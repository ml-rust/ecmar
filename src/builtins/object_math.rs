//! `Object`, `Math`, and `console` built-in namespaces.

use crate::error::{EcmaError, EcmaResult};
use crate::heap::{CellMut, CellRef, HeapObject};
use crate::property::{PropertyAttributes, PropertyDescriptor, PropertyKind};
use crate::shape::ShapeId;
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::{ConsoleEntry, ConsoleLevel, Vm};

fn set_builtin_meta(vm: &mut Vm, fn_val: JsValue, name: &str, length: i32) -> EcmaResult<()> {
    if let Some(h) = fn_val.as_handle() {
        let bag = vm.resolve_prop_target(h)?;
        let desc = PropertyDescriptor::data(PropertyAttributes::new(false, false, true));
        let name_val = vm.heap.alloc_string(name)?;
        let _ = vm.heap.define_property(
            bag,
            "length",
            JsValue::from_int(length),
            desc,
            &mut vm.shapes,
        )?;
        let _ = vm
            .heap
            .define_property(bag, "name", name_val, desc, &mut vm.shapes)?;
    }
    Ok(())
}

pub(crate) fn install_object(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let id = vm.alloc_native_id(crate::vm::NativeCallable::BuiltinCtor {
        ctor: obj_ctor,
        prototype: proto,
    });
    let ctor = JsValue::from_handle(vm.heap.alloc(HeapObject::NativeFn(id))?);
    set_builtin_meta(vm, ctor, "Object", 1)?;
    let methods: [(&str, crate::vm::BuiltinFn, i32); 23] = [
        ("keys", obj_keys, 1),
        ("values", obj_values, 1),
        ("entries", obj_entries, 1),
        ("fromEntries", obj_from_entries, 1),
        ("groupBy", obj_group_by, 2),
        ("assign", obj_assign, 2),
        ("defineProperty", obj_define_property, 3),
        ("defineProperties", obj_define_properties, 2),
        (
            "getOwnPropertyDescriptor",
            obj_get_own_property_descriptor,
            2,
        ),
        (
            "getOwnPropertyDescriptors",
            obj_get_own_property_descriptors,
            1,
        ),
        ("getOwnPropertyNames", obj_get_own_property_names, 1),
        ("getOwnPropertySymbols", obj_get_own_property_symbols, 1),
        ("create", obj_create, 2),
        ("getPrototypeOf", obj_get_prototype_of, 1),
        ("setPrototypeOf", obj_set_prototype_of, 2),
        ("freeze", obj_freeze, 1),
        ("seal", obj_seal, 1),
        ("preventExtensions", obj_prevent_extensions, 1),
        ("isFrozen", obj_is_frozen, 1),
        ("isSealed", obj_is_sealed, 1),
        ("isExtensible", obj_is_extensible, 1),
        ("hasOwn", obj_has_own, 2),
        ("is", obj_is, 2),
    ];
    let non_enum = PropertyDescriptor::data(PropertyAttributes::new(true, false, true));
    let non_enum_fixed = PropertyDescriptor::data(PropertyAttributes::new(false, false, false));
    if let Some(ctor_h) = ctor.as_handle() {
        let bag = vm.resolve_prop_target(ctor_h)?;
        for (name, f, len) in methods {
            let val = vm.alloc_builtin(f)?;
            set_builtin_meta(vm, val, name, len)?;
            if name == "assign" {
                vm.tag_builtin(val, crate::ic::BuiltinId::ObjectAssign);
            }
            let _ = vm
                .heap
                .define_property(bag, name, val, non_enum, &mut vm.shapes)?;
        }
        let _ = vm.heap.define_property(
            bag,
            "prototype",
            JsValue::from_handle(proto),
            non_enum_fixed,
            &mut vm.shapes,
        )?;
    }
    vm.cur_realm.globals.insert("Object".into(), ctor);
    let _ = vm
        .heap
        .define_property(proto, "constructor", ctor, non_enum, &mut vm.shapes)?;

    let proto_methods: [(&str, crate::vm::BuiltinFn, i32); 10] = [
        ("hasOwnProperty", obj_proto_has_own_property, 1),
        ("toString", obj_proto_to_string, 0),
        ("toLocaleString", obj_proto_to_locale_string, 0),
        ("valueOf", obj_proto_value_of, 0),
        ("isPrototypeOf", obj_proto_is_prototype_of, 1),
        ("propertyIsEnumerable", obj_proto_property_is_enumerable, 1),
        ("__defineGetter__", obj_proto_define_getter, 2),
        ("__defineSetter__", obj_proto_define_setter, 2),
        ("__lookupGetter__", obj_proto_lookup_getter, 1),
        ("__lookupSetter__", obj_proto_lookup_setter, 1),
    ];
    for (name, f, len) in proto_methods {
        let val = vm.alloc_builtin(f)?;
        if name == "hasOwnProperty" {
            vm.tag_builtin(val, crate::ic::BuiltinId::ObjectHasOwnProperty);
        }
        set_builtin_meta(vm, val, name, len)?;
        let _ = vm
            .heap
            .define_property(proto, name, val, non_enum, &mut vm.shapes)?;
    }

    let proto_getter = vm.alloc_builtin(obj_proto_get)?;
    set_builtin_meta(vm, proto_getter, "get __proto__", 0)?;
    let proto_setter = vm.alloc_builtin(obj_proto_set)?;
    set_builtin_meta(vm, proto_setter, "set __proto__", 1)?;
    vm.define_accessor(
        proto,
        "__proto__",
        Some(proto_getter),
        Some(proto_setter),
        PropertyAttributes::new(false, false, true),
    )?;
    install_boolean(vm, proto)?;
    Ok(())
}

fn install_boolean(vm: &mut Vm, obj_proto: Handle) -> EcmaResult<()> {
    let bool_proto = vm.heap.alloc_object(Some(obj_proto))?;
    vm.heap.mark_as_prototype(bool_proto);
    let non_enum = PropertyDescriptor::data(PropertyAttributes::new(true, false, true));
    let to_string_fn = vm.alloc_builtin(bool_to_string)?;
    let value_of_fn = vm.alloc_builtin(bool_value_of)?;
    crate::builtins::intl::set_fn_meta(vm, to_string_fn, "toString", 0)?;
    crate::builtins::intl::set_fn_meta(vm, value_of_fn, "valueOf", 0)?;
    let _ = vm.heap.define_property(
        bool_proto,
        "toString",
        to_string_fn,
        non_enum,
        &mut vm.shapes,
    )?;
    let _ =
        vm.heap
            .define_property(bool_proto, "valueOf", value_of_fn, non_enum, &mut vm.shapes)?;

    let id = vm.alloc_native_id(crate::vm::NativeCallable::BuiltinCtor {
        ctor: boolean_ctor,
        prototype: bool_proto,
    });
    let ctor = JsValue::from_handle(vm.heap.alloc(HeapObject::NativeFn(id))?);
    let non_enum_fixed = PropertyDescriptor::data(PropertyAttributes::new(false, false, false));
    if let Some(ctor_h) = ctor.as_handle() {
        let bag = vm.resolve_prop_target(ctor_h)?;
        let _ = vm.heap.define_property(
            bag,
            "prototype",
            JsValue::from_handle(bool_proto),
            non_enum_fixed,
            &mut vm.shapes,
        )?;
    }
    let non_enum = PropertyDescriptor::data(PropertyAttributes::new(true, false, true));
    let _ = vm
        .heap
        .define_property(bool_proto, "constructor", ctor, non_enum, &mut vm.shapes)?;
    vm.cur_realm.globals.insert("Boolean".into(), ctor);
    Ok(())
}

/// Internal `[[BooleanData]]` slot attached to boxed `Boolean` wrapper objects.
/// Internal state for ordinary and mapped `arguments` objects (ES §10.4.4).
///
/// For sloppy-mode functions with simple parameter lists, `param_map[i]` holds
/// `Some((ctx_val, slot))` for each mapped index `i < argc` pointing into the
/// function's root context cell.
#[derive(Default)]
pub(crate) struct ArgumentsData {
    param_map: Vec<Option<(JsValue, u16)>>,
}

impl ArgumentsData {
    pub(crate) fn new() -> Self {
        Self {
            param_map: Vec::new(),
        }
    }

    pub(crate) fn link(&mut self, idx: usize, ctx_val: JsValue, slot: u16) {
        if self.param_map.len() <= idx {
            self.param_map.resize(idx + 1, None);
        }
        self.param_map[idx] = Some((ctx_val, slot));
    }

    pub(crate) fn unlink(&mut self, idx: usize) {
        if let Some(entry) = self.param_map.get_mut(idx) {
            *entry = None;
        }
    }

    pub(crate) fn get(&self, idx: usize) -> Option<(JsValue, u16)> {
        self.param_map.get(idx).copied().flatten()
    }

    #[inline]
    pub(crate) fn is_unmapped(&self) -> bool {
        self.param_map.is_empty() || self.param_map.iter().all(Option::is_none)
    }

    /// Returns every index that is still mapped, with its context and slot.
    fn links(&self) -> Vec<(usize, JsValue, u16)> {
        self.param_map
            .iter()
            .enumerate()
            .filter_map(|(idx, entry)| entry.map(|(ctx_val, slot)| (idx, ctx_val, slot)))
            .collect()
    }
}

/// Ends the mapping of every index of an `arguments` object, keeping the current values.
///
/// Freezing makes each index read-only, which removes it from the `[[ParameterMap]]`
/// (ES §10.4.4.2). This does nothing for other objects.
fn unlink_all_arguments(vm: &mut Vm, h: Handle) -> EcmaResult<()> {
    let Some(data) = vm.heap.host_data::<ArgumentsData>(h) else {
        return Ok(());
    };
    for (idx, ctx_val, slot) in data.links() {
        let key = idx.to_string();
        if let Some(ctx_h) = ctx_val.as_handle()
            && let Some(live) = vm.heap.context_slot(ctx_h, slot)
            && let Some((_, desc)) = vm.heap.get_property_descriptor(h, &key, &vm.shapes)
        {
            let key = vm.shapes.atoms.key(&key);
            vm.heap
                .force_define_property_key(h, key, live, desc, &mut vm.shapes)?;
        }
        if let Some(data) = vm.heap.host_data_mut::<ArgumentsData>(h) {
            data.unlink(idx);
        }
    }
    Ok(())
}

impl crate::HostData for ArgumentsData {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn trace(&self, visitor: &mut dyn FnMut(JsValue)) {
        for &(ctx_val, _) in self.param_map.iter().flatten() {
            visitor(ctx_val);
        }
    }
}

struct BooleanData(bool);

/// Returns the `[[BooleanData]]` slot of a boxed `Boolean` object.
pub(crate) fn boolean_data(vm: &Vm, h: Handle) -> Option<bool> {
    vm.heap.host_data::<BooleanData>(h).map(|d| d.0)
}

impl crate::HostData for BooleanData {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

fn is_fresh_boolean_instance(vm: &Vm, this: JsValue) -> Option<Handle> {
    let target = vm.cur_realm.bool_proto?;
    let h = this.as_handle()?;
    if h.kind() != HeapKind::Object {
        return None;
    }
    let obj = vm.heap.obj(h)?;
    if obj.has_host_data() {
        return None;
    }
    let mut cur = obj.proto();
    for _ in 0..32 {
        let p = cur?;
        if p == target {
            return Some(h);
        }
        cur = match vm.heap.obj(p) {
            Some(po) => po.proto(),
            _ => None,
        };
    }
    None
}

fn receiver_bool(vm: &Vm, this: JsValue) -> EcmaResult<bool> {
    if let Some(b) = this.as_bool() {
        return Ok(b);
    }
    if let Some(h) = this.as_handle() {
        if let Some(bd) = vm.heap.host_data::<BooleanData>(h) {
            return Ok(bd.0);
        }
        if vm.cur_realm.bool_proto == Some(h) {
            return Ok(false);
        }
    }
    Err(EcmaError::TypeError("Expected Boolean receiver".into()))
}

fn boolean_ctor(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let b = vm.is_truthy(val);
    if let Some(h) = is_fresh_boolean_instance(vm, this) {
        vm.heap.set_host_data(h, Box::new(BooleanData(b)))?;
        return Ok(this);
    }
    Ok(JsValue::from_bool(b))
}

fn bool_to_string(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let b = receiver_bool(vm, this)?;
    vm.heap.alloc_string(if b { "true" } else { "false" })
}

fn bool_value_of(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let b = receiver_bool(vm, this)?;
    Ok(JsValue::from_bool(b))
}

fn obj_ctor(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    // ES2024 §20.1.1.1 step 1:
    // If NewTarget is neither undefined nor the active function, return
    // OrdinaryCreateFromConstructor(NewTarget, "%Object.prototype%").
    if let Some(nt) = vm.active_new_target
        && !nt.is_undefined()
        && vm.cur_realm.globals.get("Object").copied() != Some(nt)
    {
        let proto = match nt.as_handle() {
            Some(_) => {
                let p = vm.get_property(nt, "prototype")?;
                p.as_handle().filter(|h| is_object_like_handle(*h))
            }
            None => None,
        }
        .or(vm.cur_realm.object_proto);
        let obj = vm.heap.alloc_object(proto)?;
        return Ok(JsValue::from_handle(obj));
    }
    let Some(val) = args.first().copied() else {
        let obj = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
        return Ok(JsValue::from_handle(obj));
    };
    if val.is_nullish() {
        let obj = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
        return Ok(JsValue::from_handle(obj));
    }
    to_object_for_assign(vm, val)
}

fn lookup_to_string_tag(vm: &mut Vm, target: JsValue) -> EcmaResult<Option<String>> {
    let Some(sym_ctor) = vm.cur_realm.globals.get("Symbol").copied() else {
        return Ok(None);
    };
    let sym = vm.get_property(sym_ctor, "toStringTag")?;
    if sym.is_undefined() {
        return Ok(None);
    }
    let key = vm.to_property_key(sym).into_owned();
    let tag_val = vm.get_property(target, &key)?;
    Ok(vm.heap.as_str(tag_val).map(std::borrow::Cow::into_owned))
}

pub(crate) fn obj_proto_has_own_property(
    vm: &mut Vm,
    this: JsValue,
    args: &[JsValue],
) -> EcmaResult<JsValue> {
    let key_val = args.first().copied().unwrap_or_else(JsValue::undefined);
    if let Some(h) = this.as_handle()
        && h.kind() == HeapKind::Object
        && let Some(kh) = key_val.as_handle()
        && kh.kind() == HeapKind::String
        && Some(h) != vm.cur_realm.global_this.as_handle()
        && !vm.heap.is_host_collection(h)
        && let Some((shape, _allow_writable)) = vm
            .heap
            .obj(h)
            .filter(|o| !o.is_dict())
            .map(|o| (o.shape(), !o.frozen() && !o.is_prototype()))
        && let Some(prop_key) = vm.lookup_string_handle_key(kh)
        && let crate::atom::PropertyKey::String(_atom) = prop_key
    {
        #[cfg(feature = "jit")]
        let allow_writable = _allow_writable;
        if let Some(_slot_idx) = vm.shapes.lookup_key(shape, prop_key) {
            #[cfg(feature = "jit")]
            vm.record_mega_prop_own(shape, _atom, _slot_idx, allow_writable);
            return Ok(JsValue::from_bool(true));
        }
        #[cfg(feature = "jit")]
        vm.record_mega_prop_absent(shape, _atom);
        return Ok(JsValue::from_bool(false));
    }
    let prim_key = to_property_key_primitive_throwing(vm, key_val)?;
    if this.is_nullish() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    has_own_prim_key_impl(vm, this, prim_key)
}

pub(crate) fn obj_proto_to_string(
    vm: &mut Vm,
    this: JsValue,
    _args: &[JsValue],
) -> EcmaResult<JsValue> {
    if this.is_undefined() {
        return vm.heap.alloc_string("[object Undefined]");
    }
    if this.is_null() {
        return vm.heap.alloc_string("[object Null]");
    }
    if this.as_bool().is_some() {
        if let Some(proto) = vm.cur_realm.bool_proto
            && let Some(custom) = lookup_to_string_tag(vm, JsValue::from_handle(proto))?
        {
            return vm.heap.alloc_string(format!("[object {custom}]"));
        }
        return vm.heap.alloc_string("[object Boolean]");
    }
    if this.is_number() {
        if let Some(proto) = vm.cur_realm.number_proto
            && let Some(custom) = lookup_to_string_tag(vm, JsValue::from_handle(proto))?
        {
            return vm.heap.alloc_string(format!("[object {custom}]"));
        }
        return vm.heap.alloc_string("[object Number]");
    }
    let Some(h) = this.as_handle() else {
        return vm.heap.alloc_string("[object Object]");
    };
    // ES2024 §20.1.3.6 step 4: IsArray(O) runs BEFORE Get(O, @@toStringTag) and throws
    // TypeError on a revoked Proxy.
    let builtin_tag = if h.kind() == HeapKind::Proxy {
        let mut cur = h;
        let mut depth = 0usize;
        loop {
            if depth >= 64 {
                break "Object";
            }
            let (target, _handler) = crate::builtins::proxy::proxy_parts(vm, cur)?;
            match target.as_handle() {
                Some(th) if th.kind() == HeapKind::Proxy => {
                    cur = th;
                    depth += 1;
                }
                Some(th) if th.kind() == HeapKind::Array => break "Array",
                Some(th) if th.kind() == HeapKind::Function || th.kind() == HeapKind::NativeFn => {
                    break "Function";
                }
                _ => break "Object",
            }
        }
    } else {
        match h.kind() {
            HeapKind::Array => "Array",
            HeapKind::Function | HeapKind::NativeFn => "Function",
            HeapKind::String => "String",
            HeapKind::RegExp => "RegExp",
            HeapKind::Object => {
                if crate::builtins::error_builtins::is_error_object(vm, this) {
                    "Error"
                } else if vm.heap.host_data::<ArgumentsData>(h).is_some() {
                    "Arguments"
                } else if vm
                    .heap
                    .host_data::<crate::builtins::date::DateData>(h)
                    .is_some()
                {
                    "Date"
                } else if vm.heap.host_data::<BooleanData>(h).is_some() {
                    "Boolean"
                } else if super::string::has_string_data(vm, h) {
                    "String"
                } else if super::number::has_number_data(vm, h) {
                    "Number"
                } else {
                    "Object"
                }
            }
            HeapKind::Symbol
            | HeapKind::BigInt
            | HeapKind::Map
            | HeapKind::Set
            | HeapKind::Promise
            | HeapKind::ArrayBuffer
            | HeapKind::SharedArrayBuffer
            | HeapKind::DataView
            | HeapKind::TypedArray
            | HeapKind::WeakMap
            | HeapKind::WeakSet
            | HeapKind::WeakRef
            | HeapKind::FinalizationRegistry
            | HeapKind::Generator
            | HeapKind::Proxy
            | HeapKind::Iterator
            | HeapKind::Context => "Object",
        }
    };
    if h.kind() == HeapKind::Iterator
        && let Some(sub_proto) = crate::builtins::iterator::iterator_instance_proto(vm, h)
        && let Some(custom) = lookup_to_string_tag(vm, JsValue::from_handle(sub_proto))?
    {
        return vm.heap.alloc_string(format!("[object {custom}]"));
    }
    if let Some(custom) = lookup_to_string_tag(vm, this)? {
        return vm.heap.alloc_string(format!("[object {custom}]"));
    }
    let fn_handle = if h.kind() == HeapKind::Proxy {
        unwrap_proxy_target(vm, this).unwrap_or(h)
    } else {
        h
    };
    if fn_handle.kind() == HeapKind::Function {
        let fn_proto = match vm.heap.func(fn_handle) {
            Some(f) if f.is_async() && f.is_generator() => vm.cur_realm.async_generator_fn_proto,
            Some(f) if f.is_generator() => vm.cur_realm.generator_fn_proto,
            Some(f) if f.is_async() => vm.cur_realm.async_fn_proto,
            _ => None,
        };
        if let Some(fp) = fn_proto
            && let Some(custom) = lookup_to_string_tag(vm, JsValue::from_handle(fp))?
        {
            return vm.heap.alloc_string(format!("[object {custom}]"));
        }
    }
    vm.heap.alloc_string(format!("[object {builtin_tag}]"))
}

fn obj_proto_to_locale_string(
    vm: &mut Vm,
    this: JsValue,
    _args: &[JsValue],
) -> EcmaResult<JsValue> {
    if this.is_nullish() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    let to_str = vm.get_property(this, "toString")?;
    vm.call_value(to_str, this, &[])
}

fn obj_proto_value_of(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    if this.is_nullish() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    to_object_for_assign(vm, this)
}

fn obj_proto_define_accessor(
    vm: &mut Vm,
    this: JsValue,
    args: &[JsValue],
    is_getter: bool,
) -> EcmaResult<JsValue> {
    if this.is_nullish() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    let func = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let is_callable = func
        .as_handle()
        .is_some_and(|h| matches!(h.kind(), HeapKind::Function | HeapKind::NativeFn));
    if !is_callable {
        let label = if is_getter { "Getter" } else { "Setter" };
        return Err(EcmaError::TypeError(format!("{label} must be a function")));
    }
    let key_val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let key = to_property_key_throwing(vm, key_val)?;
    let Some(h) = this.as_handle().filter(|h| is_object_like_handle(*h)) else {
        return Ok(JsValue::undefined());
    };
    vm.push_root(func);
    let desc_obj = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
    vm.push_root(JsValue::from_handle(desc_obj));
    let acc_field = if is_getter { "get" } else { "set" };
    let data_default = PropertyDescriptor::data(PropertyAttributes::DATA_DEFAULT);
    let _ = vm
        .heap
        .define_property(desc_obj, acc_field, func, data_default, &mut vm.shapes)?;
    let _ = vm.heap.define_property(
        desc_obj,
        "enumerable",
        JsValue::from_bool(true),
        data_default,
        &mut vm.shapes,
    )?;
    let _ = vm.heap.define_property(
        desc_obj,
        "configurable",
        JsValue::from_bool(true),
        data_default,
        &mut vm.shapes,
    )?;
    if h.kind() == HeapKind::Proxy {
        let key_arg = key_string_to_js_value(vm, &key)?;
        vm.push_root(key_arg);
        let ok = crate::builtins::proxy::proxy_define_property(
            vm,
            h,
            key_arg,
            JsValue::from_handle(desc_obj),
        )?;
        if !ok {
            return Err(EcmaError::TypeError(format!(
                "Cannot define property: {}",
                vm.format_property_key(key)
            )));
        }
        return Ok(JsValue::undefined());
    }
    let target_h = resolve_define_target(vm, this, "Object.defineProperty")?;
    if let Some(target_h) = target_h {
        apply_define_property(vm, target_h, &key, JsValue::from_handle(desc_obj))?;
        if let Some(orig_h) = this.as_handle()
            && orig_h != target_h
        {
            vm.on_proto_mutated(orig_h);
        }
    }
    Ok(JsValue::undefined())
}

fn obj_proto_define_getter(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    obj_proto_define_accessor(vm, this, args, true)
}

fn obj_proto_define_setter(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    obj_proto_define_accessor(vm, this, args, false)
}

fn obj_proto_lookup_accessor(
    vm: &mut Vm,
    this: JsValue,
    args: &[JsValue],
    is_getter: bool,
) -> EcmaResult<JsValue> {
    if this.is_nullish() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    let key_val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let key = to_property_key_throwing(vm, key_val)?;
    let Some(mut cur) = this.as_handle().filter(|h| is_object_like_handle(*h)) else {
        return Ok(JsValue::undefined());
    };
    let field = if is_getter { "get" } else { "set" };
    let mut guard = 0usize;
    loop {
        if guard > 128 {
            return Ok(JsValue::undefined());
        }
        guard += 1;
        if cur.kind() == HeapKind::Proxy {
            let iter_mark = vm.save_roots();
            let key_arg = key_string_to_js_value(vm, &key)?;
            vm.push_root(key_arg);
            let desc_val = crate::builtins::proxy_get_own_descriptor(vm, cur, key_arg)?;
            vm.push_root(desc_val);
            if !desc_val.is_undefined() {
                if let Some(dh) = desc_val.as_handle()
                    && (vm.heap.get_own_property(dh, "get", &vm.shapes).is_some()
                        || vm.heap.get_own_property(dh, "set", &vm.shapes).is_some())
                {
                    let res = vm.get_property(desc_val, field);
                    vm.restore_roots(iter_mark);
                    return res;
                }
                vm.restore_roots(iter_mark);
                return Ok(JsValue::undefined());
            }
            vm.restore_roots(iter_mark);
        } else if let Some((_, desc)) = get_own_descriptor_for(vm, cur, &key, 0)? {
            return match desc.kind {
                PropertyKind::Accessor { getter, setter } => {
                    let acc = if is_getter { getter } else { setter };
                    Ok(acc.unwrap_or_else(JsValue::undefined))
                }
                PropertyKind::Data => Ok(JsValue::undefined()),
            };
        }
        match next_proto_handle(vm, cur)? {
            Some(next) => cur = next,
            None => return Ok(JsValue::undefined()),
        }
    }
}

fn obj_proto_lookup_getter(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    obj_proto_lookup_accessor(vm, this, args, true)
}

fn obj_proto_lookup_setter(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    obj_proto_lookup_accessor(vm, this, args, false)
}

fn next_proto_handle(vm: &mut Vm, h: Handle) -> EcmaResult<Option<Handle>> {
    if h.kind() == HeapKind::Proxy {
        let proto = crate::builtins::proxy::proxy_get_prototype_of(vm, h)?;
        if proto.is_null() {
            return Ok(None);
        }
        return Ok(proto.as_handle().filter(|p| is_object_like_handle(*p)));
    }
    Ok(get_proto_handle(vm, h))
}

fn obj_proto_is_prototype_of(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    let Some(target_h) = target.as_handle().filter(|h| is_object_like_handle(*h)) else {
        return Ok(JsValue::from_bool(false));
    };
    if this.is_nullish() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    let Some(this_h) = this.as_handle() else {
        return Ok(JsValue::from_bool(false));
    };
    let mut cur = next_proto_handle(vm, target_h)?;
    let mut guard = 0usize;
    while let Some(p) = cur {
        if p == this_h {
            return Ok(JsValue::from_bool(true));
        }
        if guard > 64 {
            break;
        }
        guard += 1;
        cur = next_proto_handle(vm, p)?;
    }
    Ok(JsValue::from_bool(false))
}

fn obj_proto_property_is_enumerable(
    vm: &mut Vm,
    this: JsValue,
    args: &[JsValue],
) -> EcmaResult<JsValue> {
    let key =
        to_property_key_throwing(vm, args.first().copied().unwrap_or_else(JsValue::undefined))?;
    if this.is_nullish() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    let Some(h) = this.as_handle() else {
        return Ok(JsValue::from_bool(false));
    };
    if vm.heap.is_host_collection(h) && !Vm::is_symbol_key(&key) {
        let desc = vm.host_collection_own_descriptor_checked(h, &key)?;
        return Ok(JsValue::from_bool(
            desc.is_some_and(|(_, d)| d.attrs.enumerable),
        ));
    }
    let enumerable = match h.kind() {
        HeapKind::Object => vm
            .heap
            .get_property_descriptor(h, &key, &vm.shapes)
            .is_some_and(|(_, d)| d.attrs.enumerable),
        HeapKind::Array => {
            if vm.array_props_len > 0
                && let Some(&crate::vm::ArrayPropBag::Obj(bag)) = vm.array_props.get(&h)
                && let Some((_, d)) = vm.heap.get_property_descriptor(bag, &key, &vm.shapes)
            {
                d.attrs.enumerable
            } else if vm.get_regexp_match(h).is_some()
                && matches!(key.as_ref(), "index" | "input" | "groups")
            {
                true
            } else {
                array_index_of(&key)
                    .zip(vm.heap.array(h).map(|a| a.len()))
                    .is_some_and(|(idx, len)| (idx as usize) < len)
            }
        }
        HeapKind::String => array_index_of(&key)
            .zip(vm.heap.get_string(h).map(|s| s.chars().count()))
            .is_some_and(|(idx, len)| (idx as usize) < len),
        HeapKind::TypedArray => {
            if let Some(num_idx) = canonical_numeric_index_string(vm, &key) {
                is_valid_integer_index(vm, h, num_idx).is_some()
            } else {
                existing_prop_bag(vm, h).is_some_and(|bag| {
                    vm.heap
                        .get_property_descriptor(bag, &key, &vm.shapes)
                        .is_some_and(|(_, desc)| desc.attrs.enumerable)
                })
            }
        }
        HeapKind::Proxy => {
            let key_val = if Vm::is_symbol_key(&key) {
                if let Some(arg0) = args.first().copied()
                    && arg0
                        .as_handle()
                        .is_some_and(|ah| vm.heap.symbol(ah).is_some())
                {
                    arg0
                } else if let Ok(id) = key[crate::vm::SYMBOL_KEY_PREFIX.len()..].parse::<u64>() {
                    let desc = vm.symbol_description(id);
                    let sym_h = vm.symbol_for_id(id, desc)?;
                    JsValue::from_handle(sym_h)
                } else {
                    vm.heap.alloc_string(key.clone())?
                }
            } else {
                vm.heap.alloc_string_from_key(&key)?
            };
            vm.push_root(key_val);
            let desc = crate::builtins::proxy::proxy_get_own_descriptor(vm, h, key_val)?;
            vm.push_root(desc);
            if desc.is_undefined() {
                false
            } else {
                let en = vm.get_property(desc, "enumerable")?;
                vm.is_truthy(en)
            }
        }
        _ => existing_prop_bag(vm, h).is_some_and(|bag| {
            vm.heap
                .get_property_descriptor(bag, &key, &vm.shapes)
                .is_some_and(|(_, desc)| desc.attrs.enumerable)
        }),
    };
    Ok(JsValue::from_bool(enumerable))
}

fn fn_proto_noop(_vm: &mut Vm, _this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    Ok(JsValue::undefined())
}

pub(crate) fn install_function(vm: &mut Vm, obj_proto: Handle) -> EcmaResult<()> {
    let fn_proto_val = vm.alloc_builtin(fn_proto_noop)?;
    let Some(fn_proto) = fn_proto_val.as_handle() else {
        return Err(EcmaError::TypeError(
            "Failed to allocate Function.prototype".into(),
        ));
    };
    if let Some(id) = vm.heap.native_fn(fn_proto) {
        vm.native_protos.insert(id.0, obj_proto);
        vm.mark_native_proto_dirty(id.0);
    }
    let fn_proto_bag = vm.resolve_prop_target(fn_proto)?;
    vm.heap.mark_as_prototype(fn_proto_bag);
    set_builtin_meta(vm, fn_proto_val, "", 0)?;
    let non_enum = PropertyDescriptor::data(PropertyAttributes::new(true, false, true));
    let call_fn = vm.alloc_builtin(fn_call)?;
    set_builtin_meta(vm, call_fn, "call", 1)?;
    let apply_fn = vm.alloc_builtin(fn_apply)?;
    set_builtin_meta(vm, apply_fn, "apply", 2)?;
    let bind_fn = vm.alloc_builtin(fn_bind)?;
    set_builtin_meta(vm, bind_fn, "bind", 1)?;
    let to_string_fn = vm.alloc_builtin(fn_to_string)?;
    set_builtin_meta(vm, to_string_fn, "toString", 0)?;
    let _ = vm
        .heap
        .define_property(fn_proto_bag, "call", call_fn, non_enum, &mut vm.shapes)?;
    let _ = vm
        .heap
        .define_property(fn_proto_bag, "apply", apply_fn, non_enum, &mut vm.shapes)?;
    let _ = vm
        .heap
        .define_property(fn_proto_bag, "bind", bind_fn, non_enum, &mut vm.shapes)?;
    let _ = vm.heap.define_property(
        fn_proto_bag,
        "toString",
        to_string_fn,
        non_enum,
        &mut vm.shapes,
    )?;
    let throw_type_err = vm.alloc_builtin(throw_type_error)?;
    if let Some(h) = throw_type_err.as_handle() {
        let bag = vm.resolve_prop_target(h)?;
        let ro_desc = PropertyDescriptor::data(PropertyAttributes::new(false, false, false));
        let empty = vm.heap.alloc_string(String::new())?;
        let _ = vm.heap.define_property(
            bag,
            "length",
            JsValue::from_int(0),
            ro_desc,
            &mut vm.shapes,
        )?;
        let _ = vm
            .heap
            .define_property(bag, "name", empty, ro_desc, &mut vm.shapes)?;
        if let Some(mut o) = vm.heap.obj_mut(bag) {
            o.set_extensible(false);
        }
    }
    vm.cur_realm.throw_type_error = throw_type_err.as_handle();
    let restricted_desc = PropertyDescriptor::accessor(
        Some(throw_type_err),
        Some(throw_type_err),
        PropertyAttributes::new(false, false, true),
    );
    let _ = vm.heap.define_property(
        fn_proto_bag,
        "caller",
        JsValue::undefined(),
        restricted_desc,
        &mut vm.shapes,
    )?;
    let _ = vm.heap.define_property(
        fn_proto_bag,
        "arguments",
        JsValue::undefined(),
        restricted_desc,
        &mut vm.shapes,
    )?;
    vm.cur_realm.function_proto = Some(fn_proto);
    vm.heap.mark_as_prototype(fn_proto);
    #[cfg(feature = "jit")]
    vm.sync_fn_call_apply_bits();
    Ok(())
}

fn throw_type_error(_vm: &mut Vm, _this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    Err(EcmaError::TypeError(
        "'caller', 'callee', and 'arguments' properties may not be accessed on strict mode functions or the arguments objects for calls to them".into(),
    ))
}

fn is_valid_native_fn_name(name: &str) -> bool {
    let ident = name
        .strip_prefix("get ")
        .or_else(|| name.strip_prefix("set "))
        .unwrap_or(name);
    let mut chars = ident.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphanumeric() || first == '_' || first == '$') {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$')
}

fn format_native_fn(name: &str) -> String {
    if is_valid_native_fn_name(name) {
        format!("function {name}() {{ [native code] }}")
    } else {
        "function () { [native code] }".into()
    }
}

fn fn_to_string(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Value is not a function".into()));
    };
    let text = match h.kind() {
        HeapKind::Function => {
            if let Some(src) = vm
                .heap
                .func(h)
                .and_then(|f| vm.protos.get(f.proto_id() as usize))
                .and_then(|p| p.source_text.as_deref().or_else(|| p.source_slice()))
            {
                src.to_string()
            } else {
                let name = match vm.heap.func(h) {
                    Some(f) => {
                        let (props, proto_id) = (f.props(), f.proto_id());
                        let own_name = props
                            .and_then(|p| vm.heap.get_own_property(p, "name", &vm.shapes))
                            .and_then(|v| vm.heap.as_str(v))
                            .map(std::borrow::Cow::into_owned);
                        own_name.unwrap_or_else(|| {
                            vm.protos
                                .get(proto_id as usize)
                                .and_then(|p| p.name.clone())
                                .unwrap_or_default()
                        })
                    }
                    _ => String::new(),
                };
                format_native_fn(&name)
            }
        }
        HeapKind::NativeFn => {
            let name = match vm.heap.native_fn(h) {
                Some(id) => vm
                    .native_props
                    .get(&id.0)
                    .and_then(|p| vm.heap.get_own_property(*p, "name", &vm.shapes))
                    .and_then(|v| vm.heap.as_str(v))
                    .map(std::borrow::Cow::into_owned)
                    .unwrap_or_default(),
                _ => String::new(),
            };
            format_native_fn(&name)
        }
        HeapKind::Proxy => {
            let mut cur = this;
            let mut hops = 0usize;
            while let Some(ch) = cur.as_handle()
                && let Some(p) = vm.heap.proxy(ch)
                && hops < 64
            {
                cur = p.target;
                hops += 1;
            }
            let target_callable = cur
                .as_handle()
                .is_some_and(|th| matches!(th.kind(), HeapKind::Function | HeapKind::NativeFn));
            if !target_callable {
                return Err(EcmaError::TypeError("Value is not a function".into()));
            }
            "function () { [native code] }".into()
        }
        _ => return Err(EcmaError::TypeError("Value is not a function".into())),
    };
    vm.heap.alloc_string(text)
}

fn check_fn_receiver(this: JsValue) -> EcmaResult<()> {
    let is_callable = this.as_handle().is_some_and(|h| {
        matches!(
            h.kind(),
            HeapKind::Function | HeapKind::NativeFn | HeapKind::Proxy
        )
    });
    if !is_callable {
        return Err(EcmaError::TypeError("Value is not a function".into()));
    }
    Ok(())
}

pub(crate) fn fn_call(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    check_fn_receiver(this)?;
    let this_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let call_args = if args.len() > 1 { &args[1..] } else { &[] };
    vm.call_value(this, this_arg, call_args)
}

pub(crate) fn fn_apply(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    check_fn_receiver(this)?;
    let this_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    match args.get(1).copied() {
        None => return vm.call_value(this, this_arg, &[]),
        Some(v) if v.is_nullish() => return vm.call_value(this, this_arg, &[]),
        Some(v) => {
            if let Some(ah) = v.as_handle()
                && ah.kind() == HeapKind::Array
                && !vm.array_props.contains_key(&ah)
                && let Some(arr) = vm.heap.array(ah)
                && arr.len() <= 8
                && !arr.iter().any(|x| x.is_empty())
            {
                let len = arr.len();
                let mut buf = [JsValue::undefined(); 8];
                buf[..len].copy_from_slice(arr.as_slice());
                return vm.call_value(this, this_arg, &buf[..len]);
            }
        }
    }
    let arg_list = match args.get(1).copied() {
        None => vm.rooted_vec(),
        Some(v) if v.is_nullish() => vm.rooted_vec(),
        Some(v) => {
            if !v.as_handle().is_some_and(is_object_like_handle) {
                return Err(EcmaError::TypeError(
                    "CreateListFromArrayLike called on non-object".into(),
                ));
            }
            vm.push_root(v);
            let len_val = vm.get_property(v, "length")?;
            let raw = vm.to_number_checked(len_val)?;
            let len = if raw.is_nan() || raw <= 0.0 {
                0usize
            } else if raw >= 9_007_199_254_740_991.0 {
                9_007_199_254_740_991.0 as usize
            } else {
                raw.trunc() as usize
            };
            let mut items = vm.rooted_vec_with_capacity(len.min(64));
            for i in 0..len {
                if i & 0x3FF == 0 {
                    vm.check_stop_signal()?;
                }
                let key = if i <= i32::MAX as usize {
                    JsValue::from_int(i as i32)
                } else {
                    JsValue::from_f64(i as f64)
                };
                let item = vm.get_index(v, key)?;
                items.push(vm, item);
            }
            items
        }
    };
    vm.call_value_rooted(this, this_arg, arg_list)
}

/// Reads the `length` and `name` that a function forwarding to `target` gets
/// (`CopyNameAndLength`).
pub(super) fn name_and_length(
    vm: &mut Vm,
    target: JsValue,
    arg_count: usize,
) -> EcmaResult<(f64, String)> {
    let mut len = 0.0_f64;
    let len_key = vm.heap.alloc_string("length")?;
    let target_has_length = has_own_impl(vm, target, len_key)?
        .as_bool()
        .unwrap_or(false);
    if target_has_length {
        let target_len = vm.get_property(target, "length")?;
        if target_len.is_number() {
            let n = target_len.as_number().unwrap_or(0.0);
            if n.is_infinite() && n.is_sign_positive() {
                len = f64::INFINITY;
            } else if n.is_infinite() && n.is_sign_negative() {
                len = 0.0;
            } else if !n.is_nan() {
                let int_len = n.trunc();
                len = (int_len - arg_count as f64).max(0.0);
            }
        }
    }
    let target_name_val = vm.get_property(target, "name")?;
    let target_name = if target_name_val
        .as_handle()
        .is_some_and(|h| h.kind() == HeapKind::String)
    {
        vm.to_js_string(target_name_val)?
    } else {
        String::new()
    };
    Ok((len, target_name))
}

/// Sets the prototype, `length` and `name` of the new forwarding native with id `id`.
pub(super) fn init_forwarder(
    vm: &mut Vm,
    id: crate::heap::NativeFnId,
    proto: Option<Handle>,
    len: f64,
    name: String,
) -> EcmaResult<()> {
    if let Some(proto) = proto {
        vm.native_protos.insert(id.0, proto);
        vm.mark_native_proto_dirty(id.0);
        vm.native_null_protos.remove(&id.0);
    } else {
        vm.native_null_protos.insert(id.0);
    }
    // Brand-new forwarding function has never been exposed to JS, so no IC can cache a
    // prototype lookup on it; allocate its prop bag without invalidating prototype cells.
    let bag = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
    vm.native_props.insert(id.0, bag);
    vm.mark_native_prop_dirty(id.0);
    let meta_desc = PropertyDescriptor::data(PropertyAttributes::new(false, false, true));
    let _ = vm.heap.define_property(
        bag,
        "length",
        JsValue::from_f64(len),
        meta_desc,
        &mut vm.shapes,
    )?;
    let name_val = vm.heap.alloc_string(name)?;
    let _ = vm
        .heap
        .define_property(bag, "name", name_val, meta_desc, &mut vm.shapes)?;
    Ok(())
}

fn fn_bind(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    check_fn_receiver(this)?;
    let this_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let target_proto = this.as_handle().and_then(|th| get_proto_handle(vm, th));
    vm.push_root(this);
    vm.push_root(this_arg);
    let bound_args = if args.len() > 1 {
        for &a in &args[1..] {
            vm.push_root(a);
        }
        args[1..].to_vec()
    } else {
        Vec::new()
    };
    let (len, target_name) = name_and_length(vm, this, bound_args.len())?;
    let bound_name = format!("bound {target_name}");
    let id = vm.alloc_native(crate::vm::NativeCallable::Bound {
        target: this,
        this_arg,
        bound_args,
    })?;
    let h = vm.heap.alloc(HeapObject::NativeFn(id))?;
    init_forwarder(vm, id, target_proto, len, bound_name)?;
    Ok(JsValue::from_handle(h))
}

/// Returns the `[[Prototype]]` of any non-proxy heap value, including subclass instances
/// of built-ins recorded in `instance_protos`.
pub(crate) fn get_proto_handle(vm: &Vm, h: Handle) -> Option<Handle> {
    match h.kind() {
        HeapKind::Object => match vm.heap.obj(h) {
            Some(o) => o.proto(),
            _ => None,
        },
        HeapKind::Array => vm.effective_builtin_proto(h, vm.cur_realm.array_proto),
        HeapKind::String => vm.cur_realm.string_proto,
        HeapKind::Promise => vm.effective_builtin_proto(h, vm.cur_realm.promise_proto),
        HeapKind::Map => vm.effective_builtin_proto(h, vm.cur_realm.map_proto),
        HeapKind::Set => vm.effective_builtin_proto(h, vm.cur_realm.set_proto),
        HeapKind::Symbol => vm.cur_realm.symbol_proto,
        HeapKind::TypedArray => {
            let default = match vm.heap.typed_array(h) {
                Some(ta) => vm
                    .cur_realm
                    .typed_array_protos
                    .get(ta.kind as usize)
                    .copied()
                    .flatten()
                    .or(vm.cur_realm.typed_array_proto),
                _ => vm.cur_realm.typed_array_proto,
            };
            vm.effective_builtin_proto(h, default)
        }
        HeapKind::RegExp => vm.effective_builtin_proto(h, vm.cur_realm.regexp_proto),
        HeapKind::Generator => {
            let default = match vm.heap.generator(h) {
                Some(g) if g.is_async => vm.cur_realm.async_generator_proto,
                _ => vm.cur_realm.generator_proto,
            };
            vm.effective_builtin_proto(h, default)
        }
        HeapKind::ArrayBuffer => vm.effective_builtin_proto(
            h,
            vm.cur_realm
                .array_buffer_proto
                .or(vm.cur_realm.object_proto),
        ),
        HeapKind::SharedArrayBuffer => vm.effective_builtin_proto(
            h,
            vm.cur_realm
                .shared_array_buffer_proto
                .or(vm.cur_realm.object_proto),
        ),
        HeapKind::DataView => vm.effective_builtin_proto(
            h,
            vm.cur_realm.data_view_proto.or(vm.cur_realm.object_proto),
        ),
        HeapKind::WeakMap => vm.effective_builtin_proto(h, vm.cur_realm.weak_map_proto),
        HeapKind::WeakSet => vm.effective_builtin_proto(h, vm.cur_realm.weak_set_proto),
        HeapKind::WeakRef => vm.effective_builtin_proto(h, vm.cur_realm.weak_ref_proto),
        HeapKind::FinalizationRegistry => {
            vm.effective_builtin_proto(h, vm.cur_realm.finalization_registry_proto)
        }
        HeapKind::BigInt => vm.cur_realm.bigint_proto,
        HeapKind::Iterator => {
            let default = crate::builtins::iterator::iterator_instance_proto(vm, h);
            vm.effective_builtin_proto(h, default)
        }
        HeapKind::Context => None,
        HeapKind::Function => match vm.heap.func(h) {
            Some(f) => {
                if f.has_null_proto() {
                    return None;
                }
                let fn_realm = vm.realm_state(vm.heap.fn_realm(h)).unwrap_or(&vm.cur_realm);
                let default = f
                    .proto()
                    .or(if f.is_async() && f.is_generator() {
                        fn_realm.async_generator_fn_proto
                    } else if f.is_generator() {
                        fn_realm.generator_fn_proto
                    } else if f.is_async() {
                        fn_realm.async_fn_proto
                    } else {
                        None
                    })
                    .or(fn_realm.function_proto)
                    .or(fn_realm.object_proto);
                vm.effective_builtin_proto(h, default)
            }
            _ => vm.cur_realm.function_proto.or(vm.cur_realm.object_proto),
        },
        HeapKind::NativeFn => match vm.heap.native_fn(h) {
            Some(id) => {
                if vm.native_null_protos.contains(&id.0) {
                    None
                } else {
                    let nr = vm.realm_state(vm.native_realm(id)).unwrap_or(&vm.cur_realm);
                    vm.native_protos
                        .get(&id.0)
                        .copied()
                        // `Function.prototype` itself inherits from `Object.prototype`.
                        .or(nr.function_proto.filter(|&p| p != h))
                        .or(nr.object_proto)
                }
            }
            _ => vm.cur_realm.function_proto.or(vm.cur_realm.object_proto),
        },
        HeapKind::Proxy => vm.cur_realm.object_proto,
    }
}

fn same_value(vm: &Vm, a: JsValue, b: JsValue) -> bool {
    if let (Some(na), Some(nb)) = (a.as_number(), b.as_number()) {
        if na.is_nan() && nb.is_nan() {
            true
        } else {
            na.to_bits() == nb.to_bits()
        }
    } else {
        vm.strict_eq(a, b)
    }
}

fn obj_is(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let a = args.first().copied().unwrap_or_else(JsValue::undefined);
    let b = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    Ok(JsValue::from_bool(same_value(vm, a, b)))
}

fn obj_proto_get(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    if this.is_nullish() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    let Some(h) = this.as_handle() else {
        return Ok(JsValue::null());
    };
    if h.kind() == HeapKind::Proxy {
        return crate::builtins::proxy::proxy_get_prototype_of(vm, h);
    }
    if h.kind() == HeapKind::BigInt {
        vm.ensure_lazy_bigint()?;
    }
    let proto = get_proto_handle(vm, h);
    Ok(proto.map_or_else(JsValue::null, JsValue::from_handle))
}

fn obj_proto_set(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if this.is_nullish() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    let new_proto = args.first().copied().unwrap_or_else(JsValue::undefined);
    let target_proto = if new_proto.is_null() {
        None
    } else if let Some(ph) = new_proto.as_handle().filter(|h| is_object_like_handle(*h)) {
        Some(ph)
    } else {
        return Ok(JsValue::undefined());
    };
    let Some(h) = this.as_handle().filter(|h| is_object_like_handle(*h)) else {
        return Ok(JsValue::undefined());
    };
    if h.kind() == HeapKind::Proxy {
        let proto_val = target_proto.map_or_else(JsValue::null, JsValue::from_handle);
        let ok = crate::builtins::proxy::proxy_set_prototype_of(vm, h, proto_val)?;
        if !ok {
            return Err(EcmaError::TypeError("Cannot set prototype of proxy".into()));
        }
        return Ok(JsValue::undefined());
    }
    set_ordinary_prototype(vm, h, target_proto)?;
    Ok(JsValue::undefined())
}

/// Fixed-point signed two's-complement Kulisch super-accumulator for exact
/// IEEE 754 `f64` summation (exponents `-1074` .. `1229`).
struct ExactSumAccumulator {
    limbs: [u64; Self::N],
}

impl ExactSumAccumulator {
    const N: usize = 36;

    fn new() -> Self {
        Self {
            limbs: [0; Self::N],
        }
    }

    fn add(&mut self, x: f64) {
        let bits = x.to_bits();
        let exp_bits = ((bits >> 52) & 0x7ff) as usize;
        let frac = bits & ((1u64 << 52) - 1);
        let (mant, shift) = if exp_bits == 0 {
            (frac, 0usize)
        } else {
            (frac | (1u64 << 52), exp_bits - 1)
        };
        let limb = shift / 64;
        let bit = shift % 64;
        let lo = mant << bit;
        let hi = if bit == 0 { 0 } else { mant >> (64 - bit) };
        if (bits >> 63) == 0 {
            let (v, carry1) = self.limbs[limb].overflowing_add(lo);
            self.limbs[limb] = v;
            let (v, c2) = self.limbs[limb + 1].overflowing_add(hi);
            let (v, c3) = v.overflowing_add(u64::from(carry1));
            self.limbs[limb + 1] = v;
            let mut carry = c2 || c3;
            let mut idx = limb + 2;
            while carry && idx < Self::N {
                let (v, c) = self.limbs[idx].overflowing_add(1);
                self.limbs[idx] = v;
                carry = c;
                idx += 1;
            }
        } else {
            let (v, borrow1) = self.limbs[limb].overflowing_sub(lo);
            self.limbs[limb] = v;
            let (v, b2) = self.limbs[limb + 1].overflowing_sub(hi);
            let (v, b3) = v.overflowing_sub(u64::from(borrow1));
            self.limbs[limb + 1] = v;
            let mut borrow = b2 || b3;
            let mut idx = limb + 2;
            while borrow && idx < Self::N {
                let (v, b) = self.limbs[idx].overflowing_sub(1);
                self.limbs[idx] = v;
                borrow = b;
                idx += 1;
            }
        }
    }

    fn get_bit(&self, bit_idx: usize) -> bool {
        ((self.limbs[bit_idx / 64] >> (bit_idx % 64)) & 1) != 0
    }

    fn any_bit_below(&self, bit_idx: usize) -> bool {
        let limb = bit_idx / 64;
        let rem = bit_idx % 64;
        if rem != 0 && (self.limbs[limb] & ((1u64 << rem) - 1)) != 0 {
            return true;
        }
        self.limbs[..limb].iter().any(|&w| w != 0)
    }

    fn read_53_bits(&self, start: usize) -> u64 {
        let limb = start / 64;
        let bit = start % 64;
        let mut val = self.limbs[limb] >> bit;
        if bit > 11 && limb + 1 < Self::N {
            val |= self.limbs[limb + 1] << (64 - bit);
        }
        val & ((1u64 << 53) - 1)
    }

    fn into_f64(mut self) -> f64 {
        let neg = (self.limbs[Self::N - 1] >> 63) != 0;
        if neg {
            let mut carry = true;
            for w in &mut self.limbs {
                let inv = !*w;
                let (v, c) = inv.overflowing_add(u64::from(carry));
                *w = v;
                carry = c;
            }
        }
        let mut msb_opt = None;
        for i in (0..Self::N).rev() {
            if self.limbs[i] != 0 {
                msb_opt = Some(i * 64 + (63 - self.limbs[i].leading_zeros() as usize));
                break;
            }
        }
        let Some(msb) = msb_opt else {
            return 0.0;
        };
        let sign_bit = u64::from(neg) << 63;
        if msb <= 51 {
            return f64::from_bits(sign_bit | self.limbs[0]);
        }
        let mut biased_exp = msb - 51;
        if biased_exp >= 2047 {
            return if neg {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
        }
        let p = msb - 52;
        let mut sig = self.read_53_bits(p);
        if p > 0 {
            let half = self.get_bit(p - 1);
            let sticky = self.any_bit_below(p - 1);
            if half && (sticky || (sig & 1) != 0) {
                sig += 1;
                if sig == (1u64 << 53) {
                    sig >>= 1;
                    biased_exp += 1;
                }
            }
        }
        if biased_exp >= 2047 {
            return if neg {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
        }
        let frac = sig & ((1u64 << 52) - 1);
        f64::from_bits(sign_bit | ((biased_exp as u64) << 52) | frac)
    }
}

fn math_sum_precise(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum SumState {
        MinusZero,
        Finite,
        PlusInf,
        MinusInf,
        NotANumber,
    }

    let items = args.first().copied().unwrap_or_else(JsValue::undefined);
    if items.is_nullish() {
        return Err(EcmaError::TypeError(
            "Math.sumPrecise requires an iterable".into(),
        ));
    }
    let iter_h = crate::builtins::iterator::make_iterator_handle(vm, items)?;
    let root_mark = vm.save_roots();
    vm.push_root(JsValue::from_handle(iter_h));

    let mut state = SumState::MinusZero;
    let mut acc = ExactSumAccumulator::new();
    let res: EcmaResult<f64> = (|| {
        while let Some(val) = crate::builtins::iterator::next_iterator_value(vm, iter_h)? {
            let Some(n) = val.as_number() else {
                close_iterator(vm, iter_h);
                return Err(EcmaError::TypeError(
                    "Math.sumPrecise values must be numbers".into(),
                ));
            };
            if n.is_nan() {
                state = SumState::NotANumber;
            } else if n == f64::INFINITY {
                state = match state {
                    SumState::MinusInf | SumState::NotANumber => SumState::NotANumber,
                    _ => SumState::PlusInf,
                };
            } else if n == f64::NEG_INFINITY {
                state = match state {
                    SumState::PlusInf | SumState::NotANumber => SumState::NotANumber,
                    _ => SumState::MinusInf,
                };
            } else if n == 0.0 {
                if !n.is_sign_negative() && state == SumState::MinusZero {
                    state = SumState::Finite;
                }
            } else {
                if state == SumState::MinusZero {
                    state = SumState::Finite;
                }
                if state == SumState::Finite {
                    acc.add(n);
                }
            }
        }
        Ok(match state {
            SumState::NotANumber => f64::NAN,
            SumState::PlusInf => f64::INFINITY,
            SumState::MinusInf => f64::NEG_INFINITY,
            SumState::MinusZero => -0.0,
            SumState::Finite => acc.into_f64(),
        })
    })();
    vm.restore_roots(root_mark);
    Ok(Vm::number_to_value(res?))
}

pub(crate) fn install_math(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let math = vm.heap.alloc_object(Some(proto))?;
    let methods: [(&str, crate::vm::BuiltinFn, i32); 35] = [
        ("floor", math_floor, 1),
        ("ceil", math_ceil, 1),
        ("round", math_round, 1),
        ("trunc", math_trunc, 1),
        ("sign", math_sign, 1),
        ("abs", math_abs, 1),
        ("min", math_min, 2),
        ("max", math_max, 2),
        ("sqrt", math_sqrt, 1),
        ("cbrt", math_cbrt, 1),
        ("pow", math_pow, 2),
        ("exp", math_exp, 1),
        ("expm1", math_expm1, 1),
        ("log", math_log, 1),
        ("log2", math_log2, 1),
        ("log10", math_log10, 1),
        ("log1p", math_log1p, 1),
        ("sin", math_sin, 1),
        ("cos", math_cos, 1),
        ("tan", math_tan, 1),
        ("asin", math_asin, 1),
        ("acos", math_acos, 1),
        ("atan", math_atan, 1),
        ("atan2", math_atan2, 2),
        ("sinh", math_sinh, 1),
        ("cosh", math_cosh, 1),
        ("tanh", math_tanh, 1),
        ("clz32", math_clz32, 1),
        ("imul", math_imul, 2),
        ("fround", math_fround, 1),
        ("f16round", math_f16round, 1),
        ("hypot", math_hypot, 2),
        ("random", math_random, 0),
        ("sumPrecise", math_sum_precise, 1),
        (
            "acosh",
            |vm, _, a| {
                let n = match a.first() {
                    Some(v) => vm.to_number_checked(*v)?,
                    None => f64::NAN,
                };
                Ok(Vm::number_to_value(n.acosh()))
            },
            1,
        ),
    ];
    let method_desc = PropertyDescriptor::data(PropertyAttributes::new(true, false, true));
    for (name, f, len) in methods {
        let val = vm.alloc_builtin(f)?;
        set_builtin_meta(vm, val, name, len)?;
        match name {
            "floor" => vm.tag_builtin(val, crate::ic::BuiltinId::MathFloor),
            "abs" => vm.tag_builtin(val, crate::ic::BuiltinId::MathAbs),
            "min" => vm.tag_builtin(val, crate::ic::BuiltinId::MathMin),
            "max" => vm.tag_builtin(val, crate::ic::BuiltinId::MathMax),
            "sqrt" => vm.tag_builtin(val, crate::ic::BuiltinId::MathSqrt),
            "sin" => vm.tag_builtin(val, crate::ic::BuiltinId::MathSin),
            "cos" => vm.tag_builtin(val, crate::ic::BuiltinId::MathCos),
            "imul" => vm.tag_builtin(val, crate::ic::BuiltinId::MathImul),
            _ => {}
        }
        let _ = vm
            .heap
            .define_property(math, name, val, method_desc, &mut vm.shapes)?;
    }
    let asinh_fn = vm.alloc_builtin(|vm, _, a| {
        let n = match a.first() {
            Some(v) => vm.to_number_checked(*v)?,
            None => f64::NAN,
        };
        Ok(Vm::number_to_value(n.asinh()))
    })?;
    set_builtin_meta(vm, asinh_fn, "asinh", 1)?;
    let atanh_fn = vm.alloc_builtin(|vm, _, a| {
        let n = match a.first() {
            Some(v) => vm.to_number_checked(*v)?,
            None => f64::NAN,
        };
        Ok(Vm::number_to_value(n.atanh()))
    })?;
    set_builtin_meta(vm, atanh_fn, "atanh", 1)?;
    let _ = vm
        .heap
        .define_property(math, "asinh", asinh_fn, method_desc, &mut vm.shapes)?;
    let _ = vm
        .heap
        .define_property(math, "atanh", atanh_fn, method_desc, &mut vm.shapes)?;

    let const_desc = PropertyDescriptor::data(PropertyAttributes::new(false, false, false));
    let constants: [(&str, f64); 8] = [
        ("E", std::f64::consts::E),
        ("LN10", std::f64::consts::LN_10),
        ("LN2", std::f64::consts::LN_2),
        ("LOG10E", std::f64::consts::LOG10_E),
        ("LOG2E", std::f64::consts::LOG2_E),
        ("PI", std::f64::consts::PI),
        ("SQRT1_2", std::f64::consts::FRAC_1_SQRT_2),
        ("SQRT2", std::f64::consts::SQRT_2),
    ];
    for (name, c) in constants {
        let _ = vm.heap.define_property(
            math,
            name,
            JsValue::from_f64(c),
            const_desc,
            &mut vm.shapes,
        )?;
    }
    if let Some(sym_ctor) = vm.cur_realm.globals.get("Symbol").copied()
        && let Ok(tag_sym) = vm.get_property(sym_ctor, "toStringTag")
    {
        let key = vm.to_property_key(tag_sym).into_owned();
        let tag_val = vm.heap.alloc_string("Math")?;
        let tag_desc = PropertyDescriptor::data(PropertyAttributes::new(false, false, true));
        let _ = vm
            .heap
            .define_property(math, &key, tag_val, tag_desc, &mut vm.shapes)?;
    }
    vm.cur_realm
        .globals
        .insert("Math".into(), JsValue::from_handle(math));
    Ok(())
}

pub(crate) fn install_console(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let console = vm.heap.alloc_object(Some(proto))?;
    let non_enum = PropertyDescriptor::data(PropertyAttributes::new(true, false, true));
    let log = vm.alloc_builtin(|vm, _, args| console_emit(vm, ConsoleLevel::Log, args))?;
    let warn = vm.alloc_builtin(|vm, _, args| console_emit(vm, ConsoleLevel::Warn, args))?;
    let err = vm.alloc_builtin(|vm, _, args| console_emit(vm, ConsoleLevel::Error, args))?;
    let _ = vm
        .heap
        .define_property(console, "log", log, non_enum, &mut vm.shapes)?;
    let _ = vm
        .heap
        .define_property(console, "warn", warn, non_enum, &mut vm.shapes)?;
    let _ = vm
        .heap
        .define_property(console, "error", err, non_enum, &mut vm.shapes)?;
    vm.cur_realm
        .globals
        .insert("console".into(), JsValue::from_handle(console));
    Ok(())
}

fn console_emit(vm: &mut Vm, level: ConsoleLevel, args: &[JsValue]) -> EcmaResult<JsValue> {
    if vm.console.len() >= crate::vm::MAX_CONSOLE_ENTRIES {
        return Ok(JsValue::undefined());
    }
    let message = args
        .iter()
        .map(|v| vm.format_value(*v))
        .collect::<Vec<_>>()
        .join(" ");
    vm.console.push(ConsoleEntry { level, message });
    Ok(JsValue::undefined())
}

#[inline]
fn plain_object_fast_shape(vm: &Vm, h: Handle) -> Option<(crate::shape::ShapeId, usize)> {
    if h.kind() != HeapKind::Object || vm.heap.is_host_collection(h) {
        return None;
    }
    let o = vm.heap.obj(h)?;
    if o.is_dict() || !o.shape().is_plain_public() {
        return None;
    }
    let keys = vm.shapes.keys(o.shape());
    if keys.len() != o.slot_len() as usize {
        return None;
    }
    for k in keys {
        let crate::atom::PropertyKey::String(a) = *k else {
            return None;
        };
        if vm
            .shapes
            .atoms
            .str(a)
            .as_bytes()
            .first()
            .is_some_and(u8::is_ascii_digit)
        {
            return None;
        }
    }
    Some((o.shape(), keys.len()))
}

fn append_lazy_regexp_match_keys(vm: &Vm, h: Handle, keys: &mut Vec<String>) {
    if h.kind() == HeapKind::Array && vm.get_regexp_match(h).is_some() {
        keys.push("index".into());
        keys.push("input".into());
        keys.push("groups".into());
    }
}

fn obj_keys(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    if target.is_nullish() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    if let Some(h) = target.as_handle()
        && h.kind() == HeapKind::Object
        && !vm.heap.is_host_collection(h)
        && let Some(obj) = vm.heap.obj(h)
    {
        if !obj.is_dict() {
            let shape = obj.shape();
            let keys = vm.shapes.enum_keys_arc(shape);
            let mut vals = vm.heap.take_reusable_array_vec(keys.len());
            for &key in keys.iter() {
                vals.push(vm.get_or_alloc_atom_str(key)?);
            }
            let arr = vm.heap.alloc_array(vals)?;
            return Ok(JsValue::from_handle(arr));
        }
        if let Some(dict) = obj.dict() {
            let mut indices: Vec<u32> = Vec::new();
            let mut strings: Vec<crate::atom::PropertyKey> = Vec::new();
            for (k, _, desc) in dict.iter() {
                if !desc.is_none_or(|d| d.attrs.enumerable) {
                    continue;
                }
                match k {
                    crate::atom::PropertyKey::Index(i) => indices.push(i),
                    crate::atom::PropertyKey::String(_) => {
                        strings.push(k);
                    }
                    crate::atom::PropertyKey::Symbol(_) | crate::atom::PropertyKey::Private(_) => {}
                }
            }
            let mut vals = vm
                .heap
                .take_reusable_array_vec(indices.len() + strings.len());
            if !indices.is_empty() {
                indices.sort_unstable();
                for i in indices {
                    vals.push(JsValue::from_handle(vm.heap.alloc_u32_str(i)?));
                }
            }
            for k in strings {
                vals.push(vm.get_or_alloc_atom_str(k)?);
            }
            let arr = vm.heap.alloc_array(vals)?;
            return Ok(JsValue::from_handle(arr));
        }
    }
    let keys = if let Some(h) = target.as_handle() {
        match h.kind() {
            HeapKind::Proxy => crate::builtins::proxy_enumerable_own_keys(vm, h)?,
            HeapKind::String => {
                let len = vm.heap.str_utf16_len(h).unwrap_or(0);
                let mut vals = vm.heap.take_reusable_array_vec(len);
                for i in 0..len {
                    if let Ok(idx) = u32::try_from(i) {
                        vals.push(JsValue::from_handle(vm.heap.alloc_u32_str(idx)?));
                    } else {
                        vals.push(JsValue::from_handle(vm.heap.alloc_str(&i.to_string())?));
                    }
                }
                let arr = vm.heap.alloc_array(vals)?;
                return Ok(JsValue::from_handle(arr));
            }
            HeapKind::TypedArray => {
                let len = typed_array_current_length(vm, h).unwrap_or(0);
                let mut vals = vm.heap.take_reusable_array_vec(len);
                for i in 0..len {
                    if let Ok(idx) = u32::try_from(i) {
                        vals.push(JsValue::from_handle(vm.heap.alloc_u32_str(idx)?));
                    } else {
                        vals.push(JsValue::from_handle(vm.heap.alloc_str(&i.to_string())?));
                    }
                }
                if let Some(bag) = existing_prop_bag(vm, h) {
                    for k in vm.own_keys(JsValue::from_handle(bag)) {
                        if !Vm::is_symbol_key(&k) {
                            vals.push(JsValue::from_handle(vm.heap.alloc_str_from_key(&k)?));
                        }
                    }
                }
                let arr = vm.heap.alloc_array(vals)?;
                return Ok(JsValue::from_handle(arr));
            }
            HeapKind::Function => {
                let mut keys = vm.own_keys(target);
                reorder_function_intrinsic_keys(&mut keys);
                keys
            }
            HeapKind::Object if vm.heap.is_host_collection(h) => {
                let raw_keys = vm.host_collection_own_keys_checked(h)?.unwrap_or_default();
                let mut out = Vec::with_capacity(raw_keys.len());
                for k in raw_keys {
                    if vm
                        .host_collection_own_descriptor_checked(h, &k)?
                        .is_some_and(|(_, d)| d.attrs.enumerable)
                    {
                        out.push(k);
                    }
                }
                out
            }
            _ => {
                let mut keys = vm.own_keys(target);
                append_lazy_regexp_match_keys(vm, h, &mut keys);
                sort_ordinary_string_keys(&mut keys);
                keys
            }
        }
    } else {
        vm.own_keys(target)
    };
    let mut vals = vm.heap.take_reusable_array_vec(keys.len());
    for k in keys {
        vals.push(JsValue::from_handle(vm.heap.alloc_str_from_key(&k)?));
    }
    let h = vm.heap.alloc_array(vals)?;
    Ok(JsValue::from_handle(h))
}

fn obj_values(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    if target.is_nullish() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    if let Some(h) = target.as_handle()
        && let Some((_shape, len)) = plain_object_fast_shape(vm, h)
    {
        let mut vals = vm.heap.take_reusable_array_vec(len);
        for i in 0..len {
            let v = vm
                .heap
                .get_object_slot(h, i as u32)
                .unwrap_or_else(JsValue::undefined);
            vals.push(v);
        }
        let out = vm.heap.alloc_array(vals)?;
        return Ok(JsValue::from_handle(out));
    }
    let mut vals = vm.rooted_vec();
    if let Some(h) = target.as_handle() {
        vm.push_root(target);
        if h.kind() == HeapKind::Proxy {
            let keys = crate::builtins::proxy_own_keys(vm, h)?;
            for k in keys {
                if k.starts_with("\u{0001}__sym_") {
                    continue;
                }
                if let Some(v) = vm.get_enumerable_own_property(target, &k)? {
                    vals.push(vm, v);
                }
            }
        } else if h.kind() == HeapKind::String {
            let chars: Vec<char> = vm
                .heap
                .get_string(h)
                .map_or_else(Vec::new, |s| s.chars().collect());
            for ch in chars {
                let mut buf = [0u8; 4];
                let s = JsValue::from_handle(vm.heap.alloc_str(ch.encode_utf8(&mut buf))?);
                vals.push(vm, s);
            }
        } else {
            let mut keys = vm.own_keys(target);
            append_lazy_regexp_match_keys(vm, h, &mut keys);
            sort_ordinary_string_keys(&mut keys);
            if matches!(h.kind(), HeapKind::Function | HeapKind::NativeFn) {
                reorder_function_intrinsic_keys(&mut keys);
            }
            if h.kind() == HeapKind::Object && vm.heap.is_host_collection(h) {
                let raw_keys = vm.host_collection_own_keys_checked(h)?.unwrap_or_default();
                for k in raw_keys {
                    if let Some(v) = vm.get_enumerable_own_property(target, &k)? {
                        vals.push(vm, v);
                    }
                }
            } else {
                for k in keys {
                    if let Some(v) = vm.get_enumerable_own_property(target, &k)? {
                        vals.push(vm, v);
                    }
                }
            }
        }
    }
    let raw_vals = vals.take(vm);
    let out = vm.heap.alloc_array(raw_vals)?;
    Ok(JsValue::from_handle(out))
}

fn obj_entries(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    if target.is_nullish() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    if let Some(h) = target.as_handle()
        && let Some((shape, len)) = plain_object_fast_shape(vm, h)
    {
        let mut pairs = vm.heap.take_reusable_array_vec(len);
        for (i, key) in vm.shapes.keys(shape)[..len].iter().enumerate() {
            let v = vm
                .heap
                .get_object_slot(h, i as u32)
                .unwrap_or_else(JsValue::undefined);
            let kv = JsValue::from_handle(vm.heap.alloc_str_from_key(&vm.shapes.key_name(*key))?);
            let mut pair_vec = vm.heap.take_reusable_array_vec(2);
            pair_vec.push(kv);
            pair_vec.push(v);
            let pair = vm.heap.alloc_array(pair_vec)?;
            pairs.push(JsValue::from_handle(pair));
        }
        let out = vm.heap.alloc_array(pairs)?;
        return Ok(JsValue::from_handle(out));
    }
    let mut pairs = vm.rooted_vec();
    if let Some(h) = target.as_handle() {
        vm.push_root(target);
        if h.kind() == HeapKind::Proxy {
            let keys = crate::builtins::proxy_own_keys(vm, h)?;
            for k in keys {
                if k.starts_with("\u{0001}__sym_") {
                    continue;
                }
                let iter_mark = vm.save_roots();
                if let Some(v) = vm.get_enumerable_own_property(target, &k)? {
                    vm.push_root(v);
                    let kv = JsValue::from_handle(vm.heap.alloc_str_from_key(&k)?);
                    let mut pair_vec = vm.heap.take_reusable_array_vec(2);
                    pair_vec.push(kv);
                    pair_vec.push(v);
                    let pair = vm.heap.alloc_array(pair_vec)?;
                    pairs.push(vm, JsValue::from_handle(pair));
                }
                vm.restore_roots(iter_mark);
            }
        } else if h.kind() == HeapKind::String {
            let chars: Vec<char> = vm
                .heap
                .get_string(h)
                .map_or_else(Vec::new, |s| s.chars().collect());
            for (i, ch) in chars.into_iter().enumerate() {
                let mut buf = [0u8; 4];
                let kv = JsValue::from_handle(vm.heap.alloc_str(&i.to_string())?);
                vm.push_root(kv);
                let v = JsValue::from_handle(vm.heap.alloc_str(ch.encode_utf8(&mut buf))?);
                let mut pair_vec = vm.heap.take_reusable_array_vec(2);
                pair_vec.push(kv);
                pair_vec.push(v);
                let pair = vm.heap.alloc_array(pair_vec)?;
                pairs.push(vm, JsValue::from_handle(pair));
            }
        } else {
            let mut keys = vm.own_keys(target);
            append_lazy_regexp_match_keys(vm, h, &mut keys);
            sort_ordinary_string_keys(&mut keys);
            if matches!(h.kind(), HeapKind::Function | HeapKind::NativeFn) {
                reorder_function_intrinsic_keys(&mut keys);
            }
            if h.kind() == HeapKind::Object && vm.heap.is_host_collection(h) {
                let raw_keys = vm.host_collection_own_keys_checked(h)?.unwrap_or_default();
                for k in raw_keys {
                    let iter_mark = vm.save_roots();
                    if let Some(v) = vm.get_enumerable_own_property(target, &k)? {
                        vm.push_root(v);
                        let kv = JsValue::from_handle(vm.heap.alloc_str_from_key(&k)?);
                        let mut pair_vec = vm.heap.take_reusable_array_vec(2);
                        pair_vec.push(kv);
                        pair_vec.push(v);
                        let pair = vm.heap.alloc_array(pair_vec)?;
                        pairs.push(vm, JsValue::from_handle(pair));
                    }
                    vm.restore_roots(iter_mark);
                }
            } else {
                for k in keys {
                    let iter_mark = vm.save_roots();
                    if let Some(v) = vm.get_enumerable_own_property(target, &k)? {
                        vm.push_root(v);
                        let kv = JsValue::from_handle(vm.heap.alloc_str_from_key(&k)?);
                        let mut pair_vec = vm.heap.take_reusable_array_vec(2);
                        pair_vec.push(kv);
                        pair_vec.push(v);
                        let pair = vm.heap.alloc_array(pair_vec)?;
                        pairs.push(vm, JsValue::from_handle(pair));
                    }
                    vm.restore_roots(iter_mark);
                }
            }
        }
    }
    let raw_pairs = pairs.take(vm);
    let out = vm.heap.alloc_array(raw_pairs)?;
    Ok(JsValue::from_handle(out))
}

fn to_object_for_assign(vm: &mut Vm, val: JsValue) -> EcmaResult<JsValue> {
    if let Some(h) = val.as_handle()
        && is_object_like_handle(h)
    {
        return Ok(val);
    }
    if val.is_number()
        && let Some(proto) = vm.cur_realm.number_proto
        && let Some(num_ctor) = vm.cur_realm.globals.get("Number").copied()
    {
        let obj = vm.heap.alloc_object(Some(proto))?;
        return vm.call_value(num_ctor, JsValue::from_handle(obj), &[val]);
    }
    if val
        .as_handle()
        .is_some_and(|h| h.kind() == HeapKind::String)
        && let Some(proto) = vm.cur_realm.string_proto
        && let Some(str_ctor) = vm.cur_realm.globals.get("String").copied()
    {
        let obj = vm.heap.alloc_object(Some(proto))?;
        return vm.call_value(str_ctor, JsValue::from_handle(obj), &[val]);
    }
    let proto = if val.as_bool().is_some() {
        vm.cur_realm.bool_proto.or(vm.cur_realm.object_proto)
    } else if val
        .as_handle()
        .is_some_and(|h| h.kind() == HeapKind::Symbol)
    {
        vm.cur_realm.symbol_proto.or(vm.cur_realm.object_proto)
    } else if val
        .as_handle()
        .is_some_and(|h| h.kind() == HeapKind::BigInt)
    {
        let _ = vm.ensure_lazy_bigint();
        vm.cur_realm.bigint_proto.or(vm.cur_realm.object_proto)
    } else {
        vm.cur_realm.object_proto
    };
    let obj = vm.heap.alloc_object(proto)?;
    if let Some(b) = val.as_bool() {
        vm.heap.set_host_data(obj, Box::new(BooleanData(b)))?;
    } else if let Some(h) = val.as_handle()
        && h.kind() == HeapKind::Symbol
    {
        vm.heap.set_host_data(
            obj,
            Box::new(crate::builtins::date_symbol_regex::SymbolData(h)),
        )?;
    } else if let Some(bi) = vm.heap.as_js_bigint(val) {
        vm.heap
            .set_host_data(obj, Box::new(crate::builtins::bigint::BigIntData(bi)))?;
    }
    Ok(JsValue::from_handle(obj))
}

const ASSIGN_PLAN_CACHE_MAX: usize = 1024;
const ASSIGN_PLAN_MAX_SRC_SLOTS: usize = 16;

/// Applies a cached or freshly built `(target_shape, src_shape)` copy plan.
/// Returns `Ok(false)` when this pair is ineligible and should fall back.
fn try_assign_with_plan(
    vm: &mut Vm,
    target_h: Handle,
    target_shape: ShapeId,
    src_h: Handle,
    src_shape: ShapeId,
    src_len: usize,
) -> EcmaResult<bool> {
    if src_len > ASSIGN_PLAN_MAX_SRC_SLOTS {
        return Ok(false);
    }
    if let Some(plan_opt) = vm.assign_plan_cache.get(&(target_shape, src_shape)) {
        if let Some(plan) = plan_opt {
            if !plan.adds_new_keys || vm.cur_realm.for_in_proto_ver == plan.proto_epoch {
                vm.heap.copy_object_slots_with_shape(
                    target_h,
                    src_h,
                    plan.final_shape,
                    Some(&plan.copies),
                )?;
                return Ok(true);
            }
        } else {
            return Ok(false);
        }
    }
    let mut src_keys =
        [crate::atom::PropertyKey::String(crate::atom::Atom(0)); ASSIGN_PLAN_MAX_SRC_SLOTS];
    let key_count = {
        let keys = vm.shapes.keys(src_shape);
        if keys.len() < src_len {
            return Ok(false);
        }
        let mut eligible = true;
        for (i, k) in keys.iter().take(src_len).enumerate() {
            match *k {
                crate::atom::PropertyKey::String(a) => {
                    if vm
                        .shapes
                        .atoms
                        .str(a)
                        .as_bytes()
                        .first()
                        .is_some_and(u8::is_ascii_digit)
                    {
                        eligible = false;
                        break;
                    }
                    src_keys[i] = *k;
                }
                _ => {
                    eligible = false;
                    break;
                }
            }
        }
        if !eligible {
            if vm.assign_plan_cache.len() >= ASSIGN_PLAN_CACHE_MAX {
                vm.assign_plan_cache.clear();
            }
            vm.assign_plan_cache.insert((target_shape, src_shape), None);
            return Ok(false);
        }
        src_len
    };
    let mut cur_shape = target_shape;
    let mut copies: Vec<(u16, u16)> = Vec::with_capacity(key_count);
    for (src_slot, &key) in src_keys.iter().take(key_count).enumerate() {
        if let Some((existing_slot, existing_attrs)) = vm.shapes.find(cur_shape, key) {
            if !existing_attrs.is_writable_data() {
                if vm.assign_plan_cache.len() >= ASSIGN_PLAN_CACHE_MAX {
                    vm.assign_plan_cache.clear();
                }
                vm.assign_plan_cache.insert((target_shape, src_shape), None);
                return Ok(false);
            }
            copies.push((existing_slot as u16, src_slot as u16));
        } else {
            let (next_shape, new_slot, _) =
                vm.shapes
                    .try_transition_key(cur_shape, key, crate::shape::SlotAttrs::DEFAULT)?;
            cur_shape = next_shape;
            copies.push((new_slot as u16, src_slot as u16));
        }
    }
    let copies_box = copies.into_boxed_slice();
    let adds_new_keys = cur_shape != target_shape;
    let final_slot_count = vm.shapes.keys(cur_shape).len() as u32;
    let proto_epoch = vm.cur_realm.for_in_proto_ver;
    vm.heap
        .copy_object_slots_with_shape(target_h, src_h, cur_shape, Some(&copies_box))?;
    if vm.assign_plan_cache.len() >= ASSIGN_PLAN_CACHE_MAX {
        vm.assign_plan_cache.clear();
    }
    vm.assign_plan_cache.insert(
        (target_shape, src_shape),
        Some(crate::vm::AssignPlan {
            final_shape: cur_shape,
            final_slot_count,
            proto_epoch,
            adds_new_keys,
            copies: copies_box,
        }),
    );
    Ok(true)
}

fn obj_assign(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let raw_target = args.first().copied().unwrap_or_else(JsValue::undefined);
    if raw_target.is_nullish() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    let target = to_object_for_assign(vm, raw_target)?;
    vm.push_root(target);
    let Some(target_h) = target.as_handle() else {
        return Ok(target);
    };
    let object_proto_clean = {
        let op = vm.cur_realm.object_proto;
        vm.is_virtual_alloc_proto_clean()
            || op.is_some_and(|p| {
                vm.heap.obj(p).is_some_and(|pobj| {
                    pobj.shape().is_plain()
                        && !pobj.is_dict()
                        && !pobj.frozen()
                        && pobj.proto().is_none()
                })
            })
    };
    let mut target_is_plain = object_proto_clean
        && vm.heap.obj(target_h).is_some_and(|tobj| {
            !tobj.is_dict()
                && tobj.shape().is_plain()
                && tobj.extensible()
                && !tobj.is_prototype()
                && tobj.proto() == vm.cur_realm.object_proto
        });
    for src in args.iter().skip(1) {
        if src.is_nullish() {
            continue;
        }
        let Some(src_h) = src.as_handle().filter(|h| is_object_like_handle(*h)) else {
            if let Some(str_h) = src.as_handle().filter(|h| h.kind() == HeapKind::String) {
                let units = vm.heap.collect_utf16_units(str_h);
                for (i, unit) in units.into_iter().enumerate() {
                    let k = i.to_string();
                    let v = JsValue::from_handle(vm.heap.alloc_utf16_string(&[unit])?);
                    if target_h.kind() == HeapKind::Object {
                        let prop_key = vm.shapes.atoms.key(&k);
                        match vm.lookup_for_set(target_h, prop_key) {
                            crate::vm::SetPropLookup::Setter(setter_opt) => {
                                if let Some(setter_fn) = setter_opt {
                                    vm.call_value(setter_fn, target, &[v])?;
                                    continue;
                                }
                                return Err(EcmaError::TypeError(format!(
                                    "Cannot set property {} of #<Object> which has only a getter",
                                    vm.format_property_key(&k)
                                )));
                            }
                            crate::vm::SetPropLookup::ReadOnly => {
                                return Err(EcmaError::TypeError(format!(
                                    "Cannot assign to read only property '{}' of object '#<Object>'",
                                    vm.format_property_key(&k)
                                )));
                            }
                            crate::vm::SetPropLookup::Absent => {
                                if let Some(tobj) = vm.heap.obj(target_h)
                                    && (!tobj.extensible() || tobj.frozen())
                                {
                                    return Err(EcmaError::TypeError(format!(
                                        "Cannot add property {}, object is not extensible",
                                        vm.format_property_key(&k)
                                    )));
                                }
                            }
                            crate::vm::SetPropLookup::OwnDataWritable
                            | crate::vm::SetPropLookup::ProtoProxy(_) => {}
                        }
                    }
                    vm.set_property(target, &k, v)?;
                }
                target_is_plain = false;
            }
            continue;
        };
        if target_is_plain
            && !vm.heap.is_host_collection(src_h)
            && let Some((src_shape, src_len)) = vm.heap.obj(src_h).and_then(|sobj| {
                (!sobj.is_dict()
                    && !sobj.has_host_data()
                    && sobj.shape().is_plain_public()
                    && !vm.shapes.has_proto_key(sobj.shape()))
                .then_some((sobj.shape(), sobj.slot_len() as usize))
            })
        {
            if src_len == 0 || target_h == src_h {
                continue;
            }
            let Some(mut target_shape) = vm
                .heap
                .obj(target_h)
                .filter(|tobj| !tobj.is_dict())
                .map(|tobj| tobj.shape())
            else {
                target_is_plain = false;
                continue;
            };
            if target_shape == ShapeId::ROOT {
                vm.heap.clone_object_slots_into(src_h, target_h, src_shape);
                continue;
            }
            if Some(target_h) != vm.cur_realm.global_this.as_handle()
                && try_assign_with_plan(vm, target_h, target_shape, src_h, src_shape, src_len)?
            {
                continue;
            }
            if src_len <= 8 {
                let mut keys = [crate::atom::PropertyKey::String(crate::atom::Atom(0)); 8];
                let mut vals = [JsValue::undefined(); 8];
                let src_keys = vm.shapes.keys(src_shape);
                let count = src_len.min(src_keys.len());
                keys[..count].copy_from_slice(&src_keys[..count]);
                let mut ok = true;
                for (i, slot_val) in vals[..count].iter_mut().enumerate() {
                    if let Some(v) = vm.heap.get_object_slot(src_h, i as u32) {
                        *slot_val = v;
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    let mut still_shape = true;
                    for i in 0..count {
                        let key = keys[i];
                        let val = vals[i];
                        if still_shape
                            && let Some((existing_slot, attrs)) = vm.shapes.find(target_shape, key)
                            && attrs.is_writable_data()
                            && vm
                                .heap
                                .set_object_slot_in_place(target_h, existing_slot, val)
                        {
                            continue;
                        }
                        let _ = vm
                            .heap
                            .set_property_key(target_h, key, val, &mut vm.shapes)?;
                        if let Some(tobj) = vm.heap.obj(target_h)
                            && !tobj.is_dict()
                        {
                            target_shape = tobj.shape();
                        } else {
                            still_shape = false;
                            target_is_plain = false;
                        }
                    }
                    continue;
                }
            }
            for slot_idx in 0..src_len {
                let Some(key) = vm.shapes.keys(src_shape).get(slot_idx).copied() else {
                    break;
                };
                let Some(val) = vm.heap.get_object_slot(src_h, slot_idx as u32) else {
                    break;
                };
                let _ = vm
                    .heap
                    .set_property_key(target_h, key, val, &mut vm.shapes)?;
            }
            if let Some(tobj) = vm.heap.obj(target_h)
                && (tobj.is_dict() || !tobj.shape().is_plain())
            {
                target_is_plain = false;
            }
            continue;
        }
        // Slow source may execute getters/proxies and mutate target shape or prototype.
        target_is_plain = false;
        let keys = if src_h.kind() == HeapKind::Proxy {
            crate::builtins::proxy_own_keys(vm, src_h)?
        } else {
            vm.own_enumerable_keys_with_symbols(*src, src_h)?
        };
        for k in keys {
            let iter_mark = vm.save_roots();
            // ES262 §20.1.2.1 step 4.c.ii: re-check [[GetOwnProperty]] before [[Get]]
            // because an earlier getter or trap may have deleted or changed this key.
            let Some(v) = (match vm.get_enumerable_own_property(*src, &k) {
                Ok(opt) => opt,
                Err(e) => {
                    vm.restore_roots(iter_mark);
                    return Err(e);
                }
            }) else {
                vm.restore_roots(iter_mark);
                continue;
            };
            vm.push_root(v);
            if target_h.kind() == HeapKind::Object {
                let prop_key = vm.shapes.atoms.key(&k);
                match vm.lookup_for_set(target_h, prop_key) {
                    crate::vm::SetPropLookup::Setter(setter_opt) => {
                        if let Some(setter_fn) = setter_opt {
                            let step = vm.call_value(setter_fn, target, &[v]);
                            vm.restore_roots(iter_mark);
                            step?;
                            continue;
                        }
                        vm.restore_roots(iter_mark);
                        return Err(EcmaError::TypeError(format!(
                            "Cannot set property {} of #<Object> which has only a getter",
                            vm.format_property_key(&k)
                        )));
                    }
                    crate::vm::SetPropLookup::ReadOnly => {
                        vm.restore_roots(iter_mark);
                        return Err(EcmaError::TypeError(format!(
                            "Cannot assign to read only property '{}' of object '#<Object>'",
                            vm.format_property_key(&k)
                        )));
                    }
                    crate::vm::SetPropLookup::Absent => {
                        if let Some(tobj) = vm.heap.obj(target_h)
                            && (!tobj.extensible() || tobj.frozen())
                        {
                            vm.restore_roots(iter_mark);
                            return Err(EcmaError::TypeError(format!(
                                "Cannot add property {}, object is not extensible",
                                vm.format_property_key(&k)
                            )));
                        }
                    }
                    crate::vm::SetPropLookup::OwnDataWritable
                    | crate::vm::SetPropLookup::ProtoProxy(_) => {}
                }
            }
            let step = vm.set_property(target, &k, v);
            vm.restore_roots(iter_mark);
            step?;
        }
    }
    Ok(target)
}

fn check_callable(val: JsValue, label: &str) -> EcmaResult<Option<JsValue>> {
    if val.is_undefined() {
        return Ok(None);
    }
    let is_fn = val
        .as_handle()
        .is_some_and(|h| matches!(h.kind(), HeapKind::Function | HeapKind::NativeFn));
    if !is_fn {
        return Err(EcmaError::TypeError(format!("{label} must be a function")));
    }
    Ok(Some(val))
}

fn has_desc_prop(vm: &Vm, desc_val: JsValue, desc_h: Handle, key: &str) -> bool {
    match desc_h.kind() {
        HeapKind::Array
        | HeapKind::RegExp
        | HeapKind::Promise
        | HeapKind::TypedArray
        | HeapKind::Map
        | HeapKind::Set
        | HeapKind::WeakMap
        | HeapKind::WeakSet
        | HeapKind::ArrayBuffer
        | HeapKind::SharedArrayBuffer
        | HeapKind::DataView
        | HeapKind::WeakRef
        | HeapKind::FinalizationRegistry => {
            if let Some(crate::vm::ArrayPropBag::Obj(bag)) = vm.array_props.get(&desc_h).copied()
                && vm.heap.get_own_property(bag, key, &vm.shapes).is_some()
            {
                return true;
            }
            vm.has_property_str(desc_val, key)
        }
        HeapKind::NativeFn => {
            if let Some(id) = vm.heap.native_fn(desc_h)
                && let Some(&bag) = vm.native_props.get(&id.0)
                && vm.heap.get_own_property(bag, key, &vm.shapes).is_some()
            {
                return true;
            }
            vm.cur_realm
                .function_proto
                .or(vm.cur_realm.object_proto)
                .is_some_and(|p| vm.has_property_str(JsValue::from_handle(p), key))
        }
        _ => vm.has_property_str(desc_val, key),
    }
}

fn get_desc_prop(
    vm: &mut Vm,
    desc_val: JsValue,
    desc_h: Handle,
    key: &str,
) -> EcmaResult<Option<JsValue>> {
    let has = if desc_h.kind() == HeapKind::Proxy {
        let key_val = vm.heap.alloc_string(key.to_owned())?;
        crate::builtins::proxy::proxy_has(vm, desc_h, key_val)?
    } else {
        has_desc_prop(vm, desc_val, desc_h, key)
    };
    if has {
        Ok(Some(vm.get_property(desc_val, key)?))
    } else {
        Ok(None)
    }
}

fn normalize_property_descriptor(vm: &mut Vm, desc_val: JsValue) -> EcmaResult<JsValue> {
    let Some(desc_h) = desc_val.as_handle().filter(|h| is_object_like_handle(*h)) else {
        return Err(EcmaError::TypeError(
            "Property description must be an object".into(),
        ));
    };
    vm.push_root(desc_val);
    let own_enumerable = get_desc_prop(vm, desc_val, desc_h, "enumerable")?;
    if let Some(v) = own_enumerable {
        vm.push_root(v);
    }
    let own_configurable = get_desc_prop(vm, desc_val, desc_h, "configurable")?;
    if let Some(v) = own_configurable {
        vm.push_root(v);
    }
    let own_value = get_desc_prop(vm, desc_val, desc_h, "value")?;
    if let Some(v) = own_value {
        vm.push_root(v);
    }
    let own_writable = get_desc_prop(vm, desc_val, desc_h, "writable")?;
    if let Some(v) = own_writable {
        vm.push_root(v);
    }
    let own_get = get_desc_prop(vm, desc_val, desc_h, "get")?;
    if let Some(v) = own_get {
        vm.push_root(v);
    }
    let own_set = get_desc_prop(vm, desc_val, desc_h, "set")?;
    if let Some(v) = own_set {
        vm.push_root(v);
    }

    let req_get = match own_get {
        Some(v) => Some(check_callable(v, "Getter")?),
        None => None,
    };
    let req_set = match own_set {
        Some(v) => Some(check_callable(v, "Setter")?),
        None => None,
    };

    let is_accessor = req_get.is_some() || req_set.is_some();
    let has_data = own_value.is_some() || own_writable.is_some();
    if is_accessor && has_data {
        return Err(EcmaError::TypeError(
            "Invalid property descriptor. Cannot both specify accessors and a value or writable attribute, #<Object>".into(),
        ));
    }

    let out = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
    let attrs = PropertyDescriptor::data(PropertyAttributes::DATA_DEFAULT);
    if is_accessor {
        if let Some(v) = own_get {
            let _ = vm
                .heap
                .define_property(out, "get", v, attrs, &mut vm.shapes)?;
        }
        if let Some(v) = own_set {
            let _ = vm
                .heap
                .define_property(out, "set", v, attrs, &mut vm.shapes)?;
        }
    } else {
        if let Some(v) = own_value {
            let _ = vm
                .heap
                .define_property(out, "value", v, attrs, &mut vm.shapes)?;
        }
        if let Some(v) = own_writable {
            let _ = vm.heap.define_property(
                out,
                "writable",
                JsValue::from_bool(vm.is_truthy(v)),
                attrs,
                &mut vm.shapes,
            )?;
        }
    }
    if let Some(v) = own_enumerable {
        let _ = vm.heap.define_property(
            out,
            "enumerable",
            JsValue::from_bool(vm.is_truthy(v)),
            attrs,
            &mut vm.shapes,
        )?;
    }
    if let Some(v) = own_configurable {
        let _ = vm.heap.define_property(
            out,
            "configurable",
            JsValue::from_bool(vm.is_truthy(v)),
            attrs,
            &mut vm.shapes,
        )?;
    }
    Ok(JsValue::from_handle(out))
}

fn array_existing_element_desc(
    vm: &Vm,
    arr_h: Handle,
    idx: u32,
) -> Option<(JsValue, PropertyDescriptor)> {
    let a = vm.heap.array(arr_h)?;
    let elem = a.at(idx as usize)?;
    if elem.is_empty() {
        return None;
    }
    Some((
        elem,
        PropertyDescriptor::data(PropertyAttributes::new(true, true, true)),
    ))
}

fn apply_define_property(
    vm: &mut Vm,
    target: Handle,
    key: &str,
    desc_val: JsValue,
) -> EcmaResult<()> {
    apply_define_property_with_array(vm, target, key, desc_val, None)
}

fn apply_define_property_with_array(
    vm: &mut Vm,
    target: Handle,
    key: &str,
    desc_val: JsValue,
    array_elem: Option<(Handle, u32)>,
) -> EcmaResult<()> {
    let Some(desc_h) = desc_val.as_handle().filter(|h| is_object_like_handle(*h)) else {
        return Err(EcmaError::TypeError(
            "Property description must be an object".into(),
        ));
    };

    let mapped_arg_idx = if target.kind() == HeapKind::Object
        && vm.heap.obj(target).is_some_and(|o| o.has_host_data())
        && vm.heap.host_data::<ArgumentsData>(target).is_some()
    {
        array_index_of(key).map(|i| i as usize)
    } else {
        None
    };
    let mapped_arg_entry = mapped_arg_idx.and_then(|idx| {
        vm.heap
            .host_data::<ArgumentsData>(target)
            .and_then(|ad| ad.get(idx))
    });
    let mark = vm.save_roots();
    vm.push_root(desc_val);
    vm.push_root(JsValue::from_handle(target));
    let existing = vm
        .heap
        .get_property_descriptor(target, key, &vm.shapes)
        .map(|(cur_val, cur_desc)| {
            if let Some((ctx_val, slot)) = mapped_arg_entry
                && let Some(ctx_h) = ctx_val.as_handle()
                && let Some(live) = vm.heap.context_slot(ctx_h, slot)
            {
                (live, cur_desc)
            } else {
                (cur_val, cur_desc)
            }
        })
        .or_else(|| {
            array_elem.and_then(|(arr_h, idx)| array_existing_element_desc(vm, arr_h, idx))
        });
    if let Some((cur_val, cur_desc)) = existing {
        vm.push_root(cur_val);
        if let PropertyKind::Accessor { getter, setter } = cur_desc.kind {
            if let Some(g) = getter {
                vm.push_root(g);
            }
            if let Some(s) = setter {
                vm.push_root(s);
            }
        }
    }
    let own_enumerable = get_desc_prop(vm, desc_val, desc_h, "enumerable")?;
    if let Some(v) = own_enumerable {
        vm.push_root(v);
    }
    let own_configurable = get_desc_prop(vm, desc_val, desc_h, "configurable")?;
    if let Some(v) = own_configurable {
        vm.push_root(v);
    }
    let own_value = get_desc_prop(vm, desc_val, desc_h, "value")?;
    if let Some(v) = own_value {
        vm.push_root(v);
    }
    let own_writable = get_desc_prop(vm, desc_val, desc_h, "writable")?;
    if let Some(v) = own_writable {
        vm.push_root(v);
    }
    let own_get = get_desc_prop(vm, desc_val, desc_h, "get")?;
    if let Some(v) = own_get {
        vm.push_root(v);
    }
    let own_set = get_desc_prop(vm, desc_val, desc_h, "set")?;
    if let Some(v) = own_set {
        vm.push_root(v);
    }
    let _ = mark;

    let req_get = match own_get {
        Some(v) => Some(check_callable(v, "Getter")?),
        None => None,
    };
    let req_set = match own_set {
        Some(v) => Some(check_callable(v, "Setter")?),
        None => None,
    };

    let is_accessor = req_get.is_some() || req_set.is_some();
    let has_data = own_value.is_some() || own_writable.is_some();
    if is_accessor && has_data {
        return Err(EcmaError::TypeError(
            "Invalid property descriptor. Cannot both specify accessors and a value or writable attribute, #<Object>".into(),
        ));
    }
    let req_enumerable = own_enumerable.map(|v| vm.is_truthy(v));
    let req_configurable = own_configurable.map(|v| vm.is_truthy(v));
    let req_writable = own_writable.map(|v| vm.is_truthy(v));
    let (target, existing) = if target.kind() == HeapKind::TypedArray {
        if let Some(num_idx) = canonical_numeric_index_string(vm, key) {
            let Some(idx) = is_valid_integer_index(vm, target, num_idx) else {
                return Err(EcmaError::TypeError(format!(
                    "Cannot define property: {}",
                    vm.format_property_key(key)
                )));
            };
            let immutable = match vm.heap.typed_array(target) {
                Some(ta) => vm.heap.array_buffer(ta.buffer).is_some_and(|b| b.immutable),
                _ => false,
            };
            if immutable {
                if is_accessor
                    || req_configurable == Some(true)
                    || req_enumerable == Some(false)
                    || req_writable == Some(true)
                {
                    return Err(EcmaError::TypeError(format!(
                        "Cannot define property: {}",
                        vm.format_property_key(key)
                    )));
                }
                if let Some(val) = own_value {
                    let cur = crate::builtins::typed_array::typed_array_get_mut(
                        &mut vm.heap,
                        target,
                        idx,
                    )
                    .unwrap_or_else(JsValue::undefined);
                    if !same_value(vm, val, cur) {
                        return Err(EcmaError::TypeError(format!(
                            "Cannot define property: {}",
                            vm.format_property_key(key)
                        )));
                    }
                }
                return Ok(());
            }
            if is_accessor
                || req_configurable == Some(false)
                || req_enumerable == Some(false)
                || req_writable == Some(false)
            {
                return Err(EcmaError::TypeError(format!(
                    "Cannot define property: {}",
                    vm.format_property_key(key)
                )));
            }
            if let Some(val) = own_value {
                crate::builtins::typed_array::write_element_value(vm, target, idx, val)?;
            }
            return Ok(());
        }
        let bag = vm.resolve_prop_target(target)?;
        let bag_existing = vm.heap.get_property_descriptor(bag, key, &vm.shapes);
        (bag, bag_existing)
    } else {
        (target, existing)
    };

    let existing_accessor = matches!(
        existing,
        Some((
            _,
            PropertyDescriptor {
                kind: PropertyKind::Accessor { .. },
                ..
            },
        ))
    );

    if let Some((cur_val, cur_desc)) = existing {
        if !cur_desc.attrs.configurable {
            if req_configurable == Some(true) {
                return Err(EcmaError::TypeError(format!(
                    "Cannot redefine property: {}",
                    vm.format_property_key(key)
                )));
            }
            if let Some(e) = req_enumerable
                && e != cur_desc.attrs.enumerable
            {
                return Err(EcmaError::TypeError(format!(
                    "Cannot redefine property: {}",
                    vm.format_property_key(key)
                )));
            }
            if (is_accessor && !existing_accessor) || (has_data && existing_accessor) {
                return Err(EcmaError::TypeError(format!(
                    "Cannot redefine property: {}",
                    vm.format_property_key(key)
                )));
            }
            match cur_desc.kind {
                PropertyKind::Data => {
                    if !cur_desc.attrs.writable {
                        if req_writable == Some(true) {
                            return Err(EcmaError::TypeError(format!(
                                "Cannot redefine property: {}",
                                vm.format_property_key(key)
                            )));
                        }
                        if let Some(new_val) = own_value
                            && !same_value(vm, new_val, cur_val)
                        {
                            return Err(EcmaError::TypeError(format!(
                                "Cannot redefine property: {}",
                                vm.format_property_key(key)
                            )));
                        }
                    }
                }
                PropertyKind::Accessor { getter, setter } => {
                    if let Some(new_get) = req_get
                        && !same_value(
                            vm,
                            new_get.unwrap_or_else(JsValue::undefined),
                            getter.unwrap_or_else(JsValue::undefined),
                        )
                    {
                        return Err(EcmaError::TypeError(format!(
                            "Cannot redefine property: {}",
                            vm.format_property_key(key)
                        )));
                    }
                    if let Some(new_set) = req_set
                        && !same_value(
                            vm,
                            new_set.unwrap_or_else(JsValue::undefined),
                            setter.unwrap_or_else(JsValue::undefined),
                        )
                    {
                        return Err(EcmaError::TypeError(format!(
                            "Cannot redefine property: {}",
                            vm.format_property_key(key)
                        )));
                    }
                }
            }
        }
    } else if !vm.heap.is_extensible(target) {
        return Err(EcmaError::TypeError(format!(
            "Cannot define property {}, object is not extensible",
            vm.format_property_key(key)
        )));
    }

    let base_attrs = existing
        .map(|(_, d)| d.attrs)
        .unwrap_or(PropertyAttributes::DEFAULT_DEFINE);
    let enumerable = req_enumerable.unwrap_or(base_attrs.enumerable);
    let configurable = req_configurable.unwrap_or(base_attrs.configurable);

    if is_accessor || (!has_data && existing_accessor) {
        let (prev_get, prev_set) = match existing {
            Some((
                _,
                PropertyDescriptor {
                    kind: PropertyKind::Accessor { getter, setter },
                    ..
                },
            )) => (getter, setter),
            _ => (None, None),
        };
        let getter = req_get.unwrap_or(prev_get);
        let setter = req_set.unwrap_or(prev_set);
        let desc = PropertyDescriptor::accessor(
            getter,
            setter,
            PropertyAttributes {
                writable: false,
                enumerable,
                configurable,
            },
        );
        let _ = vm
            .heap
            .define_property(target, key, JsValue::undefined(), desc, &mut vm.shapes)?;
        if let Some(idx) = mapped_arg_idx
            && let Some(ad) = vm.heap.host_data_mut::<ArgumentsData>(target)
        {
            ad.unlink(idx);
        }
        if Some(target) == vm.cur_realm.global_this.as_handle() {
            vm.cur_realm.global_non_plain.insert(key.to_owned());
            vm.cur_realm.globals.remove(key);
            vm.bump_global_epoch();
        }
    } else {
        let value = own_value
            .or_else(|| existing.filter(|_| !existing_accessor).map(|(v, _)| v))
            .unwrap_or_else(JsValue::undefined);
        let writable = req_writable.unwrap_or(if existing_accessor {
            false
        } else {
            base_attrs.writable
        });
        let desc = PropertyDescriptor::data(PropertyAttributes {
            writable,
            enumerable,
            configurable,
        });
        let _ = vm
            .heap
            .define_property(target, key, value, desc, &mut vm.shapes)?;
        if let (Some(idx), Some((ctx_val, slot))) = (mapped_arg_idx, mapped_arg_entry) {
            if let Some(val) = own_value
                && let Some(ctx_h) = ctx_val.as_handle()
            {
                let _ = vm.heap.set_context_slot(ctx_h, slot, val);
            }
            if req_writable == Some(false)
                && let Some(ad) = vm.heap.host_data_mut::<ArgumentsData>(target)
            {
                ad.unlink(idx);
            }
        }
        if Some(target) == vm.cur_realm.global_this.as_handle() {
            if !writable {
                vm.cur_realm.global_non_plain.insert(key.to_owned());
                vm.cur_realm.globals.remove(key);
            } else {
                vm.cur_realm.global_non_plain.remove(key);
                if let Some(slot) = vm.cur_realm.globals.get_mut(key) {
                    *slot = value;
                }
            }
            vm.bump_global_epoch();
        }
        if let Some((arr_h, idx)) = array_elem {
            let wrote = if let Some(mut a) = vm.heap.array_mut(arr_h)
                && let Some(slot) = a.get_mut(idx as usize)
            {
                *slot = value;
                true
            } else {
                false
            };
            if wrote {
                vm.heap.write_barrier(arr_h.index() as usize);
            }
        }
    }
    if key == "name" {
        let _ = vm
            .heap
            .remove_property(target, "__ecmar_del_name", &mut vm.shapes)?;
    } else if key == "length" {
        let _ = vm
            .heap
            .remove_property(target, "__ecmar_del_length", &mut vm.shapes)?;
    }
    if vm.heap.is_prototype_cell(target)
        || key == "prototype"
        || vm.symbol_has_instance_str.as_deref() == Some(key)
    {
        vm.on_proto_mutated(target);
    }
    Ok(())
}

fn resolve_define_target(
    vm: &mut Vm,
    target: JsValue,
    fn_name: &str,
) -> EcmaResult<Option<Handle>> {
    let Some(h) = target.as_handle().filter(|h| is_object_like_handle(*h)) else {
        return Err(EcmaError::TypeError(format!(
            "{fn_name} called on non-object"
        )));
    };
    match h.kind() {
        HeapKind::Object => Ok(Some(h)),
        HeapKind::Function
        | HeapKind::NativeFn
        | HeapKind::Array
        | HeapKind::RegExp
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
        | HeapKind::Iterator => vm.resolve_prop_target(h).map(Some),
        HeapKind::Promise => vm.ensure_promise_prop_bag(h).map(Some),
        HeapKind::TypedArray => Ok(Some(h)),
        HeapKind::Proxy => {
            let inner = match vm.heap.proxy(h) {
                Some(p) => p.target,
                _ => JsValue::undefined(),
            };
            resolve_define_target(vm, inner, fn_name)
        }
        _ => Ok(None),
    }
}

use crate::vm::{MAX_DENSE_ARRAY_LEN, SPARSE_LEN_KEY};

fn f64_to_uint32(n: f64) -> u32 {
    if !n.is_finite() || n == 0.0 {
        return 0;
    }
    n.trunc().rem_euclid(4_294_967_296.0) as u32
}

fn canonical_numeric_index_string(vm: &Vm, key: &str) -> Option<f64> {
    if key.is_empty() {
        return None;
    }
    if key == "-0" {
        return Some(-0.0);
    }
    if key == "NaN" {
        return Some(f64::NAN);
    }
    if key == "Infinity" {
        return Some(f64::INFINITY);
    }
    if key == "-Infinity" {
        return Some(f64::NEG_INFINITY);
    }
    let bytes = key.as_bytes();
    if bytes
        .first()
        .is_some_and(|b| !b.is_ascii_digit() && *b != b'-')
    {
        return None;
    }
    let n = key.parse::<f64>().ok()?;
    if !n.is_finite() {
        return None;
    }
    let formatted = vm.format_value(Vm::number_to_value(n));
    (formatted == key).then_some(n)
}

fn typed_array_current_length(vm: &Vm, h: Handle) -> Option<usize> {
    let ta = *vm.heap.typed_array(h)?;
    crate::builtins::typed_array_current_length(&vm.heap, ta)
}

fn is_valid_integer_index(vm: &Vm, h: Handle, num_idx: f64) -> Option<usize> {
    if !num_idx.is_finite()
        || num_idx.fract() != 0.0
        || num_idx < 0.0
        || (num_idx == 0.0 && num_idx.is_sign_negative())
    {
        return None;
    }
    let cur_len = typed_array_current_length(vm, h)?;
    (num_idx < cur_len as f64).then_some(num_idx as usize)
}

fn parse_array_index_str(name: &str) -> Option<u32> {
    if name.is_empty() || (name.len() > 1 && name.starts_with('0')) {
        return None;
    }
    let idx = name.parse::<u32>().ok()?;
    (idx != u32::MAX).then_some(idx)
}

fn unwrap_proxy_target(vm: &Vm, mut target: JsValue) -> Option<Handle> {
    let mut guard = 0usize;
    while let Some(h) = target.as_handle().filter(|h| is_object_like_handle(*h)) {
        if h.kind() != HeapKind::Proxy {
            return Some(h);
        }
        if guard > 64 {
            return None;
        }
        guard += 1;
        target = match vm.heap.proxy(h) {
            Some(p) => p.target,
            _ => return None,
        };
    }
    None
}

fn get_array_length_and_writable(vm: &Vm, array_h: Handle) -> (u32, bool) {
    let bag_opt = existing_prop_bag(vm, array_h);
    let writable = bag_opt
        .and_then(|bag| vm.heap.get_property_descriptor(bag, "length", &vm.shapes))
        .is_none_or(|(_, d)| d.attrs.writable);
    let len = bag_opt
        .and_then(|bag| vm.heap.get_own_property(bag, SPARSE_LEN_KEY, &vm.shapes))
        .map_or_else(
            || match vm.heap.array(array_h) {
                Some(a) => a.len() as u32,
                _ => 0,
            },
            |v| vm.to_number(v) as u32,
        );
    (len, writable)
}

fn set_array_backing_length(vm: &mut Vm, array_h: Handle, new_len: usize) -> EcmaResult<()> {
    let cur_len = vm.heap.array_len(array_h).unwrap_or(0);
    if new_len <= MAX_DENSE_ARRAY_LEN || new_len <= cur_len {
        if let Some(mut a) = vm.heap.array_mut(array_h) {
            if new_len < a.len() {
                a.truncate(new_len);
            } else if new_len > a.len() {
                a.resize(new_len, JsValue::empty());
            }
        }
        if let Some(bag) = existing_prop_bag(vm, array_h) {
            let _ = vm
                .heap
                .remove_property(bag, SPARSE_LEN_KEY, &mut vm.shapes)?;
            if vm.array_bag_is_empty(bag) {
                vm.remove_array_prop_bag(array_h);
            }
        }
    } else {
        if let Some(mut a) = vm.heap.array_mut(array_h)
            && new_len < a.len()
        {
            a.truncate(new_len);
        }
        let bag = vm.resolve_prop_target(array_h)?;
        let _ = vm.heap.set_property(
            bag,
            SPARSE_LEN_KEY,
            Vm::number_to_value(new_len as f64),
            &mut vm.shapes,
        )?;
    }
    vm.heap.refresh_fast_meta(array_h);
    Ok(())
}

fn apply_array_set_length(vm: &mut Vm, array_h: Handle, desc_val: JsValue) -> EcmaResult<()> {
    let Some(desc_h) = desc_val.as_handle().filter(|h| is_object_like_handle(*h)) else {
        return Err(EcmaError::TypeError(
            "Property description must be an object".into(),
        ));
    };

    vm.push_root(desc_val);
    vm.push_root(JsValue::from_handle(array_h));
    let own_enumerable = get_desc_prop(vm, desc_val, desc_h, "enumerable")?;
    if let Some(v) = own_enumerable {
        vm.push_root(v);
    }
    let own_configurable = get_desc_prop(vm, desc_val, desc_h, "configurable")?;
    if let Some(v) = own_configurable {
        vm.push_root(v);
    }
    let own_value = get_desc_prop(vm, desc_val, desc_h, "value")?;
    if let Some(v) = own_value {
        vm.push_root(v);
    }
    let own_writable = get_desc_prop(vm, desc_val, desc_h, "writable")?;
    if let Some(v) = own_writable {
        vm.push_root(v);
    }
    let own_get = get_desc_prop(vm, desc_val, desc_h, "get")?;
    if let Some(v) = own_get {
        vm.push_root(v);
    }
    let own_set = get_desc_prop(vm, desc_val, desc_h, "set")?;
    if let Some(v) = own_set {
        vm.push_root(v);
    }

    let req_get = match own_get {
        Some(v) => Some(check_callable(v, "Getter")?),
        None => None,
    };
    let req_set = match own_set {
        Some(v) => Some(check_callable(v, "Setter")?),
        None => None,
    };

    let is_accessor = req_get.is_some() || req_set.is_some();
    let has_data = own_value.is_some() || own_writable.is_some();
    if is_accessor && has_data {
        return Err(EcmaError::TypeError(
            "Invalid property descriptor. Cannot both specify accessors and a value or writable attribute, #<Object>".into(),
        ));
    }

    let req_enumerable = own_enumerable.map(|v| vm.is_truthy(v));
    let req_configurable = own_configurable.map(|v| vm.is_truthy(v));
    let req_writable = own_writable.map(|v| vm.is_truthy(v));

    let Some(val) = own_value else {
        let (old_len, old_writable) = get_array_length_and_writable(vm, array_h);
        if req_configurable == Some(true)
            || req_enumerable == Some(true)
            || is_accessor
            || (!old_writable && req_writable == Some(true))
        {
            return Err(EcmaError::TypeError(
                "Cannot redefine property: length".into(),
            ));
        }
        if req_writable == Some(false) && old_writable {
            let bag = vm.resolve_prop_target(array_h)?;
            let desc = PropertyDescriptor::data(PropertyAttributes::new(false, false, false));
            let _ = vm.heap.define_property(
                bag,
                "length",
                Vm::number_to_value(old_len as f64),
                desc,
                &mut vm.shapes,
            )?;
        }
        return Ok(());
    };

    // ES2024 §10.4.2.4 steps 3-5: coerce and validate length before attribute checks.
    let uint_num = vm.to_number_checked(val)?;
    let new_len = f64_to_uint32(uint_num);
    let number_len = if val.as_handle().is_some_and(is_object_like_handle) {
        vm.to_number_checked(val)?
    } else {
        uint_num
    };
    if (new_len as f64) != number_len {
        return Err(EcmaError::RangeError("Invalid array length".into()));
    }

    // ES2024 §10.4.2.4 step 7: read current length descriptor after coercing [[Value]].
    let (old_len, old_writable) = get_array_length_and_writable(vm, array_h);

    if req_configurable == Some(true) || req_enumerable == Some(true) || is_accessor {
        return Err(EcmaError::TypeError(
            "Cannot redefine property: length".into(),
        ));
    }

    if new_len >= old_len {
        if !old_writable && (req_writable == Some(true) || new_len != old_len) {
            return Err(EcmaError::TypeError(
                "Cannot redefine property: length".into(),
            ));
        }
        set_array_backing_length(vm, array_h, new_len as usize)?;
        if req_writable == Some(false) || !old_writable {
            let bag = vm.resolve_prop_target(array_h)?;
            let desc = PropertyDescriptor::data(PropertyAttributes::new(false, false, false));
            let _ = vm.heap.define_property(
                bag,
                "length",
                Vm::number_to_value(new_len as f64),
                desc,
                &mut vm.shapes,
            )?;
        }
        return Ok(());
    }

    if !old_writable {
        return Err(EcmaError::TypeError(
            "Cannot redefine property: length".into(),
        ));
    }

    let new_writable = req_writable.unwrap_or(true);
    let mut deletable_keys: Vec<String> = Vec::new();
    let mut blocked_len: Option<u32> = None;

    if let Some(bag) = existing_prop_bag(vm, array_h) {
        let mut indices: Vec<(u32, String)> = match vm.heap.obj(bag) {
            Some(o) => {
                if let Some(dict) = o.dict() {
                    dict.iter()
                        .filter_map(|(k, _, _)| match k {
                            crate::atom::PropertyKey::Index(i) if i >= new_len => {
                                Some((i, i.to_string()))
                            }
                            _ => None,
                        })
                        .collect()
                } else {
                    vm.shapes
                        .keys(o.shape())
                        .iter()
                        .filter_map(|k| match *k {
                            crate::atom::PropertyKey::Index(i) if i >= new_len => {
                                Some((i, i.to_string()))
                            }
                            _ => None,
                        })
                        .collect()
                }
            }
            _ => Vec::new(),
        };
        indices.sort_by_key(|a| std::cmp::Reverse(a.0));
        for (idx, k) in indices {
            if let Some((_, d)) = vm.heap.get_property_descriptor(bag, &k, &vm.shapes)
                && !d.attrs.configurable
            {
                blocked_len = Some(idx.saturating_add(1));
                break;
            }
            deletable_keys.push(k);
        }
        for k in deletable_keys {
            let _ = vm.heap.remove_property(bag, &k, &mut vm.shapes)?;
        }
    }

    let final_len = blocked_len.unwrap_or(new_len);
    set_array_backing_length(vm, array_h, final_len as usize)?;
    if !new_writable {
        let bag = vm.resolve_prop_target(array_h)?;
        let desc = PropertyDescriptor::data(PropertyAttributes::new(false, false, false));
        let _ = vm.heap.define_property(
            bag,
            "length",
            Vm::number_to_value(final_len as f64),
            desc,
            &mut vm.shapes,
        )?;
    }
    if blocked_len.is_some() {
        return Err(EcmaError::TypeError(
            "Cannot redefine property: length".into(),
        ));
    }
    Ok(())
}

fn obj_define_property(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    if !target.as_handle().is_some_and(is_object_like_handle) {
        return Err(EcmaError::TypeError(
            "Object.defineProperty called on non-object".into(),
        ));
    }
    let raw_key = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let key = to_property_key_throwing(vm, raw_key)?;
    let desc = args.get(2).copied().unwrap_or_else(JsValue::undefined);
    if let Some(h) = target.as_handle()
        && h.kind() == HeapKind::Proxy
    {
        let normalized_desc = normalize_property_descriptor(vm, desc)?;
        vm.push_root(normalized_desc);
        let key_arg = if raw_key
            .as_handle()
            .is_some_and(|kh| kh.kind() == HeapKind::Symbol)
        {
            raw_key
        } else {
            vm.heap.alloc_string_from_key(&key)?
        };
        vm.push_root(key_arg);
        let ok = crate::builtins::proxy::proxy_define_property(vm, h, key_arg, normalized_desc)?;
        if !ok {
            return Err(EcmaError::TypeError(format!(
                "Cannot define property: {}",
                vm.format_property_key(key)
            )));
        }
        return Ok(target);
    }
    if let Some(orig_h) = unwrap_proxy_target(vm, target)
        && orig_h.kind() == HeapKind::Array
        && key == "length"
    {
        apply_array_set_length(vm, orig_h, desc)?;
        return Ok(target);
    }
    let target_h = resolve_define_target(vm, target, "Object.defineProperty")?;
    if let Some(target_h) = target_h {
        if let Some(coll) = vm.heap.host_collection_rc(target_h) {
            if coll.supports_indexed()
                && let Some(idx) = parse_array_index_str(&key)
            {
                if coll.indexed_writable()
                    && let Some(dh) = desc.as_handle()
                    && vm.heap.get_own_property(dh, "get", &vm.shapes).is_none()
                    && vm.heap.get_own_property(dh, "set", &vm.shapes).is_none()
                    && let Some(v) = vm.heap.get_own_property(dh, "value", &vm.shapes)
                    && coll.set_index(vm, target_h, idx, v)? == Some(true)
                {
                    return Ok(target);
                }
                return Err(EcmaError::TypeError(format!(
                    "Cannot define indexed property '{key}' on host collection"
                )));
            }
            if !Vm::is_symbol_key(&key)
                && coll.supports_named()
                && coll.has_named_properties()
                && coll.named_writable()
                && let Some(dh) = desc.as_handle()
                && vm.heap.get_own_property(dh, "get", &vm.shapes).is_none()
                && vm.heap.get_own_property(dh, "set", &vm.shapes).is_none()
                && let Some(v) = vm.heap.get_own_property(dh, "value", &vm.shapes)
                && coll.set_named(vm, target_h, &key, v)? == Some(true)
            {
                return Ok(target);
            }
        }
        let arr_idx = unwrap_proxy_target(vm, target)
            .filter(|h| h.kind() == HeapKind::Array)
            .and_then(|arr_h| parse_array_index_str(&key).map(|idx| (arr_h, idx)));
        if let Some((arr_h, idx)) = arr_idx {
            let (old_len, writable) = get_array_length_and_writable(vm, arr_h);
            if idx >= old_len && !writable {
                return Err(EcmaError::TypeError(
                    "Cannot define property on array with non-writable length".into(),
                ));
            }
            apply_define_property_with_array(vm, target_h, &key, desc, Some((arr_h, idx)))?;
            if idx >= old_len {
                set_array_backing_length(vm, arr_h, idx as usize + 1)?;
            }
        } else {
            ensure_fn_meta_prop(vm, target, target_h, &key)?;
            apply_define_property(vm, target_h, &key, desc)?;
        }
        if let Some(orig_h) = target.as_handle()
            && orig_h != target_h
        {
            vm.on_proto_mutated(orig_h);
        }
    }
    Ok(target)
}

fn ensure_fn_meta_prop(vm: &mut Vm, orig: JsValue, bag: Handle, key: &str) -> EcmaResult<()> {
    if key != "length" && key != "name" && key != "prototype" {
        return Ok(());
    }
    let Some(orig_h) = orig.as_handle() else {
        return Ok(());
    };
    if orig_h.kind() != HeapKind::Function {
        return Ok(());
    }
    if vm
        .heap
        .get_property_descriptor(bag, key, &vm.shapes)
        .is_some()
    {
        return Ok(());
    }
    if key == "prototype" {
        if let Some(proto) = vm.ensure_fn_prototype(orig_h)? {
            let is_class_ctor = vm
                .heap
                .func(orig_h)
                .and_then(|f| vm.protos.get(f.proto_id() as usize))
                .is_some_and(|p| p.is_class_ctor);
            let desc =
                PropertyDescriptor::data(PropertyAttributes::new(!is_class_ctor, false, false));
            let _ = vm.heap.define_property(
                bag,
                key,
                JsValue::from_handle(proto),
                desc,
                &mut vm.shapes,
            )?;
        }
        return Ok(());
    }
    let del_marker = if key == "length" {
        "__ecmar_del_length"
    } else {
        "__ecmar_del_name"
    };
    if vm
        .heap
        .get_own_property(bag, del_marker, &vm.shapes)
        .is_some()
    {
        return Ok(());
    }
    let Some(closure) = vm.heap.func(orig_h) else {
        return Ok(());
    };
    let proto_id = closure.proto_id();
    let val = if key == "length" {
        let arity = vm
            .protos
            .get(proto_id as usize)
            .map_or(0, |p| p.param_count);
        JsValue::from_int(i32::from(arity))
    } else {
        let fn_name = vm
            .protos
            .get(proto_id as usize)
            .and_then(|p| p.name.clone())
            .unwrap_or_default();
        vm.heap.alloc_string(fn_name)?
    };
    let meta_desc = PropertyDescriptor::data(PropertyAttributes::new(false, false, true));
    let _ = vm
        .heap
        .define_property(bag, key, val, meta_desc, &mut vm.shapes)?;
    Ok(())
}

pub(crate) fn build_property_descriptor(
    vm: &mut Vm,
    val: JsValue,
    desc: PropertyDescriptor,
) -> EcmaResult<JsValue> {
    let out = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
    match desc.kind {
        PropertyKind::Data => {
            let _ = vm.heap.set_property(out, "value", val, &mut vm.shapes)?;
            let _ = vm.heap.set_property(
                out,
                "writable",
                JsValue::from_bool(desc.attrs.writable),
                &mut vm.shapes,
            )?;
        }
        PropertyKind::Accessor { getter, setter } => {
            let _ = vm.heap.set_property(
                out,
                "get",
                getter.unwrap_or_else(JsValue::undefined),
                &mut vm.shapes,
            )?;
            let _ = vm.heap.set_property(
                out,
                "set",
                setter.unwrap_or_else(JsValue::undefined),
                &mut vm.shapes,
            )?;
        }
    }
    let _ = vm.heap.set_property(
        out,
        "enumerable",
        JsValue::from_bool(desc.attrs.enumerable),
        &mut vm.shapes,
    )?;
    let _ = vm.heap.set_property(
        out,
        "configurable",
        JsValue::from_bool(desc.attrs.configurable),
        &mut vm.shapes,
    )?;
    Ok(JsValue::from_handle(out))
}

fn array_index_of(key: &str) -> Option<u32> {
    if key.is_empty() {
        return None;
    }
    if key == "0" {
        return Some(0);
    }
    let bytes = key.as_bytes();
    if bytes[0] == b'0' || !bytes.iter().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let idx = key.parse::<u32>().ok()?;
    (idx < u32::MAX).then_some(idx)
}

fn sort_ordinary_string_keys(keys: &mut [String]) {
    keys.sort_by_key(|k| array_index_of(k).map_or((1u8, 0u32), |i| (0u8, i)));
}

fn reorder_function_intrinsic_keys(keys: &mut [String]) {
    keys.sort_by_key(|k| {
        if let Some(i) = array_index_of(k) {
            (0u8, i)
        } else if k == "length" {
            (1u8, 0u32)
        } else if k == "name" {
            (1u8, 1u32)
        } else {
            (2u8, 0u32)
        }
    });
}

fn all_own_string_keys(vm: &mut Vm, target: JsValue) -> EcmaResult<Vec<String>> {
    let Some(h) = target.as_handle() else {
        return Ok(Vec::new());
    };
    if vm.heap.is_host_collection(h)
        && let Some(keys) = vm.host_collection_own_keys_checked(h)?
    {
        return Ok(keys);
    }
    if h.kind() == crate::value::HeapKind::String {
        let count = vm.heap.get_string(h).map_or(0, |s| s.chars().count());
        let mut keys: Vec<String> = (0..count).map(|i| i.to_string()).collect();
        keys.push("length".into());
        return Ok(keys);
    }
    Ok(match vm.heap.cell(h) {
        Some(CellRef::Object(o)) => {
            let mut keys: Vec<String> = if let Some(dict) = o.dict() {
                dict.iter()
                    .filter(|(k, _, _)| !k.is_private() && !k.is_symbol())
                    .map(|(k, _, _)| vm.shapes.key_name(k))
                    .filter(|k| !k.starts_with('\0'))
                    .map(std::borrow::Cow::into_owned)
                    .collect()
            } else {
                vm.shapes
                    .keys(o.shape())
                    .iter()
                    .filter(|k| !k.is_private() && !k.is_symbol())
                    .map(|k| vm.shapes.key_name(*k))
                    .filter(|k| !k.starts_with('\0'))
                    .map(std::borrow::Cow::into_owned)
                    .collect()
            };
            if let Some(gt_realm) = vm.realm_of_global_this(h)
                && let Some(state) = vm.realm_state(gt_realm)
            {
                for k in state.globals.keys() {
                    if !Vm::is_symbol_key(k)
                        && !k.starts_with('\0')
                        && !keys.iter().any(|existing| existing == k)
                    {
                        keys.push(k.clone());
                    }
                }
            }
            sort_ordinary_string_keys(&mut keys);
            keys
        }
        Some(CellRef::Array(a)) => {
            let mut keys: Vec<String> = a
                .iter()
                .enumerate()
                .filter(|(_, v)| !v.is_empty())
                .map(|(i, _)| i.to_string())
                .collect();
            let mut non_index_keys: Vec<String> = Vec::new();
            if let Some(bag) = existing_prop_bag(vm, h)
                && let Some(o) = vm.heap.obj(bag)
            {
                let mut extra_indices: Vec<(u32, String)> = Vec::new();
                let mut push_key = |k: crate::atom::PropertyKey| {
                    let name = vm.shapes.key_name(k);
                    if k.is_private() || k.is_symbol() || name.starts_with('\0') || name == "length"
                    {
                        return;
                    }
                    if let Some(idx) = array_index_of(&name) {
                        let i = idx as usize;
                        let in_dense = i < a.len() && !a[i].is_empty();
                        if !in_dense && !extra_indices.iter().any(|(existing, _)| *existing == idx)
                        {
                            extra_indices.push((idx, name.into_owned()));
                        }
                    } else if !non_index_keys.iter().any(|existing| existing == &*name) {
                        non_index_keys.push(name.into_owned());
                    }
                };
                if let Some(dict) = o.dict() {
                    for (k, _, _) in dict.iter() {
                        push_key(k);
                    }
                } else {
                    for k in vm.shapes.keys(o.shape()) {
                        push_key(*k);
                    }
                }
                if !extra_indices.is_empty() {
                    let mut all_indices: Vec<(u32, String)> = a
                        .iter()
                        .enumerate()
                        .filter(|(_, v)| !v.is_empty())
                        .map(|(i, _)| (i as u32, i.to_string()))
                        .collect();
                    all_indices.extend(extra_indices);
                    all_indices.sort_unstable_by_key(|(idx, _)| *idx);
                    keys = all_indices.into_iter().map(|(_, k)| k).collect();
                }
            }
            keys.push("length".into());
            if vm.get_regexp_match(h).is_some() {
                for name in ["index", "input", "groups"] {
                    if !non_index_keys.iter().any(|existing| existing == name) {
                        keys.push(name.into());
                    }
                }
            }
            keys.extend(non_index_keys);
            keys
        }
        Some(CellRef::TypedArray(_)) => {
            let len = typed_array_current_length(vm, h).unwrap_or(0);
            let mut keys: Vec<String> = (0..len).map(|i| i.to_string()).collect();
            let mut non_index_keys: Vec<String> = Vec::new();
            if let Some(bag) = existing_prop_bag(vm, h)
                && let Some(o) = vm.heap.obj(bag)
            {
                let mut extra_indices: Vec<(u32, String)> = Vec::new();
                let mut push_key = |k: crate::atom::PropertyKey| {
                    let name = vm.shapes.key_name(k);
                    if k.is_private() || k.is_symbol() || name.starts_with('\0') {
                        return;
                    }
                    if let Some(idx) = array_index_of(&name) {
                        if (idx as usize) >= len
                            && !extra_indices.iter().any(|(existing, _)| *existing == idx)
                        {
                            extra_indices.push((idx, name.into_owned()));
                        }
                    } else if !non_index_keys.iter().any(|existing| existing == &*name) {
                        non_index_keys.push(name.into_owned());
                    }
                };
                if let Some(dict) = o.dict() {
                    for (k, _, _) in dict.iter() {
                        push_key(k);
                    }
                } else {
                    for k in vm.shapes.keys(o.shape()) {
                        push_key(*k);
                    }
                }
                if !extra_indices.is_empty() {
                    extra_indices.sort_unstable_by_key(|(idx, _)| *idx);
                    keys.extend(extra_indices.into_iter().map(|(_, k)| k));
                }
            }
            keys.extend(non_index_keys);
            keys
        }
        Some(CellRef::RegExp(_)) => {
            let mut keys = vec!["lastIndex".into()];
            if vm.array_props_len > 0
                && let Some(&crate::vm::ArrayPropBag::Obj(bag)) = vm.array_props.get(&h)
                && let Some(o) = vm.heap.obj(bag)
            {
                if let Some(dict) = o.dict() {
                    for (k, _, _) in dict.iter() {
                        let name = vm.shapes.key_name(k);
                        if !k.is_private()
                            && !k.is_symbol()
                            && !name.starts_with('\0')
                            && name != "lastIndex"
                        {
                            keys.push(name.into_owned());
                        }
                    }
                } else {
                    for k in vm.shapes.keys(o.shape()) {
                        let name = vm.shapes.key_name(*k);
                        if !k.is_private()
                            && !k.is_symbol()
                            && !name.starts_with('\0')
                            && name != "lastIndex"
                        {
                            keys.push(name.into_owned());
                        }
                    }
                }
            }
            keys
        }
        Some(CellRef::Function(f)) => {
            let mut keys = f
                .props()
                .and_then(|p| match vm.heap.obj(p) {
                    Some(o) => {
                        if let Some(dict) = o.dict() {
                            Some(
                                dict.iter()
                                    .filter(|(k, _, _)| !k.is_private() && !k.is_symbol())
                                    .map(|(k, _, _)| vm.shapes.key_name(k).into_owned())
                                    .collect::<Vec<_>>(),
                            )
                        } else {
                            Some(
                                vm.shapes
                                    .keys(o.shape())
                                    .iter()
                                    .filter(|k| !k.is_private() && !k.is_symbol())
                                    .map(|k| vm.shapes.key_name(*k).into_owned())
                                    .collect::<Vec<_>>(),
                            )
                        }
                    }
                    _ => None,
                })
                .unwrap_or_default();
            let del_name = keys.iter().any(|k| k == "__ecmar_del_name");
            let del_length = keys.iter().any(|k| k == "__ecmar_del_length");
            keys.retain(|k| k != "__ecmar_del_name" && k != "__ecmar_del_length");
            let mut ordered = Vec::with_capacity(keys.len() + 3);
            for intrinsic in ["length", "name", "prototype"] {
                if (intrinsic == "name" && del_name) || (intrinsic == "length" && del_length) {
                    continue;
                }
                keys.retain(|k| k != intrinsic);
                ordered.push(intrinsic.into());
            }
            ordered.extend(keys);
            ordered
        }
        Some(CellRef::NativeFn(id)) => {
            let mut keys = vm
                .native_props
                .get(&id.0)
                .and_then(|p| match vm.heap.obj(*p) {
                    Some(o) => {
                        if let Some(dict) = o.dict() {
                            Some(
                                dict.iter()
                                    .filter(|(k, _, _)| !k.is_private() && !k.is_symbol())
                                    .map(|(k, _, _)| vm.shapes.key_name(k).into_owned())
                                    .collect::<Vec<_>>(),
                            )
                        } else {
                            Some(
                                vm.shapes
                                    .keys(o.shape())
                                    .iter()
                                    .filter(|k| !k.is_private() && !k.is_symbol())
                                    .map(|k| vm.shapes.key_name(*k).into_owned())
                                    .collect::<Vec<_>>(),
                            )
                        }
                    }
                    _ => None,
                })
                .unwrap_or_default();
            let del_name = keys.iter().any(|k| k == "__ecmar_del_name");
            let del_length = keys.iter().any(|k| k == "__ecmar_del_length");
            keys.retain(|k| k != "__ecmar_del_name" && k != "__ecmar_del_length");
            for intrinsic in ["length", "name"] {
                if (intrinsic == "name" && del_name) || (intrinsic == "length" && del_length) {
                    continue;
                }
                if !keys.iter().any(|k| k == intrinsic) {
                    keys.push(intrinsic.into());
                }
            }
            if matches!(
                vm.natives.get(id.0 as usize),
                Some(
                    crate::vm::NativeCallable::HostCtor { .. }
                        | crate::vm::NativeCallable::BuiltinCtor { .. }
                )
            ) && !keys.iter().any(|k| k == "prototype")
            {
                keys.push("prototype".into());
            }
            keys
        }
        Some(
            CellRef::Map(_)
            | CellRef::Set(_)
            | CellRef::WeakMap(_)
            | CellRef::WeakSet(_)
            | CellRef::ArrayBuffer(_)
            | CellRef::SharedArrayBuffer(_)
            | CellRef::DataView(_)
            | CellRef::WeakRef(_)
            | CellRef::FinalizationRegistry(_)
            | CellRef::Promise(_)
            | CellRef::Generator(_)
            | CellRef::Iterator(_),
        ) => {
            if vm.array_props_len > 0
                && let Some(bag) = existing_prop_bag(vm, h)
                && let Some(o) = vm.heap.obj(bag)
            {
                if let Some(dict) = o.dict() {
                    dict.iter()
                        .filter(|(k, _, _)| !k.is_private() && !k.is_symbol())
                        .map(|(k, _, _)| vm.shapes.key_name(k))
                        .filter(|k| !k.starts_with('\0'))
                        .map(std::borrow::Cow::into_owned)
                        .collect()
                } else {
                    vm.shapes
                        .keys(o.shape())
                        .iter()
                        .filter(|k| !k.is_private() && !k.is_symbol())
                        .map(|k| vm.shapes.key_name(*k))
                        .filter(|k| !k.starts_with('\0'))
                        .map(std::borrow::Cow::into_owned)
                        .collect()
                }
            } else {
                Vec::new()
            }
        }
        _ => Vec::new(),
    })
}

pub(crate) fn get_own_descriptor_for(
    vm: &mut Vm,
    target_h: Handle,
    key: &str,
    depth: usize,
) -> EcmaResult<Option<(JsValue, PropertyDescriptor)>> {
    if depth > 8 {
        return Ok(None);
    }
    match target_h.kind() {
        HeapKind::Object => {
            if vm.heap.is_host_collection(target_h) {
                return vm.host_collection_own_descriptor_checked(target_h, key);
            }
            if let Some((cur_val, cur_desc)) =
                vm.heap.get_property_descriptor(target_h, key, &vm.shapes)
            {
                let val = if vm.heap.obj(target_h).is_some_and(|o| o.has_host_data())
                    && let Some(idx) = array_index_of(key)
                    && let Some(ad) = vm.heap.host_data::<ArgumentsData>(target_h)
                    && let Some((ctx_val, slot)) = ad.get(idx as usize)
                    && let Some(ctx_h) = ctx_val.as_handle()
                    && let Some(live) = vm.heap.context_slot(ctx_h, slot)
                {
                    live
                } else {
                    cur_val
                };
                return Ok(Some((val, cur_desc)));
            }
            if let Some(gt_realm) = vm.realm_of_global_this(target_h)
                && let Some(&val) = vm.realm_state(gt_realm).and_then(|s| s.globals.get(key))
            {
                let attrs = if matches!(key, "NaN" | "Infinity" | "undefined") {
                    PropertyAttributes::new(false, false, false)
                } else {
                    PropertyAttributes::new(true, false, true)
                };
                return Ok(Some((val, PropertyDescriptor::data(attrs))));
            }
            Ok(None)
        }
        HeapKind::Array => {
            if key == "length" {
                let (len, writable) = get_array_length_and_writable(vm, target_h);
                return Ok(Some((
                    Vm::number_to_value(len as f64),
                    PropertyDescriptor::data(PropertyAttributes::new(writable, false, false)),
                )));
            }
            if let Some(m) = vm.get_regexp_match(target_h)
                && let Some(val) =
                    crate::vm::ArrayPropBag::regexp_prop(m.index, m.input, m.groups, key)
            {
                return Ok(Some((
                    val,
                    PropertyDescriptor::data(PropertyAttributes::new(true, true, true)),
                )));
            }
            if let Some(crate::vm::ArrayPropBag::Obj(bag)) = vm.array_props.get(&target_h).copied()
                && let Some(found) = vm.heap.get_property_descriptor(bag, key, &vm.shapes)
            {
                return Ok(Some(found));
            }
            if let Some(idx) = array_index_of(key)
                && let Some(a) = vm.heap.array(target_h)
            {
                let Some(&elem) = a.get(idx as usize) else {
                    return Ok(None);
                };
                if elem.is_empty() {
                    return Ok(None);
                }
                return Ok(Some((
                    elem,
                    PropertyDescriptor::data(PropertyAttributes::new(true, true, true)),
                )));
            }
            Ok(None)
        }
        HeapKind::TypedArray => {
            if let Some(num_idx) = canonical_numeric_index_string(vm, key) {
                let Some(idx) = is_valid_integer_index(vm, target_h, num_idx) else {
                    return Ok(None);
                };
                let Some(val) =
                    crate::builtins::typed_array::typed_array_get_mut(&mut vm.heap, target_h, idx)
                else {
                    return Ok(None);
                };
                let immutable = match vm.heap.typed_array(target_h) {
                    Some(ta) => vm.heap.array_buffer(ta.buffer).is_some_and(|b| b.immutable),
                    _ => false,
                };
                let attrs = if immutable {
                    PropertyAttributes::new(false, true, false)
                } else {
                    PropertyAttributes::new(true, true, true)
                };
                return Ok(Some((val, PropertyDescriptor::data(attrs))));
            }
            if vm.array_props_len > 0
                && let Some(&crate::vm::ArrayPropBag::Obj(bag)) = vm.array_props.get(&target_h)
            {
                return Ok(vm.heap.get_property_descriptor(bag, key, &vm.shapes));
            }
            Ok(None)
        }
        HeapKind::RegExp
        | HeapKind::Promise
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
        | HeapKind::Iterator => {
            if vm.array_props_len > 0
                && let Some(&crate::vm::ArrayPropBag::Obj(bag)) = vm.array_props.get(&target_h)
                && let Some(found) = vm.heap.get_property_descriptor(bag, key, &vm.shapes)
            {
                return Ok(Some(found));
            }
            if target_h.kind() == HeapKind::RegExp && key == "lastIndex" {
                let li = match vm.heap.regexp(target_h) {
                    Some(re) => Vm::number_to_value(re.last_index as f64),
                    _ => JsValue::from_int(0),
                };
                return Ok(Some((
                    li,
                    PropertyDescriptor::data(PropertyAttributes::new(true, false, false)),
                )));
            }
            Ok(None)
        }
        HeapKind::Function => {
            let (props, proto_id) = match vm.heap.func(target_h) {
                Some(f) => (f.props(), f.proto_id()),
                _ => return Ok(None),
            };
            if let Some(bag) = props
                && let Some(found) = vm.heap.get_property_descriptor(bag, key, &vm.shapes)
            {
                return Ok(Some(found));
            }
            match key {
                "name" => {
                    if props.is_some_and(|p| {
                        vm.heap
                            .get_own_property(p, "__ecmar_del_name", &vm.shapes)
                            .is_some()
                    }) {
                        return Ok(None);
                    }
                    let fn_name = vm
                        .protos
                        .get(proto_id as usize)
                        .and_then(|p| p.name.clone())
                        .unwrap_or_default();
                    let val = vm.heap.alloc_string(fn_name)?;
                    Ok(Some((
                        val,
                        PropertyDescriptor::data(PropertyAttributes::new(false, false, true)),
                    )))
                }
                "length" => {
                    if props.is_some_and(|p| {
                        vm.heap
                            .get_own_property(p, "__ecmar_del_length", &vm.shapes)
                            .is_some()
                    }) {
                        return Ok(None);
                    }
                    let arity = vm
                        .protos
                        .get(proto_id as usize)
                        .map_or(0, |p| p.param_count);
                    Ok(Some((
                        JsValue::from_int(i32::from(arity)),
                        PropertyDescriptor::data(PropertyAttributes::new(false, false, true)),
                    )))
                }
                "prototype" => {
                    let prototype = vm.ensure_fn_prototype(target_h)?;
                    let is_class_ctor = vm
                        .heap
                        .func(target_h)
                        .and_then(|f| vm.protos.get(f.proto_id() as usize))
                        .is_some_and(|p| p.is_class_ctor);
                    Ok(prototype.map(|p| {
                        (
                            JsValue::from_handle(p),
                            PropertyDescriptor::data(PropertyAttributes::new(
                                !is_class_ctor,
                                false,
                                false,
                            )),
                        )
                    }))
                }
                _ => Ok(None),
            }
        }
        HeapKind::NativeFn => {
            let Some(nid) = vm.heap.native_fn(target_h).map(|id| id.0) else {
                return Ok(None);
            };
            if let Some(bag) = vm.native_props.get(&nid).copied()
                && let Some(found) = vm.heap.get_property_descriptor(bag, key, &vm.shapes)
            {
                return Ok(Some(found));
            }
            if key == "prototype"
                && let Some(
                    crate::vm::NativeCallable::HostCtor { prototype, .. }
                    | crate::vm::NativeCallable::BuiltinCtor { prototype, .. },
                ) = vm.natives.get(nid as usize)
            {
                return Ok(Some((
                    JsValue::from_handle(*prototype),
                    PropertyDescriptor::data(PropertyAttributes::new(false, false, false)),
                )));
            }
            match key {
                "name" => {
                    if vm.native_props.get(&nid).copied().is_some_and(|p| {
                        vm.heap
                            .get_own_property(p, "__ecmar_del_name", &vm.shapes)
                            .is_some()
                    }) {
                        return Ok(None);
                    }
                    let val = vm.heap.alloc_string("")?;
                    Ok(Some((
                        val,
                        PropertyDescriptor::data(PropertyAttributes::new(false, false, true)),
                    )))
                }
                "length" => {
                    if vm.native_props.get(&nid).copied().is_some_and(|p| {
                        vm.heap
                            .get_own_property(p, "__ecmar_del_length", &vm.shapes)
                            .is_some()
                    }) {
                        return Ok(None);
                    }
                    Ok(Some((
                        JsValue::from_int(0),
                        PropertyDescriptor::data(PropertyAttributes::new(false, false, true)),
                    )))
                }
                "prototype" => match vm.natives.get(nid as usize) {
                    Some(
                        crate::vm::NativeCallable::HostCtor { prototype, .. }
                        | crate::vm::NativeCallable::BuiltinCtor { prototype, .. },
                    ) => Ok(Some((
                        JsValue::from_handle(*prototype),
                        PropertyDescriptor::data(PropertyAttributes::new(false, false, false)),
                    ))),
                    _ => Ok(None),
                },
                _ => Ok(None),
            }
        }
        HeapKind::String => {
            let Some(s) = vm
                .heap
                .get_string(target_h)
                .map(std::borrow::Cow::into_owned)
            else {
                return Ok(None);
            };
            if key == "length" {
                let len = s.chars().count();
                return Ok(Some((
                    JsValue::from_int(len as i32),
                    PropertyDescriptor::data(PropertyAttributes::new(false, false, false)),
                )));
            }
            if let Some(idx) = array_index_of(key)
                && let Some(ch) = s.chars().nth(idx as usize)
            {
                let val = vm.heap.alloc_string(ch.to_string())?;
                return Ok(Some((
                    val,
                    PropertyDescriptor::data(PropertyAttributes::new(false, true, false)),
                )));
            }
            Ok(None)
        }
        HeapKind::Proxy => {
            let inner = match vm.heap.proxy(target_h) {
                Some(p) => p.target,
                _ => return Ok(None),
            };
            let Some(inner_h) = inner.as_handle() else {
                return Ok(None);
            };
            get_own_descriptor_for(vm, inner_h, key, depth + 1)
        }
        _ => Ok(None),
    }
}

fn obj_get_own_property_descriptor(
    vm: &mut Vm,
    _this: JsValue,
    args: &[JsValue],
) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    if target.is_nullish() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    let Some(target_h) = target.as_handle() else {
        return Ok(JsValue::undefined());
    };
    let key_val = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    if target_h.kind() == HeapKind::Proxy {
        let key_arg = if key_val
            .as_handle()
            .is_some_and(|h| matches!(h.kind(), HeapKind::String | HeapKind::Symbol))
        {
            key_val
        } else {
            let s = to_property_key_throwing(vm, key_val)?;
            key_string_to_js_value(vm, &s)?
        };
        return crate::builtins::proxy_get_own_descriptor(vm, target_h, key_arg);
    }
    let key = to_property_key_throwing(vm, key_val)?;
    if let Some(gt_realm) = vm.realm_of_global_this(target_h) {
        vm.ensure_lazy_global_in_realm(gt_realm, &key)?;
    }
    let Some((val, desc)) = get_own_descriptor_for(vm, target_h, &key, 0)? else {
        return Ok(JsValue::undefined());
    };
    build_property_descriptor(vm, val, desc)
}

fn obj_get_own_property_descriptors(
    vm: &mut Vm,
    _this: JsValue,
    args: &[JsValue],
) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    if target.is_nullish() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    let out = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
    vm.push_root(JsValue::from_handle(out));
    let Some(target_h) = target.as_handle() else {
        return Ok(JsValue::from_handle(out));
    };
    vm.push_root(target);
    if let Some(gt_realm) = vm.realm_of_global_this(target_h) {
        vm.ensure_all_lazy_globals(gt_realm)?;
    }
    let out_data_desc = PropertyDescriptor::data(PropertyAttributes::new(true, true, true));
    match target_h.kind() {
        HeapKind::Object => {
            for key in all_own_string_keys(vm, target)? {
                if let Some((val, desc)) = get_own_descriptor_for(vm, target_h, &key, 0)? {
                    let desc_obj = build_property_descriptor(vm, val, desc)?;
                    let _ = vm.heap.define_property(
                        out,
                        &key,
                        desc_obj,
                        out_data_desc,
                        &mut vm.shapes,
                    )?;
                }
            }
            let sym_keys: Vec<String> = match vm.heap.obj(target_h) {
                Some(o) => {
                    if let Some(dict) = o.dict() {
                        dict.iter()
                            .filter(|(k, _, _)| k.is_symbol())
                            .map(|(k, _, _)| vm.shapes.key_name(k).into_owned())
                            .collect()
                    } else {
                        vm.shapes
                            .keys(o.shape())
                            .iter()
                            .filter(|k| k.is_symbol())
                            .map(|k| vm.shapes.key_name(*k).into_owned())
                            .collect()
                    }
                }
                _ => Vec::new(),
            };
            for key in sym_keys {
                if let Some((val, desc)) =
                    vm.heap.get_property_descriptor(target_h, &key, &vm.shapes)
                {
                    let desc_obj = build_property_descriptor(vm, val, desc)?;
                    let _ = vm.heap.define_property(
                        out,
                        &key,
                        desc_obj,
                        out_data_desc,
                        &mut vm.shapes,
                    )?;
                }
            }
        }
        HeapKind::String => {
            let chars: Vec<char> = vm
                .heap
                .get_string(target_h)
                .map_or_else(Vec::new, |s| s.chars().collect());
            let len = chars.len();
            let char_desc = PropertyDescriptor::data(PropertyAttributes::new(false, true, false));
            for (i, ch) in chars.into_iter().enumerate() {
                let mut buf = [0u8; 4];
                let ch_val = vm.heap.alloc_string(&*ch.encode_utf8(&mut buf))?;
                let desc_obj = build_property_descriptor(vm, ch_val, char_desc)?;
                let _ = vm.heap.define_property(
                    out,
                    &i.to_string(),
                    desc_obj,
                    out_data_desc,
                    &mut vm.shapes,
                )?;
            }
            let len_desc = build_property_descriptor(
                vm,
                Vm::number_to_value(len as f64),
                PropertyDescriptor::data(PropertyAttributes::new(false, false, false)),
            )?;
            let _ =
                vm.heap
                    .define_property(out, "length", len_desc, out_data_desc, &mut vm.shapes)?;
        }
        HeapKind::Array => {
            let items = match vm.heap.array(target_h) {
                Some(a) => a.to_vec(),
                _ => Vec::new(),
            };
            let len = items.len();
            for (i, val) in items.into_iter().enumerate() {
                let desc_obj = build_property_descriptor(
                    vm,
                    val,
                    PropertyDescriptor::data(PropertyAttributes::new(true, true, true)),
                )?;
                let _ = vm.heap.define_property(
                    out,
                    &i.to_string(),
                    desc_obj,
                    out_data_desc,
                    &mut vm.shapes,
                )?;
            }
            let len_desc = build_property_descriptor(
                vm,
                Vm::number_to_value(len as f64),
                PropertyDescriptor::data(PropertyAttributes::new(true, false, false)),
            )?;
            let _ =
                vm.heap
                    .define_property(out, "length", len_desc, out_data_desc, &mut vm.shapes)?;
            if vm.array_props_len > 0
                && let Some(&crate::vm::ArrayPropBag::Obj(bag)) = vm.array_props.get(&target_h)
            {
                let bag_keys: Vec<String> = match vm.heap.obj(bag) {
                    Some(o) => {
                        if let Some(dict) = o.dict() {
                            dict.iter()
                                .filter(|(k, _, _)| !k.is_private())
                                .map(|(k, _, _)| vm.shapes.key_name(k).into_owned())
                                .collect()
                        } else {
                            vm.shapes
                                .keys(o.shape())
                                .iter()
                                .filter(|k| !k.is_private())
                                .map(|k| vm.shapes.key_name(*k).into_owned())
                                .collect()
                        }
                    }
                    _ => Vec::new(),
                };
                for key in bag_keys {
                    if key == "length" {
                        continue;
                    }
                    if let Some((val, desc)) =
                        vm.heap.get_property_descriptor(bag, &key, &vm.shapes)
                    {
                        let desc_obj = build_property_descriptor(vm, val, desc)?;
                        let _ = vm.heap.define_property(
                            out,
                            &key,
                            desc_obj,
                            out_data_desc,
                            &mut vm.shapes,
                        )?;
                    }
                }
            }
        }
        HeapKind::RegExp => {
            for key in all_own_string_keys(vm, target)? {
                if let Some((val, desc)) = get_own_descriptor_for(vm, target_h, &key, 0)? {
                    let desc_obj = build_property_descriptor(vm, val, desc)?;
                    let _ = vm.heap.define_property(
                        out,
                        &key,
                        desc_obj,
                        out_data_desc,
                        &mut vm.shapes,
                    )?;
                }
            }
        }
        HeapKind::Proxy => {
            for key in crate::builtins::proxy_own_keys(vm, target_h)? {
                let iter_mark = vm.save_roots();
                let key_val = key_string_to_js_value(vm, &key)?;
                vm.push_root(key_val);
                let desc_obj = crate::builtins::proxy_get_own_descriptor(vm, target_h, key_val)?;
                if desc_obj.as_handle().is_some_and(is_object_like_handle) {
                    let _ = vm.heap.define_property(
                        out,
                        &key,
                        desc_obj,
                        out_data_desc,
                        &mut vm.shapes,
                    )?;
                }
                vm.restore_roots(iter_mark);
            }
        }
        _ => {}
    }
    Ok(JsValue::from_handle(out))
}

fn obj_get_own_property_names(
    vm: &mut Vm,
    _this: JsValue,
    args: &[JsValue],
) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    if target.is_nullish() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    if let Some(h) = target.as_handle()
        && let Some(gt_realm) = vm.realm_of_global_this(h)
    {
        vm.ensure_all_lazy_globals(gt_realm)?;
    }
    let keys = if let Some(h) = target.as_handle()
        && h.kind() == HeapKind::Proxy
    {
        crate::builtins::proxy_own_keys(vm, h)?
            .into_iter()
            .filter(|k| !Vm::is_symbol_key(k))
            .collect()
    } else {
        all_own_string_keys(vm, target)?
    };
    let mut vals = vm.rooted_vec_with_capacity(keys.len());
    for k in keys {
        let v = vm.heap.alloc_string_from_key(&k)?;
        vals.push(vm, v);
    }
    let raw_vals = vals.take(vm);
    let out = vm.heap.alloc_array(raw_vals)?;
    Ok(JsValue::from_handle(out))
}

fn obj_get_own_property_symbols(
    vm: &mut Vm,
    _this: JsValue,
    args: &[JsValue],
) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    if target.is_nullish() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    let sym_keys: Vec<String> = if let Some(h) = target.as_handle() {
        if h.kind() == HeapKind::Proxy {
            crate::builtins::proxy_own_keys(vm, h)?
                .into_iter()
                .filter(|k| {
                    k.strip_prefix("\u{0001}__sym_")
                        .and_then(|s| s.parse::<u64>().ok())
                        .is_some()
                })
                .collect()
        } else if let Some(bag) = existing_prop_bag(vm, h)
            && let Some(o) = vm.heap.obj(bag)
        {
            if let Some(dict) = o.dict() {
                dict.iter()
                    .filter(|(k, _, _)| k.is_symbol())
                    .map(|(k, _, _)| vm.shapes.key_name(k).into_owned())
                    .collect()
            } else {
                vm.shapes
                    .keys(o.shape())
                    .iter()
                    .filter(|k| k.is_symbol())
                    .map(|k| vm.shapes.key_name(*k).into_owned())
                    .collect()
            }
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };
    let mut vals = vm.rooted_vec_with_capacity(sym_keys.len());
    for k in sym_keys {
        let v = key_string_to_js_value(vm, &k)?;
        vals.push(vm, v);
    }
    let raw_vals = vals.take(vm);
    let out = vm.heap.alloc_array(raw_vals)?;
    Ok(JsValue::from_handle(out))
}

fn own_symbol_keys(vm: &Vm, h: Handle) -> Vec<String> {
    let Some(o) = existing_prop_bag(vm, h).and_then(|bag| vm.heap.obj(bag)) else {
        return Vec::new();
    };
    let name = |k| vm.shapes.key_name(k).into_owned();
    let mut keys: Vec<String> = if let Some(dict) = o.dict() {
        dict.iter()
            .filter(|(k, _, _)| k.is_symbol())
            .map(|(k, _, _)| name(k))
            .collect()
    } else {
        let keys = vm.shapes.keys(o.shape());
        keys.iter()
            .filter(|k| k.is_symbol())
            .map(|k| name(*k))
            .collect()
    };
    keys.retain(|k| k != SPARSE_LEN_KEY);
    keys
}

fn collect_define_properties(
    vm: &mut Vm,
    props: JsValue,
    props_h: Handle,
) -> EcmaResult<Vec<(String, JsValue)>> {
    vm.push_root(props);
    if props_h.kind() == HeapKind::Proxy {
        let keys = crate::builtins::proxy_own_keys(vm, props_h)?;
        let mut pairs = Vec::with_capacity(keys.len());
        for key in keys {
            let key_val = key_string_to_js_value(vm, &key)?;
            vm.push_root(key_val);
            let desc_obj = crate::builtins::proxy_get_own_descriptor(vm, props_h, key_val)?;
            vm.push_root(desc_obj);
            if desc_obj.is_undefined() {
                continue;
            }
            let enumerable = vm.get_property(desc_obj, "enumerable")?;
            if !vm.is_truthy(enumerable) {
                continue;
            }
            let desc_val = vm.get_index(props, key_val)?;
            vm.push_root(desc_val);
            pairs.push((key, desc_val));
        }
        return Ok(pairs);
    }
    let mut keys = own_enumerable_keys_for(vm, props_h);
    sort_ordinary_string_keys(&mut keys);
    keys.extend(own_symbol_keys(vm, props_h));
    let mut pairs = Vec::with_capacity(keys.len());
    for key in keys {
        let Some((_, desc)) = get_own_descriptor_for(vm, props_h, &key, 0)? else {
            continue;
        };
        if !desc.attrs.enumerable {
            continue;
        }
        let desc_val = vm.get_property(props, &key)?;
        vm.push_root(desc_val);
        pairs.push((key, desc_val));
    }
    Ok(pairs)
}

fn obj_define_properties(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    if !target.as_handle().is_some_and(is_object_like_handle) {
        return Err(EcmaError::TypeError(
            "Object.defineProperties called on non-object".into(),
        ));
    }
    let props = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    if props.is_nullish() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    if let Some(props_h) = props.as_handle()
        && props_h.kind() == HeapKind::String
        && vm.heap.get_string(props_h).is_some_and(|s| !s.is_empty())
    {
        return Err(EcmaError::TypeError(
            "Property description must be an object".into(),
        ));
    }
    if let Some(target_proxy_h) = target.as_handle().filter(|h| h.kind() == HeapKind::Proxy) {
        if let Some(props_h) = props.as_handle().filter(|h| is_object_like_handle(*h)) {
            let keys_and_descs = collect_define_properties(vm, props, props_h)?;
            for (key, desc_val) in keys_and_descs {
                let iter_mark = vm.save_roots();
                let normalized_desc = normalize_property_descriptor(vm, desc_val)?;
                vm.push_root(normalized_desc);
                let key_arg = key_string_to_js_value(vm, &key)?;
                vm.push_root(key_arg);
                let ok = crate::builtins::proxy::proxy_define_property(
                    vm,
                    target_proxy_h,
                    key_arg,
                    normalized_desc,
                );
                vm.restore_roots(iter_mark);
                if !ok? {
                    return Err(EcmaError::TypeError(format!(
                        "Cannot define property: {}",
                        vm.format_property_key(key)
                    )));
                }
            }
        }
        return Ok(target);
    }
    let target_h = resolve_define_target(vm, target, "Object.defineProperties")?;
    let array_h = unwrap_proxy_target(vm, target).filter(|h| h.kind() == HeapKind::Array);
    if let Some(target_h) = target_h
        && let Some(props_h) = props.as_handle().filter(|h| is_object_like_handle(*h))
    {
        let keys_and_descs = collect_define_properties(vm, props, props_h)?;
        for (key, desc_val) in keys_and_descs {
            if let Some(ah) = array_h
                && key == "length"
            {
                apply_array_set_length(vm, ah, desc_val)?;
            } else if let Some(ah) = array_h
                && let Some(idx) = parse_array_index_str(&key)
            {
                let (old_len, writable) = get_array_length_and_writable(vm, ah);
                if idx >= old_len && !writable {
                    return Err(EcmaError::TypeError(
                        "Cannot define property on array with non-writable length".into(),
                    ));
                }
                apply_define_property_with_array(vm, target_h, &key, desc_val, Some((ah, idx)))?;
                if idx >= old_len {
                    set_array_backing_length(vm, ah, idx as usize + 1)?;
                }
            } else {
                apply_define_property(vm, target_h, &key, desc_val)?;
            }
            if let Some(orig_h) = target.as_handle()
                && orig_h != target_h
            {
                vm.on_proto_mutated(orig_h);
            }
        }
    }
    Ok(target)
}

fn obj_from_entries(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let iterable = args.first().copied().unwrap_or_else(JsValue::undefined);
    if iterable.is_nullish() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    let iter_h = crate::builtins::iterator::make_iterator_handle(vm, iterable)?;
    let out = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
    let root_mark = vm.save_roots();
    vm.push_root(JsValue::from_handle(iter_h));
    vm.push_root(JsValue::from_handle(out));
    let data_desc = PropertyDescriptor::data(PropertyAttributes::new(true, true, true));

    let res: EcmaResult<()> = (|| {
        while let Some(entry) = crate::builtins::iterator::next_iterator_value(vm, iter_h)? {
            let Some(_eh) = entry.as_handle().filter(|h| is_object_like_handle(*h)) else {
                close_iterator(vm, iter_h);
                return Err(EcmaError::TypeError(
                    "Iterator value is not an entry object".into(),
                ));
            };
            let entry_mark = vm.save_roots();
            vm.push_root(entry);
            let k = match vm.get_property(entry, "0") {
                Ok(v) => v,
                Err(e) => {
                    vm.restore_roots(entry_mark);
                    close_iterator(vm, iter_h);
                    return Err(e);
                }
            };
            vm.push_root(k);
            let v = match vm.get_property(entry, "1") {
                Ok(v) => v,
                Err(e) => {
                    vm.restore_roots(entry_mark);
                    close_iterator(vm, iter_h);
                    return Err(e);
                }
            };
            vm.push_root(v);
            let key_str = match to_property_key_throwing(vm, k) {
                Ok(s) => s,
                Err(e) => {
                    vm.restore_roots(entry_mark);
                    close_iterator(vm, iter_h);
                    return Err(e);
                }
            };
            let _ = vm
                .heap
                .define_property(out, &key_str, v, data_desc, &mut vm.shapes)?;
            vm.restore_roots(entry_mark);
        }
        Ok(())
    })();

    vm.restore_roots(root_mark);
    res?;
    Ok(JsValue::from_handle(out))
}

fn close_iterator(vm: &mut Vm, iter_h: Handle) {
    let target = match vm.heap.iterator(iter_h) {
        Some(it) => match &it.source {
            crate::heap::IteratorSource::Wrapped(v)
            | crate::heap::IteratorSource::Record { iter: v, .. } => *v,
            _ => return,
        },
        _ => return,
    };
    if let Ok(ret_fn) = vm.get_property(target, "return")
        && !ret_fn.is_nullish()
    {
        let _ = vm.call_value(ret_fn, target, &[]);
    }
}

fn format_js_f64(f: f64) -> String {
    if f.is_nan() {
        return "NaN".into();
    }
    if f.is_infinite() {
        return if f.is_sign_positive() {
            "Infinity".into()
        } else {
            "-Infinity".into()
        };
    }
    if f == 0.0 {
        return "0".into();
    }
    let abs = f.abs();
    if !(1e-6..1e21).contains(&abs) {
        let s = format!("{f:e}");
        if let Some((mant, exp_str)) = s.split_once('e')
            && let Ok(exp) = exp_str.parse::<i32>()
        {
            return if exp >= 0 {
                format!("{mant}e+{exp}")
            } else {
                format!("{mant}e{exp}")
            };
        }
        return s;
    }
    format!("{f}")
}

fn primitive_to_property_key(vm: &Vm, val: JsValue) -> String {
    if let Some(f) = val.as_f64() {
        return format_js_f64(f);
    }
    vm.to_property_key(val).into_owned()
}

fn to_property_key_primitive_throwing(vm: &mut Vm, val: JsValue) -> EcmaResult<JsValue> {
    if let Some(h) = val.as_handle()
        && is_object_like_handle(h)
    {
        vm.push_root(val);
        let to_prim_key = vm
            .cur_realm
            .globals
            .get("Symbol")
            .copied()
            .and_then(|sym_ctor| vm.get_property(sym_ctor, "toPrimitive").ok())
            .filter(|v| !v.is_undefined())
            .map(|sym| vm.to_property_key(sym).into_owned());
        if let Some(key) = &to_prim_key {
            let exotic = vm.get_property(val, key)?;
            vm.push_root(exotic);
            if !exotic.is_nullish() {
                if !exotic
                    .as_handle()
                    .is_some_and(|fh| matches!(fh.kind(), HeapKind::Function | HeapKind::NativeFn))
                {
                    return Err(EcmaError::TypeError(
                        "Symbol.toPrimitive is not a function".into(),
                    ));
                }
                let hint = vm.heap.alloc_string("string")?;
                vm.push_root(hint);
                let res = vm.call_value(exotic, val, &[hint])?;
                if res.as_handle().is_some_and(is_object_like_handle) {
                    return Err(EcmaError::TypeError(
                        "Cannot convert object to primitive value".into(),
                    ));
                }
                return Ok(res);
            }
        }
        let to_string = vm.get_property(val, "toString")?;
        vm.push_root(to_string);
        if to_string
            .as_handle()
            .is_some_and(|fh| matches!(fh.kind(), HeapKind::Function | HeapKind::NativeFn))
        {
            let res = vm.call_value(to_string, val, &[])?;
            if res.as_handle().is_none_or(|rh| !is_object_like_handle(rh)) {
                return Ok(res);
            }
        }
        let value_of = vm.get_property(val, "valueOf")?;
        vm.push_root(value_of);
        if value_of
            .as_handle()
            .is_some_and(|fh| matches!(fh.kind(), HeapKind::Function | HeapKind::NativeFn))
        {
            let res = vm.call_value(value_of, val, &[])?;
            if res.as_handle().is_none_or(|rh| !is_object_like_handle(rh)) {
                return Ok(res);
            }
        }
        return Err(EcmaError::TypeError(
            "Cannot convert object to primitive value".into(),
        ));
    }
    if val
        .as_handle()
        .is_some_and(|h| h.kind() == HeapKind::Symbol)
    {
        vm.record_symbol_description(val);
    }
    Ok(val)
}

fn to_property_key_throwing(vm: &mut Vm, val: JsValue) -> EcmaResult<String> {
    let prim = to_property_key_primitive_throwing(vm, val)?;
    Ok(primitive_to_property_key(vm, prim))
}

fn obj_group_by(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let items = args.first().copied().unwrap_or_else(JsValue::undefined);
    if items.is_nullish() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    let callback = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let is_callable = callback
        .as_handle()
        .is_some_and(|h| matches!(h.kind(), HeapKind::Function | HeapKind::NativeFn));
    if !is_callable {
        return Err(EcmaError::TypeError(
            "Object.groupBy callback must be a function".into(),
        ));
    }
    let iter_h = crate::builtins::iterator::make_iterator_handle(vm, items)?;
    let out = vm.heap.alloc_object(None)?;
    let root_mark = vm.save_roots();
    vm.push_root(JsValue::from_handle(iter_h));
    vm.push_root(JsValue::from_handle(out));
    vm.push_root(callback);

    let mut k: u64 = 0;
    let res: EcmaResult<()> = (|| {
        while let Some(elem) = crate::builtins::iterator::next_iterator_value(vm, iter_h)? {
            if k >= 9_007_199_254_740_991 {
                close_iterator(vm, iter_h);
                return Err(EcmaError::TypeError(
                    "Object.groupBy index exceeds safe integer range".into(),
                ));
            }
            let iter_mark = vm.save_roots();
            vm.push_root(elem);
            let key_val = match vm.call_value(
                callback,
                JsValue::undefined(),
                &[elem, Vm::number_to_value(k as f64)],
            ) {
                Ok(v) => v,
                Err(e) => {
                    vm.restore_roots(iter_mark);
                    close_iterator(vm, iter_h);
                    return Err(e);
                }
            };
            vm.push_root(key_val);
            let key_str = match to_property_key_throwing(vm, key_val) {
                Ok(s) => s,
                Err(e) => {
                    vm.restore_roots(iter_mark);
                    close_iterator(vm, iter_h);
                    return Err(e);
                }
            };
            let mut pushed_to: Option<Handle> = None;
            if let Some(existing) = vm.heap.get_own_property(out, &key_str, &vm.shapes)
                && let Some(arr_h) = existing.as_handle()
                && let Some(mut a) = vm.heap.array_mut(arr_h)
            {
                a.push(elem);
                pushed_to = Some(arr_h);
            }
            if let Some(arr_h) = pushed_to {
                vm.heap.write_barrier(arr_h.index() as usize);
            } else {
                let arr_h = vm.heap.alloc_array(vec![elem])?;
                let desc = PropertyDescriptor::data(PropertyAttributes::DATA_DEFAULT);
                let _ = vm.heap.define_property(
                    out,
                    &key_str,
                    JsValue::from_handle(arr_h),
                    desc,
                    &mut vm.shapes,
                )?;
            }
            vm.restore_roots(iter_mark);
            k += 1;
        }
        Ok(())
    })();

    vm.restore_roots(root_mark);
    res?;
    Ok(JsValue::from_handle(out))
}

fn own_enumerable_keys_for(vm: &Vm, props_h: Handle) -> Vec<String> {
    match props_h.kind() {
        HeapKind::RegExp
        | HeapKind::Promise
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
        | HeapKind::Iterator => existing_prop_bag(vm, props_h)
            .map(|bag| vm.own_keys(JsValue::from_handle(bag)))
            .unwrap_or_default(),
        _ => vm.own_keys(JsValue::from_handle(props_h)),
    }
}

fn existing_prop_bag(vm: &Vm, h: Handle) -> Option<Handle> {
    match h.kind() {
        HeapKind::Object => Some(h),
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
        | HeapKind::Iterator => vm
            .array_props
            .get(&h)
            .copied()
            .map(|crate::vm::ArrayPropBag::Obj(bag)| bag),
        HeapKind::Function => match vm.heap.func(h) {
            Some(f) => f.props(),
            _ => None,
        },
        HeapKind::NativeFn => match vm.heap.native_fn(h) {
            Some(id) => vm.native_props.get(&id.0).copied(),
            _ => None,
        },
        _ => None,
    }
}

/// Implements ECMA-262 §7.2.5 `IsExtensible(O)` for all JS value kinds.
pub(crate) fn is_extensible_value(vm: &mut Vm, val: JsValue) -> EcmaResult<bool> {
    let Some(h) = val.as_handle() else {
        return Ok(false);
    };
    match h.kind() {
        HeapKind::String | HeapKind::Symbol | HeapKind::BigInt => Ok(false),
        HeapKind::Proxy => crate::builtins::proxy_is_extensible(vm, h),
        HeapKind::Object => Ok(vm.heap.is_extensible(h)),
        HeapKind::Array
        | HeapKind::Promise
        | HeapKind::RegExp
        | HeapKind::Function
        | HeapKind::NativeFn
        | HeapKind::Map
        | HeapKind::Set
        | HeapKind::ArrayBuffer
        | HeapKind::WeakMap
        | HeapKind::WeakSet
        | HeapKind::WeakRef
        | HeapKind::FinalizationRegistry
        | HeapKind::DataView
        | HeapKind::SharedArrayBuffer
        | HeapKind::TypedArray
        | HeapKind::Generator
        | HeapKind::Iterator => {
            Ok(existing_prop_bag(vm, h).is_none_or(|bag| vm.heap.is_extensible(bag)))
        }
        HeapKind::Context => Ok(false),
    }
}

pub(crate) fn key_string_to_js_value(vm: &mut Vm, key: &str) -> EcmaResult<JsValue> {
    if let Some(id_str) = key.strip_prefix("\u{0001}__sym_")
        && let Ok(id) = id_str.parse::<u64>()
    {
        let description = vm.symbol_description(id);
        return vm.symbol_for_id(id, description).map(JsValue::from_handle);
    }
    vm.heap.alloc_string_from_key(key)
}

fn obj_seal(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    if let Some(th) = target.as_handle() {
        match th.kind() {
            HeapKind::Proxy => {
                let ok = crate::builtins::proxy_prevent_extensions(vm, th)?;
                if !ok {
                    return Err(EcmaError::TypeError("Cannot seal proxy".into()));
                }
                let keys = crate::builtins::proxy_own_keys(vm, th)?;
                for k in keys {
                    let iter_mark = vm.save_roots();
                    let key_val = key_string_to_js_value(vm, &k)?;
                    vm.push_root(key_val);
                    let desc_obj = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
                    vm.push_root(JsValue::from_handle(desc_obj));
                    let _ = vm.heap.define_property(
                        desc_obj,
                        "configurable",
                        JsValue::from_bool(false),
                        PropertyDescriptor::data(PropertyAttributes::DATA_DEFAULT),
                        &mut vm.shapes,
                    )?;
                    let def_ok = crate::builtins::proxy::proxy_define_property(
                        vm,
                        th,
                        key_val,
                        JsValue::from_handle(desc_obj),
                    );
                    vm.restore_roots(iter_mark);
                    if !def_ok? {
                        return Err(EcmaError::TypeError("Cannot seal proxy".into()));
                    }
                }
            }
            HeapKind::Object
            | HeapKind::Array
            | HeapKind::RegExp
            | HeapKind::Function
            | HeapKind::NativeFn => {
                if th.kind() == HeapKind::Object && vm.host_collection_prevents_extensions(th) {
                    return Err(EcmaError::TypeError("Cannot seal host collection".into()));
                }
                let bag = vm.resolve_prop_target(th)?;
                if th.kind() == HeapKind::Function {
                    for key in ["length", "name", "prototype"] {
                        ensure_fn_meta_prop(vm, target, bag, key)?;
                    }
                }
                if th.kind() == HeapKind::RegExp
                    && vm
                        .heap
                        .get_property_descriptor(bag, "lastIndex", &vm.shapes)
                        .is_none()
                {
                    let li = match vm.heap.regexp(th) {
                        Some(re) => Vm::number_to_value(re.last_index as f64),
                        _ => JsValue::from_int(0),
                    };
                    let _ = vm.heap.define_property(
                        bag,
                        "lastIndex",
                        li,
                        PropertyDescriptor::data(PropertyAttributes::new(true, false, false)),
                        &mut vm.shapes,
                    )?;
                }
                vm.heap.seal_object(bag, &mut vm.shapes)?;
                if vm.heap.is_prototype_cell(th) || vm.heap.is_prototype_cell(bag) {
                    vm.on_proto_mutated(th);
                }
                if Some(bag) == vm.cur_realm.global_this.as_handle() {
                    vm.cur_realm.global_this_sealed = true;
                    vm.bump_global_epoch();
                }
            }
            _ => {}
        }
    }
    Ok(target)
}

fn obj_prevent_extensions(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    if let Some(th) = target.as_handle() {
        match th.kind() {
            HeapKind::Proxy => {
                let ok = crate::builtins::proxy_prevent_extensions(vm, th)?;
                if !ok {
                    return Err(EcmaError::TypeError(
                        "Cannot prevent extensions on proxy".into(),
                    ));
                }
            }
            HeapKind::Object
            | HeapKind::Array
            | HeapKind::RegExp
            | HeapKind::TypedArray
            | HeapKind::Function
            | HeapKind::NativeFn
            | HeapKind::Promise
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
            | HeapKind::Iterator => {
                if th.kind() == HeapKind::Object && vm.host_collection_prevents_extensions(th) {
                    return Err(EcmaError::TypeError(
                        "Cannot prevent extensions on host collection".into(),
                    ));
                }
                let bag = vm.resolve_prop_target(th)?;
                vm.heap.prevent_extensions(bag);
                if vm.heap.is_prototype_cell(th) || vm.heap.is_prototype_cell(bag) {
                    vm.on_proto_mutated(th);
                }
                if Some(bag) == vm.cur_realm.global_this.as_handle() {
                    vm.cur_realm.global_this_sealed = true;
                    vm.bump_global_epoch();
                }
            }
            _ => {}
        }
    }
    Ok(target)
}

fn obj_is_extensible(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    let extensible = is_extensible_value(vm, target)?;
    Ok(JsValue::from_bool(extensible))
}

fn proxy_test_integrity_level(vm: &mut Vm, th: Handle, frozen: bool) -> EcmaResult<bool> {
    if crate::builtins::proxy_is_extensible(vm, th)? {
        return Ok(false);
    }
    let keys = crate::builtins::proxy_own_keys(vm, th)?;
    for k in keys {
        let iter_mark = vm.save_roots();
        let key_val = key_string_to_js_value(vm, &k)?;
        vm.push_root(key_val);
        let current_desc = crate::builtins::proxy_get_own_descriptor(vm, th, key_val)?;
        vm.push_root(current_desc);
        if current_desc.is_undefined() {
            vm.restore_roots(iter_mark);
            continue;
        }
        let configurable = vm.get_property(current_desc, "configurable")?;
        if vm.is_truthy(configurable) {
            vm.restore_roots(iter_mark);
            return Ok(false);
        }
        if frozen {
            let is_data = current_desc.as_handle().is_some_and(|dh| {
                vm.heap.get_own_property(dh, "value", &vm.shapes).is_some()
                    || vm
                        .heap
                        .get_own_property(dh, "writable", &vm.shapes)
                        .is_some()
            });
            if is_data {
                let writable = vm.get_property(current_desc, "writable")?;
                if vm.is_truthy(writable) {
                    vm.restore_roots(iter_mark);
                    return Ok(false);
                }
            }
        }
        vm.restore_roots(iter_mark);
    }
    Ok(true)
}

fn obj_is_sealed(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    let Some(th) = target.as_handle() else {
        return Ok(JsValue::from_bool(true));
    };
    if matches!(
        th.kind(),
        HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
    ) {
        return Ok(JsValue::from_bool(true));
    }
    if th.kind() == HeapKind::Proxy {
        return Ok(JsValue::from_bool(proxy_test_integrity_level(
            vm, th, false,
        )?));
    }
    let sealed = match existing_prop_bag(vm, th).and_then(|bag| vm.heap.obj(bag)) {
        Some(o) => {
            if o.frozen() {
                true
            } else if o.extensible() {
                false
            } else if let Some(dict) = o.dict() {
                dict.iter()
                    .filter(|(k, _, _)| !k.is_private())
                    .all(|(_, _, desc_opt)| desc_opt.is_some_and(|desc| !desc.attrs.configurable))
            } else {
                vm.shapes
                    .keys(o.shape())
                    .iter()
                    .zip(vm.shapes.attrs(o.shape()))
                    .filter(|(k, _)| !k.is_private())
                    .all(|(_, a)| !a.configurable())
            }
        }
        _ => false,
    };
    Ok(JsValue::from_bool(sealed))
}

fn obj_is_frozen(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    let Some(th) = target.as_handle() else {
        return Ok(JsValue::from_bool(true));
    };
    if matches!(
        th.kind(),
        HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
    ) {
        return Ok(JsValue::from_bool(true));
    }
    if th.kind() == HeapKind::Proxy {
        return Ok(JsValue::from_bool(proxy_test_integrity_level(
            vm, th, true,
        )?));
    }
    let frozen = match existing_prop_bag(vm, th).and_then(|bag| vm.heap.obj(bag)) {
        Some(o) => {
            if o.frozen() {
                true
            } else if o.extensible() {
                false
            } else if let Some(dict) = o.dict() {
                dict.iter()
                    .filter(|(k, _, _)| !k.is_private())
                    .all(|(_, _, desc_opt)| {
                        desc_opt.is_some_and(|desc| {
                            !desc.attrs.configurable
                                && (!matches!(desc.kind, PropertyKind::Data)
                                    || !desc.attrs.writable)
                        })
                    })
            } else {
                vm.shapes
                    .keys(o.shape())
                    .iter()
                    .zip(vm.shapes.attrs(o.shape()))
                    .filter(|(k, _)| !k.is_private())
                    .all(|(_, a)| !a.configurable() && (a.is_accessor() || !a.writable()))
            }
        }
        _ => false,
    };
    Ok(JsValue::from_bool(frozen))
}

pub(crate) fn is_object_like_handle(h: Handle) -> bool {
    !matches!(
        h.kind(),
        HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
    )
}

fn validate_proto_arg(proto_val: JsValue) -> EcmaResult<Option<Handle>> {
    if proto_val.is_null() {
        return Ok(None);
    }
    if let Some(h) = proto_val.as_handle().filter(|h| is_object_like_handle(*h)) {
        return Ok(Some(h));
    }
    Err(EcmaError::TypeError(
        "Object prototype may only be an Object or null".into(),
    ))
}

fn obj_create(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let proto_val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let proto = validate_proto_arg(proto_val)?;
    if let Some(p) = proto {
        vm.mark_proto_chain_as_prototype(p);
    }
    let obj = vm.heap.alloc_object(proto)?;
    vm.push_root(JsValue::from_handle(obj));
    if let Some(props) = args.get(1).copied().filter(|v| !v.is_undefined()) {
        if props.is_null() {
            return Err(EcmaError::TypeError(
                "Cannot convert undefined or null to object".into(),
            ));
        }
        if let Some(props_h) = props.as_handle()
            && props_h.kind() == HeapKind::String
            && vm.heap.get_string(props_h).is_some_and(|s| !s.is_empty())
        {
            return Err(EcmaError::TypeError(
                "Property description must be an object".into(),
            ));
        }
        if let Some(props_h) = props.as_handle().filter(|h| is_object_like_handle(*h)) {
            let keys_and_descs = collect_define_properties(vm, props, props_h)?;
            for (key, desc_val) in keys_and_descs {
                apply_define_property(vm, obj, &key, desc_val)?;
            }
        }
    }
    Ok(JsValue::from_handle(obj))
}

fn obj_get_prototype_of(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    if target.is_nullish() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    let Some(h) = target.as_handle() else {
        let proto = if target.as_bool().is_some() {
            vm.cur_realm.bool_proto
        } else if target.is_number() {
            vm.cur_realm.number_proto
        } else {
            None
        };
        return Ok(proto.map_or_else(JsValue::null, JsValue::from_handle));
    };
    if h.kind() == HeapKind::Proxy {
        return crate::builtins::proxy::proxy_get_prototype_of(vm, h);
    }
    if h.kind() == HeapKind::BigInt {
        vm.ensure_lazy_bigint()?;
    }
    let proto = get_proto_handle(vm, h);
    Ok(proto.map_or_else(JsValue::null, JsValue::from_handle))
}

fn obj_set_prototype_of(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    if target.is_nullish() {
        return Err(EcmaError::TypeError(
            "Object.setPrototypeOf called on null or undefined".into(),
        ));
    }
    let proto_val = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let proto = validate_proto_arg(proto_val)?;
    if let Some(th) = target.as_handle() {
        if th.kind() == HeapKind::Proxy {
            let ok = crate::builtins::proxy::proxy_set_prototype_of(vm, th, proto_val)?;
            if !ok {
                return Err(EcmaError::TypeError("Cannot set prototype of proxy".into()));
            }
            return Ok(target);
        }
        set_ordinary_prototype(vm, th, proto)?;
    }
    Ok(target)
}

fn set_ordinary_prototype(vm: &mut Vm, th: Handle, proto: Option<Handle>) -> EcmaResult<()> {
    let current = match vm.heap.cell(th) {
        Some(CellRef::Object(o)) => Some((o.proto(), o.frozen() || !o.extensible())),
        Some(CellRef::Function(_)) => {
            let non_ext = existing_prop_bag(vm, th).is_some_and(|bag| !vm.heap.is_extensible(bag));
            Some((get_proto_handle(vm, th), non_ext))
        }
        Some(CellRef::NativeFn(_)) => {
            let non_ext = existing_prop_bag(vm, th).is_some_and(|bag| !vm.heap.is_extensible(bag));
            Some((get_proto_handle(vm, th), non_ext))
        }
        Some(
            CellRef::Array(_)
            | CellRef::ArrayBuffer(_)
            | CellRef::SharedArrayBuffer(_)
            | CellRef::TypedArray(_)
            | CellRef::DataView(_)
            | CellRef::Map(_)
            | CellRef::Set(_)
            | CellRef::Promise(_)
            | CellRef::RegExp(_)
            | CellRef::WeakMap(_)
            | CellRef::WeakSet(_)
            | CellRef::WeakRef(_)
            | CellRef::FinalizationRegistry(_)
            | CellRef::Generator(_)
            | CellRef::Iterator(_),
        ) => {
            let non_ext = existing_prop_bag(vm, th).is_some_and(|bag| !vm.heap.is_extensible(bag));
            Some((get_proto_handle(vm, th), non_ext))
        }
        _ => None,
    };
    if let Some((cur_proto, non_extensible)) = current {
        if cur_proto == proto {
            return Ok(());
        }
        if Some(th) == vm.cur_realm.object_proto {
            return Err(EcmaError::TypeError(
                "Cannot change prototype of Object.prototype".into(),
            ));
        }
        if non_extensible {
            return Err(EcmaError::TypeError("#<Object> is not extensible".into()));
        }
        let mut walk = proto;
        let mut guard = 0usize;
        while let Some(p) = walk {
            if p == th {
                return Err(EcmaError::TypeError("Cyclic __proto__ value".into()));
            }
            if guard > 64 {
                break;
            }
            guard += 1;
            walk = get_proto_handle(vm, p);
        }
        if let Some(p) = proto {
            vm.mark_proto_chain_as_prototype(p);
        }
        vm.on_set_prototype_of(th, cur_proto, proto);
        if vm.heap.is_iter_watched(th) {
            vm.recompute_iteration_intact();
        }
        let mut dirty_native_proto = None;
        let mut record_instance_proto = false;
        match vm.heap.cell_mut(th) {
            Some(CellMut::Object(mut o)) => {
                o.set_proto(proto);
            }
            Some(CellMut::Function(mut f)) => {
                if proto.is_some() {
                    f.set_proto(proto);
                    vm.instance_protos.remove(&th);
                } else {
                    f.set_null_proto();
                    vm.instance_protos.insert(th, None);
                }
            }
            Some(CellMut::NativeFn(id)) => {
                let nid = id.0;
                if let Some(p) = proto {
                    vm.native_protos.insert(nid, p);
                    dirty_native_proto = Some(nid);
                    vm.native_null_protos.remove(&nid);
                } else {
                    vm.native_protos.remove(&nid);
                    vm.native_null_protos.insert(nid);
                }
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
            }
            _ => {}
        }
        if record_instance_proto {
            vm.set_instance_proto(th, proto);
        }
        if let Some(nid) = dirty_native_proto {
            vm.mark_native_proto_dirty(nid);
        }
        #[cfg(feature = "jit")]
        vm.sync_obj_has_own_prop_bits();
    }
    Ok(())
}

fn proxy_own_keys_all(vm: &mut Vm, proxy_h: Handle) -> EcmaResult<Vec<String>> {
    let mut cur = proxy_h;
    while let Some(p) = vm.heap.proxy(cur) {
        let (target, handler) = (p.target, p.handler);
        let has_trap = handler.as_handle().is_some_and(|hh| {
            hh.kind() == HeapKind::Proxy || vm.has_property_str(handler, "ownKeys")
        });
        if has_trap {
            return crate::builtins::proxy_own_keys(vm, cur);
        }
        let Some(th) = target.as_handle() else {
            return Ok(Vec::new());
        };
        match vm.heap.cell(th) {
            Some(CellRef::Proxy(_)) => cur = th,
            Some(CellRef::Object(o)) => {
                let keys = if let Some(dict) = o.dict() {
                    dict.iter()
                        .filter(|(k, _, _)| !k.is_private())
                        .map(|(k, _, _)| vm.shapes.key_name(k).into_owned())
                        .collect()
                } else {
                    vm.shapes
                        .keys(o.shape())
                        .iter()
                        .filter(|k| !k.is_private())
                        .map(|k| vm.shapes.key_name(*k).into_owned())
                        .collect()
                };
                return Ok(crate::builtins::proxy::sort_own_property_keys(keys));
            }
            _ => return crate::builtins::proxy_own_keys(vm, cur),
        }
    }
    Ok(Vec::new())
}

fn obj_freeze(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    if let Some(th) = target.as_handle() {
        match th.kind() {
            HeapKind::Proxy => {
                let ok = crate::builtins::proxy_prevent_extensions(vm, th)?;
                if !ok {
                    return Err(EcmaError::TypeError("Cannot freeze proxy".into()));
                }
                let keys = proxy_own_keys_all(vm, th)?;
                for k in keys {
                    let iter_mark = vm.save_roots();
                    let key_val = key_string_to_js_value(vm, &k)?;
                    vm.push_root(key_val);
                    let current_desc = crate::builtins::proxy_get_own_descriptor(vm, th, key_val)?;
                    vm.push_root(current_desc);
                    if !current_desc.is_undefined() {
                        let is_accessor = if let Some(dh) = current_desc.as_handle() {
                            vm.heap.get_own_property(dh, "get", &vm.shapes).is_some()
                                || vm.heap.get_own_property(dh, "set", &vm.shapes).is_some()
                        } else {
                            false
                        };
                        let desc_obj = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
                        vm.push_root(JsValue::from_handle(desc_obj));
                        let _ = vm.heap.define_property(
                            desc_obj,
                            "configurable",
                            JsValue::from_bool(false),
                            PropertyDescriptor::data(PropertyAttributes::DATA_DEFAULT),
                            &mut vm.shapes,
                        )?;
                        if !is_accessor {
                            let _ = vm.heap.define_property(
                                desc_obj,
                                "writable",
                                JsValue::from_bool(false),
                                PropertyDescriptor::data(PropertyAttributes::DATA_DEFAULT),
                                &mut vm.shapes,
                            )?;
                        }
                        let def_ok = crate::builtins::proxy::proxy_define_property(
                            vm,
                            th,
                            key_val,
                            JsValue::from_handle(desc_obj),
                        );
                        vm.restore_roots(iter_mark);
                        if !def_ok? {
                            return Err(EcmaError::TypeError("Cannot freeze proxy".into()));
                        }
                        continue;
                    }
                    vm.restore_roots(iter_mark);
                }
            }
            HeapKind::Array => {
                let elems: Vec<(usize, JsValue)> = match vm.heap.array(th) {
                    Some(a) => a
                        .iter()
                        .copied()
                        .enumerate()
                        .filter(|(_, v)| !v.is_empty())
                        .collect(),
                    _ => Vec::new(),
                };
                let (len, _) = get_array_length_and_writable(vm, th);
                let bag = vm.resolve_prop_target(th)?;
                for (i, val) in elems {
                    let key = i.to_string();
                    if vm
                        .heap
                        .get_property_descriptor(bag, &key, &vm.shapes)
                        .is_none()
                    {
                        let _ = vm.heap.define_property(
                            bag,
                            &key,
                            val,
                            PropertyDescriptor::data(PropertyAttributes::new(false, true, false)),
                            &mut vm.shapes,
                        )?;
                    }
                }
                let _ = vm.heap.define_property(
                    bag,
                    "length",
                    Vm::number_to_value(len as f64),
                    PropertyDescriptor::data(PropertyAttributes::new(false, false, false)),
                    &mut vm.shapes,
                )?;
                vm.heap.freeze_object(bag, &mut vm.shapes)?;
                if vm.heap.is_prototype_cell(th) || vm.heap.is_prototype_cell(bag) {
                    vm.on_proto_mutated(th);
                }
            }
            HeapKind::Object | HeapKind::RegExp | HeapKind::Function | HeapKind::NativeFn => {
                if th.kind() == HeapKind::Object && vm.host_collection_prevents_extensions(th) {
                    return Err(EcmaError::TypeError("Cannot freeze host collection".into()));
                }
                let bag = vm.resolve_prop_target(th)?;
                if th.kind() == HeapKind::Function {
                    for key in ["length", "name", "prototype"] {
                        ensure_fn_meta_prop(vm, target, bag, key)?;
                    }
                }
                if th.kind() == HeapKind::RegExp
                    && vm
                        .heap
                        .get_property_descriptor(bag, "lastIndex", &vm.shapes)
                        .is_none()
                {
                    let li = match vm.heap.regexp(th) {
                        Some(re) => Vm::number_to_value(re.last_index as f64),
                        _ => JsValue::from_int(0),
                    };
                    let _ = vm.heap.define_property(
                        bag,
                        "lastIndex",
                        li,
                        PropertyDescriptor::data(PropertyAttributes::new(false, false, false)),
                        &mut vm.shapes,
                    )?;
                }
                unlink_all_arguments(vm, bag)?;
                vm.heap.freeze_object(bag, &mut vm.shapes)?;
                if vm.heap.is_prototype_cell(th) || vm.heap.is_prototype_cell(bag) {
                    vm.on_proto_mutated(th);
                }
                if Some(bag) == vm.cur_realm.global_this.as_handle() {
                    vm.cur_realm.global_this_sealed = true;
                    vm.bump_global_epoch();
                }
            }
            HeapKind::TypedArray => {
                if let Some(ta) = vm.heap.typed_array(th) {
                    let ta = *ta;
                    let is_resizable = vm
                        .heap
                        .array_buffer(ta.buffer)
                        .is_some_and(|b| b.max_byte_length.is_some())
                        || vm.heap.sab_max_byte_length(ta.buffer).is_some();
                    if is_resizable {
                        return Err(EcmaError::TypeError(
                            "Cannot freeze a TypedArray backed by a resizable or growable buffer"
                                .into(),
                        ));
                    }
                    let len = typed_array_current_length(vm, th).unwrap_or(0);
                    if len > 0 {
                        return Err(EcmaError::TypeError(
                            "Cannot freeze array buffer views with elements".into(),
                        ));
                    }
                }
                let bag = vm.resolve_prop_target(th)?;
                vm.heap.freeze_object(bag, &mut vm.shapes)?;
                if vm.heap.is_prototype_cell(th) || vm.heap.is_prototype_cell(bag) {
                    vm.on_proto_mutated(th);
                }
            }
            _ => {}
        }
    }
    Ok(target)
}

fn obj_has_own(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    let key_val = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    has_own_impl(vm, target, key_val)
}

pub(super) fn has_own_impl(vm: &mut Vm, target: JsValue, key_val: JsValue) -> EcmaResult<JsValue> {
    if target.is_nullish() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    let prim_key = to_property_key_primitive_throwing(vm, key_val)?;
    has_own_prim_key_impl(vm, target, prim_key)
}

fn has_own_prim_key_impl(vm: &mut Vm, target: JsValue, prim_key: JsValue) -> EcmaResult<JsValue> {
    let Some(h) = target.as_handle() else {
        return Ok(JsValue::from_bool(false));
    };
    if h.kind() == HeapKind::Proxy {
        let key_val = if prim_key
            .as_handle()
            .is_some_and(|kh| matches!(kh.kind(), HeapKind::String | HeapKind::Symbol))
        {
            prim_key
        } else {
            let key_owned = primitive_to_property_key(vm, prim_key);
            vm.heap.alloc_string_from_key(&key_owned)?
        };
        vm.push_root(key_val);
        let desc = crate::builtins::proxy_get_own_descriptor(vm, h, key_val)?;
        return Ok(JsValue::from_bool(!desc.is_undefined()));
    }
    if vm.heap.is_host_collection(h) {
        let key_buf = vm.copy_primitive_property_key_small(prim_key);
        let key_str = key_buf.as_str();
        if !Vm::is_symbol_key(key_str) {
            let desc = vm.host_collection_own_descriptor_checked(h, key_str)?;
            return Ok(JsValue::from_bool(desc.is_some()));
        }
    }
    if Some(h) == vm.cur_realm.global_this.as_handle()
        && vm.cur_realm.lazy_builtins != crate::vm::realm_state::LAZY_ALL
    {
        let key_buf = vm.copy_primitive_property_key_small(prim_key);
        vm.ensure_lazy_global(key_buf.as_str())?;
    }
    let prim_str_handle = prim_key
        .as_handle()
        .filter(|kh| kh.kind() == HeapKind::String);
    let cached_prop_key = prim_str_handle.map(|kh| vm.lookup_string_handle_key(kh));
    if h.kind() == HeapKind::Object
        && let Some(kh) = prim_str_handle
        && Some(h) != vm.cur_realm.global_this.as_handle()
    {
        let prop_key = match cached_prop_key {
            Some(Some(k)) => k,
            _ => vm.intern_string_handle_key(kh),
        };
        let is_non_dict =
            !vm.heap.is_host_collection(h) && vm.heap.obj(h).is_some_and(|o| !o.is_dict());
        if is_non_dict
            && let crate::atom::PropertyKey::String(_atom) = prop_key
            && let Some(o) = vm.heap.obj(h)
        {
            let shape = o.shape();
            #[cfg(feature = "jit")]
            let allow_writable = !o.frozen() && !o.is_prototype();
            if let Some(_slot_idx) = vm.shapes.lookup_key(shape, prop_key) {
                #[cfg(feature = "jit")]
                vm.record_mega_prop_own(shape, _atom, _slot_idx, allow_writable);
                return Ok(JsValue::from_bool(true));
            }
            #[cfg(feature = "jit")]
            vm.record_mega_prop_absent(shape, _atom);
            return Ok(JsValue::from_bool(false));
        }
        return Ok(JsValue::from_bool(
            vm.heap
                .get_own_property_key(h, prop_key, &vm.shapes)
                .is_some(),
        ));
    }
    let mut buf = [0u8; 64];
    let (prop_key, key) = match cached_prop_key {
        Some(pk) => {
            let s = match pk {
                Some(k) => vm.shapes.key_name(k),
                None => vm.primitive_property_key_cow(prim_key, &mut buf),
            };
            (pk, s)
        }
        None => {
            let s = vm.primitive_property_key_cow(prim_key, &mut buf);
            let pk = vm.shapes.atoms.lookup_key(&s);
            (pk, s)
        }
    };
    let has = match h.kind() {
        HeapKind::Object => {
            if Some(h) == vm.cur_realm.global_this.as_handle() {
                if Vm::lazy_builtin_bit(key.as_ref()) != 0 {
                    let owned_key = key.into_owned();
                    vm.ensure_lazy_global(&owned_key)?;
                    prop_key
                        .is_some_and(|k| vm.heap.get_own_property_key(h, k, &vm.shapes).is_some())
                        || vm.cur_realm.globals.contains_key(&owned_key)
                } else {
                    prop_key
                        .is_some_and(|k| vm.heap.get_own_property_key(h, k, &vm.shapes).is_some())
                        || vm.cur_realm.globals.contains_key(key.as_ref())
                }
            } else {
                prop_key.is_some_and(|k| vm.heap.get_own_property_key(h, k, &vm.shapes).is_some())
            }
        }
        HeapKind::Array => {
            if key.as_ref() == "length" {
                true
            } else if let Some(crate::atom::PropertyKey::Index(idx)) = prop_key
                && let Some(a) = vm.heap.array(h)
                && (idx as usize) < a.len()
                && !a[idx as usize].is_empty()
            {
                true
            } else {
                (vm.array_props_len > 0
                    && prop_key.is_some_and(|k| {
                        vm.array_props.get(&h).copied().is_some_and(
                            |crate::vm::ArrayPropBag::Obj(bag)| {
                                vm.heap.get_own_property_key(bag, k, &vm.shapes).is_some()
                            },
                        )
                    }))
                    || (vm.get_regexp_match(h).is_some()
                        && matches!(key.as_ref(), "index" | "input" | "groups"))
            }
        }
        HeapKind::String => {
            key.as_ref() == "length"
                || matches!(prop_key, Some(crate::atom::PropertyKey::Index(idx))
                    if (idx as usize) < vm.heap.str_utf16_len(h).unwrap_or(0))
        }
        HeapKind::TypedArray => {
            let in_bag = vm.array_props_len > 0
                && prop_key.is_some_and(|k| {
                    matches!(
                        vm.array_props.get(&h),
                        Some(&crate::vm::ArrayPropBag::Obj(bag))
                            if vm.heap.get_own_property_key(bag, k, &vm.shapes).is_some()
                    )
                });
            if in_bag {
                true
            } else if let Some(num_idx) = canonical_numeric_index_string(vm, &key) {
                is_valid_integer_index(vm, h, num_idx).is_some()
            } else {
                false
            }
        }
        HeapKind::RegExp => {
            matches!(
                key.as_ref(),
                "source" | "flags" | "ignoreCase" | "multiline" | "dotAll" | "global" | "lastIndex"
            ) || (vm.array_props_len > 0
                && prop_key.is_some_and(|k| {
                    matches!(
                        vm.array_props.get(&h),
                        Some(&crate::vm::ArrayPropBag::Obj(bag))
                            if vm.heap.get_own_property_key(bag, k, &vm.shapes).is_some()
                    )
                }))
        }
        HeapKind::Symbol => key.as_ref() == "description",
        HeapKind::ArrayBuffer => {
            key.as_ref() == "byteLength"
                || (vm.array_props_len > 0
                    && prop_key.is_some_and(|k| {
                        matches!(
                            vm.array_props.get(&h),
                            Some(&crate::vm::ArrayPropBag::Obj(bag))
                                if vm.heap.get_own_property_key(bag, k, &vm.shapes).is_some()
                        )
                    }))
        }
        HeapKind::Map
        | HeapKind::Set
        | HeapKind::WeakMap
        | HeapKind::WeakSet
        | HeapKind::SharedArrayBuffer
        | HeapKind::DataView
        | HeapKind::WeakRef
        | HeapKind::FinalizationRegistry
        | HeapKind::Generator
        | HeapKind::Iterator => {
            vm.array_props_len > 0
                && prop_key.is_some_and(|k| {
                    matches!(
                        vm.array_props.get(&h),
                        Some(&crate::vm::ArrayPropBag::Obj(bag))
                            if vm.heap.get_own_property_key(bag, k, &vm.shapes).is_some()
                    )
                })
        }
        HeapKind::Function => {
            let (props, has_proto) = match vm.heap.func(h) {
                Some(f) => (f.props(), f.prototype().is_some() || f.has_lazy_proto()),
                _ => (None, false),
            };
            let in_bag = prop_key.is_some_and(|k| {
                props.is_some_and(|p| vm.heap.get_own_property_key(p, k, &vm.shapes).is_some())
            });
            in_bag
                || match key.as_ref() {
                    "name" => !props.is_some_and(|p| {
                        vm.heap
                            .get_own_property(p, "__ecmar_del_name", &vm.shapes)
                            .is_some()
                    }),
                    "length" => !props.is_some_and(|p| {
                        vm.heap
                            .get_own_property(p, "__ecmar_del_length", &vm.shapes)
                            .is_some()
                    }),
                    "prototype" => has_proto,
                    _ => false,
                }
        }
        HeapKind::NativeFn => match vm.heap.native_fn(h) {
            Some(id) => {
                let bag = vm.native_props.get(&id.0).copied();
                let in_bag = prop_key.is_some_and(|k| {
                    bag.is_some_and(|p| vm.heap.get_own_property_key(p, k, &vm.shapes).is_some())
                });
                in_bag
                    || match key.as_ref() {
                        "name" => !bag.is_some_and(|p| {
                            vm.heap
                                .get_own_property(p, "__ecmar_del_name", &vm.shapes)
                                .is_some()
                        }),
                        "length" => !bag.is_some_and(|p| {
                            vm.heap
                                .get_own_property(p, "__ecmar_del_length", &vm.shapes)
                                .is_some()
                        }),
                        "prototype" => {
                            vm.cur_realm
                                .globals
                                .get("Proxy")
                                .copied()
                                .and_then(JsValue::as_handle)
                                != Some(h)
                                && matches!(
                                    vm.natives.get(id.0 as usize),
                                    Some(
                                        crate::vm::NativeCallable::HostCtor { .. }
                                            | crate::vm::NativeCallable::BuiltinCtor { .. }
                                    )
                                )
                        }
                        _ => false,
                    }
            }
            _ => false,
        },
        HeapKind::Promise => {
            if vm.array_props_len > 0
                && let Some(&crate::vm::ArrayPropBag::Obj(bag)) = vm.array_props.get(&h)
            {
                prop_key.is_some_and(|k| vm.heap.get_own_property_key(bag, k, &vm.shapes).is_some())
            } else {
                false
            }
        }
        HeapKind::Proxy | HeapKind::BigInt | HeapKind::Context => false,
    };
    Ok(JsValue::from_bool(has))
}

fn math_floor(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = match args.first() {
        Some(v) => vm.to_number_checked(*v)?,
        None => f64::NAN,
    };
    Ok(Vm::number_to_value(n.floor()))
}

fn math_ceil(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = match args.first() {
        Some(v) => vm.to_number_checked(*v)?,
        None => f64::NAN,
    };
    Ok(Vm::number_to_value(n.ceil()))
}

fn math_round(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = match args.first() {
        Some(v) => vm.to_number_checked(*v)?,
        None => f64::NAN,
    };
    let r = if n.is_nan() || n.is_infinite() || n == 0.0 {
        n
    } else if n > 0.0 && n < 0.5 {
        0.0
    } else if (-0.5..0.0).contains(&n) {
        -0.0
    } else {
        let c = n.floor();
        if n - c >= 0.5 { c + 1.0 } else { c }
    };
    Ok(Vm::number_to_value(r))
}

fn math_abs(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = match args.first() {
        Some(v) => vm.to_number_checked(*v)?,
        None => f64::NAN,
    };
    Ok(Vm::number_to_value(n.abs()))
}

fn math_sqrt(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = match args.first() {
        Some(v) => vm.to_number_checked(*v)?,
        None => f64::NAN,
    };
    Ok(Vm::number_to_value(n.sqrt()))
}

fn math_pow(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let a = match args.first() {
        Some(v) => vm.to_number_checked(*v)?,
        None => f64::NAN,
    };
    let b = match args.get(1) {
        Some(v) => vm.to_number_checked(*v)?,
        None => f64::NAN,
    };
    Ok(Vm::number_to_value(crate::vm::js_pow(a, b)))
}

fn math_min(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let mut best = f64::INFINITY;
    let mut has_nan = false;
    for a in args {
        let n = vm.to_number_checked(*a)?;
        if n.is_nan() {
            has_nan = true;
        } else if !has_nan && (n < best || (n == 0.0 && best == 0.0 && n.is_sign_negative())) {
            best = n;
        }
    }
    Ok(if has_nan {
        JsValue::from_f64(f64::NAN)
    } else {
        Vm::number_to_value(best)
    })
}

fn math_max(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let mut best = f64::NEG_INFINITY;
    let mut has_nan = false;
    for a in args {
        let n = vm.to_number_checked(*a)?;
        if n.is_nan() {
            has_nan = true;
        } else if !has_nan && (n > best || (n == 0.0 && best == 0.0 && best.is_sign_negative())) {
            best = n;
        }
    }
    Ok(if has_nan {
        JsValue::from_f64(f64::NAN)
    } else {
        Vm::number_to_value(best)
    })
}

fn math_trunc(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = match args.first() {
        Some(v) => vm.to_number_checked(*v)?,
        None => f64::NAN,
    };
    Ok(Vm::number_to_value(n.trunc()))
}

fn math_sign(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = match args.first() {
        Some(v) => vm.to_number_checked(*v)?,
        None => f64::NAN,
    };
    let r = if n.is_nan() || n == 0.0 {
        n
    } else if n > 0.0 {
        1.0
    } else {
        -1.0
    };
    Ok(Vm::number_to_value(r))
}

fn math_cbrt(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = match args.first() {
        Some(v) => vm.to_number_checked(*v)?,
        None => f64::NAN,
    };
    Ok(Vm::number_to_value(n.cbrt()))
}

fn math_exp(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = match args.first() {
        Some(v) => vm.to_number_checked(*v)?,
        None => f64::NAN,
    };
    Ok(Vm::number_to_value(n.exp()))
}

fn math_expm1(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = match args.first() {
        Some(v) => vm.to_number_checked(*v)?,
        None => f64::NAN,
    };
    Ok(Vm::number_to_value(n.exp_m1()))
}

fn math_log(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = match args.first() {
        Some(v) => vm.to_number_checked(*v)?,
        None => f64::NAN,
    };
    Ok(Vm::number_to_value(n.ln()))
}

fn math_log2(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = match args.first() {
        Some(v) => vm.to_number_checked(*v)?,
        None => f64::NAN,
    };
    Ok(Vm::number_to_value(n.log2()))
}

fn math_log10(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = match args.first() {
        Some(v) => vm.to_number_checked(*v)?,
        None => f64::NAN,
    };
    Ok(Vm::number_to_value(n.log10()))
}

fn math_log1p(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = match args.first() {
        Some(v) => vm.to_number_checked(*v)?,
        None => f64::NAN,
    };
    Ok(Vm::number_to_value(n.ln_1p()))
}

fn math_sin(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = match args.first() {
        Some(v) => vm.to_number_checked(*v)?,
        None => f64::NAN,
    };
    Ok(Vm::number_to_value(n.sin()))
}

fn math_cos(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = match args.first() {
        Some(v) => vm.to_number_checked(*v)?,
        None => f64::NAN,
    };
    Ok(Vm::number_to_value(n.cos()))
}

fn math_tan(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = match args.first() {
        Some(v) => vm.to_number_checked(*v)?,
        None => f64::NAN,
    };
    Ok(Vm::number_to_value(n.tan()))
}

fn math_asin(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = match args.first() {
        Some(v) => vm.to_number_checked(*v)?,
        None => f64::NAN,
    };
    Ok(Vm::number_to_value(n.asin()))
}

fn math_acos(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = match args.first() {
        Some(v) => vm.to_number_checked(*v)?,
        None => f64::NAN,
    };
    Ok(Vm::number_to_value(n.acos()))
}

fn math_atan(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = match args.first() {
        Some(v) => vm.to_number_checked(*v)?,
        None => f64::NAN,
    };
    Ok(Vm::number_to_value(n.atan()))
}

fn math_atan2(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let y = match args.first() {
        Some(v) => vm.to_number_checked(*v)?,
        None => f64::NAN,
    };
    let x = match args.get(1) {
        Some(v) => vm.to_number_checked(*v)?,
        None => f64::NAN,
    };
    Ok(Vm::number_to_value(y.atan2(x)))
}

fn math_sinh(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = match args.first() {
        Some(v) => vm.to_number_checked(*v)?,
        None => f64::NAN,
    };
    Ok(Vm::number_to_value(n.sinh()))
}

fn math_cosh(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = match args.first() {
        Some(v) => vm.to_number_checked(*v)?,
        None => f64::NAN,
    };
    Ok(Vm::number_to_value(n.cosh()))
}

fn math_tanh(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = match args.first() {
        Some(v) => vm.to_number_checked(*v)?,
        None => f64::NAN,
    };
    Ok(Vm::number_to_value(n.tanh()))
}

fn math_clz32(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = match args.first() {
        Some(v) => vm.to_number_checked(*v)?,
        None => 0.0,
    };
    let u = if !n.is_finite() || n == 0.0 {
        0u32
    } else {
        n.trunc().rem_euclid(4_294_967_296.0) as u32
    };
    Ok(JsValue::from_int(u.leading_zeros() as i32))
}

fn math_imul(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let a = match args.first() {
        Some(v) => vm.to_number_checked(*v)?,
        None => 0.0,
    };
    let b = match args.get(1) {
        Some(v) => vm.to_number_checked(*v)?,
        None => 0.0,
    };
    let ia = if !a.is_finite() || a == 0.0 {
        0i32
    } else {
        (a.trunc().rem_euclid(4_294_967_296.0) as u32) as i32
    };
    let ib = if !b.is_finite() || b == 0.0 {
        0i32
    } else {
        (b.trunc().rem_euclid(4_294_967_296.0) as u32) as i32
    };
    Ok(JsValue::from_int(ia.wrapping_mul(ib)))
}

fn math_fround(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = match args.first() {
        Some(v) => vm.to_number_checked(*v)?,
        None => f64::NAN,
    };
    Ok(Vm::number_to_value(f64::from(n as f32)))
}

fn math_f16round(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = match args.first() {
        Some(v) => vm.to_number_checked(*v)?,
        None => f64::NAN,
    };
    let bits = crate::builtins::typed_array::f64_to_f16(n);
    Ok(Vm::number_to_value(
        crate::builtins::typed_array::f16_to_f64(bits),
    ))
}

fn math_hypot(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let mut sum = 0.0f64;
    let mut has_inf = false;
    let mut has_nan = false;
    for a in args {
        let n = vm.to_number_checked(*a)?;
        if n.is_infinite() {
            has_inf = true;
        } else if n.is_nan() {
            has_nan = true;
        } else {
            sum = sum.hypot(n);
        }
    }
    if has_inf {
        Ok(JsValue::from_f64(f64::INFINITY))
    } else if has_nan {
        Ok(JsValue::from_f64(f64::NAN))
    } else {
        Ok(Vm::number_to_value(sum))
    }
}

fn math_random(_vm: &mut Vm, _this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static STATE: AtomicU64 = AtomicU64::new(0x9e37_79b9_7f4a_7c15);
    let prev = STATE.fetch_add(0x9e37_79b9_7f4a_7c15, Ordering::Relaxed);
    let mut z = prev;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z = z ^ (z >> 31);
    let frac = (z >> 11) as f64 / ((1u64 << 53) as f64);
    Ok(JsValue::from_f64(frac))
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use crate::Realm;

    #[test]
    fn object_get_own_property_names_includes_non_enumerable() {
        let mut realm = Realm::new().expect("create realm");
        let ok = realm
            .eval(
                r#"
                const o = { a: 1 };
                Object.defineProperty(o, "hidden", { value: 2, enumerable: false });
                const names = Object.getOwnPropertyNames(o);
                names.length === 2 && names.includes("a") && names.includes("hidden");
                "#,
            )
            .expect("eval");
        assert_eq!(ok.as_bool(), Some(true));
    }

    #[test]
    fn object_from_entries_and_define_properties_and_descriptors() {
        let mut realm = Realm::new().expect("create realm");
        let ok = realm
            .eval(
                r#"
                const obj = Object.fromEntries([["x", 10], ["y", 20]]);
                Object.defineProperties(obj, {
                    z: { value: 30, writable: false, enumerable: false, configurable: true }
                });
                const descs = Object.getOwnPropertyDescriptors(obj);
                obj.x === 10
                    && obj.y === 20
                    && obj.z === 30
                    && descs.x.value === 10
                    && descs.z.writable === false
                    && descs.z.enumerable === false
                    && descs.z.configurable === true;
                "#,
            )
            .expect("eval");
        assert_eq!(ok.as_bool(), Some(true));
    }

    #[test]
    fn object_prototype_methods_and_constructor_prototypes() {
        let mut realm = Realm::new().expect("create realm");
        let ok = realm
            .eval(
                r#"
                Object.prototype.hasOwnProperty.call({ a: 1 }, "a") === true
                    && Object.prototype.toString.call([]) === "[object Array]"
                    && Object.prototype.toString.call(null) === "[object Null]"
                    && typeof Function.prototype.call === "function"
                    && typeof Promise.prototype.then === "function"
                    && typeof RegExp.prototype.test === "function";
                "#,
            )
            .expect("eval");
        assert_eq!(ok.as_bool(), Some(true));
    }

    #[test]
    fn is_extensible_and_prevent_extensions_all_object_kinds() {
        let mut realm = Realm::new().expect("create realm");
        let ok = realm
            .eval(
                r#"
                const a = [];
                const fnVal = () => {};
                const pArr = new Proxy([], {});
                const before =
                    Object.isExtensible({}) === true
                    && Object.isExtensible(a) === true
                    && Object.isExtensible(new Map()) === true
                    && Object.isExtensible(new Set()) === true
                    && Object.isExtensible(fnVal) === true
                    && Object.isExtensible(pArr) === true
                    && Reflect.isExtensible(a) === true
                    && Reflect.isExtensible(pArr) === true
                    && Object.isExtensible(42) === false
                    && Object.isExtensible("abc") === false
                    && Object.isExtensible(null) === false
                    && Object.isExtensible(undefined) === false;
                Object.preventExtensions(a);
                Object.preventExtensions(fnVal);
                const after =
                    Object.isExtensible(a) === false
                    && Reflect.isExtensible(a) === false
                    && Object.isExtensible(fnVal) === false
                    && Object.isExtensible(new Proxy(a, {})) === false;
                const f = [];
                Object.freeze(f);
                const frozenOk =
                    Object.isExtensible(f) === false
                    && Object.isFrozen(f) === true
                    && Object.isSealed(f) === true;
                before && after && frozenOk;
                "#,
            )
            .expect("eval");
        assert_eq!(ok.as_bool(), Some(true));
    }

    #[test]
    fn dict_mode_handles_many_dynamic_objects_and_descriptors() {
        let mut realm = crate::Realm::new().expect("realm");
        let ok = realm
            .eval(
                r#"
                const objs = [];
                for (let i = 0; i < 200; i++) {
                    const o = {};
                    for (let j = 0; j < 200; j++) {
                        o["k_" + i + "_" + j] = { v: i * 1000 + j };
                    }
                    objs.push(o);
                }
                const sample = objs[42];
                const keys = Object.keys(sample);
                const orderOk =
                    keys.length === 200
                    && keys[0] === "k_42_0"
                    && keys[199] === "k_42_199"
                    && sample.k_42_150.v === 42150;

                const deleted = delete sample.k_42_10;
                const deleteOk =
                    deleted === true
                    && !("k_42_10" in sample)
                    && Object.keys(sample).length === 199
                    && Object.keys(sample)[9] === "k_42_9"
                    && Object.keys(sample)[10] === "k_42_11";

                const d0 = Object.getOwnPropertyDescriptor(sample, "k_42_0");
                const descOk =
                    d0.value.v === 42000
                    && d0.writable === true
                    && d0.enumerable === true
                    && d0.configurable === true;

                let backing = 7;
                Object.defineProperty(sample, "dyn", {
                    get() { return backing * 2; },
                    set(v) { backing = v; },
                    enumerable: true,
                    configurable: true,
                });
                sample.dyn = 21;
                const accOk = sample.dyn === 42;

                Object.freeze(sample);
                sample.k_42_0 = 999;
                sample.extra = 1;
                const freezeOk =
                    Object.isFrozen(sample) === true
                    && Object.isSealed(sample) === true
                    && sample.k_42_0.v === 42000
                    && !("extra" in sample);

                orderOk && deleteOk && descOk && accOk && freezeOk;
                "#,
            )
            .expect("eval");
        assert_eq!(ok.as_bool(), Some(true));
        let _ = realm.collect_garbage();
        let after_gc = realm
            .eval("objs[42].k_42_150.v === 42150 && objs[199].k_199_199.v === 199199")
            .expect("eval after gc");
        assert_eq!(after_gc.as_bool(), Some(true));
    }

    #[test]
    fn proxy_enumerable_own_properties_uses_get_own_property_descriptor_trap() {
        let mut realm = crate::Realm::new().expect("realm");
        let ok = realm
            .eval(
                r#"
                const target = { a: 1, b: 2, c: 3 };
                const p = new Proxy(target, {
                    ownKeys() {
                        return ["a", "b", "c"];
                    },
                    getOwnPropertyDescriptor(_, k) {
                        if (k === "b") {
                            return { enumerable: false, configurable: true, value: 2 };
                        }
                        return { enumerable: true, configurable: true, value: target[k] };
                    },
                });
                const keys = Object.keys(p);
                const entries = Object.entries(p);
                const assigned = Object.assign({}, p);
                const descB = Object.getOwnPropertyDescriptor(p, "b");
                const forInKeys = [];
                for (const k in p) forInKeys.push(k);
                const spread = { ...p };

                keys.length === 2
                    && keys[0] === "a"
                    && keys[1] === "c"
                    && entries.length === 2
                    && entries[0][0] === "a" && entries[0][1] === 1
                    && entries[1][0] === "c" && entries[1][1] === 3
                    && assigned.a === 1 && !("b" in assigned) && assigned.c === 3
                    && descB.enumerable === false
                    && forInKeys.length === 2 && forInKeys[0] === "a" && forInKeys[1] === "c"
                    && spread.a === 1 && !("b" in spread) && spread.c === 3;
                "#,
            )
            .expect("eval");
        assert_eq!(ok.as_bool(), Some(true));
    }

    #[test]
    fn object_assign_guards_setters_and_non_extensible() {
        let mut realm = Realm::new().expect("realm");
        let ok = realm
            .eval(
                r#"
                // Fast-path clone: Object.assign({}, src)
                const src = { a: 1, b: 2, c: 3 };
                const cloned = Object.assign({}, src);
                const cloneOk = cloned.a === 1 && cloned.b === 2 && cloned.c === 3 && cloned !== src;

                // Non-empty plain target fast path
                const dest = { x: 10, b: 99 };
                Object.assign(dest, src);
                const mergeOk = dest.x === 10 && dest.a === 1 && dest.b === 2 && dest.c === 3;

                // Setter on target must fire (not be bypassed)
                let setterVal = null;
                const withSetter = {
                    set a(v) { setterVal = v; }
                };
                Object.assign(withSetter, { a: 42 });
                const setterOk = setterVal === 42;

                // Setter on target prototype must fire
                let protoSetterVal = null;
                const proto = { set a(v) { protoSetterVal = v; } };
                const child = Object.create(proto);
                Object.assign(child, { a: 77 });
                const protoSetterOk = protoSetterVal === 77;

                // Non-extensible target must throw TypeError on new key
                const sealed = Object.preventExtensions({ existing: 1 });
                let threw = false;
                try {
                    Object.assign(sealed, { added: 2 });
                } catch (e) {
                    threw = e instanceof TypeError;
                }

                cloneOk && mergeOk && setterOk && protoSetterOk && threw;
                "#,
            )
            .expect("eval");
        assert_eq!(ok.as_bool(), Some(true));
    }

    #[test]
    fn define_properties_on_builtin_collections_and_intern_map() {
        let mut realm = Realm::new().expect("realm");
        let ok = realm
            .eval(
                r#"
                const targets = [
                    new Map(),
                    new Set(),
                    new WeakMap(),
                    new WeakSet(),
                    new Date(0),
                    new ArrayBuffer(8),
                    new DataView(new ArrayBuffer(8)),
                ];
                const allOk = targets.every((t) => {
                    Object.defineProperties(t, {
                        _key: { value: () => 42, enumerable: true, configurable: true },
                    });
                    t.extra = 7;
                    const desc = Object.getOwnPropertyDescriptor(t, "_key");
                    return typeof t._key === "function"
                        && t._key() === 42
                        && t.extra === 7
                        && desc !== undefined
                        && desc.enumerable === true
                        && desc.writable === false
                        && desc.configurable === true
                        && Object.keys(t).includes("_key")
                        && Object.keys(t).includes("extra")
                        && Object.getOwnPropertyNames(t).includes("_key")
                        && delete t._key
                        && t._key === undefined;
                });

                class InternMap extends Map {
                    constructor(entries, key = (x) => x) {
                        super();
                        Object.defineProperties(this, {
                            _intern: { value: new Map() },
                            _key: { value: key },
                        });
                        if (entries != null) {
                            for (const [k, v] of entries) this.set(k, v);
                        }
                    }
                    get(k) {
                        return super.get(this._key(k));
                    }
                    set(k, v) {
                        const ik = this._key(k);
                        if (!this._intern.has(ik)) {
                            this._intern.set(ik, k);
                        }
                        return super.set(ik, v);
                    }
                }
                const im = new InternMap([[{ id: 1 }, "one"]], (o) => o.id);
                const internOk = typeof im._key === "function"
                    && im.get({ id: 1 }) === "one"
                    && im._intern.size === 1
                    && im.size === 1;

                allOk && internOk;
                "#,
            )
            .expect("eval");
        assert_eq!(ok.as_bool(), Some(true));
    }

    #[test]
    fn intern_map_array_props_survive_minor_and_major_gc() {
        let mut realm = Realm::new().expect("realm");
        let ok = realm
            .eval(
                r#"
                class InternMap extends Map {
                    constructor(entries, key = (x) => x) {
                        super();
                        Object.defineProperties(this, {
                            _intern: { value: new Map() },
                            _key: { value: key },
                        });
                        if (entries != null) {
                            for (const [k, v] of entries) this.set(k, v);
                        }
                    }
                    get(k) {
                        return super.get(this._key(k));
                    }
                    set(k, v) {
                        const ik = this._key(k);
                        if (!this._intern.has(ik)) {
                            this._intern.set(ik, k);
                        }
                        return super.set(ik, v);
                    }
                }
                const im = new InternMap([[{ id: 1 }, "one"]], (o) => o.id);
                const oldMap = new Map();
                // Churn young allocations to trigger multiple Minor GCs (promoting im and oldMap).
                for (let i = 0; i < 6000; i++) {
                    const tmp = { a: i, b: "churn-" + i };
                    if (tmp.a < 0) break;
                }
                // Attach a fresh young array_props bag onto now-old oldMap (tests write barrier).
                Object.defineProperties(oldMap, { _tag: { value: () => "alive" } });
                for (let i = 0; i < 6000; i++) {
                    const tmp = { a: i, b: "churn2-" + i };
                    if (tmp.a < 0) break;
                }
                typeof im._key === "function"
                    && im.get({ id: 1 }) === "one"
                    && im._intern.size === 1
                    && typeof oldMap._tag === "function"
                    && oldMap._tag() === "alive";
                "#,
            )
            .expect("eval");
        assert_eq!(ok.as_bool(), Some(true));
        realm.vm_mut().collect_garbage();
        let after_major = realm
            .eval(
                r#"
                typeof im._key === "function"
                    && im.get({ id: 1 }) === "one"
                    && typeof oldMap._tag === "function"
                    && oldMap._tag() === "alive";
                "#,
            )
            .expect("eval after major gc");
        assert_eq!(after_major.as_bool(), Some(true));
    }
}
