//! Real ECMAScript `Error` constructors, `.stack`, `.cause`, and `Error.isError`.

use crate::error::{EcmaError, EcmaResult};
use crate::property::{HostData, PropertyAttributes, PropertyDescriptor, PropertyKind};
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::Vm;

/// Unforgeable internal brand marking real ECMAScript `Error` objects.
struct ErrorBrand {
    stack: String,
}

impl HostData for ErrorBrand {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

/// Returns `true` if `val` is a branded ECMAScript `Error` object.
pub(crate) fn is_error_object(vm: &Vm, val: JsValue) -> bool {
    let Some(h) = val.as_handle() else {
        return false;
    };
    vm.heap.host_data::<ErrorBrand>(h).is_some()
}

fn get_prop_proto_chain(vm: &Vm, start: Handle, key: &str) -> Option<JsValue> {
    let mut cur = start;
    for _ in 0..32 {
        if let Some(v) = vm.heap.get_own_property(cur, key, &vm.shapes) {
            return Some(v);
        }
        let o = vm.heap.obj(cur)?;
        cur = o.proto()?;
    }
    None
}

/// Formats an `Error` object (or ordinary object with `name`/`message` on its prototype chain)
/// as `"Name: message"` (or `name` / `message` if one is empty).
pub(crate) fn format_error_object(vm: &Vm, val: JsValue) -> Option<String> {
    let h = val.as_handle()?;
    let is_branded = vm.heap.host_data::<ErrorBrand>(h).is_some();
    let name_val = get_prop_proto_chain(vm, h, "name");
    let msg_val = get_prop_proto_chain(vm, h, "message");
    if !is_branded && name_val.is_none() && msg_val.is_none() {
        return None;
    }
    let name = name_val.map(|v| vm.format_value(v)).unwrap_or_else(|| {
        if is_branded {
            "Error".into()
        } else {
            String::new()
        }
    });
    let msg = msg_val.map(|v| vm.format_value(v)).unwrap_or_default();
    if name.is_empty() {
        Some(msg)
    } else if msg.is_empty() {
        Some(name)
    } else {
        Some(format!("{name}: {msg}"))
    }
}

/// Builds a stack trace string from the active VM call frames.
pub(crate) fn format_stack(vm: &Vm, name: &str, message: &str) -> String {
    let mut out = if message.is_empty() {
        name.to_owned()
    } else {
        format!("{name}: {message}")
    };
    for frame in vm.frames.iter().rev() {
        let fn_name = vm
            .protos
            .get(frame.proto_id as usize)
            .and_then(|p| p.name.as_deref())
            .unwrap_or("<anonymous>");
        out.push_str("\n    at ");
        out.push_str(fn_name);
    }
    out
}

fn is_object_value(val: JsValue) -> Option<Handle> {
    val.as_handle().filter(|h| {
        !matches!(
            h.kind(),
            HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
        )
    })
}

/// Allocates a real branded `Error` (or subclass) object with `.name`, `.message`, `.stack`,
/// and optional `.cause`.
pub(crate) fn alloc_error_object(
    vm: &mut Vm,
    name: &str,
    message: &str,
    cause: Option<JsValue>,
) -> EcmaResult<JsValue> {
    alloc_error_object_opt_msg(vm, name, Some(message), cause)
}

fn alloc_error_object_opt_msg(
    vm: &mut Vm,
    name: &str,
    message: Option<&str>,
    cause: Option<JsValue>,
) -> EcmaResult<JsValue> {
    let msg_val = match message {
        Some(msg) => Some(vm.heap.alloc_string(msg)?),
        None => None,
    };
    alloc_error_object_opt_msg_val(vm, name, msg_val, cause)
}

fn alloc_error_object_opt_msg_val(
    vm: &mut Vm,
    name: &str,
    message_val: Option<JsValue>,
    cause: Option<JsValue>,
) -> EcmaResult<JsValue> {
    let proto = vm
        .cur_realm
        .error_protos
        .get(name)
        .copied()
        .or(vm.cur_realm.error_proto)
        .or(vm.cur_realm.object_proto);
    let root_mark = vm.save_roots();
    if let Some(m) = message_val {
        vm.push_root(m);
    }
    if let Some(c) = cause {
        vm.push_root(c);
    }
    let res = (|| -> EcmaResult<JsValue> {
        let obj = vm.heap.alloc_object(proto)?;
        vm.push_root(JsValue::from_handle(obj));
        let stack_msg = message_val.map(|v| vm.format_value(v)).unwrap_or_default();
        let stack_str = format_stack(vm, name, &stack_msg);
        let _ = vm
            .heap
            .set_host_data(obj, Box::new(ErrorBrand { stack: stack_str }));

        let has_proto_name = proto
            .and_then(|p| vm.heap.get_own_property(p, "name", &vm.shapes))
            .and_then(|v| vm.heap.as_str(v))
            .is_some_and(|s| s == name);
        let non_enum = PropertyDescriptor::data(PropertyAttributes::new(true, false, true));
        if !has_proto_name {
            let name_val = vm.heap.alloc_string(name)?;
            let _ = vm
                .heap
                .define_property(obj, "name", name_val, non_enum, &mut vm.shapes)?;
        }
        if let Some(msg_val) = message_val {
            let _ = vm
                .heap
                .define_property(obj, "message", msg_val, non_enum, &mut vm.shapes)?;
        }

        if let Some(c) = cause {
            let _ = vm
                .heap
                .define_property(obj, "cause", c, non_enum, &mut vm.shapes)?;
        }

        Ok(JsValue::from_handle(obj))
    })();
    vm.restore_roots(root_mark);
    res
}

fn extract_cause(vm: &mut Vm, options: Option<&JsValue>) -> EcmaResult<Option<JsValue>> {
    let Some(opt) = options.copied() else {
        return Ok(None);
    };
    let Some(h) = is_object_value(opt) else {
        return Ok(None);
    };
    let has_cause = if h.kind() == HeapKind::Proxy {
        let key = vm.heap.alloc_string("cause")?;
        vm.push_root(key);
        crate::builtins::proxy_has(vm, h, key)?
    } else {
        vm.has_property_str(opt, "cause")
    };
    if !has_cause {
        return Ok(None);
    }
    Ok(Some(vm.get_property(opt, "cause")?))
}

fn error_to_string(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    if is_object_value(this).is_none() {
        return Err(EcmaError::TypeError(
            "Error.prototype.toString called on non-object".into(),
        ));
    }
    let root_mark = vm.save_roots();
    let name_val = vm.get_property(this, "name")?;
    let name_js = if name_val.is_undefined() {
        vm.heap.alloc_string("Error")?
    } else {
        vm.to_js_string_value(name_val)?
    };
    vm.push_root(name_js);
    let msg_res = (|| -> EcmaResult<JsValue> {
        let msg_val = vm.get_property(this, "message")?;
        if msg_val.is_undefined() {
            vm.heap.alloc_string(String::new())
        } else {
            vm.to_js_string_value(msg_val)
        }
    })();
    vm.restore_roots(root_mark);
    let msg_js = msg_res?;
    let name_h = name_js.as_handle();
    let msg_h = msg_js.as_handle();
    let name_empty = name_h.is_none_or(|h| vm.heap.string_utf16_len(h) == Some(0));
    let msg_empty = msg_h.is_none_or(|h| vm.heap.string_utf16_len(h) == Some(0));
    if name_empty {
        return Ok(msg_js);
    }
    if msg_empty {
        return Ok(name_js);
    }
    let has_lone = name_h.is_some_and(|h| vm.heap.string_has_lone_surrogate(h))
        || msg_h.is_some_and(|h| vm.heap.string_has_lone_surrogate(h));
    if has_lone {
        let mut out = Vec::new();
        if let Some(h) = name_h {
            vm.heap.append_utf16_to(h, &mut out);
        }
        out.extend_from_slice(&[b':' as u16, b' ' as u16]);
        if let Some(h) = msg_h {
            vm.heap.append_utf16_to(h, &mut out);
        }
        return vm
            .heap
            .alloc_utf16_string_vec(out)
            .map(JsValue::from_handle);
    }
    let name = vm.format_value(name_js);
    let msg = vm.format_value(msg_js);
    vm.heap.alloc_string(format!("{name}: {msg}"))
}

fn error_is_error(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    Ok(JsValue::from_bool(is_error_object(vm, val)))
}

fn error_stack_get(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = is_object_value(this) else {
        return Err(EcmaError::TypeError(
            "Error.prototype.stack getter called on non-object".into(),
        ));
    };
    let Some(brand) = vm.heap.host_data::<ErrorBrand>(h) else {
        return Ok(JsValue::undefined());
    };
    let stack = brand.stack.clone();
    vm.heap.alloc_string(stack)
}

fn error_stack_set(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = is_object_value(this) else {
        return Err(EcmaError::TypeError(
            "Error.prototype.stack setter called on non-object".into(),
        ));
    };
    let v = args.first().copied().unwrap_or_else(JsValue::undefined);
    if !v.is_string() {
        return Err(EcmaError::TypeError(
            "Error.prototype.stack setter value must be a string".into(),
        ));
    }
    if vm.cur_realm.error_proto == Some(h) {
        return Err(EcmaError::TypeError(
            "Cannot assign to read only property 'stack' of Error.prototype".into(),
        ));
    }
    if h.kind() == HeapKind::Proxy {
        let key_val = vm.heap.alloc_string("stack")?;
        vm.push_root(key_val);
        let existing = crate::builtins::proxy_get_own_descriptor(vm, h, key_val)?;
        if existing.is_undefined() {
            let desc_obj = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
            vm.push_root(JsValue::from_handle(desc_obj));
            let def = PropertyDescriptor::data_default();
            let _ = vm
                .heap
                .define_property(desc_obj, "value", v, def, &mut vm.shapes)?;
            let _ = vm.heap.define_property(
                desc_obj,
                "writable",
                JsValue::from_bool(true),
                def,
                &mut vm.shapes,
            )?;
            let _ = vm.heap.define_property(
                desc_obj,
                "enumerable",
                JsValue::from_bool(true),
                def,
                &mut vm.shapes,
            )?;
            let _ = vm.heap.define_property(
                desc_obj,
                "configurable",
                JsValue::from_bool(true),
                def,
                &mut vm.shapes,
            )?;
            let ok = crate::builtins::proxy_define_property(
                vm,
                h,
                key_val,
                JsValue::from_handle(desc_obj),
            )?;
            if !ok {
                return Err(EcmaError::TypeError(
                    "Cannot define property 'stack' on object".into(),
                ));
            }
        } else {
            let ok = crate::builtins::proxy_set(vm, h, key_val, v, this)?;
            if !ok {
                return Err(EcmaError::TypeError(
                    "Cannot set property 'stack' on object".into(),
                ));
            }
        }
        return Ok(JsValue::undefined());
    }
    let bag = vm.resolve_prop_target(h)?;
    match vm.heap.get_property_descriptor(bag, "stack", &vm.shapes) {
        None => {
            if !vm.heap.is_extensible(bag) {
                return Err(EcmaError::TypeError(
                    "Cannot add property stack, object is not extensible".into(),
                ));
            }
            let _ = vm.heap.define_property(
                bag,
                "stack",
                v,
                PropertyDescriptor::data_default(),
                &mut vm.shapes,
            )?;
        }
        Some((_, desc)) => match desc.kind {
            PropertyKind::Accessor { setter, .. } => {
                if let Some(setter_fn) = setter {
                    let _ = vm.call_value(setter_fn, this, &[v])?;
                } else {
                    return Err(EcmaError::TypeError(
                        "Cannot set property stack which has only a getter".into(),
                    ));
                }
            }
            PropertyKind::Data => {
                if !desc.attrs.writable {
                    return Err(EcmaError::TypeError(
                        "Cannot assign to read only property 'stack'".into(),
                    ));
                }
                let _ = vm.heap.set_property(bag, "stack", v, &mut vm.shapes)?;
            }
        },
    }
    Ok(JsValue::undefined())
}

fn make_standard_error(vm: &mut Vm, error_name: &str, args: &[JsValue]) -> EcmaResult<JsValue> {
    let message_val = match args.first().copied() {
        Some(v) if !v.is_undefined() => {
            let s = vm.to_js_string_value(v)?;
            vm.push_root(s);
            Some(s)
        }
        _ => None,
    };
    let cause = extract_cause(vm, args.get(1))?;
    alloc_error_object_opt_msg_val(vm, error_name, message_val, cause)
}

fn iterable_to_list(vm: &mut Vm, val: JsValue) -> EcmaResult<Vec<JsValue>> {
    if val
        .as_handle()
        .is_some_and(|h| matches!(h.kind(), HeapKind::Object | HeapKind::Proxy))
        && let Some(iter) = vm.lookup_symbol_iterator(val, false)?
    {
        if is_object_value(iter).is_none() {
            return Err(EcmaError::TypeError(
                "Iterator result is not an object".into(),
            ));
        }
        if iter
            .as_handle()
            .is_some_and(|h| matches!(h.kind(), HeapKind::Iterator | HeapKind::Generator))
        {
            return crate::builtins::iterator::collect_iterable(vm, iter);
        }
        let root_mark = vm.save_roots();
        vm.push_root(iter);
        let mut out = Vec::new();
        let res = (|| -> EcmaResult<()> {
            let next_method = vm.get_prop_ic(iter, "next", u32::MAX, 0)?;
            vm.push_root(next_method);
            loop {
                let step = vm.call_value(next_method, iter, &[])?;
                if is_object_value(step).is_none() {
                    return Err(EcmaError::TypeError(
                        "Iterator result is not an object".into(),
                    ));
                }
                let iter_mark = vm.save_roots();
                vm.push_root(step);
                let done_val = vm.get_prop_ic(step, "done", u32::MAX, 0)?;
                if vm.is_truthy(done_val) {
                    vm.restore_roots(iter_mark);
                    break;
                }
                let item = vm.get_prop_ic(step, "value", u32::MAX, 0)?;
                vm.restore_roots(iter_mark);
                vm.push_root(item);
                out.push(item);
            }
            Ok(())
        })();
        vm.restore_roots(root_mark);
        res?;
        return Ok(out);
    }
    crate::builtins::iterator::collect_iterable(vm, val)
}

fn make_aggregate_error(vm: &mut Vm, args: &[JsValue]) -> EcmaResult<JsValue> {
    let message_val = match args.get(1).copied() {
        Some(v) if !v.is_undefined() => {
            let s = vm.to_js_string_value(v)?;
            vm.push_root(s);
            Some(s)
        }
        _ => None,
    };
    let cause = extract_cause(vm, args.get(2))?;
    if let Some(c) = cause {
        vm.push_root(c);
    }
    let errors_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let root_mark = vm.save_roots();
    let items = iterable_to_list(vm, errors_arg)?;
    for &item in &items {
        vm.push_root(item);
    }
    let errors_val = JsValue::from_handle(vm.heap.alloc_array(items)?);
    vm.restore_roots(root_mark);
    vm.push_root(errors_val);
    let err_val = alloc_error_object_opt_msg_val(vm, "AggregateError", message_val, cause)?;
    if let Some(h) = err_val.as_handle() {
        let non_enum = PropertyDescriptor::data(PropertyAttributes::new(true, false, true));
        let _ = vm
            .heap
            .define_property(h, "errors", errors_val, non_enum, &mut vm.shapes)?;
    }
    Ok(err_val)
}

fn make_suppressed_error(vm: &mut Vm, args: &[JsValue]) -> EcmaResult<JsValue> {
    let error_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let suppressed_arg = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let message_val = match args.get(2).copied() {
        Some(v) if !v.is_undefined() => {
            let s = vm.to_js_string_value(v)?;
            vm.push_root(s);
            Some(s)
        }
        _ => None,
    };
    let cause = extract_cause(vm, args.get(3))?;
    alloc_error_object_opt_msg_val(vm, "SuppressedError", message_val, cause).and_then(|err_val| {
        if let Some(h) = err_val.as_handle() {
            let non_enum = PropertyDescriptor::data(PropertyAttributes::new(true, false, true));
            let _ = vm
                .heap
                .define_property(h, "error", error_arg, non_enum, &mut vm.shapes)?;
            let _ = vm.heap.define_property(
                h,
                "suppressed",
                suppressed_arg,
                non_enum,
                &mut vm.shapes,
            )?;
        }
        Ok(err_val)
    })
}

/// Installs `Error`, `EvalError`, `TypeError`, `RangeError`, `SyntaxError`, `ReferenceError`,
/// `URIError`, `AggregateError`, `SuppressedError`, and `Error.isError`.
pub(crate) fn install_errors(vm: &mut Vm, object_proto: Handle) -> EcmaResult<()> {
    let (err_ctor, error_proto) = vm.create_constructor(Box::new(|vm, _this, args| {
        make_standard_error(vm, "Error", args)
    }))?;
    if let Some(mut o) = vm.heap.obj_mut(error_proto) {
        o.set_proto(Some(object_proto));
    }
    vm.cur_realm.error_proto = Some(error_proto);
    vm.cur_realm
        .error_protos
        .insert("Error".into(), error_proto);

    let non_enum = PropertyDescriptor::data(PropertyAttributes::new(true, false, true));
    let non_all = PropertyDescriptor::data(PropertyAttributes::new(false, false, false));
    let fn_meta_desc = PropertyDescriptor::data(PropertyAttributes::new(false, false, true));
    let set_ctor_meta = |vm: &mut Vm, nid: u32, name: &str, length: i32| -> EcmaResult<()> {
        let bag = match vm.native_props.get(&nid).copied() {
            Some(h) => h,
            None => {
                let h = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
                vm.native_props.insert(nid, h);
                vm.mark_native_prop_dirty(nid);
                h
            }
        };
        let n = vm.heap.alloc_string(name)?;
        let _ = vm
            .heap
            .define_property(bag, "name", n, fn_meta_desc, &mut vm.shapes)?;
        let _ = vm.heap.define_property(
            bag,
            "length",
            JsValue::from_int(length),
            fn_meta_desc,
            &mut vm.shapes,
        )?;
        Ok(())
    };
    let set_ctor_proto = |vm: &mut Vm, nid: u32, proto: Handle| -> EcmaResult<()> {
        let bag = match vm.native_props.get(&nid).copied() {
            Some(h) => h,
            None => {
                let h = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
                vm.native_props.insert(nid, h);
                vm.mark_native_prop_dirty(nid);
                h
            }
        };
        let _ = vm.heap.define_property(
            bag,
            "prototype",
            JsValue::from_handle(proto),
            non_all,
            &mut vm.shapes,
        )?;
        Ok(())
    };

    let err_name = vm.heap.alloc_string("Error")?;
    let err_msg = vm.heap.alloc_string("")?;
    let to_str = vm.alloc_builtin(error_to_string)?;
    if let Some(to_str_nid) = to_str
        .as_handle()
        .and_then(|h| vm.heap.native_fn(h).map(|id| id.0))
    {
        set_ctor_meta(vm, to_str_nid, "toString", 0)?;
    }
    let _ = vm
        .heap
        .define_property(error_proto, "name", err_name, non_enum, &mut vm.shapes)?;
    let _ = vm
        .heap
        .define_property(error_proto, "message", err_msg, non_enum, &mut vm.shapes)?;
    let _ = vm
        .heap
        .define_property(error_proto, "toString", to_str, non_enum, &mut vm.shapes)?;
    let stack_get = vm.alloc_builtin(error_stack_get)?;
    if let Some(nid) = stack_get
        .as_handle()
        .and_then(|h| vm.heap.native_fn(h).map(|id| id.0))
    {
        set_ctor_meta(vm, nid, "get stack", 0)?;
    }
    let stack_set = vm.alloc_builtin(error_stack_set)?;
    if let Some(nid) = stack_set
        .as_handle()
        .and_then(|h| vm.heap.native_fn(h).map(|id| id.0))
    {
        set_ctor_meta(vm, nid, "set stack", 1)?;
    }
    vm.define_accessor(
        error_proto,
        "stack",
        Some(stack_get),
        Some(stack_set),
        PropertyAttributes::new(false, false, true),
    )?;

    let err_nid = vm.heap.native_fn(err_ctor).map(|id| id.0);
    if let Some(nid) = err_nid {
        let is_err_fn = vm.alloc_builtin(error_is_error)?;
        let is_err_nid = is_err_fn
            .as_handle()
            .and_then(|h| vm.heap.native_fn(h))
            .map(|id| id.0);
        if let Some(is_err_nid) = is_err_nid {
            set_ctor_meta(vm, is_err_nid, "isError", 1)?;
        }
        vm.set_native_prop(nid, "isError", is_err_fn)?;
        set_ctor_proto(vm, nid, error_proto)?;
        set_ctor_meta(vm, nid, "Error", 1)?;
    }
    let _ = vm.heap.define_property(
        error_proto,
        "constructor",
        JsValue::from_handle(err_ctor),
        non_enum,
        &mut vm.shapes,
    )?;
    vm.cur_realm
        .globals
        .insert("Error".into(), JsValue::from_handle(err_ctor));

    let subclasses: [&'static str; 6] = [
        "EvalError",
        "TypeError",
        "RangeError",
        "SyntaxError",
        "ReferenceError",
        "URIError",
    ];
    for name in subclasses {
        let (sub_ctor, sub_proto) = vm.create_constructor(Box::new(move |vm, _this, args| {
            make_standard_error(vm, name, args)
        }))?;
        if let Some(mut o) = vm.heap.obj_mut(sub_proto) {
            o.set_proto(Some(error_proto));
        }
        vm.cur_realm.error_protos.insert(name.into(), sub_proto);
        let n_val = vm.heap.alloc_string(name)?;
        let m_val = vm.heap.alloc_string("")?;
        let _ = vm
            .heap
            .define_property(sub_proto, "name", n_val, non_enum, &mut vm.shapes)?;
        let _ = vm
            .heap
            .define_property(sub_proto, "message", m_val, non_enum, &mut vm.shapes)?;
        let sub_nid = vm.heap.native_fn(sub_ctor).map(|id| id.0);
        if let Some(nid) = sub_nid {
            vm.native_protos.insert(nid, err_ctor);
            vm.mark_native_proto_dirty(nid);
            set_ctor_proto(vm, nid, sub_proto)?;
            set_ctor_meta(vm, nid, name, 1)?;
        }
        let _ = vm.heap.define_property(
            sub_proto,
            "constructor",
            JsValue::from_handle(sub_ctor),
            non_enum,
            &mut vm.shapes,
        )?;
        vm.cur_realm
            .globals
            .insert(name.into(), JsValue::from_handle(sub_ctor));
    }

    for (name, is_aggregate, len) in [("AggregateError", true, 2), ("SuppressedError", false, 3)] {
        let (sub_ctor, sub_proto) = vm.create_constructor(Box::new(move |vm, _this, args| {
            if is_aggregate {
                make_aggregate_error(vm, args)
            } else {
                make_suppressed_error(vm, args)
            }
        }))?;
        if let Some(mut o) = vm.heap.obj_mut(sub_proto) {
            o.set_proto(Some(error_proto));
        }
        vm.cur_realm.error_protos.insert(name.into(), sub_proto);
        let n_val = vm.heap.alloc_string(name)?;
        let m_val = vm.heap.alloc_string("")?;
        let _ = vm
            .heap
            .define_property(sub_proto, "name", n_val, non_enum, &mut vm.shapes)?;
        let _ = vm
            .heap
            .define_property(sub_proto, "message", m_val, non_enum, &mut vm.shapes)?;
        let sub_nid = vm.heap.native_fn(sub_ctor).map(|id| id.0);
        if let Some(nid) = sub_nid {
            vm.native_protos.insert(nid, err_ctor);
            vm.mark_native_proto_dirty(nid);
            set_ctor_proto(vm, nid, sub_proto)?;
            set_ctor_meta(vm, nid, name, len)?;
        }
        let _ = vm.heap.define_property(
            sub_proto,
            "constructor",
            JsValue::from_handle(sub_ctor),
            non_enum,
            &mut vm.shapes,
        )?;
        vm.cur_realm
            .globals
            .insert(name.into(), JsValue::from_handle(sub_ctor));
    }

    Ok(())
}
