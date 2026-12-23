//! Global `eval` and `Function` dynamic compilation builtins.

use crate::error::{EcmaError, EcmaResult};
use crate::heap::HeapObject;
use crate::property::{PropertyAttributes, PropertyDescriptor, PropertyKind};
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::{NativeCallable, Vm};

/// Installs global `eval` and `Function` onto `vm`.
pub(crate) fn install(vm: &mut Vm) -> EcmaResult<()> {
    let eval_fn = vm.alloc_builtin(global_eval)?;
    vm.globals.insert("eval".into(), eval_fn);

    let func_ctor = if let Some(fn_proto) = vm.function_proto {
        let id = crate::heap::NativeFnId(vm.natives.len() as u32);
        vm.natives.push(NativeCallable::BuiltinCtor {
            ctor: function_ctor,
            prototype: fn_proto,
        });
        JsValue::from_handle(vm.heap.alloc(HeapObject::NativeFn(id))?)
    } else {
        vm.alloc_builtin(function_ctor)?
    };
    if let Some(fn_proto) = vm.function_proto {
        if let Some(fh) = func_ctor.as_handle() {
            let bag = vm.resolve_prop_target(fh)?;
            let proto_desc = PropertyDescriptor::data(PropertyAttributes::new(false, false, false));
            let _ = vm.heap.define_property(
                bag,
                "prototype",
                JsValue::from_handle(fn_proto),
                proto_desc,
                &mut vm.shapes,
            )?;
        }
        let fn_proto_bag = vm.resolve_prop_target(fn_proto)?;
        let non_enum = PropertyDescriptor::data(PropertyAttributes::new(true, false, true));
        let _ = vm.heap.define_property(
            fn_proto_bag,
            "constructor",
            func_ctor,
            non_enum,
            &mut vm.shapes,
        )?;
        if let Some(sym_ctor) = vm.globals.get("Symbol").copied()
            && let Ok(has_inst_sym) = vm.get_property(sym_ctor, "hasInstance")
        {
            let has_inst_key = vm.to_property_key(has_inst_sym).into_owned();
            let has_inst_fn = vm.alloc_builtin(function_has_instance)?;
            if let Some(fh) = has_inst_fn.as_handle() {
                let bag = vm.resolve_prop_target(fh)?;
                let meta_desc =
                    PropertyDescriptor::data(PropertyAttributes::new(false, false, true));
                let name_val = vm.heap.alloc_string("[Symbol.hasInstance]")?;
                let _ =
                    vm.heap
                        .define_property(bag, "name", name_val, meta_desc, &mut vm.shapes)?;
                let _ = vm.heap.define_property(
                    bag,
                    "length",
                    JsValue::from_int(1),
                    meta_desc,
                    &mut vm.shapes,
                )?;
            }
            let non_all = PropertyDescriptor::data(PropertyAttributes::new(false, false, false));
            let _ = vm.heap.define_property(
                fn_proto_bag,
                &has_inst_key,
                has_inst_fn,
                non_all,
                &mut vm.shapes,
            )?;
        }
    }
    vm.globals.insert("Function".into(), func_ctor);
    Ok(())
}

/// Implements `Function.prototype[Symbol.hasInstance](V)` (ES2024 §20.2.3.6).
fn function_has_instance(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let v = args.first().copied().unwrap_or_else(JsValue::undefined);
    let mut c = this;
    for _ in 0..64 {
        if !Vm::is_callable_value(c) {
            return Ok(JsValue::from_bool(false));
        }
        let next = c.as_handle().and_then(|h| match vm.heap.native_fn(h) {
            Some(id) => match vm.natives.get(id.0 as usize) {
                Some(NativeCallable::Bound { target, .. }) => Some(*target),
                _ => None,
            },
            _ => None,
        });
        if let Some(target) = next {
            c = target;
        } else {
            break;
        }
    }
    let Some(mut cur_h) = v.as_handle() else {
        return Ok(JsValue::from_bool(false));
    };
    if matches!(
        cur_h.kind(),
        HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
    ) {
        return Ok(JsValue::from_bool(false));
    }
    let proto_val = if let Some(ch) = c.as_handle()
        && let Some(f) = vm.heap.func(ch)
        && let Some(bag) = f.props()
        && let Some(res) = read_own_prop_with_getter(vm, bag, "prototype", c)?
    {
        res
    } else {
        vm.get_property(c, "prototype")?
    };
    let Some(target_proto) = proto_val.as_handle().filter(|h| {
        !matches!(
            h.kind(),
            HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
        )
    }) else {
        return Err(EcmaError::TypeError(
            "Function has non-object prototype in instanceof check".into(),
        ));
    };
    for _ in 0..256 {
        let next = if cur_h.kind() == HeapKind::Proxy {
            let p_val = crate::builtins::proxy::proxy_get_prototype_of(vm, cur_h)?;
            p_val.as_handle().filter(|h| {
                !matches!(
                    h.kind(),
                    HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
                )
            })
        } else {
            crate::builtins::get_proto_handle(vm, cur_h)
        };
        let Some(p) = next else {
            return Ok(JsValue::from_bool(false));
        };
        if p == target_proto {
            return Ok(JsValue::from_bool(true));
        }
        cur_h = p;
    }
    Ok(JsValue::from_bool(false))
}

/// Reads an own property directly from `bag`, invoking any accessor getter with `receiver`.
fn read_own_prop_with_getter(
    vm: &mut Vm,
    bag: Handle,
    name: &str,
    receiver: JsValue,
) -> EcmaResult<Option<JsValue>> {
    let (val, getter) = match vm.heap.obj(bag) {
        Some(o) => {
            if let Some(dict) = o.dict() {
                let Some(idx) = dict.get_index_str(&vm.shapes.atoms, name) else {
                    return Ok(None);
                };
                if let Some((_, v, desc_opt)) = dict.entries.get(idx) {
                    if let Some(desc) = desc_opt
                        && let PropertyKind::Accessor { getter, .. } = desc.kind
                    {
                        (None, Some(getter))
                    } else {
                        (Some(*v), None)
                    }
                } else {
                    return Ok(None);
                }
            } else {
                let Some(slot) = vm.shapes.lookup(o.shape(), name) else {
                    return Ok(None);
                };
                let attrs = vm.shapes.slot_attrs(o.shape(), slot);
                if attrs.is_accessor() {
                    let pair = o.accessor(slot).unwrap_or_default();
                    (None, Some(pair.getter))
                } else {
                    (vm.heap.get_object_slot(bag, slot), None)
                }
            }
        }
        _ => return Ok(None),
    };
    if let Some(getter_opt) = getter {
        return match getter_opt {
            Some(g) => Ok(Some(vm.call_value(g, receiver, &[])?)),
            None => Ok(Some(JsValue::undefined())),
        };
    }
    Ok(Some(val.unwrap_or_else(JsValue::undefined)))
}

/// Returns `true` if `obj` has an own `"constructor"` property (without invoking getters).
fn has_own_constructor(vm: &Vm, obj: Handle) -> bool {
    let Some(o) = vm.heap.obj(obj) else {
        return false;
    };
    if let Some(dict) = o.dict() {
        return dict
            .get_index_str(&vm.shapes.atoms, "constructor")
            .is_some();
    }
    vm.shapes.lookup(o.shape(), "constructor").is_some()
}

/// Resolves the `[[HomeObject]]` for direct `eval` inside a method or class field initializer.
///
/// `emit_super_base` applies `Object.getPrototypeOf(home)` to obtain the `super` lookup base.
fn resolve_eval_home_object(vm: &Vm, this_val: JsValue) -> Option<JsValue> {
    let h = this_val.as_handle()?;
    match h.kind() {
        HeapKind::Function | HeapKind::NativeFn => Some(this_val),
        HeapKind::String | HeapKind::Symbol | HeapKind::BigInt => None,
        _ => {
            if has_own_constructor(vm, h) {
                Some(this_val)
            } else if let Some(proto) = crate::builtins::get_proto_handle(vm, h) {
                Some(JsValue::from_handle(proto))
            } else {
                Some(this_val)
            }
        }
    }
}

/// Prepends `let __ecmar_home_eval = __ecmar_eval_home_tmp;` inside the eval's lexical block
/// so `super` property accesses (and arrow functions closing over them) capture the caller's
/// `[[HomeObject]]` without polluting the global object or altering the completion value.
fn inject_eval_home_binding(program: &mut crate::ast::Program) {
    use crate::ast::{Expr, Pattern, Stmt, VarKind};
    let decl = Stmt::VarDecl {
        kind: VarKind::Let,
        pattern: Pattern::Ident("__ecmar_home_eval".into()),
        init: Some(Expr::Ident("__ecmar_eval_home_tmp".into())),
    };
    let mut split = 0usize;
    while split < program.body.len() && matches!(&program.body[split], Stmt::Expr(Expr::String(_)))
    {
        split += 1;
    }
    if program.body.len() == split + 1
        && let Some(Stmt::Block(body)) = program.body.get_mut(split)
    {
        body.insert(0, decl);
        return;
    }
    let mut block_body = program.body.split_off(split);
    block_body.insert(0, decl);
    program.body.push(Stmt::Block(block_body));
}

/// Implements global `eval(source)`.
///
/// Non-string arguments are returned unchanged per ECMAScript spec.
pub(crate) fn global_eval(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let is_direct = std::mem::take(&mut vm.direct_eval_call);
    let Some(first) = args.first().copied() else {
        return Ok(JsValue::undefined());
    };
    let Some(source) = vm.heap.as_str(first).map(std::borrow::Cow::into_owned) else {
        return Ok(first);
    };
    let caller_ctx = if is_direct {
        vm.frames
            .last()
            .and_then(|f| vm.protos.get(f.proto_id as usize))
            .map(|p| {
                (
                    p.is_strict,
                    p.eval_allow_super_property,
                    p.eval_allow_super_call,
                    p.eval_allow_new_target,
                    p.eval_in_class_field_init,
                    p.eval_param_names.clone(),
                )
            })
    } else {
        None
    };
    let caller_strict = caller_ctx.as_ref().is_some_and(|(s, ..)| *s);
    let caller_allows_new_target = caller_ctx
        .as_ref()
        .is_some_and(|(_, _, _, allow, ..)| *allow);
    // A direct eval runs with the calling frame's `this` and `new.target`.
    let caller = if is_direct {
        vm.frames.len().checked_sub(1).and_then(|idx| {
            let this_val = vm.frames.get(idx)?.this_val;
            Some((this_val, vm.frames.new_target(idx)))
        })
    } else {
        None
    };
    if let Some((
        strict,
        allow_super_property,
        allow_super_call,
        allow_new_target,
        in_class_field_init,
        param_names,
    )) = caller_ctx
        && (allow_super_property
            || allow_super_call
            || in_class_field_init
            || !param_names.is_empty())
    {
        let stripped = if strict {
            Vm::strip_hashbang(&source)
        } else {
            &source
        };
        if stripped.trim().is_empty() {
            return Ok(JsValue::undefined());
        }
        vm.pending_exception = None;
        let eval_src = if strict {
            format!("\"use strict\";\n{stripped}")
        } else {
            source.clone()
        };
        let mut program = crate::parser::Parser::parse_direct_eval_source(
            &eval_src,
            strict,
            allow_super_property,
            false,
            allow_new_target,
            in_class_field_init,
            &param_names,
        )?;
        if strict && !program.body.is_empty() {
            program.body.insert(1, Vm::void_zero_stmt());
        }
        if strict || body_has_use_strict(&eval_src) {
            Vm::isolate_strict_eval_vars(&mut program);
        }
        let eval_home = if allow_super_property && source.contains("super") {
            caller.and_then(|(this_val, _)| resolve_eval_home_object(vm, this_val))
        } else {
            None
        };
        if eval_home.is_some() {
            inject_eval_home_binding(&mut program);
        }
        let (mut new_protos, entry_id) = crate::compiler::Compiler::compile(&program)?;
        let base_id = vm.rebase_and_load_protos(&mut new_protos);
        let prev_home =
            eval_home.map(|home| vm.globals.insert("__ecmar_eval_home_tmp".into(), home));
        let res = if let Some((this_val, new_target)) = caller {
            vm.run_script_with_this(base_id + entry_id, this_val, new_target)
        } else {
            vm.run_script(base_id + entry_id)
        };
        if let Some(prev) = prev_home {
            if let Some(v) = prev {
                vm.globals.insert("__ecmar_eval_home_tmp".into(), v);
            } else {
                vm.globals.remove("__ecmar_eval_home_tmp");
            }
        }
        return res;
    }
    vm.eval_source_with_strict(&source, caller_strict, caller, caller_allows_new_target)
}

/// Coerces `val` to a string, calling a callable `toString()` method on non-string objects.
fn to_js_string(vm: &mut Vm, val: JsValue) -> EcmaResult<String> {
    vm.to_js_string(val)
}

/// Skips leading ECMAScript whitespace and comments starting at `pos`.
fn skip_ws_and_comments(bytes: &[u8], mut pos: usize) -> usize {
    while pos < bytes.len() {
        match bytes[pos] {
            b' ' | b'\t' | b'\r' | b'\n' | 0x0B | 0x0C => pos += 1,
            b'/' if pos + 1 < bytes.len() && bytes[pos + 1] == b'/' => {
                pos += 2;
                while pos < bytes.len() && bytes[pos] != b'\n' && bytes[pos] != b'\r' {
                    pos += 1;
                }
            }
            b'/' if pos + 1 < bytes.len() && bytes[pos + 1] == b'*' => {
                pos += 2;
                while pos + 1 < bytes.len() && !(bytes[pos] == b'*' && bytes[pos + 1] == b'/') {
                    pos += 1;
                }
                pos = (pos + 2).min(bytes.len());
            }
            _ => break,
        }
    }
    pos
}

/// Returns `true` if `body` begins with a `"use strict"` or `'use strict'` directive prologue.
fn body_has_use_strict(body: &str) -> bool {
    let bytes = body.as_bytes();
    let mut pos = 0;
    loop {
        pos = skip_ws_and_comments(bytes, pos);
        let Some(&quote) = bytes.get(pos) else {
            return false;
        };
        if quote != b'"' && quote != b'\'' {
            return false;
        }
        let start = pos + 1;
        let mut end = start;
        let mut has_escape = false;
        while end < bytes.len() {
            let b = bytes[end];
            if b == b'\\' {
                has_escape = true;
                end = (end + 2).min(bytes.len());
                continue;
            }
            if b == quote {
                break;
            }
            if b == b'\n' || b == b'\r' {
                return false;
            }
            end += 1;
        }
        if end >= bytes.len() {
            return false;
        }
        let is_use_strict = !has_escape && &bytes[start..end] == b"use strict";
        let after = skip_ws_and_comments(bytes, end + 1);
        let is_stmt_end = match bytes.get(after) {
            None | Some(b';') | Some(b'}') => true,
            _ => bytes[end + 1..after]
                .iter()
                .any(|&b| b == b'\n' || b == b'\r'),
        };
        if is_use_strict && is_stmt_end {
            return true;
        }
        if !is_stmt_end {
            return false;
        }
        pos = if bytes.get(after) == Some(&b';') {
            after + 1
        } else {
            after
        };
    }
}

/// Validates simple formal parameter names in strict mode (no `eval`, `arguments`, or duplicates).
fn validate_strict_params(params: &str) -> EcmaResult<()> {
    let bytes = params.as_bytes();
    let mut pos = 0;
    let mut seen: Vec<&str> = Vec::new();
    while pos < bytes.len() {
        pos = skip_ws_and_comments(bytes, pos);
        if pos >= bytes.len() {
            break;
        }
        if bytes[pos] == b',' {
            pos += 1;
            continue;
        }
        if params[pos..].starts_with("...") {
            pos = skip_ws_and_comments(bytes, pos + 3);
        }
        let start = pos;
        while pos < bytes.len()
            && (bytes[pos].is_ascii_alphanumeric() || bytes[pos] == b'_' || bytes[pos] == b'$')
        {
            pos += 1;
        }
        if pos == start {
            // Non-simple parameter syntax (destructuring, etc.); let the parser handle it.
            break;
        }
        let ident = &params[start..pos];
        if ident == "eval" || ident == "arguments" {
            return Err(EcmaError::SyntaxError(
                "Unexpected eval or arguments in strict mode".into(),
            ));
        }
        if seen.contains(&ident) {
            return Err(EcmaError::SyntaxError(
                "Duplicate parameter name not allowed in this context".into(),
            ));
        }
        seen.push(ident);
        pos = skip_ws_and_comments(bytes, pos);
        if pos < bytes.len() && bytes[pos] != b',' {
            // Default initializer or other non-simple parameter syntax; stop simple scan.
            break;
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DynamicFnKind {
    Normal,
    Generator,
    Async,
    AsyncGenerator,
}

/// Implements ES2024 `CreateDynamicFunction` for `Function`, `GeneratorFunction`,
/// `AsyncFunction`, and `AsyncGeneratorFunction`.
pub(crate) fn create_dynamic_function(
    vm: &mut Vm,
    kind: DynamicFnKind,
    args: &[JsValue],
) -> EcmaResult<JsValue> {
    let (params, body) = if args.is_empty() {
        (String::new(), String::new())
    } else {
        let last = args.len() - 1;
        let mut param_parts = Vec::with_capacity(last);
        for &arg in &args[..last] {
            param_parts.push(to_js_string(vm, arg)?);
        }
        let body_str = to_js_string(vm, args[last])?;
        (param_parts.join(","), body_str)
    };
    if body_has_use_strict(&body) {
        validate_strict_params(&params)?;
    }
    let prefix = match kind {
        DynamicFnKind::Normal => "function",
        DynamicFnKind::Generator => "function*",
        DynamicFnKind::Async => "async function",
        DynamicFnKind::AsyncGenerator => "async function*",
    };
    let source = format!("({prefix}({params}\n) {{\n{body}\n}})");
    let func = vm.eval_source(&source)?;
    if let Some(fh) = func.as_handle() {
        let bag = vm.resolve_prop_target(fh)?;
        let name_val = vm.heap.alloc_string("anonymous")?;
        let name_desc = PropertyDescriptor::data(PropertyAttributes::new(false, false, true));
        let _ = vm
            .heap
            .define_property(bag, "name", name_val, name_desc, &mut vm.shapes)?;
        match kind {
            DynamicFnKind::Generator | DynamicFnKind::AsyncGenerator => {
                let proto_parent = if kind == DynamicFnKind::Generator {
                    vm.generator_proto
                } else {
                    vm.async_generator_proto
                };
                let inst_proto = vm.heap.alloc_object(proto_parent)?;
                let proto_desc =
                    PropertyDescriptor::data(PropertyAttributes::new(true, false, false));
                let _ = vm.heap.define_property(
                    bag,
                    "prototype",
                    JsValue::from_handle(inst_proto),
                    proto_desc,
                    &mut vm.shapes,
                )?;
                if let Some(mut f) = vm.heap.func_mut(fh) {
                    f.set_prototype(Some(inst_proto));
                    f.set_has_lazy_proto(false);
                }
                vm.heap.write_barrier(fh.index() as usize);
            }
            DynamicFnKind::Async => {
                if let Some(mut f) = vm.heap.func_mut(fh) {
                    f.set_prototype(None);
                    f.set_has_lazy_proto(false);
                }
            }
            DynamicFnKind::Normal => {}
        }
    }
    Ok(func)
}

/// Implements `Function(...params, body)` and `new Function(...params, body)`.
fn function_ctor(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    create_dynamic_function(vm, DynamicFnKind::Normal, args)
}

/// Implements `GeneratorFunction(...params, body)` and `new GeneratorFunction(...params, body)`.
pub(crate) fn generator_fn_ctor(
    vm: &mut Vm,
    _this: JsValue,
    args: &[JsValue],
) -> EcmaResult<JsValue> {
    create_dynamic_function(vm, DynamicFnKind::Generator, args)
}

/// Implements `AsyncFunction(...params, body)` and `new AsyncFunction(...params, body)`.
pub(crate) fn async_fn_ctor(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    create_dynamic_function(vm, DynamicFnKind::Async, args)
}

/// Implements `AsyncGeneratorFunction(...params, body)` and `new AsyncGeneratorFunction(...params, body)`.
pub(crate) fn async_generator_fn_ctor(
    vm: &mut Vm,
    _this: JsValue,
    args: &[JsValue],
) -> EcmaResult<JsValue> {
    create_dynamic_function(vm, DynamicFnKind::AsyncGenerator, args)
}
