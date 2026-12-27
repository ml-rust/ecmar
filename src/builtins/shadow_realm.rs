//! `ShadowRealm` and wrapped function exotic objects.

use crate::error::{EcmaError, EcmaResult, EvalPhase};
use crate::heap::{HeapObject, PromiseReaction};
use crate::property::{HostData, PropertyAttributes, PropertyDescriptor};
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::{NativeCallable, RealmId, Vm};

/// Host data of a `ShadowRealm` instance (`[[ShadowRealm]]`).
struct ShadowRealmData {
    realm: RealmId,
    /// Global object of `realm`, traced so that the realm lives as long as this instance.
    global: JsValue,
}

impl HostData for ShadowRealmData {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn trace(&self, visitor: &mut dyn FnMut(JsValue)) {
        visitor(self.global);
    }
}

/// Installs `ShadowRealm` and its prototype.
pub(crate) fn install(vm: &mut Vm, object_proto: Handle) -> EcmaResult<()> {
    let proto = vm.heap.alloc_object(Some(object_proto))?;
    vm.heap.mark_as_prototype(proto);
    let non_enum = PropertyDescriptor::data(PropertyAttributes::new(true, false, true));
    let methods: [(&str, crate::vm::BuiltinFn, i32); 2] =
        [("evaluate", evaluate, 1), ("importValue", import_value, 2)];
    for (name, f, len) in methods {
        let val = vm.alloc_builtin(f)?;
        super::disposable::set_fn_meta(vm, val, name, len)?;
        let _ = vm
            .heap
            .define_property(proto, name, val, non_enum, &mut vm.shapes)?;
    }
    super::disposable::set_to_string_tag(vm, proto, "ShadowRealm")?;

    let id = vm.alloc_native(NativeCallable::BuiltinCtor {
        ctor: construct,
        prototype: proto,
    })?;
    let ctor = vm.heap.alloc(HeapObject::NativeFn(id))?;
    super::disposable::attach_proto_and_ctor(vm, ctor, proto, "ShadowRealm", 0)?;
    vm.cur_realm
        .named_protos
        .insert("ShadowRealm".into(), proto);
    vm.cur_realm
        .globals
        .insert("ShadowRealm".into(), JsValue::from_handle(ctor));
    Ok(())
}

fn construct(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let instance = this
        .as_handle()
        .filter(|&h| h.kind() == HeapKind::Object && vm.realm_of_global_this(h).is_none())
        .filter(|&h| vm.heap.obj(h).is_some_and(|o| !o.has_host_data()));
    let (Some(h), Some(new_target)) = (instance, vm.active_new_target) else {
        return Err(EcmaError::TypeError(
            "Constructor ShadowRealm requires 'new'".into(),
        ));
    };
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.active_new_target = None;
    let realm = vm.create_script_realm();
    vm.active_new_target = Some(new_target);
    vm.restore_roots(root_mark);
    let realm = realm?;
    let global = vm.realm_global(realm).unwrap_or_else(JsValue::undefined);
    vm.heap
        .set_host_data(h, Box::new(ShadowRealmData { realm, global }))?;
    Ok(this)
}

/// Runs `f` with `realm` as the running realm.
///
/// The global objects of both realms are roots meanwhile, so that a GC inside `f` cannot
/// reclaim the realm to return to.
fn in_realm<R>(vm: &mut Vm, realm: RealmId, f: impl FnOnce(&mut Vm) -> R) -> R {
    let root_mark = vm.save_roots();
    vm.push_root(vm.cur_realm.global_this);
    let prev = vm.switch_realm(realm);
    vm.push_root(vm.cur_realm.global_this);
    let res = f(vm);
    vm.switch_realm(prev);
    vm.restore_roots(root_mark);
    res
}

/// `ValidateShadowRealmObject`: returns the realm behind `this`.
fn validate(vm: &Vm, this: JsValue) -> EcmaResult<RealmId> {
    this.as_handle()
        .and_then(|h| vm.heap.host_data::<ShadowRealmData>(h))
        .map(|d| d.realm)
        .ok_or_else(|| EcmaError::TypeError("Receiver is not a ShadowRealm".into()))
}

/// Implements `ShadowRealm.prototype.evaluate(sourceText)`.
fn evaluate(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let realm = validate(vm, this)?;
    let Some(source) = string_arg(vm, args.first().copied()) else {
        return Err(EcmaError::TypeError(
            "ShadowRealm.prototype.evaluate requires a string".into(),
        ));
    };
    let outcome = in_realm(vm, realm, |vm| vm.eval_indirect_with_phase(&source));
    match outcome {
        Ok(value) => wrap_value(vm, vm.current_realm(), value),
        // Early errors belong to the caller, unlike a SyntaxError thrown while running.
        Err((EvalPhase::Parse, err)) => Err(err),
        Err((_, err)) => Err(boundary_error(vm, err)),
    }
}

/// Implements `ShadowRealm.prototype.importValue(specifier, exportName)`.
fn import_value(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let realm = validate(vm, this)?;
    let specifier = args.first().copied().unwrap_or_else(JsValue::undefined);
    let specifier = vm.to_js_string(specifier)?;
    let Some(name) = string_arg(vm, args.get(1).copied()) else {
        return Err(EcmaError::TypeError(
            "ShadowRealm.prototype.importValue requires a string export name".into(),
        ));
    };
    let root_mark = vm.save_roots();
    let res = import_export(vm, realm, &specifier, &name);
    vm.restore_roots(root_mark);
    res
}

/// Imports `specifier` in `realm` and returns a promise of the running realm for its export
/// `name` (`ShadowRealmImportValue`).
///
/// The caller restores the roots.
fn import_export(vm: &mut Vm, realm: RealmId, specifier: &str, name: &str) -> EcmaResult<JsValue> {
    let result = vm.heap.alloc_promise()?;
    vm.push_root(JsValue::from_handle(result));
    let name = vm.heap.alloc_string(name)?;
    vm.push_root(name);
    let on_fulfilled = import_reaction(vm, import_fulfilled, name)?;
    vm.push_root(on_fulfilled);
    let on_rejected = import_reaction(vm, import_rejected, JsValue::undefined())?;
    vm.push_root(on_rejected);

    let referrer = match vm.frames.len().checked_sub(1) {
        Some(idx) => vm.current_module_url_for_frame(idx),
        None => String::new(),
    };
    let inner = in_realm(vm, realm, |vm| -> EcmaResult<_> {
        let inner = vm.heap.alloc_promise()?;
        vm.push_root(JsValue::from_handle(inner));
        let started = match vm.module_loader.as_ref() {
            Some(loader) => loader.resolve(specifier, &referrer),
            None => Err(EcmaError::TypeError(format!(
                "No ModuleLoader registered to resolve '{specifier}'"
            ))),
        }
        .and_then(|resolved| vm.start_dynamic_import(inner, resolved, None, 0));
        if let Err(err) = started {
            if is_fatal(&err) {
                return Err(err);
            }
            let reason = vm.error_to_js_value(&err)?;
            vm.queue_settle_promise(inner, reason, false);
        }
        Ok(inner)
    })?;
    vm.promise_react(
        inner,
        PromiseReaction::Then {
            result_promise: result,
            on_fulfilled: Some(on_fulfilled),
            on_rejected: Some(on_rejected),
            realm: vm.current_realm(),
        },
    );
    Ok(JsValue::from_handle(result))
}

/// Allocates a reaction of the running realm that calls `f` with `this` set to `data`.
fn import_reaction(vm: &mut Vm, f: crate::vm::BuiltinFn, data: JsValue) -> EcmaResult<JsValue> {
    let target = vm.alloc_builtin(f)?;
    vm.push_root(target);
    let id = vm.alloc_native(NativeCallable::Bound {
        target,
        this_arg: data,
        bound_args: Vec::new(),
    })?;
    Ok(JsValue::from_handle(
        vm.heap.alloc(HeapObject::NativeFn(id))?,
    ))
}

/// `ExportGetter`: reads the export named `this` from the namespace in `args`.
fn import_fulfilled(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let namespace = args.first().copied().unwrap_or_else(JsValue::undefined);
    let name = string_arg(vm, Some(this)).unwrap_or_default();
    let found = super::object_math::has_own_impl(vm, namespace, this)?;
    if found.as_bool() != Some(true) {
        return Err(EcmaError::TypeError(format!(
            "The module has no export '{name}'"
        )));
    }
    let value = vm.get_property(namespace, &name)?;
    wrap_value(vm, vm.current_realm(), value)
}

fn import_rejected(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let reason = args.first().copied().unwrap_or_else(JsValue::undefined);
    let reason = vm.format_value(reason);
    Err(EcmaError::TypeError(format!("{BOUNDARY_PREFIX}{reason}")))
}

/// `[[Call]]` of a wrapped function that belongs to `own_realm`.
pub(crate) fn call_wrapped(
    vm: &mut Vm,
    own_realm: RealmId,
    target: JsValue,
    this: JsValue,
    args: &[JsValue],
) -> EcmaResult<JsValue> {
    let root_mark = vm.save_roots();
    vm.push_root(target);
    let res = in_realm(vm, own_realm, |vm| {
        let res = call_target(vm, target, this, args);
        if let Err(err) = &res {
            vm.materialize_pending_error_in_current_realm(err);
        }
        res
    });
    vm.restore_roots(root_mark);
    res
}

/// `OrdinaryWrappedFunctionCall`. The caller restores the roots.
fn call_target(
    vm: &mut Vm,
    target: JsValue,
    this: JsValue,
    args: &[JsValue],
) -> EcmaResult<JsValue> {
    let target_realm = vm.get_function_realm(target)?;
    let mut wrapped = Vec::with_capacity(args.len());
    for &arg in args {
        let arg = wrap_value(vm, target_realm, arg)?;
        vm.push_root(arg);
        wrapped.push(arg);
    }
    let this = wrap_value(vm, target_realm, this)?;
    vm.push_root(this);
    match vm.call_value(target, this, &wrapped) {
        Ok(value) => wrap_value(vm, vm.current_realm(), value),
        Err(err) => Err(boundary_error(vm, err)),
    }
}

/// `GetWrappedValue`: primitives pass through and callables are wrapped in `realm`.
fn wrap_value(vm: &mut Vm, realm: RealmId, value: JsValue) -> EcmaResult<JsValue> {
    let Some(h) = value.as_handle() else {
        return Ok(value);
    };
    let callable = match h.kind() {
        HeapKind::String | HeapKind::Symbol | HeapKind::BigInt => return Ok(value),
        HeapKind::Function | HeapKind::NativeFn => true,
        HeapKind::Proxy => vm.heap.proxy(h).is_some_and(|p| p.callable),
        _ => false,
    };
    if !callable {
        return Err(EcmaError::TypeError(
            "Only primitives and callables can cross a ShadowRealm boundary".into(),
        ));
    }
    in_realm(vm, realm, |vm| create_wrapped(vm, value)).map_err(|err| boundary_error(vm, err))
}

/// `WrappedFunctionCreate` for the running realm.
fn create_wrapped(vm: &mut Vm, target: JsValue) -> EcmaResult<JsValue> {
    let root_mark = vm.save_roots();
    vm.push_root(target);
    let res = (|| {
        let (len, name) = super::object_math::name_and_length(vm, target, 0)?;
        let id = vm.alloc_native(NativeCallable::Wrapped { target })?;
        let h = vm.heap.alloc(HeapObject::NativeFn(id))?;
        vm.push_root(JsValue::from_handle(h));
        super::object_math::init_forwarder(vm, id, vm.cur_realm.function_proto, len, name)?;
        Ok(JsValue::from_handle(h))
    })();
    vm.restore_roots(root_mark);
    res
}

/// Returns `true` for engine limits, which scripts must not be able to catch.
fn is_fatal(err: &EcmaError) -> bool {
    matches!(
        err,
        EcmaError::OutOfMemory | EcmaError::FuelExhausted | EcmaError::Timeout
    )
}

const BOUNDARY_PREFIX: &str = "Error from another realm: ";

/// Replaces an error of another realm by a `TypeError` of the running one.
fn boundary_error(vm: &mut Vm, err: EcmaError) -> EcmaError {
    if is_fatal(&err) {
        return err;
    }
    vm.pending_exception = None;
    // An error that crosses several boundaries keeps one prefix.
    let text = err.to_string();
    let cause = text.rsplit(BOUNDARY_PREFIX).next().unwrap_or(&text);
    EcmaError::TypeError(format!("{BOUNDARY_PREFIX}{cause}"))
}

fn string_arg(vm: &Vm, val: Option<JsValue>) -> Option<String> {
    let val = val.filter(|v| v.as_handle().is_some_and(|h| h.kind() == HeapKind::String))?;
    vm.heap.as_str(val).map(std::borrow::Cow::into_owned)
}
