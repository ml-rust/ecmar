//! Tests for `Vm::retaining_path` / `Realm::retaining_path` covering every `RetainEdgeKind`.

use ecmar::{
    EcmaError, EcmaResult, HostData, JsValue, Realm, RetainEdgeKind, format_retaining_path,
};

struct TracingHostData {
    held: JsValue,
}

impl HostData for TracingHostData {
    fn trace(&self, visit: &mut dyn FnMut(JsValue)) {
        visit(self.held);
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

fn eval_handle(realm: &mut Realm, code: &str) -> EcmaResult<JsValue> {
    let val = realm.eval(code)?;
    if val.as_handle().is_none() {
        return Err(EcmaError::TypeError("expected heap handle".to_owned()));
    }
    Ok(val)
}

#[test]
fn retaining_path_root_group() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let target = eval_handle(&mut realm, "let rootTarget = { id: 1 }; rootTarget")?;
    let path = realm
        .retaining_path(target)
        .ok_or_else(|| EcmaError::TypeError("expected retaining path".to_owned()))?;
    assert_eq!(path.len(), 1);
    assert_eq!(path[0].kind, RetainEdgeKind::RootGroup);
    assert!(
        path[0].detail.starts_with("globals"),
        "unexpected root detail: {}",
        path[0].detail
    );
    assert_eq!(path[0].target_kind, "Object");
    assert!(format_retaining_path(&path).starts_with("RootGroup("));
    Ok(())
}

#[test]
fn retaining_path_property_key() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let target = eval_handle(
        &mut realm,
        "var holder = { a: 1, b: 2, c: 3, d: 4, e: 5, payload: { secret: 42 } }; holder.payload",
    )?;
    let path = realm
        .retaining_path(target)
        .ok_or_else(|| EcmaError::TypeError("expected retaining path".to_owned()))?;
    assert!(
        path.iter()
            .any(|e| e.kind == RetainEdgeKind::PropertyKey && e.detail == "payload"),
        "missing PropertyKey(payload) in {}",
        format_retaining_path(&path)
    );
    Ok(())
}

#[test]
fn retaining_path_context_slot() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let target = eval_handle(
        &mut realm,
        "var fnRef; { let captured = { tag: 'ctx' }; fnRef = () => captured; captured }",
    )?;
    // Remove direct global holder only; `fnRef` keeps `captured` alive via its Context.
    let path = realm
        .retaining_path(target)
        .ok_or_else(|| EcmaError::TypeError("expected retaining path".to_owned()))?;
    assert!(
        path.iter().any(|e| e.kind == RetainEdgeKind::ContextSlot),
        "missing ContextSlot in {}",
        format_retaining_path(&path)
    );
    Ok(())
}

#[test]
fn retaining_path_internal_slot() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let t = eval_handle(
        &mut realm,
        "var p; { let inner = { inner: 9 }; p = new Proxy(inner, {}); inner }",
    )?;
    let path = realm
        .retaining_path(t)
        .ok_or_else(|| EcmaError::TypeError("expected retaining path".to_owned()))?;
    assert!(
        path.iter().any(|e| e.kind == RetainEdgeKind::InternalSlot),
        "missing InternalSlot in {}",
        format_retaining_path(&path)
    );
    Ok(())
}

#[test]
fn retaining_path_array_index() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let target = eval_handle(&mut realm, "var arr = [0, { idx: 1 }]; arr[1]")?;
    let path = realm
        .retaining_path(target)
        .ok_or_else(|| EcmaError::TypeError("expected retaining path".to_owned()))?;
    assert!(
        path.iter()
            .any(|e| e.kind == RetainEdgeKind::ArrayIndex && e.detail == "1"),
        "missing ArrayIndex(1) in {}",
        format_retaining_path(&path)
    );
    Ok(())
}

#[test]
fn retaining_path_proto_cache() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let tpl = eval_handle(
        &mut realm,
        "function tag(strings) { return strings; } var makeTpl = () => tag`hello ${1} world`; makeTpl()",
    )?;
    // `makeTpl` is a live global closure whose `proto_id` keeps the tagged template
    // array alive inside `template_cache`.
    let path = realm
        .retaining_path(tpl)
        .ok_or_else(|| EcmaError::TypeError("expected retaining path".to_owned()))?;
    assert!(
        path.iter()
            .any(|e| e.kind == RetainEdgeKind::ProtoCache && e.detail.contains("template_cache")),
        "missing ProtoCache(template_cache) in {}",
        format_retaining_path(&path)
    );
    Ok(())
}

#[test]
fn retaining_path_native_table() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let target = eval_handle(
        &mut realm,
        "var nativeHolder = Array.isArray; nativeHolder.extra = { n: 1 }; nativeHolder.extra",
    )?;
    let path = realm
        .retaining_path(target)
        .ok_or_else(|| EcmaError::TypeError("expected retaining path".to_owned()))?;
    assert!(
        path.iter().any(|e| e.kind == RetainEdgeKind::NativeTable),
        "missing NativeTable in {}",
        format_retaining_path(&path)
    );
    Ok(())
}

#[test]
fn retaining_path_host_data() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let owner = eval_handle(&mut realm, "var hostOwner = {}; hostOwner")?
        .as_handle()
        .ok_or_else(|| EcmaError::TypeError("expected owner handle".to_owned()))?;
    let target = realm.vm_mut().heap.alloc_object(None)?;
    realm.set_host_data(
        owner,
        Box::new(TracingHostData {
            held: JsValue::from_handle(target),
        }),
    )?;
    let path = realm
        .retaining_path(JsValue::from_handle(target))
        .ok_or_else(|| EcmaError::TypeError("expected retaining path".to_owned()))?;
    assert!(
        path.iter()
            .any(|e| e.kind == RetainEdgeKind::HostData && e.detail == "host_data"),
        "missing HostData(host_data) in {}",
        format_retaining_path(&path)
    );
    Ok(())
}

#[test]
fn retaining_path_weak_map_value_and_unreachable() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let target = eval_handle(
        &mut realm,
        "var wm = new WeakMap(); var wmKey = {}; var wmVal = { wm: 1 }; wm.set(wmKey, wmVal); var out = wmVal; wmVal = null; out",
    )?;
    // Drop `out` so only the ephemeron `(wm, wmKey) -> target` keeps `target` alive.
    realm.eval("out = null;")?;
    let path = realm
        .retaining_path(target)
        .ok_or_else(|| EcmaError::TypeError("expected WeakMapValue path".to_owned()))?;
    assert!(
        path.iter().any(|e| e.kind == RetainEdgeKind::WeakMapValue),
        "missing WeakMapValue in {}",
        format_retaining_path(&path)
    );

    // Drop the key: `target` becomes unreachable and `retaining_path` must return `None`.
    realm.eval("wmKey = null;")?;
    assert_eq!(realm.retaining_path(target), None);
    realm.collect_garbage();
    assert_eq!(realm.retaining_path(target), None);
    Ok(())
}
