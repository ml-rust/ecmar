//! Integration tests for re-entrant `HostFn`, `HostMethodFn`, and `HostCtor` closures.

use ecmar::{EcmaError, EcmaResult, JsValue, PropertyAttributes, Realm, VmConfig};
use std::cell::Cell;
use std::rc::Rc;

#[derive(Clone, Copy)]
enum Mode {
    NoJit,
    Base1,
    Sync1,
    DefaultJit,
}

fn realm_for_mode(mode: Mode) -> EcmaResult<Realm> {
    let mut realm = match mode {
        Mode::NoJit => Realm::with_config(VmConfig::default())?,
        Mode::Base1 => Realm::with_config(VmConfig {
            baseline_threshold: 1,
            ..VmConfig::default()
        })?,
        Mode::Sync1 => Realm::with_config(VmConfig {
            sync_jit: true,
            hot_threshold: 1,
            baseline_threshold: 1,
            jit_loop_free_threshold: 1,
            ..VmConfig::default()
        })?,
        Mode::DefaultJit => Realm::with_config(VmConfig::default())?,
    };
    if matches!(mode, Mode::NoJit) {
        realm.set_jit_enabled(false);
    }
    Ok(realm)
}

#[test]
fn reentrant_host_fn_all_modes() -> EcmaResult<()> {
    for mode in [Mode::NoJit, Mode::Base1, Mode::Sync1, Mode::DefaultJit] {
        let mut realm = realm_for_mode(mode)?;
        let max_depth = Rc::new(Cell::new(0_i32));
        let max_depth_cb = Rc::clone(&max_depth);
        realm.register_host_fn(
            "hostRec",
            Box::new(move |vm, args| {
                let n = args.first().copied().and_then(JsValue::as_int).unwrap_or(0);
                let cb = args.get(1).copied().unwrap_or_else(JsValue::undefined);
                let cur = 5 - n + 1;
                if cur > max_depth_cb.get() {
                    max_depth_cb.set(cur);
                }
                if n <= 0 {
                    return Ok(JsValue::from_int(0));
                }
                let next = vm.call_value(cb, JsValue::undefined(), &[JsValue::from_int(n - 1)])?;
                Ok(JsValue::from_int(n + next.as_int().unwrap_or(0)))
            }),
        )?;
        let val = realm.eval(
            "function step(k) { return hostRec(k, step); } \
             let out = 0; \
             for (let i = 0; i < 8; i++) out = hostRec(5, step); \
             out",
        )?;
        assert_eq!(val.as_int(), Some(15));
        assert_eq!(max_depth.get(), 6);
    }
    Ok(())
}

#[test]
fn reentrant_host_method_all_modes() -> EcmaResult<()> {
    for mode in [Mode::NoJit, Mode::Base1, Mode::Sync1, Mode::DefaultJit] {
        let mut realm = realm_for_mode(mode)?;
        let obj = realm.vm_mut().heap.alloc_object(None)?;
        let method = realm.alloc_host_method(Box::new(|vm, this_val, args| {
            let n = args.first().copied().and_then(JsValue::as_int).unwrap_or(0);
            let cb = args.get(1).copied().unwrap_or_else(JsValue::undefined);
            if n <= 0 {
                return Ok(JsValue::from_int(0));
            }
            let next = vm.call_value(cb, this_val, &[JsValue::from_int(n - 1)])?;
            Ok(JsValue::from_int(n + next.as_int().unwrap_or(0)))
        }))?;
        realm.define_property(obj, "dispatch", method, PropertyAttributes::DATA_DEFAULT)?;
        let Some(g) = realm.eval("globalThis")?.as_handle() else {
            return Err(EcmaError::TypeError("missing globalThis handle".into()));
        };
        realm.define_property(
            g,
            "emitter",
            JsValue::from_handle(obj),
            PropertyAttributes::DATA_DEFAULT,
        )?;

        let val = realm.eval(
            "function handler(k) { return this.dispatch(k, handler); } \
             let out = 0; \
             for (let i = 0; i < 32; i++) out = emitter.dispatch(5, handler); \
             out",
        )?;
        assert_eq!(val.as_int(), Some(15));
    }
    Ok(())
}

#[test]
fn reentrant_host_ctor_all_modes() -> EcmaResult<()> {
    for mode in [Mode::NoJit, Mode::Base1, Mode::Sync1, Mode::DefaultJit] {
        let mut realm = realm_for_mode(mode)?;
        let proto = realm.register_constructor(
            "MyHostCtor",
            Box::new(|vm, this_val, args| {
                let n = args.first().copied().and_then(JsValue::as_int).unwrap_or(0);
                let cb = args.get(1).copied().unwrap_or_else(JsValue::undefined);
                let total = if n <= 0 {
                    0
                } else {
                    let child =
                        vm.call_value(cb, JsValue::undefined(), &[JsValue::from_int(n - 1)])?;
                    let child_total = child
                        .as_handle()
                        .and_then(|h| vm.heap.get_own_property(h, "total", &vm.shapes))
                        .and_then(JsValue::as_int)
                        .unwrap_or(0);
                    n + child_total
                };
                if let Some(h) = this_val.as_handle() {
                    vm.define_property(
                        h,
                        "total",
                        JsValue::from_int(total),
                        PropertyAttributes::DATA_DEFAULT,
                    )?;
                }
                Ok(JsValue::undefined())
            }),
        )?;
        let _ = proto;
        let val = realm.eval(
            "function makeChild(k) { return new MyHostCtor(k, makeChild); } \
             let out = 0; \
             for (let i = 0; i < 8; i++) out = new MyHostCtor(5, makeChild).total; \
             out",
        )?;
        assert_eq!(val.as_int(), Some(15));
    }
    Ok(())
}

#[test]
fn infinite_reentrant_host_recursion_throws_range_error() -> EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        max_call_depth: 64,
        ..VmConfig::default()
    })?;
    realm.register_host_fn(
        "spinHost",
        Box::new(|vm, args| {
            let cb = args.first().copied().unwrap_or_else(JsValue::undefined);
            vm.call_value(cb, JsValue::undefined(), &[cb])
        }),
    )?;
    let err = realm.eval("function loop(f) { return spinHost(f); } spinHost(loop);");
    assert!(matches!(err, Err(EcmaError::RangeError(_))));

    let caught = realm.eval(
        "let ok = false; \
         try { spinHost(loop); } catch (e) { ok = e instanceof RangeError; } \
         ok",
    )?;
    assert_eq!(caught.as_bool(), Some(true));
    Ok(())
}
