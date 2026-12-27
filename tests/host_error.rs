//! Named errors from native functions must reach script as objects, not strings.

#![allow(clippy::panic, clippy::unwrap_used)]

use ecmar::{EcmaError, EcmaResult, JsValue, PropertyAttributes, Realm, Vm, VmConfig};

fn fail(_vm: &mut Vm, _args: &[JsValue]) -> EcmaResult<JsValue> {
    Err(EcmaError::Host {
        name: "NotFoundError".into(),
        message: "no such node".into(),
    })
}

fn factory(vm: &mut Vm, name: &str, message: &str) -> EcmaResult<JsValue> {
    let obj = vm.heap.alloc_object(None)?;
    for (key, text) in [("name", name), ("message", message), ("made", "factory")] {
        let val = vm.heap.alloc_string(text)?;
        vm.define_property(obj, key, val, PropertyAttributes::new(true, true, true))?;
    }
    Ok(JsValue::from_handle(obj))
}

fn configs() -> [VmConfig; 3] {
    [
        VmConfig::default(),
        VmConfig {
            hot_threshold: u32::MAX,
            baseline_threshold: u32::MAX,
            jit_loop_free_threshold: u32::MAX,
            max_jit_code_bytes: 0,
            ..VmConfig::default()
        },
        VmConfig {
            hot_threshold: 20,
            sync_jit: true,
            ..VmConfig::default()
        },
    ]
}

fn eval(cfg: VmConfig, with_factory: bool, src: &str) -> String {
    let mut realm = Realm::with_config(cfg).unwrap();
    let vm = realm.vm_mut();
    if with_factory {
        vm.set_host_error_factory(factory);
    }
    let f = vm.alloc_host_fn(Box::new(fail)).unwrap();
    vm.set_global("fail", f);
    let out = realm.eval(src).unwrap();
    realm.format_value(out)
}

#[test]
fn catch_receives_the_factory_object() {
    for cfg in configs() {
        let out = eval(
            cfg,
            true,
            "var r = ''; for (var i = 0; i < 200; i++) { \
               try { fail(); } catch (e) { r = [typeof e, e.name, e.message, e.made].join('|'); } } r",
        );
        assert_eq!(out, "object|NotFoundError|no such node|factory");
    }
}

#[test]
fn catch_receives_an_error_without_a_factory() {
    for cfg in configs() {
        let out = eval(
            cfg,
            false,
            "try { fail(); } catch (e) { [e instanceof Error, e.name, e.message].join('|'); }",
        );
        assert_eq!(out, "true|NotFoundError|no such node");
    }
}

#[test]
fn async_generator_iterator_and_using_paths_keep_the_object() {
    for cfg in configs() {
        let mut realm = Realm::with_config(cfg).unwrap();
        let vm = realm.vm_mut();
        vm.set_host_error_factory(factory);
        let f = vm.alloc_host_fn(Box::new(fail)).unwrap();
        vm.set_global("fail", f);
        realm
            .eval(
                "var log = []; \
                 (async function () { fail(); })().catch(e => log.push('a' + e.made)); \
                 (async function () { try { await null; fail(); } catch (e) { log.push('b' + e.made); } })(); \
                 new Promise(fail).catch(e => log.push('c' + e.made)); \
                 Promise.resolve().then(fail).catch(e => log.push('d' + e.made)); \
                 function* g() { fail(); } try { g().next(); } catch (e) { log.push('e' + e.made); } \
                 try { Array.from([1], fail); } catch (e) { log.push('f' + e.made); } \
                 try { new Map([1].map(fail)); } catch (e) { log.push('g' + e.made); } \
                 try { Reflect.apply(fail, null, []); } catch (e) { log.push('h' + e.made); }",
            )
            .unwrap();
        realm.drain_microtasks().unwrap();
        let out = realm.eval("log.sort().join(',')").unwrap();
        assert_eq!(
            realm.format_value(out),
            "afactory,bfactory,cfactory,dfactory,efactory,ffactory,gfactory,hfactory"
        );
    }
}

#[test]
fn uncaught_error_text_names_the_error() {
    let mut realm = Realm::with_config(VmConfig::default()).unwrap();
    let vm = realm.vm_mut();
    let f = vm.alloc_host_fn(Box::new(fail)).unwrap();
    vm.set_global("fail", f);
    let err = realm.eval("fail()").unwrap_err();
    assert_eq!(err.to_string(), "NotFoundError: no such node");
    let val = realm.vm_mut().take_error_value(&err).unwrap();
    assert!(val.as_handle().is_some());
}
