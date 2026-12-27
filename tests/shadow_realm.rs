//! `ShadowRealm` and the wrapped functions at its boundary.

use ecmar::{EcmaError, EcmaResult, Realm, VmConfig};

fn shadow_realm() -> EcmaResult<Realm> {
    Realm::with_config(VmConfig {
        shadow_realm: true,
        ..VmConfig::default()
    })
}

/// `ShadowRealm` is off by default and hidden from every realm.
#[test]
fn shadow_realm_hidden_by_default() -> EcmaResult<()> {
    let check = "[
        typeof ShadowRealm,
        'ShadowRealm' in globalThis,
        Object.hasOwn(globalThis, 'ShadowRealm'),
        Object.prototype.hasOwnProperty.call(globalThis, 'ShadowRealm'),
        Object.getOwnPropertyNames(globalThis).includes('ShadowRealm'),
        Reflect.ownKeys(globalThis).includes('ShadowRealm'),
    ].join()";
    let mut realm = Realm::new()?;
    let root = realm.eval(check)?;
    assert_eq!(
        realm.format_value(root),
        "undefined,false,false,false,false,false"
    );
    let second = realm.create_realm()?;
    let other = realm.eval_in_realm(second, check)?;
    assert_eq!(
        realm.format_value(other),
        "undefined,false,false,false,false,false"
    );
    Ok(())
}

/// Values cross a `ShadowRealm` boundary as primitives or wrapped functions only.
#[test]
fn shadow_realm_wraps_functions_in_both_directions() -> EcmaResult<()> {
    let mut realm = shadow_realm()?;
    let out = realm.eval(
        "var r = new ShadowRealm();
         var log = [];
         var apply = r.evaluate('(f, x) => f(x) + 1');
         log.push(apply((x) => x * 2, 20));
         log.push(Object.getPrototypeOf(apply) === Function.prototype);
         r.evaluate('var hidden = 1; let lexical = 2;');
         log.push(typeof hidden, r.evaluate('hidden'), r.evaluate('typeof lexical'));
         for (const src of ['({})', 'throw new RangeError(1)', 'JSON.parse(\"{\")', 'null.x']) {
             try { r.evaluate(src); log.push('no error'); }
             catch (e) { log.push(e.constructor === TypeError); }
         }
         try { r.evaluate('}'); } catch (e) { log.push(e.constructor === SyntaxError); }
         try { ShadowRealm(); } catch (e) { log.push(e.constructor === TypeError); }
         try { new apply(); } catch (e) { log.push(e.constructor === TypeError); }
         log.join()",
    )?;
    assert_eq!(
        realm.format_value(out),
        "41,true,undefined,1,undefined,true,true,true,true,true,true,true"
    );
    Ok(())
}

#[test]
fn shadow_realm_survives_gc_and_deep_recursion() -> EcmaResult<()> {
    let mut realm = shadow_realm()?;
    realm.eval(
        "var r = new ShadowRealm();
         var keep = r.evaluate('var n = 0; () => { n++; return () => n; }');
         for (var i = 0; i < 3000; i++) keep(() => [i]);",
    )?;
    realm.collect_garbage();
    let out = realm.eval(
        "var down = r.evaluate('(f, n) => n === 0 ? 0 : f(n - 1) + 1');
         var up = (n) => down(up, n);
         var endless = (n) => down(endless, n + 1);
         var caught;
         try { endless(1); } catch (e) { caught = e.constructor === TypeError || e.constructor === RangeError; }
         [keep()(), up(50), caught].join()",
    )?;
    assert_eq!(realm.format_value(out), "3001,50,true");
    Ok(())
}

/// Scripts must not escape engine limits through a realm of their own.
#[test]
fn shadow_realm_obeys_heap_and_fuel_limits() -> EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        max_heap_bytes: 8 * 1024 * 1024,
        shadow_realm: true,
        ..VmConfig::default()
    })?;
    let res = realm.eval("var all = []; for (;;) all.push(new ShadowRealm());");
    assert!(matches!(res, Err(EcmaError::OutOfMemory)), "{res:?}");

    let mut realm = shadow_realm()?;
    realm.set_fuel(200_000);
    let res = realm.eval("try { new ShadowRealm().evaluate('for (;;) {}'); } catch (e) { 1 }");
    assert!(matches!(res, Err(EcmaError::FuelExhausted)), "{res:?}");
    Ok(())
}

/// Each realm evaluates its own copy of a module.
#[test]
fn shadow_realm_has_its_own_module_map() -> EcmaResult<()> {
    struct Loader;
    impl ecmar::ModuleLoader for Loader {
        fn resolve(&self, specifier: &str, _referrer: &str) -> EcmaResult<String> {
            Ok(specifier.to_owned())
        }
        fn load(&self, _resolved: &str, _import_type: Option<&str>) -> EcmaResult<String> {
            Ok("let n = 0; export function next() { return ++n; } export const obj = {};".into())
        }
    }
    let mut realm = shadow_realm()?;
    realm.set_module_loader(Some(Box::new(Loader)));
    realm.eval(
        "var log = [];
         var r = new ShadowRealm();
         import('counter').then((ns) => { ns.next(); ns.next(); log.push('outer' + ns.next()); })
             .then(() => r.importValue('counter', 'next'))
             .then((next) => { log.push('inner' + next()); return r.importValue('counter', 'next'); })
             .then((next) => { log.push('inner' + next()); return import('counter'); })
             .then((ns) => { log.push('outer' + ns.next()); return r.importValue('counter', 'obj'); })
             .catch((e) => log.push(e.constructor === TypeError))
             .then(() => r.importValue('counter', 'missing'))
             .catch((e) => log.push(e.constructor === TypeError));",
    )?;
    realm.drain_microtasks()?;
    let out = realm.eval("log.join()")?;
    assert_eq!(
        realm.format_value(out),
        "outer3,inner1,inner2,outer4,true,true"
    );
    Ok(())
}

/// A realm goes away with its `ShadowRealm` and every function that came from it.
#[test]
fn unreachable_shadow_realms_are_reclaimed() -> EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        max_heap_bytes: 24 * 1024 * 1024,
        shadow_realm: true,
        ..VmConfig::default()
    })?;
    // Lazily installed built-ins must not raise the heap limit either.
    let out = realm.eval(
        "var kept = new ShadowRealm().evaluate('var n = 41, big = Array(50000).fill(1); () => { n++; return n; }');
         for (var i = 0; i < 300; i++) new ShadowRealm().evaluate('typeof Intl + typeof Temporal');
         '' + kept()",
    )?;
    assert_eq!(realm.format_value(out), "42");
    realm.collect_garbage();
    let before = realm.live_bytes();
    let out = realm.eval("kept = kept() + ',' + kept(); kept")?;
    assert_eq!(realm.format_value(out), "43,44");
    realm.collect_garbage();
    let after = realm.live_bytes();
    assert!(after + 100_000 < before, "{before} -> {after}");
    Ok(())
}

/// `importValue` settles even when only its promise is still reachable.
#[test]
fn import_value_waits_for_a_pending_module() -> EcmaResult<()> {
    struct Loader;
    impl ecmar::ModuleLoader for Loader {
        fn resolve(&self, specifier: &str, _referrer: &str) -> EcmaResult<String> {
            Ok(specifier.to_owned())
        }
        fn load(&self, _resolved: &str, _import_type: Option<&str>) -> EcmaResult<String> {
            Err(EcmaError::TypeError("not loaded synchronously".into()))
        }
        fn request(
            &self,
            _resolved: &str,
            _import_type: Option<&str>,
        ) -> EcmaResult<ecmar::ModuleSource> {
            Ok(ecmar::ModuleSource::Pending)
        }
    }
    let mut realm = shadow_realm()?;
    realm.set_module_loader(Some(Box::new(Loader)));
    realm.eval(
        "var log = [];
         new ShadowRealm().importValue('m', 'f').then((f) => log.push(f()));
         new ShadowRealm().importValue('bad', 'f')
             .catch((e) => log.push(e.constructor === TypeError));",
    )?;
    realm.collect_garbage();
    realm.finish_module_load("m", None, Ok("export const f = () => 'loaded';".into()))?;
    realm.finish_module_load("bad", None, Err(EcmaError::TypeError("404".into())))?;
    realm.drain_microtasks()?;
    let out = realm.eval("log.join()")?;
    assert_eq!(realm.format_value(out), "loaded,true");
    Ok(())
}

/// Calls across the boundary stay correct once both sides are compiled.
#[test]
fn hot_calls_cross_the_boundary() -> EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        baseline_threshold: 2,
        hot_threshold: 50,
        sync_jit: true,
        shadow_realm: true,
        ..VmConfig::default()
    })?;
    let out = realm.eval(
        "var x = 1;
         var add = new ShadowRealm().evaluate('var x = 2; (f, n) => f(n) + x');
         function twice(n) { return n * 2 + x; }
         function run() { var s = 0; for (var i = 0; i < 5000; i++) s += add(twice, i); return s; }
         '' + run()",
    )?;
    assert_eq!(realm.format_value(out), "25010000");
    Ok(())
}

/// Built-ins that are installed on first use are own properties of every global object.
#[test]
fn unused_builtins_are_own_properties_of_the_global() -> EcmaResult<()> {
    let mut realm = shadow_realm()?;
    let out = realm.eval(
        "var src = \"['Date', 'WeakMap', 'ShadowRealm', 'missing'].map((k) => Object.hasOwn(globalThis, k)).join()\";
         (0, eval)(src) + ';' + new ShadowRealm().evaluate(src)",
    )?;
    assert_eq!(
        realm.format_value(out),
        "true,true,true,false;true,true,true,false"
    );
    Ok(())
}
