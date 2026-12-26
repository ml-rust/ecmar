//! Cache-attack regression tests for the unmodified `Promise` fast path and
//! a 1M host-entry listener benchmark/test.

use std::time::Instant;

use ecmar::{EcmaResult, JsValue, Realm};

fn check(source: &str, expr: &str) -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    realm.eval(source)?;
    realm.drain_microtasks()?;
    let got = realm.eval(expr)?;
    assert_eq!(got.as_bool(), Some(true), "{expr}");
    Ok(())
}

#[test]
fn promise_fast_path_survives_all_cache_attacks() -> EcmaResult<()> {
    // (a) Promise.prototype.constructor = CustomPromise
    check(
        r#"
        let hits = 0;
        const p = Promise.resolve(1);
        for (let i = 0; i < 64; i++) p.then(v => v);
        function CustomPromise(executor) {
            hits++;
            return new Promise(executor);
        }
        CustomPromise[Symbol.species] = CustomPromise;
        Promise.prototype.constructor = CustomPromise;
        p.then(v => v + 1);
        "#,
        "hits === 1",
    )?;

    // (b) Object.defineProperty(Promise.prototype, 'constructor', { get() { ... } })
    check(
        r#"
        let getterHits = 0;
        let ctorHits = 0;
        const p = Promise.resolve(1);
        for (let i = 0; i < 64; i++) p.then(v => v);
        function CustomPromise(executor) {
            ctorHits++;
            return new Promise(executor);
        }
        CustomPromise[Symbol.species] = CustomPromise;
        Object.defineProperty(Promise.prototype, "constructor", {
            get() {
                getterHits++;
                return CustomPromise;
            },
            configurable: true,
        });
        p.then(v => v + 1);
        "#,
        "getterHits === 1 && ctorHits === 1",
    )?;

    // (c) delete Promise.prototype.constructor
    check(
        r#"
        const p = Promise.resolve(42);
        for (let i = 0; i < 64; i++) p.then(v => v);
        let saw = 0;
        delete Promise.prototype.constructor;
        p.then(v => { saw = v; });
        "#,
        "saw === 42",
    )?;

    // (d) Object.defineProperty(Promise, Symbol.species, { get() { ... } })
    check(
        r#"
        let speciesHits = 0;
        let ctorHits = 0;
        const p = Promise.resolve(1);
        for (let i = 0; i < 64; i++) p.then(v => v);
        function CustomPromise(executor) {
            ctorHits++;
            return new Promise(executor);
        }
        Object.defineProperty(Promise, Symbol.species, {
            get() {
                speciesHits++;
                return CustomPromise;
            },
            configurable: true,
        });
        p.then(v => v + 1);
        "#,
        "speciesHits === 1 && ctorHits === 1",
    )?;

    // (e) Object.setPrototypeOf(p, customProto)
    check(
        r#"
        let ctorHits = 0;
        const p = Promise.resolve(1);
        for (let i = 0; i < 64; i++) p.then(v => v);
        function CustomPromise(executor) {
            ctorHits++;
            return new Promise(executor);
        }
        CustomPromise[Symbol.species] = CustomPromise;
        const customProto = Object.create(Promise.prototype);
        customProto.constructor = CustomPromise;
        Object.setPrototypeOf(p, customProto);
        p.then(v => v + 1);
        "#,
        "ctorHits === 1",
    )?;

    // (f) p.constructor = CustomPromise (own property on instance p)
    check(
        r#"
        let ctorHits = 0;
        const p = Promise.resolve(1);
        for (let i = 0; i < 64; i++) p.then(v => v);
        function CustomPromise(executor) {
            ctorHits++;
            return new Promise(executor);
        }
        CustomPromise[Symbol.species] = CustomPromise;
        p.constructor = CustomPromise;
        p.then(v => v + 1);
        "#,
        "ctorHits === 1",
    )?;

    // Overwriting globalThis.Promise must not break intrinsic %Promise%.
    check(
        r#"
        let globalHits = 0;
        const p = Promise.resolve(7);
        globalThis.Promise = function FakePromise() {
            globalHits++;
        };
        let saw = 0;
        p.then(v => { saw = v; });
        "#,
        "globalHits === 0 && saw === 7",
    )
}

#[test]
fn host_entry_one_million_listener_calls() -> EcmaResult<()> {
    const N: i32 = 1_000_000;
    let mut realm = Realm::new()?;
    let global = realm
        .eval("globalThis")?
        .as_handle()
        .ok_or_else(|| ecmar::EcmaError::TypeError("globalThis is not an object".to_owned()))?;
    let elapsed_cell = std::rc::Rc::new(std::cell::Cell::new(0u128));
    let elapsed_cb = std::rc::Rc::clone(&elapsed_cell);
    realm.register_host_method(
        global,
        "__dispatch",
        Box::new(move |vm, _this, args| {
            let cb = args.first().copied().unwrap_or_else(JsValue::undefined);
            let n = args.get(1).and_then(|v| v.as_int()).unwrap_or(0);
            let start = Instant::now();
            for i in 0..n {
                vm.call_value(cb, JsValue::undefined(), &[JsValue::from_int(i)])?;
            }
            elapsed_cb.set(start.elapsed().as_nanos());
            Ok(JsValue::undefined())
        }),
    )?;
    realm.eval(&format!(
        r#"
        var sum = 0;
        function onEvent(ev) {{ sum = (sum + ev) | 0; }}
        __dispatch(onEvent, {N});
        "#
    ))?;
    let expected = (0..N).fold(0i32, i32::wrapping_add);
    let got = realm.eval("sum")?.as_int();
    let ns_per_call = elapsed_cell.get() as f64 / f64::from(N);
    println!("host_entry_ns_per_call={ns_per_call:.2}");
    assert_eq!(got, Some(expected));
    Ok(())
}
