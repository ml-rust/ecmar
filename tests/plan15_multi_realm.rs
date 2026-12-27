//! Plan 15 multi-realm contract tests.
//!
//! `root_realm_default_api_works` runs today against the single root realm API.
//! The remaining tests are marked `#[ignore = "Plan 15 Items C-F"]` until the
//! multi-realm runtime, cache guards, global proxy, and lifetime work land.

#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::field_reassign_with_default
)]

use ecmar::{
    EcmaError, EcmaResult, EvalPhase, JsValue, PropertyAttributes, Realm, RealmId, VmConfig,
};

fn attach_other_global(
    realm: &mut Realm,
    owner: RealmId,
    other: RealmId,
    name: &str,
) -> EcmaResult<()> {
    let owner_global = realm
        .realm_global(owner)
        .and_then(JsValue::as_handle)
        .expect("owner realm global handle");
    let other_global = realm.realm_global(other).expect("other realm global value");
    realm.define_property(
        owner_global,
        name,
        other_global,
        PropertyAttributes::DATA_DEFAULT,
    )
}

#[test]
fn root_realm_default_api_works() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    assert_eq!(RealmId::ROOT.index(), 0);
    assert_eq!(RealmId::ROOT.generation(), 0);
    assert_eq!(realm.current_realm(), RealmId::ROOT);

    let out = realm.with_realm(RealmId::ROOT, |vm| vm.eval_source("1 + 2"))?;
    assert_eq!(realm.format_value(out), "3");

    let root_global = realm.realm_global(RealmId::ROOT);
    assert!(root_global.is_some());
    assert!(root_global.and_then(JsValue::as_handle).is_some());

    let eval_out = realm.eval_in_realm(RealmId::ROOT, "20 + 22")?;
    assert_eq!(realm.format_value(eval_out), "42");

    let phase_out = realm.eval_in_realm_with_phase(RealmId::ROOT, "7 * 6");
    assert_eq!(realm.format_value(phase_out.unwrap()), "42");

    let bogus = RealmId::ROOT;
    assert!(!realm.drop_realm(bogus));

    let child = realm.create_realm()?;
    assert_ne!(child, RealmId::ROOT);
    assert!(realm.realm_global(child).is_some());
    let err = realm.eval_in_realm_with_phase(RealmId::ROOT, "1");
    assert!(err.is_ok());

    let parse_err = realm.eval_in_realm_with_phase(RealmId::ROOT, "let = ;");
    assert!(matches!(parse_err, Err((EvalPhase::Parse, _))));

    assert!(realm.realm_data::<u32>(RealmId::ROOT).is_none());
    assert!(realm.set_realm_data::<u32>(RealmId::ROOT, 1));
    assert_eq!(realm.realm_data::<u32>(RealmId::ROOT).copied(), Some(1));
    if let Some(d) = realm.realm_data_mut::<u32>(RealmId::ROOT) {
        *d = 2;
    }
    assert_eq!(realm.realm_data::<u32>(RealmId::ROOT).copied(), Some(2));

    Ok(())
}

#[test]
fn two_realms_let_declarations_isolated() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let r1 = realm.create_realm()?;
    let r2 = realm.create_realm()?;

    let v1 = realm.eval_in_realm(r1, "let g_let = 1; g_let + 10")?;
    let v2 = realm.eval_in_realm(r2, "let g_let = 1; g_let + 20")?;

    assert_eq!(realm.format_value(v1), "11");
    assert_eq!(realm.format_value(v2), "21");
    let g1 = realm.eval_in_realm(r1, "g_let")?;
    assert_eq!(realm.format_value(g1), "1");
    let g2 = realm.eval_in_realm(r2, "g_let")?;
    assert_eq!(realm.format_value(g2), "1");
    Ok(())
}

#[test]
fn realm_globals_and_prototypes_isolated() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let r1 = realm.create_realm()?;
    let r2 = realm.create_realm()?;
    attach_other_global(&mut realm, r1, r2, "other")?;

    realm.eval_in_realm(
        r2,
        r#"
        onmessage = "from_r2";
        Array.prototype.x = 77;
        implicit_global = "only_r2";
        "#,
    )?;

    let check = realm.eval_in_realm(
        r1,
        r#"
        [
            typeof onmessage === "undefined",
            [].x === undefined,
            typeof implicit_global === "undefined",
            other.Array !== Array,
            other.Object !== Object,
            other.onmessage === "from_r2",
            (new other.Array()).x === 77,
            other.implicit_global === "only_r2",
        ].every(Boolean)
        "#,
    )?;
    assert_eq!(realm.format_value(check), "true");
    Ok(())
}

#[test]
fn cross_realm_calls_and_realm_restoration() -> EcmaResult<()> {
    let configs = [
        ("interp", false, 10_000, false, 10_000),
        ("default_jit", true, 200, false, 50),
        ("hot50_sync", true, 50, true, 50),
        ("nobase_sync_hot50", true, 50, true, u32::MAX),
    ];

    for (mode, jit_enabled, hot_threshold, sync_jit, baseline_threshold) in configs {
        let mut config = VmConfig::default();
        config.hot_threshold = hot_threshold;
        config.baseline_threshold = baseline_threshold;
        config.sync_jit = sync_jit;
        let mut realm = Realm::with_config(config)?;
        realm.set_jit_enabled(jit_enabled);

        let r1 = realm.create_realm()?;
        let r2 = realm.create_realm()?;
        attach_other_global(&mut realm, r1, r2, "other")?;

        realm.register_host_fn(
            "hostFail",
            Box::new(|_vm, _args| Err(EcmaError::TypeError("host boom".into()))),
        )?;
        let host_fail = realm.eval_in_realm(RealmId::ROOT, "hostFail")?;
        let r2_global = realm.realm_global(r2).and_then(JsValue::as_handle).unwrap();
        realm.define_property(
            r2_global,
            "hostFail",
            host_fail,
            PropertyAttributes::DATA_DEFAULT,
        )?;

        realm.eval_in_realm(
            r2,
            r#"
            function idArray(x) { return Array.isArray(x) ? Array : null; }
            function throwErr() { throw new TypeError("r2"); }
            function* gen() {
                yield Array;
                yield Array;
            }
            async function asyncFn() {
                await Promise.resolve();
                return Array;
            }
            function callHostFail() { return hostFail(); }
            "#,
        )?;

        let full_src = r#"
            function sameRealm(n) { return n + 1; }
            let acc = 0;
            for (let i = 0; i < 120; i++) {
                acc += sameRealm(i);
                if (other.idArray([]) !== other.Array) throw new Error("callee realm wrong");
                if (Array === other.Array) throw new Error("caller realm leaked");
            }
            let caught = false;
            try { other.throwErr(); } catch (e) { caught = (e instanceof other.TypeError); }
            if (!caught) throw new Error("throw realm mismatch");
            if (Array === other.Array) throw new Error("post-throw caller realm corrupted");

            const g = other.gen();
            if (g.next().value !== other.Array) throw new Error("gen yield 1 wrong");
            if (Array === other.Array) throw new Error("post-yield 1 caller realm corrupted");
            if (g.next().value !== other.Array) throw new Error("gen yield 2 wrong");
            if (Array === other.Array) throw new Error("post-yield 2 caller realm corrupted");

            let hostErrCaught = false;
            try { other.callHostFail(); } catch (e) { hostErrCaught = true; }
            if (!hostErrCaught) throw new Error("host error missing");
            if (Array === other.Array) throw new Error("post-host-error caller realm corrupted");

            let asyncOk = false;
            other.asyncFn().then(A => { asyncOk = (A === other.Array); });
            acc > 0
            "#;
        let ok = realm.eval_in_realm(r1, full_src)?;
        assert_eq!(realm.format_value(ok), "true", "mode={mode}");
        realm.drain_microtasks()?;
        let async_ok = realm.eval_in_realm(r1, "asyncOk && Array !== other.Array")?;
        assert_eq!(realm.format_value(async_ok), "true", "mode={mode}");
    }
    Ok(())
}

#[test]
fn builtin_results_and_get_function_realm() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let r1 = realm.create_realm()?;
    let r2 = realm.create_realm()?;
    attach_other_global(&mut realm, r1, r2, "other")?;

    realm.eval_in_realm(
        r2,
        r#"
        function otherFn() {}
        otherFn.prototype = 42;
        "#,
    )?;

    let ok = realm.eval_in_realm(
        r1,
        r#"
        const a = new other.Array();
        const b = Reflect.construct(Array, [], other.otherFn);
        [
            Object.getPrototypeOf(a) === other.Array.prototype,
            Object.getPrototypeOf(a) !== Array.prototype,
            Object.getPrototypeOf(b) === other.Array.prototype,
            Object.getPrototypeOf(b) !== Array.prototype,
        ].every(Boolean)
        "#,
    )?;
    assert_eq!(realm.format_value(ok), "true");
    Ok(())
}

#[test]
fn array_species_create_cross_realm() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let r1 = realm.create_realm()?;
    let r2 = realm.create_realm()?;
    attach_other_global(&mut realm, r1, r2, "other")?;

    let ok = realm.eval_in_realm(
        r1,
        r#"
        const otherArr = new other.Array(1, 2, 3);
        const s = Array.prototype.slice.call(otherArr);
        const m = Array.prototype.map.call(otherArr, x => x * 2);
        const f = Array.prototype.filter.call(otherArr, x => x > 1);
        [
            Object.getPrototypeOf(s) === Array.prototype,
            Object.getPrototypeOf(m) === Array.prototype,
            Object.getPrototypeOf(f) === Array.prototype,
            Object.getPrototypeOf(otherArr.slice()) === other.Array.prototype,
            Object.getPrototypeOf(otherArr.map(x => x * 2)) === other.Array.prototype,
            Object.getPrototypeOf(otherArr.filter(x => x > 1)) === other.Array.prototype,
        ].every(Boolean)
        "#,
    )?;
    assert_eq!(realm.format_value(ok), "true");
    Ok(())
}

#[test]
fn cross_realm_is_array_slots_symbols_instanceof() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let r1 = realm.create_realm()?;
    let r2 = realm.create_realm()?;
    attach_other_global(&mut realm, r1, r2, "other")?;

    let ok = realm.eval_in_realm(
        r1,
        r#"
        const otherArr = new other.Array(1, 2);
        const otherMap = new other.Map();
        otherMap.set("k", 99);
        [
            Array.isArray(otherArr) === true,
            Map.prototype.get.call(otherMap, "k") === 99,
            Symbol.for("x") === other.Symbol.for("x"),
            (otherArr instanceof Array) === false,
            (otherArr instanceof other.Array) === true,
        ].every(Boolean)
        "#,
    )?;
    assert_eq!(realm.format_value(ok), "true");
    Ok(())
}

#[test]
fn microtask_and_thrown_error_realm() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let r1 = realm.create_realm()?;
    let r2 = realm.create_realm()?;
    attach_other_global(&mut realm, r1, r2, "other")?;

    realm.eval_in_realm(
        r2,
        r#"
        var seenArray = null;
        function handler() { seenArray = Array; }
        function boom() { null.x; }
        "#,
    )?;

    realm.eval_in_realm(
        r1,
        r#"
        Promise.resolve().then(other.handler);
        var errCheck = false;
        try {
            other.boom();
        } catch (e) {
            errCheck = (e instanceof other.TypeError) && !(e instanceof TypeError);
        }
        "#,
    )?;
    realm.drain_microtasks()?;

    let ok = realm.eval_in_realm(r1, "errCheck && other.seenArray === other.Array")?;
    assert_eq!(realm.format_value(ok), "true");
    Ok(())
}

#[test]
fn sloppy_this_function_ctor_indirect_eval_use_callee_realm() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let r1 = realm.create_realm()?;
    let r2 = realm.create_realm()?;
    attach_other_global(&mut realm, r1, r2, "other")?;

    realm.eval_in_realm(r2, "function sloppyThis() { return this; }")?;

    let ok = realm.eval_in_realm(
        r1,
        r#"
        const f = other.Function("return Array");
        const indirect = (0, other.eval)("Array");
        [
            other.sloppyThis() === other,
            f() === other.Array,
            f() !== Array,
            indirect === other.Array,
            indirect !== Array,
        ].every(Boolean)
        "#,
    )?;
    assert_eq!(realm.format_value(ok), "true");
    Ok(())
}

#[test]
fn shared_script_cache_two_realms_alternating() -> EcmaResult<()> {
    let configs = [
        ("interp", false, 10_000, false, 10_000),
        ("default_jit", true, 200, false, 50),
        ("hot50_sync", true, 50, true, 50),
        ("nobase_sync_hot50", true, 50, true, u32::MAX),
    ];

    let script = r#"
        var g = (typeof g === "number") ? g + 1 : 1;
        function helper(a) { return a.x + g; }
        function run() {
            const lit = { x: 10 };
            const arr = [1, 2, 3];
            let sum = 0;
            for (const v of arr) sum += v;
            return [
                helper(lit),
                sum,
                Object.getPrototypeOf(lit) === Object.prototype,
                Object.getPrototypeOf(arr) === Array.prototype,
                Array.isArray(arr),
            ];
        }
        run();
    "#;

    for (mode, jit_enabled, hot_threshold, sync_jit, baseline_threshold) in configs {
        let mut config = VmConfig::default();
        config.hot_threshold = hot_threshold;
        config.baseline_threshold = baseline_threshold;
        config.sync_jit = sync_jit;
        let mut realm = Realm::with_config(config)?;
        realm.set_jit_enabled(jit_enabled);
        let r1 = realm.create_realm()?;
        let r2 = realm.create_realm()?;

        for i in 1..=60u32 {
            let a = realm.eval_in_realm(r1, script)?;
            let b = realm.eval_in_realm(r2, script)?;
            let expected = format!("{},6,true,true,true", 10 + i);
            assert_eq!(realm.format_value(a), expected, "mode={mode} r1 iter={i}");
            assert_eq!(realm.format_value(b), expected, "mode={mode} r2 iter={i}");
        }
    }
    Ok(())
}

#[test]
fn host_fn_sees_own_realm_and_realm_data() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let r1 = realm.create_realm()?;
    let r2 = realm.create_realm()?;
    attach_other_global(&mut realm, r1, r2, "other")?;

    assert!(realm.set_realm_data::<u32>(r1, 101));
    assert!(realm.set_realm_data::<u32>(r2, 202));
    assert_eq!(realm.realm_data::<u32>(r1).copied(), Some(101));
    assert_eq!(realm.realm_data::<u32>(r2).copied(), Some(202));

    realm.with_realm(r2, |vm| {
        vm.register_host_fn(
            "whoAmI",
            Box::new(move |vm, _args| {
                assert_eq!(vm.current_realm(), r2);
                let id = vm
                    .realm_data::<u32>(vm.current_realm())
                    .copied()
                    .unwrap_or(0);
                Ok(JsValue::from_f64(id as f64))
            }),
        )
    })?;

    let val = realm.eval_in_realm(r1, "other.whoAmI()")?;
    assert_eq!(realm.format_value(val), "202");
    assert_eq!(realm.current_realm(), RealmId::ROOT);
    Ok(())
}

#[test]
fn global_proxy_identity_and_navigation() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let r1 = realm.create_realm()?;
    let r2 = realm.create_realm()?;

    let proxy = realm.global_proxy(r1)?;
    let proxy_handle = proxy.as_handle().expect("global proxy handle");
    let r1_global = realm.realm_global(r1).and_then(JsValue::as_handle).unwrap();
    realm.define_property(r1_global, "win", proxy, PropertyAttributes::DATA_DEFAULT)?;

    realm.eval_in_realm(
        r1,
        r#"
        var doc = "first";
        function oldClosure() { return doc; }
        "#,
    )?;
    let saved_closure = realm.eval_in_realm(r1, "oldClosure")?;

    realm.eval_in_realm(r2, r#"var doc = "second";"#)?;
    realm.navigate_global_proxy(proxy, r2)?;

    let after_proxy = realm.global_proxy(r2)?;
    assert_eq!(after_proxy.as_handle(), Some(proxy_handle));

    let r2_global = realm.realm_global(r2).and_then(JsValue::as_handle).unwrap();
    realm.define_property(
        r2_global,
        "win",
        after_proxy,
        PropertyAttributes::DATA_DEFAULT,
    )?;
    realm.define_property(
        r2_global,
        "oldClosure",
        saved_closure,
        PropertyAttributes::DATA_DEFAULT,
    )?;

    let ok = realm.eval_in_realm(r2, r#"win.doc === "second" && oldClosure() === "first""#)?;
    assert_eq!(realm.format_value(ok), "true");
    Ok(())
}

#[test]
fn dropped_realm_lifetime_and_generation() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let root_global = realm
        .realm_global(RealmId::ROOT)
        .and_then(JsValue::as_handle)
        .unwrap();
    let r1 = realm.create_realm()?;

    realm.eval_in_realm(
        r1,
        r#"
        var secret = 12345;
        function leaked() { return secret; }
        "#,
    )?;
    let leaked = realm.eval_in_realm(r1, "leaked")?;
    realm.define_property(
        root_global,
        "leaked",
        leaked,
        PropertyAttributes::DATA_DEFAULT,
    )?;

    assert!(realm.drop_realm(r1));
    assert!(realm.realm_global(r1).is_none());
    assert!(realm.eval_in_realm(r1, "1").is_err());

    // Detached closure keeps its old realm alive and working.
    let val = realm.eval("leaked()")?;
    assert_eq!(realm.format_value(val), "12345");

    // Re-allocating a realm after clearing the closure must advance generation so stale r1 fails.
    realm.eval("leaked = null;")?;
    let _ = realm.collect_garbage();
    let r2 = realm.create_realm()?;
    assert_ne!(r1, r2);
    assert_eq!(
        r2.index(),
        r1.index(),
        "dropped realm slot should be reclaimed by full GC"
    );
    assert!(
        r2.generation() > r1.generation(),
        "reused slot must advance generation"
    );
    assert!(realm.realm_global(r1).is_none());
    assert!(realm.eval_in_realm(r1, "1").is_err());
    Ok(())
}

#[test]
fn thousand_realm_cycles_return_memory_and_slots() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let script = "let x = 1; const a = [x, x + 1, x + 2]; a.reduce((s, v) => s + v, 0)";

    // Warm up script cache once.
    let warm = realm.create_realm()?;
    let wv = realm.eval_in_realm(warm, script)?;
    assert_eq!(realm.format_value(wv), "6");
    assert!(realm.drop_realm(warm));
    let _ = realm.collect_garbage();

    let baseline_live = realm.live_bytes();
    let baseline_code = realm.memory_breakdown().compiled_code_bytes;

    for _ in 0..1000 {
        let r = realm.create_realm()?;
        let v = realm.eval_in_realm(r, script)?;
        assert_eq!(realm.format_value(v), "6");
        assert!(realm.drop_realm(r));
    }
    let _ = realm.collect_garbage();

    let after_live = realm.live_bytes();
    let after_code = realm.memory_breakdown().compiled_code_bytes;

    let r_last = realm.create_realm()?;
    assert!(
        r_last.index() <= 4,
        "realm slots grew instead of reusing freed slots: r_last.index()={}",
        r_last.index()
    );
    assert!(realm.drop_realm(r_last));
    assert!(
        after_live <= baseline_live + 256 * 1024,
        "live bytes grew too much: baseline={baseline_live} after={after_live}"
    );
    assert!(
        after_code <= baseline_code + 256 * 1024,
        "code bytes grew too much: baseline={baseline_code} after={after_code}"
    );
    Ok(())
}

#[test]
fn native_function_sees_the_realm_that_called_it() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let r1 = realm.create_realm()?;
    let r2 = realm.create_realm()?;
    attach_other_global(&mut realm, r1, r2, "other")?;
    let name = move |id: RealmId| match id {
        id if id == r1 => 1.0,
        id if id == r2 => 2.0,
        _ => 0.0,
    };
    realm.with_realm(r2, |vm| {
        vm.register_host_fn(
            "caller",
            Box::new(move |vm, _args| Ok(JsValue::from_f64(name(vm.caller_realm())))),
        )?;
        vm.register_host_fn(
            "callBack",
            Box::new(|vm, args| {
                let cb = args.first().copied().unwrap_or_else(JsValue::undefined);
                vm.call_value(cb, JsValue::undefined(), &[])
            }),
        )?;
        vm.eval_source(
            "function viaScript() { return caller(); }
             function viaCallback() { return callBack(() => caller()); }
             function viaBuiltin() { return [0].map(() => caller())[0]; }",
        )
    })?;

    for (source, expected) in [
        ("other.caller()", "1"),
        ("Reflect.apply(other.caller, undefined, [])", "1"),
        ("other.viaScript()", "2"),
        ("other.viaCallback()", "2"),
        ("other.viaBuiltin()", "2"),
        ("other.viaScript(); other.caller()", "1"),
        ("other.callBack(() => other.caller())", "1"),
        // The callback belongs to the other realm, so its own call is a local one.
        ("other.callBack(other.viaScript)", "2"),
        (
            "let hits = 0; for (let i = 0; i < 20000; i++) hits += other.caller() === 1; hits",
            "20000",
        ),
        (
            "let own = 0; for (let i = 0; i < 20000; i++) own += other.viaScript() === 2; own",
            "20000",
        ),
    ] {
        let val = realm.eval_in_realm(r1, source)?;
        assert_eq!(realm.format_value(val), expected, "{source}");
    }
    let own = realm.eval_in_realm(r2, "caller()")?;
    assert_eq!(realm.format_value(own), "2");
    Ok(())
}

#[test]
fn with_realm_restores_the_caller_realm() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let r1 = realm.create_realm()?;
    let r2 = realm.create_realm()?;
    attach_other_global(&mut realm, r1, r2, "other")?;
    realm.with_realm(r2, |vm| {
        vm.register_host_fn(
            "callerSurvives",
            Box::new(move |vm, _args| {
                let before = vm.caller_realm();
                vm.with_realm(RealmId::ROOT, |vm| vm.eval_source("1 + 1"))?;
                let same = vm.caller_realm() == before && before == r1;
                Ok(JsValue::from_bool(same && vm.current_realm() == r2))
            }),
        )
    })?;
    let kept = realm.eval_in_realm(r1, "other.callerSurvives()")?;
    assert_eq!(kept.as_bool(), Some(true));
    Ok(())
}

#[test]
fn retained_realm_runs_until_nothing_refers_to_it() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let child = realm.create_realm()?;
    let next = realm.eval_in_realm(child, "var n = 1; function next() { return ++n; } next")?;
    realm.vm_mut().set_global("next", next);
    assert!(realm.drop_realm(child));
    realm.collect_garbage();

    let vm = realm.vm_mut();
    assert!(vm.with_realm(child, |_| Ok(())).is_err());
    let n = vm.with_retained_realm(child, |vm| {
        assert_eq!(vm.current_realm(), child);
        vm.eval_source("n + next()")
    })?;
    assert_eq!(n.as_number(), Some(3.0));
    assert_eq!(vm.current_realm(), RealmId::ROOT);

    vm.set_global("next", JsValue::undefined());
    realm.collect_garbage();
    realm.collect_garbage();
    let gone = realm.vm_mut().with_retained_realm(child, |_| Ok(()));
    assert!(gone.is_err(), "a reclaimed realm must not run");
    Ok(())
}
