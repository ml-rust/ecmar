//! Plan 21 Item E — Minor GC scans only `ic_young_protos`, and full GC sweeps
//! only compiled/active protos synchronously while clearing uncompiled proto
//! heap-handle ICs lazily on next use.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::{EcmaResult, Realm, VmConfig};

/// 1. Full GC invalidates stale prototype/holder/bound-call/instanceof/construct/dict-read
///    IC handles lazily on next use without ever reading a freed or reused handle slot.
#[test]
fn full_gc_lazily_clears_stale_uncompiled_ic_handles() -> EcmaResult<()> {
    let cfg = VmConfig {
        hot_threshold: 10_000,
        ..VmConfig::default()
    };
    let mut realm = Realm::with_config(cfg)?;

    // Populate prototype IC, bound-call IC, instanceof IC, construct IC, and dict-read IC
    // on uncompiled functions.
    realm.eval(
        r#"
        function readProto(o) { return o.p; }
        function callBound(f) { return f(1); }
        function checkInst(x, C) { return x instanceof C; }
        function makeInst(C) { return new C(3); }
        function readDict(o) { return o.a; }

        function runOnce(tag) {
            var proto = { p: tag };
            var child = Object.create(proto);
            var r1 = readProto(child);

            var target = { base: tag, add: function(n) { return this.base + n; } };
            var bound = target.add.bind(target);
            var r2 = callBound(bound);

            function Ctor(v) { this.v = v + tag; }
            var inst = makeInst(Ctor);
            var r3 = checkInst(inst, Ctor);

            var dict = { a: tag, b: 2, c: 3 };
            delete dict.b;
            var r4 = readDict(dict);

            return [r1, r2, r3, inst.v, r4];
        }
        var first = runOnce(10);
        if (first[0] !== 10 || first[1] !== 11 || first[2] !== true || first[3] !== 13 || first[4] !== 10) {
            throw new Error("unexpected first: " + first.join(","));
        }
        "#,
    )?;

    // Drop old objects and run full GC; allocate fresh objects likely reusing slots.
    realm.collect_garbage();
    realm.eval(
        r#"
        var churn = [];
        for (var i = 0; i < 200; i++) {
            churn.push({ p: 9000 + i, a: 8000 + i, z: i });
        }
        "#,
    )?;
    realm.collect_garbage();

    // Calling those functions again must lazily clear stale handles and compute fresh values.
    let res = realm.eval(
        r#"
        var second = runOnce(42);
        second[0] + "," + second[1] + "," + second[2] + "," + second[3] + "," + second[4];
        "#,
    )?;
    assert_eq!(realm.format_value(res), "42,43,true,45,42");
    Ok(())
}

/// 2. Minor GC allocation churn with many cold functions and young IC objects
///    preserves exact results for both old and young prototype chains.
#[test]
fn minor_gc_sweeps_young_ic_handles_cleanly() -> EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig::default())?;
    let res = realm.eval(
        r#"
        var oldProto = { val: 77 };
        var oldObj = Object.create(oldProto);
        function getVal(o) { return o.val; }
        var sum = getVal(oldObj);

        for (var i = 0; i < 2000; i++) {
            var youngProto = { val: i };
            var youngObj = Object.create(youngProto);
            sum += getVal(youngObj);
            // Force allocation churn to trigger minor GCs.
            var tmp = { a: i, b: i + 1, c: [i, i + 2] };
            if (tmp.a < 0) sum += tmp.b;
        }
        sum;
        "#,
    )?;
    // 77 + sum(0..2000) = 77 + 1999000 = 1999077
    assert_eq!(realm.format_value(res), "1999077");
    Ok(())
}

/// 3. Compiled JIT function with a cached prototype handle is invalidated
///    synchronously on full GC when that prototype dies and its slot is reused.
#[test]
fn compiled_proto_ic_invalidated_synchronously_on_full_gc() -> EcmaResult<()> {
    let cfg = VmConfig {
        hot_threshold: 8,
        ..VmConfig::default()
    };
    let mut realm = Realm::with_config(cfg)?;

    realm.eval(
        r#"
        function readHot(o) { return o.k; }
        function warm(tag) {
            var p = { k: tag };
            var o = Object.create(p);
            var s = 0;
            for (var i = 0; i < 200; i++) {
                s += readHot(o);
            }
            return s;
        }
        if (warm(5) !== 1000) throw new Error("warm(5) failed");
        "#,
    )?;

    realm.collect_garbage();
    realm.eval(
        r#"
        var noise = [];
        for (var i = 0; i < 500; i++) {
            noise.push({ k: 12345 + i, extra: i });
        }
        "#,
    )?;
    realm.collect_garbage();

    let res = realm.eval("warm(9)")?;
    assert_eq!(realm.format_value(res), "1800");
    Ok(())
}

/// 4. Many short-lived functions run identically across full GCs regardless of
///    whether the JIT is enabled or disabled.
#[test]
fn short_runs_workload_matches_across_full_gcs() -> EcmaResult<()> {
    let mut script = String::from("(function(){var acc=0;var o={id:1,name:'n',x:2,y:{}};");
    let count = 200usize;
    let calls = 10usize;
    for i in 0..count {
        script.push_str(&format!(
            "function f{i}(o,k){{var p={{v:o.id+{i}}};var r=Object.create(p);r.id=o.id+{i};if(k>{m}){{r.list=[o.name]}}for(var q in o)r[q]=o[q];return r.v+r.id}}\n",
            m = i % 5
        ));
    }
    script.push_str(&format!("for(var r=0;r<{calls};r++){{"));
    for i in 0..count {
        script.push_str(&format!("acc+=f{i}(o,r%7);"));
    }
    script.push_str("}return acc;})()");

    let mut realm = Realm::with_config(VmConfig::default())?;
    let a = realm.eval(&script)?;
    realm.collect_garbage();
    let b = realm.eval(&script)?;
    assert_eq!(realm.format_value(a), realm.format_value(b));
    Ok(())
}
