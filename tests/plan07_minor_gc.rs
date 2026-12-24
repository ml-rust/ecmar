//! Stress tests and timing checks for Plan 07 §6 item D4 dirty minor-GC root tables.

use ecmar::{EcmaResult, JsValue, Realm};

fn new_verified_realm() -> EcmaResult<Realm> {
    let mut realm = Realm::new()?;
    #[cfg(feature = "gc-verify-edges")]
    realm.set_verify_minor_gc_edges(true);
    Ok(realm)
}

#[test]
fn minor_gc_stress_proto_str_cache() -> EcmaResult<()> {
    let mut realm = new_verified_realm()?;
    let script = r#"(() => {
        const fns = [];
        for (let i = 0; i < 600; i++) {
            const k = "const_payload_" + i + "_tail_" + (i * 7);
            fns.push(new Function("return '" + k + "';"));
        }
        let ok = true;
        // Call newly compiled functions in waves so their proto_str_cache rows get fresh young strings.
        for (let i = 0; i < fns.length; i++) {
            const expected = "const_payload_" + i + "_tail_" + (i * 7);
            if (fns[i]() !== expected) {
                ok = false;
                break;
            }
            if ((i & 15) === 15) {
                // Allocate nursery garbage between batches.
                let junk = [];
                for (let j = 0; j < 128; j++) {
                    junk.push({ a: j, b: "junk_" + i + "_" + j });
                }
            }
        }
        globalThis.__d4_fns = fns;
        return ok;
    })()"#;
    let first = realm.eval(script)?;
    assert_eq!(first, JsValue::from_bool(true));

    // Trigger repeated minor GCs interleaved with nursery churn and full GCs.
    for round in 0..80 {
        let churn = format!(
            "(() => {{ let acc = []; for (let j = 0; j < 200; j++) acc.push({{ r: {round}, j }}); return acc.length; }})()"
        );
        let _ = realm.eval(&churn)?;
        let _ = realm.vm_mut().minor_gc_profile_once();
        if round % 20 == 19 {
            let _ = realm.vm_mut().collect_garbage();
        }
    }

    let check = r#"(() => {
        let ok = true;
        const fns = globalThis.__d4_fns;
        for (let i = 0; i < fns.length; i++) {
            const expected = "const_payload_" + i + "_tail_" + (i * 7);
            if (fns[i]() !== expected) {
                ok = false;
                break;
            }
        }
        return ok;
    })()"#;
    assert_eq!(realm.eval(check)?, JsValue::from_bool(true));
    Ok(())
}

#[test]
fn minor_gc_stress_native_props() -> EcmaResult<()> {
    let mut realm = new_verified_realm()?;
    let setup = r#"
        function base(a, b) { return a + b; }
        const natives = [];
        for (let i = 0; i < 600; i++) {
            const b = base.bind({ v: i }, i);
            b["k_" + i] = { id: i, tag: "np_" + i };
            natives.push(b);
        }
        Function.prototype.__d4_fn_tag = { origin: "fn_proto", n: 42 };
        Array.prototype.__d4_arr_tag = { origin: "arr_proto", n: 99 };
        globalThis.__d4_natives = natives;
        natives.length
    "#;
    assert_eq!(realm.eval(setup)?, JsValue::from_int(600));

    for round in 0..80 {
        let update = format!(
            r#"(() => {{
                const arr = globalThis.__d4_natives;
                for (let j = 0; j < 20; j++) {{
                    const idx = ({round} * 17 + j * 13) % arr.length;
                    arr[idx]["fresh_" + ({round} % 5)] = {{ r: {round}, idx, s: "s_" + {round} + "_" + j }};
                }}
                let tmp = [];
                for (let k = 0; k < 150; k++) tmp.push([k, "tmp_" + k]);
                return tmp.length;
            }})()"#
        );
        let _ = realm.eval(&update)?;
        let _ = realm.vm_mut().minor_gc_profile_once();
        if round % 20 == 19 {
            let _ = realm.vm_mut().collect_garbage();
        }
    }

    let check = r#"
        let ok = Function.prototype.__d4_fn_tag.origin === "fn_proto"
            && Function.prototype.__d4_fn_tag.n === 42
            && Array.prototype.__d4_arr_tag.origin === "arr_proto"
            && Array.prototype.__d4_arr_tag.n === 99;
        const arr = globalThis.__d4_natives;
        for (let i = 0; i < arr.length && ok; i++) {
            const p = arr[i]["k_" + i];
            if (!p || p.id !== i || p.tag !== "np_" + i) {
                ok = false;
            }
        }
        ok
    "#;
    assert_eq!(realm.eval(check)?, JsValue::from_bool(true));
    Ok(())
}

#[test]
fn minor_gc_stress_natives_and_bound_closures() -> EcmaResult<()> {
    let mut realm = new_verified_realm()?;
    let setup = r#"
        function combine(a, b, c) {
            return this.base + ":" + a.v + ":" + b.v + ":" + c;
        }
        const boundList = [];
        const resolvers = [];
        const promises = [];
        for (let i = 0; i < 400; i++) {
            const thisObj = { base: "t_" + i };
            const arg1 = { v: i * 2 };
            const arg2 = { v: i * 3 };
            boundList.push(combine.bind(thisObj, arg1, arg2));
            let res;
            const p = new Promise((resolve, _reject) => { res = resolve; });
            promises.push(p);
            resolvers.push(res);
        }
        globalThis.__d4_bound = boundList;
        globalThis.__d4_resolvers = resolvers;
        globalThis.__d4_promises = promises;
        globalThis.__d4_resolved_count = 0;
        for (let i = 0; i < promises.length; i++) {
            const expected = "p_" + i;
            promises[i].then((val) => {
                if (val === expected) {
                    globalThis.__d4_resolved_count++;
                }
            });
        }
        boundList.length
    "#;
    assert_eq!(realm.eval(setup)?, JsValue::from_int(400));

    for round in 0..80 {
        let churn = format!(
            r#"(() => {{
                if ({round} >= 10 && {round} < 50) {{
                    const start = ({round} - 10) * 10;
                    for (let j = 0; j < 10; j++) {{
                        const idx = start + j;
                        globalThis.__d4_resolvers[idx]("p_" + idx);
                    }}
                }}
                let junk = [];
                for (let k = 0; k < 150; k++) junk.push({{ k, r: {round} }});
                return junk.length;
            }})()"#
        );
        let _ = realm.eval(&churn)?;
        let _ = realm.vm_mut().minor_gc_profile_once();
        if round % 20 == 19 {
            let _ = realm.vm_mut().collect_garbage();
        }
    }

    realm.drain_microtasks()?;
    let check = r#"(() => {
        let ok = globalThis.__d4_resolved_count === 400;
        const arr = globalThis.__d4_bound;
        for (let i = 0; i < arr.length && ok; i++) {
            const expected = "t_" + i + ":" + (i * 2) + ":" + (i * 3) + ":end";
            if (arr[i]("end") !== expected) {
                ok = false;
            }
        }
        return ok;
    })()"#;
    assert_eq!(realm.eval(check)?, JsValue::from_bool(true));
    Ok(())
}

#[test]
fn minor_gc_stays_fast_with_many_live_functions() -> EcmaResult<()> {
    let mut realm = new_verified_realm()?;
    let setup = r#"
        function target(x) { return this.offset + x; }
        const fns = [];
        const bound = [];
        for (let i = 0; i < 10000; i++) {
            const f = new Function("return 'fn_str_" + i + "';");
            f();
            fns.push(f);
            const b = target.bind({ offset: i }, i);
            b.tag = { i };
            bound.push(b);
        }
        globalThis.__d4_live_fns = fns;
        globalThis.__d4_live_bound = bound;
        fns.length
    "#;
    assert_eq!(realm.eval(setup)?, JsValue::from_int(10000));

    // Promote everything to old gen so subsequent minor GCs see 10k clean old functions/natives.
    let _ = realm.vm_mut().collect_garbage();

    let mut total_samples_ns = Vec::with_capacity(50);
    let mut roots_samples_ns = Vec::with_capacity(50);
    let mut collect_samples_ns = Vec::with_capacity(50);
    let mut finish_samples_ns = Vec::with_capacity(50);
    let mut dirty_seen_max = 0usize;

    for round in 0..50 {
        let churn = format!(
            "(() => {{ let a = []; for (let j = 0; j < 2000; j++) a.push({{ r: {round}, j }}); return a.length; }})()"
        );
        let _ = realm.eval(&churn)?;
        if let Some(profile) = realm.vm_mut().minor_gc_profile_once() {
            total_samples_ns.push(profile.total_ns);
            roots_samples_ns.push(profile.roots_ns);
            collect_samples_ns.push(profile.collect_ns);
            finish_samples_ns.push(profile.finish_ns);
            dirty_seen_max = dirty_seen_max
                .max(profile.dirty_str_cache_protos)
                .max(profile.dirty_native_props)
                .max(profile.dirty_native_protos)
                .max(profile.dirty_natives);
        }
    }

    assert!(
        !total_samples_ns.is_empty(),
        "expected at least one minor GC sample"
    );
    total_samples_ns.sort_unstable();
    roots_samples_ns.sort_unstable();
    collect_samples_ns.sort_unstable();
    finish_samples_ns.sort_unstable();

    let mid = total_samples_ns.len() / 2;
    let med_total_us = total_samples_ns[mid] as f64 / 1000.0;
    let med_roots_us = roots_samples_ns[mid] as f64 / 1000.0;
    let med_collect_us = collect_samples_ns[mid] as f64 / 1000.0;
    let med_finish_us = finish_samples_ns[mid] as f64 / 1000.0;
    eprintln!(
        "D4 minor GC (10k live fns + 10k bound natives, {} samples): median total={:.1}us roots={:.1}us collect={:.1}us finish={:.1}us dirty_max={}",
        total_samples_ns.len(),
        med_total_us,
        med_roots_us,
        med_collect_us,
        med_finish_us,
        dirty_seen_max,
    );

    assert!(
        dirty_seen_max < 100,
        "expected dirty minor-GC root lists to stay tiny, saw max {dirty_seen_max}"
    );
    Ok(())
}
