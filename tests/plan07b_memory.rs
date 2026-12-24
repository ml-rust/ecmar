//! Plan 07b checks for inline cache memory, slot transitions, and external bytes tracking.

use ecmar::{Realm, VmConfig};
use std::fmt::Write as _;

fn eval_to_string(realm: &mut Realm, src: &str) -> Result<String, String> {
    let val = realm.eval(src).map_err(|e| format!("{e:?}"))?;
    Ok(realm.format_value(val))
}

#[test]
fn cold_property_sites_stay_within_16_bytes_per_site() -> Result<(), String> {
    let mut realm = Realm::new().map_err(|e| format!("{e:?}"))?;
    let _ = realm.collect_garbage();
    let before = realm.total_ic_memory_bytes();

    let mut src = String::with_capacity(20_000 * 14 + 256);
    src.push_str("globalThis.cold = function(o, run) { if (!run) return 0; let s = 0;\n");
    for i in 0..20_000 {
        let _ = writeln!(src, "s += o.p{i};");
    }
    src.push_str("return s; }; globalThis.cold(null, false);");

    let res = eval_to_string(&mut realm, &src)?;
    assert_eq!(res, "0");

    let after = realm.total_ic_memory_bytes();
    let delta = after.saturating_sub(before);
    assert!(
        delta > 0,
        "expected cold function to allocate inline cache slots, got delta={delta}"
    );
    assert!(
        delta <= 20_000 * 16 + 4096,
        "cold property sites exceeded 16 bytes/site + overhead: delta={delta}"
    );
    Ok(())
}

fn run_ic_transition_suite(mut realm: Realm) -> Result<String, String> {
    let script = r#"
        (function() {
            // 1. Empty -> MonoOwn
            function readMono(o) { return o.x; }
            const monoObj = { x: 7, y: 1 };
            let monoSum = 0;
            for (let i = 0; i < 400; i++) monoSum += readMono(monoObj);

            // 2. MonoOwn -> Polymorphic (4 shapes -> Full)
            function readPoly(o) { return o.a + o.b; }
            const polyObjs = [
                { a: 1, b: 2 },
                { b: 3, a: 4 },
                { c: 0, a: 5, b: 6 },
                { d: 0, c: 0, b: 7, a: 8 },
            ];
            let polySum = 0;
            for (let i = 0; i < 400; i++) polySum += readPoly(polyObjs[i & 3]);

            // 3. Polymorphic -> Megamorphic (6 shapes -> Full)
            function readMega(o) { return o.v; }
            const megaObjs = [
                { v: 1 },
                { k1: 0, v: 2 },
                { k2: 0, k1: 0, v: 3 },
                { k3: 0, v: 4, k1: 0 },
                { v: 5, k4: 0 },
                { k5: 0, k6: 0, v: 6 },
            ];
            let megaSum = 0;
            for (let i = 0; i < 600; i++) megaSum += readMega(megaObjs[i % 6]);

            // 4. Prototype read (data + getter -> ProtoIcEntry + live_proto_ics)
            const protoData = { p: 11 };
            const protoGetter = {
                get g() { return this.base + 5; },
            };
            const cData = Object.create(protoData);
            const cGetter = Object.create(protoGetter);
            cGetter.base = 10;
            function readProto(o, g) { return o.p + g.g; }
            let protoSum = 0;
            for (let i = 0; i < 400; i++) protoSum += readProto(cData, cGetter);

            // 5. Prototype setter (ProtoSetterIcEntry)
            const protoSet = {
                set s(v) { this.acc += v; },
            };
            const cSet = Object.create(protoSet);
            cSet.acc = 0;
            function writeProto(o, v) { o.s = v; }
            for (let i = 1; i <= 200; i++) writeProto(cSet, i);

            // 6. Transition IC (constructor + object literal property additions)
            function Point(x, y) {
                this.x = x;
                this.y = y;
            }
            function makeLit(x, y) {
                const o = {};
                o.x = x;
                o.y = y;
                return o;
            }
            let transSum = 0;
            for (let i = 0; i < 300; i++) {
                const p = new Point(i, i + 1);
                const l = makeLit(i + 2, i + 3);
                transSum += p.x + p.y + l.x + l.y;
            }

            return [monoSum, polySum, megaSum, protoSum, cSet.acc, transSum].join(",");
        })()
    "#;
    eval_to_string(&mut realm, script)
}

#[test]
fn ic_slot_transitions_match_across_jit_nobase_nojit() -> Result<(), String> {
    let mut jit_realm = Realm::with_config(VmConfig::default()).map_err(|e| format!("{e:?}"))?;
    jit_realm.set_jit_enabled(true);
    let jit_out = run_ic_transition_suite(jit_realm)?;

    let nobase_realm = Realm::with_config(VmConfig {
        baseline_threshold: u32::MAX,
        ..VmConfig::default()
    })
    .map_err(|e| format!("{e:?}"))?;
    let nobase_out = run_ic_transition_suite(nobase_realm)?;

    let mut nojit_realm = Realm::with_config(VmConfig::default()).map_err(|e| format!("{e:?}"))?;
    nojit_realm.set_jit_enabled(false);
    let nojit_out = run_ic_transition_suite(nojit_realm)?;

    // Hand-computed:
    // monoSum  = 400 * 7 = 2800
    // polySum  = 100 * ((1+2)+(4+3)+(5+6)+(8+7)) = 100 * 36 = 3600
    // megaSum  = 100 * (1+2+3+4+5+6) = 100 * 21 = 2100
    // protoSum = 400 * (11 + 15) = 10400
    // cSet.acc = 200 * 201 / 2 = 20100
    // transSum = sum_{i=0..299} (4*i + 6) = 4 * (299*300/2) + 6 * 300 = 179400 + 1800 = 181200
    let expected = "2800,3600,2100,10400,20100,181200";
    assert_eq!(jit_out, expected, "JIT default mismatch");
    assert_eq!(nobase_out, expected, "NOBASE mismatch");
    assert_eq!(nojit_out, expected, "NOJIT mismatch");
    assert_eq!(jit_out, nobase_out);
    assert_eq!(nobase_out, nojit_out);
    Ok(())
}

#[test]
fn function_group_external_bytes_return_to_start_after_full_gc() -> Result<(), String> {
    let mut realm = Realm::with_config(VmConfig {
        max_script_cache_bytes: Some(0),
        ..VmConfig::default()
    })
    .map_err(|e| format!("{e:?}"))?;
    let _ = eval_to_string(&mut realm, "globalThis.group = null;")?;
    let _ = realm.collect_garbage();
    let mut steady_after: Option<usize> = None;

    for round in 0..3 {
        let start = realm.external_bytes();
        let create_src = format!(
            r#"
            (function() {{
                globalThis.group = [];
                const proto = {{ p: 3 }};
                const child = Object.create(proto);
                for (let i = 0; i < 16; i++) {{
                    const f = new Function(
                        "o",
                        "c",
                        "return o.a{round}_" + i + " + o.b + c.p;"
                    );
                    const o1 = {{ b: 2 }};
                    o1["a{round}_" + i] = i;
                    const o2 = {{ extra: 1, b: 4 }};
                    o2["a{round}_" + i] = i + 1;
                    f(o1, child);
                    f(o2, child);
                    globalThis.group.push(f);
                }}
                return globalThis.group.length;
            }})();
            "#
        );
        let len = eval_to_string(&mut realm, &create_src)?;
        assert_eq!(len, "16");

        let alive = realm.external_bytes();
        assert!(
            alive > start,
            "round {round}: expected external_bytes to grow while group is live (start={start}, alive={alive})"
        );

        let _ = eval_to_string(&mut realm, "globalThis.group = null;")?;
        let _ = realm.collect_garbage();
        let after = realm.external_bytes();
        let vcells = realm.validity_cell_bytes();
        assert_eq!(
            after.saturating_sub(vcells),
            0,
            "round {round}: function proto external_bytes did not return to 0 after full GC (after={after}, vcells={vcells})"
        );
        if let Some(prev) = steady_after {
            assert_eq!(
                after, prev,
                "round {round}: external_bytes (including validity cells) grew after warm round (prev={prev}, after={after}, vcells={vcells})"
            );
        } else {
            steady_after = Some(after);
        }
    }
    Ok(())
}

#[test]
fn large_function_delta_external_bytes_return_to_start_after_full_gc() -> Result<(), String> {
    let mut realm = Realm::with_config(VmConfig {
        max_script_cache_bytes: Some(0),
        ..VmConfig::default()
    })
    .map_err(|e| format!("{e:?}"))?;
    let _ = eval_to_string(&mut realm, "globalThis.largeFn = null;")?;
    let _ = realm.collect_garbage();
    let start = realm.external_bytes();

    // Build a large function exercising:
    // - many own-property IC sites (inline MonoOwn -> boxed Full)
    // - prototype IC (lazy live_proto_ics allocation)
    // - prototype setter IC
    // - shape-transition IC
    // - index_feedback vector growth
    let mut body = String::with_capacity(1_000 * 24 + 512);
    body.push_str(
        "let s = 0;\n\
         s += protoObj.protoProp;\n\
         setterObj.acc = 1;\n\
         const fresh = {}; fresh.t0 = 1; fresh.t1 = 2; s += fresh.t0 + fresh.t1;\n\
         s += arr[0];\n",
    );
    for i in 0..500 {
        let _ = writeln!(body, "s += o.p{i};");
    }
    body.push_str("return s;");

    let mut o1 = String::from("{");
    let mut o2 = String::from("{ extra: 1, ");
    for i in 0..500 {
        let _ = write!(o1, "p{i}: 1,");
        let _ = write!(o2, "p{i}: 2,");
    }
    o1.push('}');
    o2.push('}');

    let src = format!(
        r#"
        (function() {{
            const base = {{ protoProp: 5 }};
            const protoObj = Object.create(base);
            const setterObj = {{ _v: 0, set acc(v) {{ this._v = v; }} }};
            const arr = [1, 2, 3];
            const o1 = {o1};
            const o2 = {o2};
            globalThis.largeFn = function(o, protoObj, setterObj, arr) {{
                {body}
            }};
            const r1 = globalThis.largeFn(o1, protoObj, setterObj, arr);
            const r2 = globalThis.largeFn(o2, protoObj, setterObj, arr);
            return r1 + "," + r2 + "," + setterObj._v;
        }})();
        "#
    );
    let out = eval_to_string(&mut realm, &src)?;
    assert_eq!(out, "509,1009,1");

    // Full GC while live triggers debug_audit_external_bytes against the running totals.
    let _ = realm.collect_garbage();
    let alive = realm.external_bytes();
    assert!(
        alive > start,
        "expected external_bytes to grow while largeFn is live (start={start}, alive={alive})"
    );

    let _ = eval_to_string(&mut realm, "globalThis.largeFn = null;")?;
    let _ = realm.collect_garbage();
    let after = realm.external_bytes();
    assert_eq!(
        after, start,
        "external_bytes did not return to start after full GC (start={start}, after={after})"
    );
    Ok(())
}
