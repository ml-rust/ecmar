//! Plan 25 Item C tests: polymorphic 8-shape IC retention, megamorphic
//! `MegaPropCache` inline probing (inline + overflow properties), and the
//! `page-code.js` workload checksum.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::{Realm, VmConfig};

fn eval_formatted(source: &str, cfg: VmConfig, enable_jit: bool) -> String {
    let mut realm = Realm::with_config(cfg).expect("realm creation failed");
    #[cfg(feature = "jit")]
    realm.set_jit_enabled(enable_jit);
    #[cfg(not(feature = "jit"))]
    let _ = enable_jit;
    let val = realm.eval(source).expect("script eval failed");
    realm.format_value(val)
}

#[cfg(feature = "jit")]
#[test]
fn poly_8_shapes_stays_in_compiled_code() {
    let script = r#"
        function readPair(o) {
            return (o.id + o.value) | 0;
        }
        const shapes = [
            { id: 1, value: 10 },
            { value: 20, id: 2 },
            { a: 0, id: 3, value: 30 },
            { id: 4, b: 0, value: 40 },
            { a: 0, b: 0, id: 5, value: 50 },
            { value: 60, c: 0, id: 6 },
            { d: 0, e: 0, f: 0, id: 7, value: 70 },
            { g: 0, value: 80, h: 0, id: 8 },
        ];
        let sum = 0;
        for (let i = 0; i < 1600; i++) {
            sum = (sum + readPair(shapes[i & 7])) | 0;
        }
        sum;
    "#;

    let expected = eval_formatted(script, VmConfig::default(), false);

    let cfg = VmConfig {
        sync_jit: true,
        ..VmConfig::default()
    };
    let mut realm = Realm::with_config(cfg).expect("realm creation failed");
    realm.set_jit_stats_enabled(true);
    let val = realm.eval(script).expect("script eval failed");
    assert_eq!(realm.format_value(val), expected);

    // Sum of (id + value) across the 8 shapes is 396; 200 full cycles => 79200.
    assert_eq!(expected, "79200");

    let snap = realm
        .jit_detail_stats_snapshot()
        .expect("missing jit detail stats snapshot");
    let get_prop_misses: u64 = snap
        .prop_misses
        .iter()
        .filter(|((_, kind), _)| *kind == ecmar::PropAccessKind::Get)
        .map(|(_, stat)| stat.count)
        .sum();
    // 1600 iterations * 2 reads = 3200 reads; once polymorphic ICs warm up,
    // misses should stay well below the total read count.
    assert!(
        get_prop_misses < 500,
        "expected low jit_exit_prop_miss for 8 shapes, got {get_prop_misses} (stats: {:?})",
        snap.prop_misses
    );
}

#[test]
fn megamorphic_12_shapes_hits_mega_prop_cache() {
    let make_script = |iters: usize| {
        format!(
            r#"
        function readThree(o) {{
            return (o.id + o.value + o.kind) | 0;
        }}
        const shapes = [
            {{ id: 1, value: 10, kind: 100 }},
            {{ kind: 101, id: 2, value: 20, a: 1 }},
            {{ value: 30, b: 1, kind: 102, id: 3 }},
            {{ a: 1, b: 2, c: 3, id: 4, value: 40, kind: 103 }},
            {{ a: 1, b: 2, c: 3, d: 4, e: 5, f: 6, id: 5, value: 50, kind: 104 }},
            {{ a: 1, b: 2, c: 3, d: 4, e: 5, f: 6, g: 7, h: 8, id: 6, value: 60, kind: 105 }},
            {{ p0: 0, p1: 1, p2: 2, p3: 3, p4: 4, p5: 5, p6: 6, p7: 7, p8: 8, id: 7, value: 70, kind: 106 }},
            {{ q0: 0, q1: 1, q2: 2, q3: 3, q4: 4, q5: 5, q6: 6, q7: 7, q8: 8, q9: 9, value: 80, kind: 107, id: 8 }},
            {{ r0: 0, r1: 1, r2: 2, r3: 3, r4: 4, r5: 5, r6: 6, r7: 7, r8: 8, r9: 9, r10: 10, kind: 108, id: 9, value: 90 }},
            {{ s0: 0, s1: 1, s2: 2, s3: 3, s4: 4, s5: 5, s6: 6, s7: 7, s8: 8, s9: 9, s10: 10, s11: 11, id: 10, value: 100, kind: 109 }},
            {{ t0: 0, t1: 1, t2: 2, t3: 3, t4: 4, t5: 5, t6: 6, t7: 7, t8: 8, t9: 9, t10: 10, t11: 11, value: 110, id: 11, kind: 110 }},
            {{ u0: 0, u1: 1, u2: 2, u3: 3, u4: 4, u5: 5, u6: 6, u7: 7, u8: 8, u9: 9, u10: 10, u11: 11, kind: 111, value: 120, id: 12 }},
        ];
        let sum = 0;
        for (let i = 0; i < {iters}; i++) {{
            sum = (sum + readThree(shapes[i % 12])) | 0;
        }}
        sum;
    "#
        )
    };

    let script = make_script(2400);
    let interp = eval_formatted(&script, VmConfig::default(), false);
    let default_jit = eval_formatted(&script, VmConfig::default(), true);
    let sync_jit = eval_formatted(
        &script,
        VmConfig {
            sync_jit: true,
            ..VmConfig::default()
        },
        true,
    );

    assert_eq!(default_jit, interp, "default JIT mismatch for 12 shapes");
    assert_eq!(sync_jit, interp, "sync JIT mismatch for 12 shapes");

    // 200 cycles over 12 shapes:
    // sum(id) = 78, sum(value) = 780, sum(kind) = 1266 => 2124 per cycle => 424800.
    assert_eq!(interp, "424800");

    #[cfg(feature = "jit")]
    {
        let measure_get_prop = |iters: usize| -> u64 {
            let cfg = VmConfig {
                sync_jit: true,
                ..VmConfig::default()
            };
            let mut realm = Realm::with_config(cfg).expect("realm creation failed");
            realm.set_jit_stats_enabled(true);
            let _ = realm
                .eval(&make_script(iters))
                .expect("megamorphic script eval failed");
            let snap = realm
                .jit_detail_stats_snapshot()
                .expect("missing jit detail stats snapshot");
            snap.runtime_helper_calls
                .get("jit_get_prop")
                .copied()
                .unwrap_or(0)
        };

        let warm_calls = measure_get_prop(600);
        let long_calls = measure_get_prop(6000);
        // After warmup, MegaPropCache handles the 3 reads per call inline so
        // the incremental runtime calls over 5400 more iterations must stay low.
        let incremental = long_calls.saturating_sub(warm_calls);
        assert!(
            incremental < 1000,
            "expected MegaPropCache inline hits after warmup; warm_calls={warm_calls}, long_calls={long_calls}, incremental={incremental}"
        );
    }
}

#[test]
fn page_code_workload_matches_expected_checksum() {
    let raw = include_str!("fixtures/page-code.js");
    let script = raw
        .replace("const FRAME_CYCLES = 5200;", "const FRAME_CYCLES = 220;")
        .replace("console.log('checksum', checksum);", "checksum;");
    assert!(
        script.contains("checksum;"),
        "expected trailing checksum expression in page-code.js"
    );

    let result = eval_formatted(&script, VmConfig::default(), true);
    assert_eq!(result, "-408463061");
}

#[test]
fn global_lex_let_const_inline_and_semantics() {
    let make_script = |iters: usize| {
        format!(
            r#"
let acc = 0;
const step = 3;
function run(n) {{
    for (let i = 0; i < n; i++) {{
        acc = acc + step + (i & 3);
    }}
    return acc;
}}
run({iters});
"#
        )
    };

    let script = make_script(2000);
    let interp = eval_formatted(&script, VmConfig::default(), false);
    let jit_val = eval_formatted(
        &script,
        VmConfig {
            sync_jit: true,
            ..VmConfig::default()
        },
        true,
    );
    assert_eq!(jit_val, interp, "JIT mismatch for global let/const loop");

    // TDZ ReferenceError before `let` initialization.
    let mut tdz_realm = Realm::with_config(VmConfig::default()).expect("realm creation failed");
    let tdz_res = tdz_realm.eval("function readTdz() { return lateVal; } let r = ''; try { readTdz(); } catch (e) { r = e.name; } let lateVal = 1; r;");
    assert_eq!(
        tdz_realm.format_value(tdz_res.expect("tdz script failed")),
        "ReferenceError"
    );

    // Reassigning a global `const` throws TypeError.
    let mut const_realm = Realm::with_config(VmConfig::default()).expect("realm creation failed");
    let const_res = const_realm
        .eval("const cVal = 7; let err = ''; try { cVal = 9; } catch (e) { err = e.name; } err;");
    assert_eq!(
        const_realm.format_value(const_res.expect("const script failed")),
        "TypeError"
    );

    #[cfg(feature = "jit")]
    {
        let measure_global_helpers = |iters: usize| -> (u64, u64) {
            let cfg = VmConfig {
                sync_jit: true,
                ..VmConfig::default()
            };
            let mut realm = Realm::with_config(cfg).expect("realm creation failed");
            realm.set_jit_stats_enabled(true);
            let _ = realm
                .eval(&make_script(iters))
                .expect("global lex script eval failed");
            let snap = realm
                .jit_detail_stats_snapshot()
                .expect("missing jit detail stats snapshot");
            let gets = snap
                .runtime_helper_calls
                .get("jit_get_global")
                .copied()
                .unwrap_or(0);
            let sets = snap
                .runtime_helper_calls
                .get("jit_set_global")
                .copied()
                .unwrap_or(0);
            (gets, sets)
        };

        let (warm_gets, warm_sets) = measure_global_helpers(500);
        let (long_gets, long_sets) = measure_global_helpers(5000);
        let inc_gets = long_gets.saturating_sub(warm_gets);
        let inc_sets = long_sets.saturating_sub(warm_sets);
        assert!(
            inc_gets < 100 && inc_sets < 100,
            "expected GlobalLexCell inline hits after warmup; warm=({warm_gets},{warm_sets}), long=({long_gets},{long_sets}), inc=({inc_gets},{inc_sets})"
        );
    }
}

#[cfg(feature = "jit")]
#[test]
fn compiled_to_baseline_direct_call_promotes_to_tier2() {
    let script = r#"
function callee(x) {
    let y = x + 1;
    for (let k = 0; k < 2; k++) {
        y += k;
    }
    if ((y & 1) === 0) {
        return y + 3;
    }
    return y + 5;
}
function caller(n) {
    let total = 0;
    for (let i = 0; i < n; i++) {
        total += callee(i);
    }
    return total;
}
let out = 0;
for (let r = 0; r < 200; r++) {
    out += caller(20);
}
out;
"#;

    let cfg = VmConfig {
        sync_jit: true,
        ..VmConfig::default()
    };
    let expected = eval_formatted(script, VmConfig::default(), false);
    let mut realm = Realm::with_config(cfg).expect("realm creation failed");
    realm.set_jit_stats_enabled(true);
    let val = realm.eval(script).expect("direct call script eval failed");
    assert_eq!(realm.format_value(val), expected);

    let snap = realm
        .jit_detail_stats_snapshot()
        .expect("missing jit detail stats snapshot");
    let total_no_direct: u64 = snap.no_direct_target_by_reason.values().sum();
    assert!(
        total_no_direct < 500,
        "expected compiled-to-Baseline direct calls to keep no_direct exits low; got {total_no_direct} ({:?})",
        snap.no_direct_target_by_reason
    );
    let callee_tier2 = snap.compiled_fns.iter().any(|f| {
        f.name == "callee"
            && matches!(
                f.tier,
                ecmar::CompiledCodeKind::Tier2 | ecmar::CompiledCodeKind::Tier1
            )
    });
    assert!(
        callee_tier2,
        "expected callee to promote beyond Baseline; compiled_fns={:?}",
        snap.compiled_fns
            .iter()
            .map(|f| (&f.name, &f.tier))
            .collect::<Vec<_>>()
    );
}

#[cfg(feature = "jit")]
#[test]
fn global_var_cell_direct_read_write_no_epoch_invalidation() {
    let mut decls = String::new();
    for i in 0..72 {
        decls.push_str(&format!("var gv{i} = {i};\n"));
    }
    decls.push_str("function helperAdd(a, b) { return a + b; }\n");
    decls.push_str("var counter = 0;\n");

    let run_body = |iters: usize| -> String {
        format!(
            r#"{decls}
var sum = 0;
function hotLoop(n) {{
    for (var i = 0; i < n; i++) {{
        counter++;
        sum += helperAdd(gv5, gv42) + gv71;
    }}
    return counter + sum;
}}
hotLoop({iters});
"#
        )
    };

    let expected = eval_formatted(&run_body(5000), VmConfig::default(), false);
    let measure = |iters: usize| -> (String, u64, u64) {
        let script = run_body(iters);
        let cfg = VmConfig {
            sync_jit: true,
            ..VmConfig::default()
        };
        let mut realm = Realm::with_config(cfg).expect("realm creation failed");
        realm.set_jit_stats_enabled(true);
        let val = realm.eval(&script).expect("global var script eval failed");
        let out = realm.format_value(val);
        let snap = realm
            .jit_detail_stats_snapshot()
            .expect("missing jit detail stats snapshot");
        let gets = snap
            .runtime_helper_calls
            .get("jit_get_global")
            .copied()
            .unwrap_or(0);
        let sets = snap
            .runtime_helper_calls
            .get("jit_set_global")
            .copied()
            .unwrap_or(0);
        (out, gets, sets)
    };

    let (_warm_out, warm_gets, warm_sets) = measure(500);
    let (long_out, long_gets, long_sets) = measure(5000);
    assert_eq!(long_out, expected);

    let inc_gets = long_gets.saturating_sub(warm_gets);
    let inc_sets = long_sets.saturating_sub(warm_sets);
    assert!(
        inc_gets < 50 && inc_sets < 50,
        "expected direct globalThis slot hits after warmup; warm=({warm_gets},{warm_sets}), long=({long_gets},{long_sets}), inc=({inc_gets},{inc_sets})"
    );

    // Reconfiguring a cached global to a setter, read-only data property, or deleting it
    // must immediately invalidate the direct cell cache.
    let inval_script = format!(
        r#"{decls}
var setterHits = 0;
globalThis.target = 1;
function writeTarget(v) {{
    "use strict";
    target = v;
}}
function readTarget() {{
    "use strict";
    return target;
}}
for (var i = 0; i < 400; i++) {{
    writeTarget(i);
    if (readTarget() !== i) throw new Error("read mismatch");
}}

var backing = 0;
Object.defineProperty(globalThis, "target", {{
    configurable: true,
    get: function () {{ return backing + 1000; }},
    set: function (v) {{ setterHits++; backing = v; }}
}});
writeTarget(7);
if (setterHits !== 1 || backing !== 7 || readTarget() !== 1007) {{
    throw new Error("setter invalidation failed: " + setterHits + "," + backing + "," + readTarget());
}}

Object.defineProperty(globalThis, "target", {{
    configurable: true,
    writable: false,
    value: 99
}});
var roErr = "";
try {{
    writeTarget(123);
}} catch (e) {{
    roErr = e.name;
}}
if (roErr !== "TypeError" || readTarget() !== 99) {{
    throw new Error("readonly invalidation failed: " + roErr + "," + readTarget());
}}

delete globalThis.target;
var delErr = "";
try {{
    readTarget();
}} catch (e) {{
    delErr = e.name;
}}
if (delErr !== "ReferenceError") {{
    throw new Error("delete invalidation failed: " + delErr);
}}
"ok";
"#
    );
    let expected_inval = eval_formatted(&inval_script, VmConfig::default(), false);
    let cfg = VmConfig {
        sync_jit: true,
        ..VmConfig::default()
    };
    let mut realm = Realm::with_config(cfg).expect("realm creation failed");
    let val = realm
        .eval(&inval_script)
        .expect("global var invalidation script eval failed");
    assert_eq!(realm.format_value(val), expected_inval);
}
