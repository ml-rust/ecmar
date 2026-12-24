//! Plan 07 Check 2 & Check 3 tests for function-ID reuse, full-GC cost, and
//! background-JIT generation safety.

#[cfg(feature = "jit")]
use ecmar::VmConfig;
use ecmar::{EcmaResult, Realm};
use std::time::Instant;

/// Creates and drops 200 groups of 300 functions (60,000 total) while keeping a
/// late anchor closure alive so tail truncation alone cannot reclaim IDs.
/// Verifies `fn_ids_total < 2 * live_peak` and logs group 20 vs group 200 GC medians.
#[test]
fn fn_id_reuse_bounds_total_ids_and_full_gc_time() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let mut live_peak = realm.stats().fn_ids_live;
    let mut g20_samples = Vec::with_capacity(5);
    let mut g200_samples = Vec::with_capacity(5);

    // Keep one closure pinned so early dead slots can only be reclaimed via `free_protos`.
    realm.eval(
        "var __anchor = (function makeGroup(k) { \
            var arr = []; \
            for (var i = 0; i < 300; i++) { \
                arr.push(new Function('x', 'return x + ' + (k * 300 + i) + ';')); \
            } \
            return arr[299]; \
        })(0);",
    )?;
    let _ = realm.collect_garbage();
    live_peak = live_peak.max(realm.stats().fn_ids_live);

    for group in 1..=200u32 {
        let code = format!(
            "(function() {{ \
                var arr = []; \
                for (var i = 0; i < 300; i++) {{ \
                    arr.push(new Function('x', 'return x + ' + ({group} * 300 + i) + ';')); \
                }} \
                var sum = 0; \
                for (var i = 0; i < 300; i++) sum += arr[i](1); \
                return sum; \
            }})();"
        );
        let _ = realm.eval(&code)?;
        let before = realm.stats();
        live_peak = live_peak.max(before.fn_ids_live);

        let t0 = Instant::now();
        let _ = realm.collect_garbage();
        let elapsed_ns = t0.elapsed().as_nanos();

        let after = realm.stats();
        live_peak = live_peak.max(after.fn_ids_live);
        if (18..=22).contains(&group) {
            g20_samples.push(elapsed_ns);
        }
        if (196..=200).contains(&group) {
            g200_samples.push(elapsed_ns);
        }
    }

    g20_samples.sort_unstable();
    g200_samples.sort_unstable();
    let g20_med_ms = g20_samples[g20_samples.len() / 2] as f64 / 1e6;
    let g200_med_ms = g200_samples[g200_samples.len() / 2] as f64 / 1e6;
    let final_stats = realm.stats();
    eprintln!(
        "plan07 check2: fn_ids_total={} fn_ids_live={} live_peak={} g20_med={g20_med_ms:.3}ms g200_med={g200_med_ms:.3}ms",
        final_stats.fn_ids_total, final_stats.fn_ids_live, live_peak
    );

    assert!(
        final_stats.fn_ids_total < 2 * live_peak,
        "expected fn_ids_total ({}) < 2 * live_peak ({})",
        final_stats.fn_ids_total,
        2 * live_peak
    );
    Ok(())
}

/// Exercises ID reuse with active background compiles, direct calls between old
/// and newly-reused functions, and frequent full GCs, comparing against no-JIT.
#[cfg(feature = "jit")]
#[test]
fn fn_id_reuse_under_gc_and_bg_compile_stress_matches_nojit() -> EcmaResult<()> {
    fn run_stress(config: VmConfig) -> EcmaResult<f64> {
        let mut realm = Realm::with_config(config)?;
        realm.eval(
            "var oldCaller = function(f, n) { \
                var acc = 0; \
                for (var i = 0; i < n; i++) acc = (acc + f(i)) | 0; \
                return acc; \
            }; \
            var anchor = function(x) { return (x * 3 + 1) | 0; }; \
            var total = 0;",
        )?;

        for iter in 0..80u32 {
            let src = format!(
                "(function() {{ \
                    var fns = []; \
                    for (var j = 0; j < 24; j++) {{ \
                        fns.push(new Function('x', 'return (x + ' + ({iter} * 31 + j) + ') | 0;')); \
                    }} \
                    var s = 0; \
                    for (var j = 0; j < 24; j++) {{ \
                        s = (s + oldCaller(fns[j], 40)) | 0; \
                        s = (s + anchor(s & 255)) | 0; \
                    }} \
                    total = (total + s) | 0; \
                    return s; \
                }})();"
            );
            let _ = realm.eval(&src)?;
            if iter % 2 == 0 {
                let _ = realm.collect_garbage();
            }
        }

        let res = realm.eval("total")?;
        res.as_number()
            .ok_or_else(|| ecmar::EcmaError::TypeError("expected number".to_owned()))
    }

    let jit_cfg = VmConfig {
        sync_jit: false,
        hot_threshold: 4,
        baseline_threshold: 2,
        jit_loop_free_threshold: 8,
        ..VmConfig::default()
    };
    let nojit_cfg = VmConfig {
        sync_jit: true,
        hot_threshold: u32::MAX,
        baseline_threshold: u32::MAX,
        jit_loop_free_threshold: u32::MAX,
        ..VmConfig::default()
    };

    let jit_out = run_stress(jit_cfg)?;
    let nojit_out = run_stress(nojit_cfg)?;
    assert_eq!(jit_out.to_bits(), nojit_out.to_bits());
    Ok(())
}

#[cfg(feature = "jit")]
fn id_reuse_configs() -> [(&'static str, VmConfig); 3] {
    [
        (
            "interp",
            VmConfig {
                sync_jit: true,
                hot_threshold: u32::MAX,
                baseline_threshold: u32::MAX,
                jit_loop_free_threshold: u32::MAX,
                max_script_cache_bytes: Some(0),
                ..VmConfig::default()
            },
        ),
        (
            "sync_hot200",
            VmConfig {
                sync_jit: true,
                hot_threshold: 200,
                max_script_cache_bytes: Some(0),
                ..VmConfig::default()
            },
        ),
        (
            "nobase_hot200_sync",
            VmConfig {
                sync_jit: true,
                hot_threshold: 200,
                baseline_threshold: u32::MAX,
                max_script_cache_bytes: Some(0),
                ..VmConfig::default()
            },
        ),
    ]
}

/// Section 5 Test 1: OSR loop caller (`loopCall` pattern from `id-reuse.js`).
#[cfg(feature = "jit")]
#[test]
fn embedded_proto_id_osr_loop_never_runs_stale_callee() -> EcmaResult<()> {
    for (name, cfg) in id_reuse_configs() {
        let mut realm = Realm::with_config(cfg)?;
        realm.eval(
            "var __anchor = new Function('a', 'return a;'); \
             function loopCall(f, n) { var s = 0; for (var i = 0; i < n; i++) s += f(i); return s; } \
             var bad = 0; var first = '';",
        )?;
        let base_total = realm.stats().fn_ids_total;
        let rounds = 25u32;
        let mut max_pinned = 0usize;
        let mut max_total = base_total;

        for r in 1..=rounds {
            let src = format!(
                "(function() {{ \
                    var f = new Function('a', 'return a * {r} + {} ;'); \
                    var n = 2000; \
                    var got = loopCall(f, n); \
                    var want = {r} * (n * (n - 1) / 2) + {} * n; \
                    if (got !== want) {{ bad++; if (!first) first = 'r{r}: got ' + got + ' want ' + want; }} \
                    f = null; \
                }})();",
                r * 3,
                r * 3
            );
            let _ = realm.eval(&src)?;
            let _ = realm.collect_garbage();
            let stats = realm.stats();
            max_total = max_total.max(stats.fn_ids_total);
            max_pinned = max_pinned.max(realm.pinned_dead_proto_count());
        }

        let bad = realm.eval("bad")?.as_number().unwrap_or(-1.0);
        let first = realm.eval("first")?;
        assert_eq!(
            bad,
            0.0,
            "{name}: osr loop had {bad} wrong results ({})",
            realm.format_value(first)
        );
        if name != "interp" {
            let reused = max_total < base_total + rounds as usize;
            assert!(
                reused || max_pinned > 0,
                "{name}: expected id reuse (max_total={max_total} < {}) or pinning (max_pinned={max_pinned})",
                base_total + rounds as usize
            );
        }
    }
    Ok(())
}

/// Section 5 Test 2: getter IC (`getV` pattern from `id-reuse.js`).
#[cfg(feature = "jit")]
#[test]
fn embedded_proto_id_getter_never_runs_stale_getter() -> EcmaResult<()> {
    for (name, cfg) in id_reuse_configs() {
        let mut realm = Realm::with_config(cfg)?;
        realm.eval(
            "var __anchor = new Function('a', 'return a;'); \
             function getV(o) { return o.v; } \
             var bad = 0; var first = '';",
        )?;
        let base_total = realm.stats().fn_ids_total;
        let rounds = 25u32;
        let mut max_pinned = 0usize;
        let mut max_total = base_total;

        for r in 1..=rounds {
            let src = format!(
                "(function() {{ \
                    var o = new Function('return {{ get v() {{ return {r}; }} }};')(); \
                    for (var i = 0; i < 600; i++) {{ \
                        var got = getV(o); \
                        if (got !== {r}) {{ bad++; if (!first) first = 'r{r}: got ' + got + ' want {r}'; }} \
                    }} \
                    o = null; \
                }})();"
            );
            let _ = realm.eval(&src)?;
            let _ = realm.collect_garbage();
            let stats = realm.stats();
            max_total = max_total.max(stats.fn_ids_total);
            max_pinned = max_pinned.max(realm.pinned_dead_proto_count());
        }

        let bad = realm.eval("bad")?.as_number().unwrap_or(-1.0);
        let first = realm.eval("first")?;
        assert_eq!(
            bad,
            0.0,
            "{name}: getter had {bad} wrong results ({})",
            realm.format_value(first)
        );
        if name != "interp" {
            let reused = max_total < base_total + rounds as usize;
            assert!(
                reused || max_pinned > 0,
                "{name}: expected id reuse (max_total={max_total} < {}) or pinning (max_pinned={max_pinned})",
                base_total + rounds as usize
            );
        }
    }
    Ok(())
}

/// Section 5 Test 3: method call IC (`callM` pattern from `id-reuse.js`).
#[cfg(feature = "jit")]
#[test]
fn embedded_proto_id_method_never_runs_stale_method() -> EcmaResult<()> {
    for (name, cfg) in id_reuse_configs() {
        let mut realm = Realm::with_config(cfg)?;
        realm.eval(
            "var __anchor = new Function('a', 'return a;'); \
             function callM(o, a) { return o.m(a); } \
             var bad = 0; var first = '';",
        )?;
        let base_total = realm.stats().fn_ids_total;
        let rounds = 25u32;
        let mut max_pinned = 0usize;
        let mut max_total = base_total;

        for r in 1..=rounds {
            let src = format!(
                "(function() {{ \
                    var o = new Function('return {{ m(a) {{ return a + {r}; }} }};')(); \
                    for (var i = 0; i < 600; i++) {{ \
                        var got = callM(o, i); \
                        var want = i + {r}; \
                        if (got !== want) {{ bad++; if (!first) first = 'r{r}: got ' + got + ' want ' + want; }} \
                    }} \
                    o = null; \
                }})();"
            );
            let _ = realm.eval(&src)?;
            let _ = realm.collect_garbage();
            let stats = realm.stats();
            max_total = max_total.max(stats.fn_ids_total);
            max_pinned = max_pinned.max(realm.pinned_dead_proto_count());
        }

        let bad = realm.eval("bad")?.as_number().unwrap_or(-1.0);
        let first = realm.eval("first")?;
        assert_eq!(
            bad,
            0.0,
            "{name}: method had {bad} wrong results ({})",
            realm.format_value(first)
        );
        if name != "interp" {
            let reused = max_total < base_total + rounds as usize;
            assert!(
                reused || max_pinned > 0,
                "{name}: expected id reuse (max_total={max_total} < {}) or pinning (max_pinned={max_pinned})",
                base_total + rounds as usize
            );
        }
    }
    Ok(())
}

/// Section 5 Test 4: call site that starts monomorphic and becomes polymorphic.
#[cfg(feature = "jit")]
#[test]
fn embedded_proto_id_polymorphic_call_site_never_runs_stale_callee() -> EcmaResult<()> {
    for (name, cfg) in id_reuse_configs() {
        let mut realm = Realm::with_config(cfg)?;
        realm.eval(
            "var __anchor = new Function('a', 'return a;'); \
             function callIt(f, a) { return f(a); } \
             var bad = 0; var first = '';",
        )?;
        let base_total = realm.stats().fn_ids_total;
        let rounds = 20u32;
        let mut max_pinned = 0usize;
        let mut max_total = base_total;

        for r in 1..=rounds {
            // First warm monomorphically with f1 so caller compiles with embedded f1 proto_id,
            // then turn the site polymorphic by passing f2/f3 as well.
            let k1 = r * 3 + 1;
            let k2 = r * 3 + 2;
            let k3 = r * 3 + 3;
            let src = format!(
                "(function() {{ \
                    var f1 = new Function('a', 'return a * {k1} + 1;'); \
                    for (var i = 0; i < 400; i++) {{ \
                        var g = callIt(f1, i); \
                        if (g !== i * {k1} + 1) {{ bad++; if (!first) first = 'mono r{r}: ' + g; }} \
                    }} \
                    var f2 = new Function('a', 'return a * {k2} + 2;'); \
                    var f3 = new Function('a', 'return a * {k3} + 3;'); \
                    for (var i = 0; i < 300; i++) {{ \
                        var g1 = callIt(f1, i); \
                        var g2 = callIt(f2, i); \
                        var g3 = callIt(f3, i); \
                        if (g1 !== i * {k1} + 1 || g2 !== i * {k2} + 2 || g3 !== i * {k3} + 3) {{ \
                            bad++; if (!first) first = 'poly r{r}: ' + g1 + ',' + g2 + ',' + g3; \
                        }} \
                    }} \
                    f1 = null; f2 = null; f3 = null; \
                }})();"
            );
            let _ = realm.eval(&src)?;
            let _ = realm.collect_garbage();
            let stats = realm.stats();
            max_total = max_total.max(stats.fn_ids_total);
            max_pinned = max_pinned.max(realm.pinned_dead_proto_count());
        }

        let bad = realm.eval("bad")?.as_number().unwrap_or(-1.0);
        let first = realm.eval("first")?;
        assert_eq!(
            bad,
            0.0,
            "{name}: polymorphic call site had {bad} wrong results ({})",
            realm.format_value(first)
        );
        if name != "interp" {
            let created = (rounds * 3) as usize;
            let reused = max_total < base_total + created;
            assert!(
                reused || max_pinned > 0,
                "{name}: expected id reuse (max_total={max_total} < {}) or pinning (max_pinned={max_pinned})",
                base_total + created
            );
        }
    }
    Ok(())
}

/// Section 5 Test 5: callee replaced while the caller's loop is still running (`live` pattern).
#[cfg(feature = "jit")]
#[test]
fn embedded_proto_id_callee_replaced_in_live_loop_never_runs_stale_callee() -> EcmaResult<()> {
    for (name, cfg) in id_reuse_configs() {
        let mut realm = Realm::with_config(cfg)?;
        let base_total = realm.stats().fn_ids_total;
        realm.eval(
            "var __anchor = new Function('a', 'return a;'); \
             function churn(n) { \
                 var k = []; \
                 for (var i = 0; i < n; i++) k.push({ x: i, y: [i, i + 1, i + 2, i + 3] }); \
                 k = null; \
             } \
             function live(n) { \
                 var k = 1; \
                 var f = new Function('a', 'return a * ' + k + ' + ' + (k * 3) + ';'); \
                 for (var i = 0; i < n; i++) { \
                     if (i % 1500 === 1499) { \
                         f = null; \
                         churn(15000); \
                         k++; \
                         f = new Function('a', 'return a * ' + k + ' + ' + (k * 3) + ';'); \
                     } \
                     var r = f(i); \
                     if (r !== i * k + k * 3) return 'i=' + i + ' k=' + k + ' got ' + r; \
                 } \
                 return 'ok'; \
             }",
        )?;
        let res = realm.eval("live(30000)")?;
        let res_str = realm.format_value(res);
        assert_eq!(res_str, "ok", "{name}: live loop failed with {res_str}");
        let _ = realm.collect_garbage();
        let stats = realm.stats();
        let pinned = realm.pinned_dead_proto_count();
        if name != "interp" {
            // Loop creates 20 dynamic functions (`30000 / 1500`).
            let created = 20usize;
            let reused = stats.fn_ids_total < base_total + created;
            assert!(
                reused || pinned > 0,
                "{name}: expected id reuse (fn_ids_total={} < {}) or pinning (pinned={pinned})",
                stats.fn_ids_total,
                base_total + created
            );
        }
    }
    Ok(())
}
