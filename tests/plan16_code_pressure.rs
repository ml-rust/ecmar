//! Plan 16 Item E — Code pressure, script cache separation, and reclamation tests.
//!
//! Compiles and passes both with `--features jit` and without `--features jit`.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::{EcmaResult, Realm, VmConfig};

fn new_realm(config: VmConfig, jit_enabled: bool) -> EcmaResult<Realm> {
    let mut realm = Realm::with_config(config)?;
    if !jit_enabled {
        realm.set_jit_enabled(false);
    }
    #[cfg(feature = "gc-verify-edges")]
    realm.set_verify_minor_gc_edges(true);
    Ok(realm)
}

/// Exact workload from `.agents/prep/16-repro/code-pressure.js`, returning `"ok"` or `"WRONG"`.
const CODE_PRESSURE_SRC: &str = r#"
(function () {
    var SUITES = 24, FNS = 40, ROUNDS = 5;
    function source(s) {
        var t = "(function(){var a=[];for(var i=0;i<64;i++)a.push({k:i,v:i*" + (s + 1) + "});var r=0;\n";
        for (var f = 0; f < FNS; f++) {
            t += "function f" + f + "(o,n){var x=0;for(var i=0;i<n;i++){var e=o[i&63];x=(x+e.v*" + (f + 1) + "+e.k)|0;if(x&1)x^=" + (s * 100 + f) + ";}return x;}\n";
        }
        t += "for(var c=0;c<30;c++){";
        for (var f = 0; f < FNS; f++) {
            t += "r=(r+f" + f + "(a,64))|0;";
        }
        return t + "}return r;})()";
    }
    var src = [], first = [], ok = true;
    for (var s = 0; s < SUITES; s++) src.push(source(s));
    for (var r = 0; r < ROUNDS; r++) {
        for (var s = 0; s < SUITES; s++) {
            var v = (0, eval)(src[s]);
            if (r === 0) first.push(v);
            else if (v !== first[s]) ok = false;
        }
    }
    return ok ? "ok" : "WRONG";
})()
"#;

/// 1. 24 scripts, 5 rounds, small code limits (4 MiB and 1 MiB):
///    at least 96 script cache hits, 0 evictions, equal results across all rounds,
///    code in use never above `max_jit_code_bytes`, and `jit_compiles_skipped_no_room`
///    bounded to at most ~1 per function per cleanup period.
#[test]
fn code_pressure_24_scripts_5_rounds_small_limits() -> EcmaResult<()> {
    for max_jit_code_bytes in [4_194_304usize, 1_048_576usize] {
        let cfg = VmConfig {
            hot_threshold: 1000,
            max_jit_code_bytes,
            ..VmConfig::default()
        };
        let mut realm = new_realm(cfg, cfg!(feature = "jit"))?;
        let val = realm.eval(CODE_PRESSURE_SRC)?;
        let out = realm.format_value(val);
        assert_eq!(
            out, "ok",
            "expected equal results across all 5 rounds for max_jit_code_bytes={max_jit_code_bytes}"
        );

        let stats = realm.stats();
        assert!(
            stats.script_cache_hits >= 96,
            "max_jit_code_bytes={max_jit_code_bytes}: expected >= 96 script_cache_hits, got {}",
            stats.script_cache_hits
        );
        assert_eq!(
            stats.script_cache_evictions, 0,
            "max_jit_code_bytes={max_jit_code_bytes}: code pressure must not evict script cache, got {} evictions",
            stats.script_cache_evictions
        );

        #[cfg(feature = "jit")]
        {
            assert!(
                stats.jit_code_bytes_in_use <= max_jit_code_bytes,
                "max_jit_code_bytes={max_jit_code_bytes}: jit_code_bytes_in_use={} exceeded limit",
                stats.jit_code_bytes_in_use
            );
            // 24 scripts * 40 functions = 960 hot functions (+ small slack for wrappers/driver).
            let fn_estimate: u64 = 24 * 40 + 64;
            let max_allowed_skips = fn_estimate * stats.jit_code_cleanups.saturating_add(1);
            assert!(
                stats.jit_compiles_skipped_no_room <= max_allowed_skips,
                "max_jit_code_bytes={max_jit_code_bytes}: jit_compiles_skipped_no_room={} exceeded budget {} (cleanups={})",
                stats.jit_compiles_skipped_no_room,
                max_allowed_skips,
                stats.jit_code_cleanups
            );
        }
    }
    Ok(())
}

/// Helper JS source installing `globalThis.__pressure(seed)` which compiles distinct
/// medium-sized functions to trigger native code pressure and `reclaim_code()`.
const PRESSURE_HELPER_SRC: &str = r#"
globalThis.__pressure = function (seed, count) {
    var total = 0;
    for (var i = 0; i < count; i++) {
        var id = seed * 1000 + i;
        var s = "(function(){function p" + id + "(n){var x=" + (id & 255) + ";for(var j=0;j<n;j++){x=(x+j*3+1)|0;if(x&1)x^=j;if(x&2)x=(x+7)|0;}return x;}return p" + id + "(120);})()";
        total = (total + (0, eval)(s)) | 0;
    }
    return total;
};
"#;

/// 2. A code release while the function is on the stack:
///    loop, generator, async function, and recursion.
#[test]
fn code_release_while_on_stack_all_shapes() -> EcmaResult<()> {
    let max_jit_code_bytes = 256 * 1024;
    let cfg = VmConfig {
        hot_threshold: 50,
        baseline_threshold: 10,
        sync_jit: true,
        max_jit_code_bytes,
        ..VmConfig::default()
    };
    let mut realm = new_realm(cfg, cfg!(feature = "jit"))?;
    realm.eval(PRESSURE_HELPER_SRC)?;

    // 2a. Loop on the stack across code pressure.
    let loop_val = realm.eval(
        r#"
        (function () {
            function loopFn(n) {
                var sum = 0;
                for (var i = 0; i < n; i++) {
                    sum = (sum + i * 2 + 1) | 0;
                    if (i === 50 || i === 150) {
                        __pressure(i, 30);
                    }
                }
                return sum;
            }
            return loopFn(200);
        })()
        "#,
    )?;
    // sum_{i=0}^{199} (2i + 1) = 200^2 = 40000
    assert_eq!(realm.format_value(loop_val), "40000");

    // 2b. Generator suspended and resumed across code pressure.
    let gen_val = realm.eval(
        r#"
        (function () {
            function* gen(n) {
                var acc = 0;
                for (var i = 1; i <= n; i++) {
                    acc += i;
                    yield acc;
                }
            }
            var g = gen(60);
            var last = 0;
            for (var step = 1; step <= 60; step++) {
                if (step === 20 || step === 40) {
                    __pressure(100 + step, 30);
                }
                var r = g.next();
                if (r.done) return -1;
                last = r.value;
            }
            return g.next().done ? last : -2;
        })()
        "#,
    )?;
    // sum_{i=1}^{60} i = 60 * 61 / 2 = 1830
    assert_eq!(realm.format_value(gen_val), "1830");

    // 2c. Async function awaiting across code pressure.
    realm.eval(
        r#"
        globalThis.__asyncOut = -1;
        async function runAsync() {
            var acc = 0;
            for (var i = 1; i <= 40; i++) {
                var v = await Promise.resolve(i * 3);
                acc += v;
                if (i === 15 || i === 30) {
                    __pressure(200 + i, 30);
                }
            }
            return acc;
        }
        runAsync().then(function (v) { globalThis.__asyncOut = v; });
        "#,
    )?;
    realm.drain_microtasks()?;
    let async_val = realm.eval("globalThis.__asyncOut")?;
    // 3 * (40 * 41 / 2) = 3 * 820 = 2460
    assert_eq!(realm.format_value(async_val), "2460");

    // 2d. Recursion unwinding across code pressure.
    let rec_val = realm.eval(
        r#"
        (function () {
            function rec(n) {
                if (n <= 0) return 0;
                if (n === 10 || n === 5) {
                    __pressure(300 + n, 30);
                }
                return n + rec(n - 1);
            }
            return rec(25);
        })()
        "#,
    )?;
    // sum_{i=1}^{25} i = 25 * 26 / 2 = 325
    assert_eq!(realm.format_value(rec_val), "325");

    #[cfg(feature = "jit")]
    {
        let stats = realm.stats();
        assert!(
            stats.jit_code_bytes_in_use <= max_jit_code_bytes,
            "jit_code_bytes_in_use={} exceeded max_jit_code_bytes={max_jit_code_bytes}",
            stats.jit_code_bytes_in_use
        );
    }
    Ok(())
}

/// 3. A cached function loses its code due to pressure, runs from bytecode,
///    compiles again, and returns equal values while the script cache entry stays.
#[test]
fn cached_fn_loses_code_runs_bytecode_recompiles_equal() -> EcmaResult<()> {
    let max_jit_code_bytes = 256 * 1024;
    let cfg = VmConfig {
        hot_threshold: 40,
        baseline_threshold: 10,
        sync_jit: true,
        max_jit_code_bytes,
        ..VmConfig::default()
    };
    let mut realm = new_realm(cfg, cfg!(feature = "jit"))?;
    realm.eval(PRESSURE_HELPER_SRC)?;

    let cached_src = r#"
        globalThis.__targetSrc = "(function(){function work(o,n){var x=0;for(var i=0;i<n;i++){x=(x+o.a*i+o.b)|0;}return x;}return work;})()";
        globalThis.__targetObj = { a: 3, b: 7 };
        globalThis.__targetFn = (0, eval)(globalThis.__targetSrc);
    "#;
    realm.eval(cached_src)?;

    // Warm and compile the cached function.
    let v1 = realm.eval("var r=0; for(var i=0;i<60;i++){r=__targetFn(__targetObj, 80);} r")?;
    let expected = realm.format_value(v1);

    // Reloading the script hits the cache.
    let before_hit = realm.stats();
    realm.eval("(0, eval)(globalThis.__targetSrc)")?;
    let after_hit = realm.stats();
    assert_eq!(
        after_hit.script_cache_hits,
        before_hit.script_cache_hits + 1,
        "expected script cache hit before pressure"
    );

    // Drive code pressure until native code cleanup runs; script cache must stay intact.
    for round in 0..8 {
        realm.eval(&format!("__pressure({}, 40)", 500 + round))?;
    }
    let after_pressure = realm.stats();
    assert_eq!(
        after_pressure.script_cache_evictions, 0,
        "code pressure must not evict script cache entries"
    );

    // Script cache entry is still present (both wrapper and __targetSrc hit, zero misses).
    realm.eval("(0, eval)(globalThis.__targetSrc)")?;
    let after_recheck = realm.stats();
    assert!(
        after_recheck.script_cache_hits > after_pressure.script_cache_hits,
        "expected script cache hit after code pressure"
    );
    assert_eq!(
        after_recheck.script_cache_misses, after_pressure.script_cache_misses,
        "expected zero script cache misses after code pressure"
    );

    // Single call runs (from bytecode if evicted) and returns the exact same value.
    let v_after_evict = realm.eval("__targetFn(__targetObj, 80)")?;
    assert_eq!(realm.format_value(v_after_evict), expected);

    // Re-warm in a new period so it compiles again and returns equal values.
    let v_rewarmed =
        realm.eval("var r=0; for(var i=0;i<120;i++){r=__targetFn(__targetObj, 80);} r")?;
    assert_eq!(realm.format_value(v_rewarmed), expected);

    #[cfg(feature = "jit")]
    {
        let stats = realm.stats();
        assert!(
            stats.jit_code_cleanups > 0,
            "expected at least one code cleanup under tight max_jit_code_bytes={max_jit_code_bytes}"
        );
        assert!(
            stats.jit_code_bytes_in_use <= max_jit_code_bytes,
            "jit_code_bytes_in_use={} exceeded {max_jit_code_bytes}",
            stats.jit_code_bytes_in_use
        );
        assert!(
            stats.native_jit_compilations > 0,
            "expected native JIT compilations"
        );
    }
    Ok(())
}

/// 4. Script cache over its cap: the live entry stays, the oldest unused entry goes.
#[test]
fn script_cache_over_cap_keeps_live_evicts_oldest_unused() -> EcmaResult<()> {
    let cfg = VmConfig {
        max_script_cache_bytes: Some(16 * 1024),
        max_heap_bytes: 16 * 1024 * 1024,
        ..VmConfig::default()
    };
    let mut realm = new_realm(cfg, false)?;

    let pad = "x".repeat(2048);
    // Live script A defines a runner that keeps A's proto on the call stack while B_i load.
    let live_src = format!(
        "/* {pad} */ globalThis.__liveA = function (list) {{ for (var i = 0; i < list.length; i++) {{ (0, eval)(list[i]); (0, eval)(list[i]); }} return 424242; }};"
    );
    realm.eval(&live_src)?;
    // Re-eval once so A is also not one-shot.
    let s_before = realm.stats();
    realm.eval(&live_src)?;
    let s_after = realm.stats();
    assert_eq!(s_after.script_cache_hits, s_before.script_cache_hits + 1);

    // Oldest unused script B_0 (evaluated twice so it is not evicted solely as one-shot).
    let b0_src =
        format!("/* {pad} b0 */ (function () {{ function b0() {{ return 10; }} return b0(); }})()");
    realm.eval(&b0_src)?;
    realm.eval(&b0_src)?;

    // Build enough newer unused scripts to push well past the 16 KiB script cache cap.
    let mut build_list = String::from("globalThis.__bList = [");
    for i in 1..20 {
        let src = format!(
            "/* {pad} b{i} */ (function () {{ function b{i}() {{ return {i}; }} return b{i}(); }})()"
        );
        if i > 1 {
            build_list.push(',');
        }
        build_list.push_str(&format!("{src:?}"));
    }
    build_list.push_str("];");
    realm.eval(&build_list)?;

    // Evaluate B_1..B_19 while A is live on the stack.
    let ret = realm.eval("globalThis.__liveA(globalThis.__bList)")?;
    assert_eq!(realm.format_value(ret), "424242");

    let stats_evict = realm.stats();
    assert!(
        stats_evict.script_cache_evictions > 0,
        "expected evictions when script cache exceeds 16 KiB cap, got {stats_evict:?}"
    );

    let _ = realm.collect_garbage();

    // Live script A must still be cached (hit, no miss).
    let before_a = realm.stats();
    realm.eval(&live_src)?;
    let after_a = realm.stats();
    assert_eq!(
        after_a.script_cache_hits,
        before_a.script_cache_hits + 1,
        "live script A should stay in the script cache"
    );
    assert_eq!(
        after_a.script_cache_misses, before_a.script_cache_misses,
        "live script A should not miss"
    );

    // Oldest unused script B_0 must have been evicted (miss).
    let before_b0 = realm.stats();
    let b0_ret = realm.eval(&b0_src)?;
    let after_b0 = realm.stats();
    assert_eq!(realm.format_value(b0_ret), "10");
    assert_eq!(
        after_b0.script_cache_misses,
        before_b0.script_cache_misses + 1,
        "oldest unused script B_0 should have been evicted"
    );
    Ok(())
}

/// 5. Heap limit reached: cached scripts are released before the out of memory error.
#[test]
fn heap_limit_releases_cached_scripts_before_oom() -> EcmaResult<()> {
    let max_heap_bytes = 2 * 1024 * 1024;
    let cfg = VmConfig {
        max_heap_bytes,
        max_script_cache_bytes: Some(512 * 1024),
        ..VmConfig::default()
    };
    let mut realm = new_realm(cfg, false)?;

    // Fill script cache with unused scripts (below the 512 KiB script cache cap).
    let pad = "z".repeat(4096);
    for i in 0..30 {
        let src = format!(
            "/* {pad} h{i} */ (function () {{ function h{i}(x) {{ return x + {i}; }} return h{i}(1); }})()"
        );
        let v = realm.eval(&src)?;
        assert_eq!(realm.format_value(v), (i + 1).to_string());
    }
    let before_alloc = realm.stats();
    assert!(before_alloc.script_cache_bytes > 0);
    assert_eq!(
        before_alloc.script_cache_evictions, 0,
        "should not have evicted yet under 512 KiB script cache cap"
    );

    // Allocate retained heap objects to push live bytes into the high-heap zone near 2 MiB
    // so cached scripts are released before any OutOfMemory error.
    let alloc_ok = realm.eval(
        r#"
        (function () {
            globalThis.__keep = [];
            for (var i = 0; i < 1800; i++) {
                var arr = new Array(128);
                for (var j = 0; j < 128; j++) arr[j] = i * 1000 + j;
                globalThis.__keep.push(arr);
            }
            return globalThis.__keep.length;
        })()
        "#,
    )?;
    assert_eq!(realm.format_value(alloc_ok), "1800");

    let _ = realm.collect_garbage();
    let after = realm.stats();
    assert!(
        after.script_cache_evictions > 0,
        "expected heap pressure to evict unused cached scripts, got {after:?}"
    );
    assert!(
        realm.live_bytes() <= realm.max_heap_bytes(),
        "live_bytes={} exceeded max_heap_bytes={}",
        realm.live_bytes(),
        realm.max_heap_bytes()
    );
    Ok(())
}

/// 6. Two realms use one cached script. One realm is dropped, then a code release runs.
///    The other realm still returns correct values.
#[test]
fn two_realms_shared_script_drop_one_and_reclaim_code() -> EcmaResult<()> {
    let max_jit_code_bytes = 256 * 1024;
    let cfg = VmConfig {
        hot_threshold: 40,
        baseline_threshold: 10,
        sync_jit: true,
        max_jit_code_bytes,
        ..VmConfig::default()
    };
    let mut realm = new_realm(cfg, cfg!(feature = "jit"))?;

    let r1 = realm.create_realm()?;
    let r2 = realm.create_realm()?;

    let shared_script = r#"
        globalThis.compute = function (n) {
            var s = 0;
            for (var i = 0; i < n; i++) s = (s + i * 3 + 1) | 0;
            return s;
        };
        var out = 0;
        for (var k = 0; k < 60; k++) out = globalThis.compute(100);
        out
    "#;
    // sum_{i=0}^{99} (3i + 1) = 3 * 99 * 100 / 2 + 100 = 14950
    let v1 = realm.eval_in_realm(r1, shared_script)?;
    assert_eq!(realm.format_value(v1), "14950");
    let stats_after_r1 = realm.stats();

    let v2 = realm.eval_in_realm(r2, shared_script)?;
    assert_eq!(realm.format_value(v2), "14950");
    let stats_after_r2 = realm.stats();
    assert!(
        stats_after_r2.script_cache_hits > stats_after_r1.script_cache_hits,
        "expected r2 to hit the script cache populated by r1"
    );

    // Drop r1 and run GC.
    assert!(realm.drop_realm(r1));
    let _ = realm.collect_garbage();

    // Trigger code pressure release on the host realm.
    realm.eval(PRESSURE_HELPER_SRC)?;
    for round in 0..8 {
        realm.eval(&format!("__pressure({}, 40)", 900 + round))?;
    }

    // r2 must still execute and return exact correct values (both cold and hot).
    let r2_single = realm.eval_in_realm(r2, "globalThis.compute(100)")?;
    assert_eq!(realm.format_value(r2_single), "14950");

    let r2_hot = realm.eval_in_realm(
        r2,
        "var acc = 0; for (var k = 0; k < 80; k++) acc = globalThis.compute(100); acc",
    )?;
    assert_eq!(realm.format_value(r2_hot), "14950");

    let r2_other = realm.eval_in_realm(r2, "globalThis.compute(200)")?;
    // sum_{i=0}^{199} (3i + 1) = 3 * 199 * 200 / 2 + 200 = 59900
    assert_eq!(realm.format_value(r2_other), "59900");

    Ok(())
}

/// (a) An OSR placeholder (`compiled: None`) from `no_room` or eviction must not block
///     whole-function baseline compilation.
#[cfg(feature = "jit")]
#[test]
fn osr_placeholder_does_not_block_baseline_compile() -> EcmaResult<()> {
    let mut realm = new_realm(
        VmConfig {
            baseline_threshold: 4,
            hot_threshold: 1000,
            jit_loop_free_threshold: 1000,
            ..Default::default()
        },
        true,
    )?;
    realm.eval("function targetA(x) { return (x * 3 + 1) | 0; }")?;
    let pid = realm
        .proto_id_by_name_for_test("targetA")
        .expect("targetA proto should exist");
    realm.insert_osr_no_room_placeholder_for_test(pid, 0);

    let before = realm.stats().jit_baseline_compiles;
    let res = realm.eval("var acc = 0; for (var i = 0; i < 6; i++) acc = targetA(i); acc")?;
    assert_eq!(realm.format_value(res), "16");
    assert!(
        realm.stats().jit_baseline_compiles > before,
        "OSR placeholder with compiled: None must not block baseline compilation"
    );
    Ok(())
}

/// (b) A function whose hotness crossed `baseline_threshold` while blocked must still
///     compile baseline once unblocked (`>=`, not `==`).
#[cfg(feature = "jit")]
#[test]
fn baseline_compiles_after_crossing_threshold_while_blocked() -> EcmaResult<()> {
    let mut realm = new_realm(
        VmConfig {
            baseline_threshold: 4,
            hot_threshold: 1000,
            jit_loop_free_threshold: 1000,
            ..Default::default()
        },
        true,
    )?;
    realm.eval("function targetB(x) { return (x * 5 + 2) | 0; }")?;
    let pid = realm
        .proto_id_by_name_for_test("targetB")
        .expect("targetB proto should exist");
    realm.set_proto_hotness_for_test(pid, 6);
    realm.mark_proto_no_room_for_test(pid);

    let before = realm.stats().jit_baseline_compiles;
    realm.eval("targetB(1); targetB(2);")?;
    assert_eq!(
        realm.stats().jit_baseline_compiles,
        before,
        "blocked proto must not compile baseline during no_room epoch"
    );

    realm.set_code_cache_full_for_test(true, 0);
    realm.reclaim_code_for_test();
    realm.set_code_cache_full_for_test(false, 500);
    realm.set_proto_hotness_for_test(pid, 6);
    let res = realm.eval("targetB(3)")?;
    assert_eq!(realm.format_value(res), "17");
    assert!(
        realm.stats().jit_baseline_compiles > before,
        "proto with hotness > baseline_threshold must compile baseline once unblocked"
    );
    Ok(())
}

/// (c) An evicted function stays blocked before +500 ms and recompiles once the fake clock
///     advances >= 500 ms without needing another cleanup.
#[cfg(feature = "jit")]
#[test]
fn evicted_fn_recompiles_after_500ms_without_new_cleanup() -> EcmaResult<()> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static CLOCK_C: AtomicU64 = AtomicU64::new(1_000);
    fn fake_clock_c() -> u64 {
        CLOCK_C.load(Ordering::Relaxed)
    }
    CLOCK_C.store(1_000, Ordering::Relaxed);

    let mut realm = new_realm(
        VmConfig {
            baseline_threshold: 4,
            hot_threshold: 1000,
            jit_loop_free_threshold: 1000,
            ..Default::default()
        },
        true,
    )?;
    realm.set_jit_clock_for_test(fake_clock_c);
    realm.eval("function targetC(x) { return (x * 7 + 3) | 0; }")?;
    let pid = realm
        .proto_id_by_name_for_test("targetC")
        .expect("targetC proto should exist");
    realm.eval("for (var i = 0; i < 4; i++) targetC(i);")?;
    let after_first = realm.stats().jit_baseline_compiles;
    assert!(after_first >= 1, "targetC should have compiled baseline");

    let evicted_at = realm.evict_proto_for_test(pid);
    realm.set_proto_hotness_for_test(pid, 4);
    let cleanups_before = realm.stats().jit_code_cleanups;

    CLOCK_C.store(evicted_at + 499, Ordering::Relaxed);
    let r1 = realm.eval("targetC(1)")?;
    assert_eq!(realm.format_value(r1), "10");
    assert_eq!(
        realm.stats().jit_baseline_compiles,
        after_first,
        "evicted proto must remain blocked before +500 ms"
    );

    CLOCK_C.store(evicted_at + 500, Ordering::Relaxed);
    let r2 = realm.eval("targetC(2)")?;
    assert_eq!(realm.format_value(r2), "17");
    assert!(
        realm.stats().jit_baseline_compiles > after_first,
        "evicted proto must recompile once +500 ms elapsed"
    );
    assert_eq!(
        realm.stats().jit_code_cleanups,
        cleanups_before,
        "recompilation after +500 ms must not require another cleanup"
    );
    Ok(())
}

/// (d) A generator function that received a `mark_proto_no_room` placeholder still counts
///     calls and compiles baseline after cleanup advances the epoch.
#[cfg(feature = "jit")]
#[test]
fn generator_with_no_room_placeholder_compiles_after_cleanup() -> EcmaResult<()> {
    let mut realm = new_realm(
        VmConfig {
            baseline_threshold: 4,
            hot_threshold: 1000,
            jit_loop_free_threshold: 1000,
            ..Default::default()
        },
        true,
    )?;
    realm.eval("function* targetD(n) { for (let i = 0; i < n; i++) yield i; }")?;
    let pid = realm
        .proto_id_by_name_for_test("targetD")
        .expect("targetD proto should exist");
    realm.mark_proto_no_room_for_test(pid);

    let before = realm.stats().jit_baseline_compiles;
    realm.eval("for (let v of targetD(3)) {}")?;
    assert_eq!(
        realm.stats().jit_baseline_compiles,
        before,
        "generator must not compile while blocked by no_room in current epoch"
    );

    realm.set_code_cache_full_for_test(true, 0);
    realm.reclaim_code_for_test();
    realm.set_code_cache_full_for_test(false, 500);
    let res = realm
        .eval("let s = 0; for (let r = 0; r < 6; r++) { for (let v of targetD(4)) s += v; } s")?;
    assert_eq!(realm.format_value(res), "36");
    assert!(
        realm.stats().jit_baseline_compiles > before,
        "generator with prior no_room placeholder must compile after cleanup"
    );
    Ok(())
}

/// (e) After retry wait backs off above 500 ms, refusing a brand-new function without code
///     resets retry wait back to 500 ms so cleanup becomes due after +500 ms.
#[cfg(feature = "jit")]
#[test]
fn first_refusal_without_code_resets_retry_wait_to_500ms() -> EcmaResult<()> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static CLOCK_E: AtomicU64 = AtomicU64::new(10_000);
    fn fake_clock_e() -> u64 {
        CLOCK_E.load(Ordering::Relaxed)
    }
    CLOCK_E.store(10_000, Ordering::Relaxed);

    let mut realm = new_realm(VmConfig::default(), true)?;
    realm.set_jit_clock_for_test(fake_clock_e);
    realm.eval("function targetE(x) { return (x + 1) | 0; }")?;
    let pid = realm
        .proto_id_by_name_for_test("targetE")
        .expect("targetE proto should exist");

    realm.set_code_cache_full_for_test(true, 2_000);
    assert_eq!(realm.code_reclaim_wait_ms_for_test(), 2_000);

    realm.mark_proto_no_room_for_test(pid);
    assert_eq!(
        realm.code_reclaim_wait_ms_for_test(),
        500,
        "first refusal of a function without code must reset retry wait to 500 ms"
    );

    CLOCK_E.store(10_499, Ordering::Relaxed);
    for _ in 0..4_096 {
        realm.poll_code_reclaim_timer_for_test();
    }
    assert!(
        !realm.code_reclaim_due_for_test(),
        "cleanup must not be due before +500 ms"
    );

    CLOCK_E.store(10_500, Ordering::Relaxed);
    for _ in 0..4_096 {
        realm.poll_code_reclaim_timer_for_test();
    }
    assert!(
        realm.code_reclaim_due_for_test(),
        "cleanup must be due after +500 ms once retry wait reset"
    );
    Ok(())
}
