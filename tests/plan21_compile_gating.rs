//! Plan 21 Item A — Compile gating, eviction backoff, pressure-aware eviction,
//! direct-call `runs` counting, Tier-2 benefit gate, and background job pruning.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::{EcmaResult, Realm, VmConfig};

/// Generates a pressure workload defining `n` distinct functions and invoking each `calls` times.
fn pressure_script(prefix: &str, count: usize, calls: usize) -> String {
    let mut s = String::from("(function(){var acc=0;var o={id:1,name:'n',x:2,y:{}};");
    for i in 0..count {
        s.push_str(&format!(
            "function {prefix}{i}(o,k){{var r={{id:o.id+{i},list:[]}};if(k>{m}){{r.list.push(o.name);r.cb=function(x){{return x.id+k}}}}else{{r.key='k{i}'}}for(var p in o)r[p]=o[p];return r.cb?r.cb(r):r.id}}\n",
            m = i % 5
        ));
    }
    s.push_str(&format!("for(var r=0;r<{calls};r++){{"));
    for i in 0..count {
        s.push_str(&format!("acc+={prefix}{i}(o,r%7);"));
    }
    s.push_str("}return acc;})()");
    s
}

/// 1. Under code pressure with deterministic synchronous compilation, eviction resets
///    hotness and backs off recompile thresholds so functions respect exact call-count
///    gates, never thrash into recompiles, and stay within the code-size cap.
#[test]
fn eviction_resets_hotness_and_backs_off() -> EcmaResult<()> {
    const MAX_BYTES: usize = 512 * 1024;
    const FN_COUNT: usize = 120;
    const CALLS_PER_FN: usize = 10;

    // Above CALLS_PER_FN: no function (outer or inner closure) may compile.
    let gated_cfg = VmConfig {
        sync_jit: true,
        baseline_threshold: 16,
        hot_threshold: u32::MAX,
        max_jit_code_bytes: MAX_BYTES,
        ..VmConfig::default()
    };
    let mut gated_realm = Realm::with_config(gated_cfg)?;
    let gated_out = gated_realm.eval(&pressure_script("e", FN_COUNT, CALLS_PER_FN))?;
    let expected = gated_realm.format_value(gated_out);
    #[cfg(feature = "jit")]
    {
        let gated_stats = gated_realm.stats();
        assert_eq!(
            gated_stats.jit_baseline_compiles, 0,
            "expected 0 baseline compiles when threshold (16) > calls ({CALLS_PER_FN})"
        );
        assert_eq!(gated_stats.jit_tier2_compiles, 0);
    }

    // Deterministic synchronous compilation + eviction backoff under tight code cap.
    let cfg = VmConfig {
        sync_jit: true,
        baseline_threshold: 10,
        hot_threshold: 10,
        jit_loop_free_threshold: 10,
        max_jit_code_bytes: MAX_BYTES,
        ..VmConfig::default()
    };
    let mut realm = Realm::with_config(cfg)?;
    let out = realm.eval(&pressure_script("e", FN_COUNT, CALLS_PER_FN))?;
    assert_eq!(realm.format_value(out), expected);

    // Compile a numeric loop function, force code pressure to evict it, then verify
    // hotness reset + backoff prevents immediate recompilation on a small call count.
    let target_src = r#"
        function targetWork(n) {
            var s = 0;
            for (var i = 0; i < n; i++) s = (s + i * 3 + 1) | 0;
            return s;
        }
        var exp = targetWork(40);
        for (var k = 0; k < 15; k++) {
            if (targetWork(40) !== exp) throw new Error("mismatch");
        }
        exp;
    "#;
    let t_exp = realm.eval(target_src)?;
    let t_exp_str = realm.format_value(t_exp);

    #[cfg(feature = "jit")]
    let compiles_before_pressure = realm.stats().native_jit_compilations;

    let mut pressure = String::new();
    for i in 0..80 {
        pressure.push_str(&format!(
            "function p{i}(n){{var s={i};for(var j=0;j<n;j++)s=(s+j*3+1)|0;return s;}}\n"
        ));
    }
    pressure.push_str("var tot=0;\n");
    for i in 0..80 {
        pressure.push_str(&format!("for(var c=0;c<12;c++)tot=(tot+p{i}(40))|0;\n"));
    }
    pressure.push_str("tot;");
    let _ = realm.eval(&pressure)?;

    #[cfg(feature = "jit")]
    let compiles_after_pressure = realm.stats().native_jit_compilations;

    let t_after = realm.eval("var r=0; for (var k=0; k<8; k++) r = targetWork(40); r;")?;
    assert_eq!(realm.format_value(t_after), t_exp_str);

    #[cfg(feature = "jit")]
    {
        let stats = realm.stats();
        assert!(
            stats.jit_code_bytes_in_use <= MAX_BYTES,
            "code in use {} exceeded cap {}",
            stats.jit_code_bytes_in_use,
            MAX_BYTES
        );
        assert_eq!(stats.jit_compile_failures, 0);
        assert!(
            compiles_before_pressure > 0,
            "expected targetWork to compile synchronously"
        );
        assert_eq!(
            stats.native_jit_compilations, compiles_after_pressure,
            "expected backoff to prevent recompiling targetWork after only 8 calls"
        );
    }
    Ok(())
}

/// 2. Under tight code pressure, a frequently-run function keeps computing exact results
///    while cold functions are evicted first and memory stays within the limit.
#[test]
fn pressure_keeps_hot_function_alive() -> EcmaResult<()> {
    let max_jit_code_bytes = 1_048_576usize;
    let cfg = VmConfig {
        hot_threshold: 16,
        max_jit_code_bytes,
        ..VmConfig::default()
    };
    let mut realm = Realm::with_config(cfg)?;
    let src = r#"
        function hotFn(n) {
            var s = 0;
            for (var i = 0; i < n; i++) s = (s + i) | 0;
            return s;
        }
        var expected = hotFn(200);
        for (var k = 0; k < 400; k++) {
            if (hotFn(200) !== expected) throw new Error("mismatch");
        }
        expected;
    "#;
    let v_exp = realm.eval(src)?;
    let expected = realm.format_value(v_exp);
    for round in 0..4 {
        let p = pressure_script(&format!("cold{round}_"), 60, 60);
        realm.eval(&p)?;
        let v_got = realm.eval("hotFn(200)")?;
        let got = realm.format_value(v_got);
        assert_eq!(got, expected);
    }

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

/// 3. Direct calls increment `DirectCallTarget::runs` and fold into `JITSTATS` snapshots.
#[test]
fn direct_calls_increment_runs_counter() -> EcmaResult<()> {
    let cfg = VmConfig {
        hot_threshold: 8,
        sync_jit: true,
        baseline_threshold: u32::MAX,
        ..VmConfig::default()
    };
    let mut realm = Realm::with_config(cfg)?;
    realm.set_jit_stats_enabled(true);
    let val = realm.eval(
        r#"
        function addPair(a, b) {
            var acc = (a + b) | 0;
            for (var k = 0; k < 4; k++) {
                acc = (acc + ((k ^ a) & 3)) | 0;
            }
            return acc;
        }
        function caller() {
            var s = 0;
            for (var i = 0; i < 2500; i++) {
                s = (s + addPair(i, 1)) | 0;
            }
            return s;
        }
        caller();
        "#,
    )?;
    assert_eq!(realm.format_value(val), "3141250");

    #[cfg(feature = "jit")]
    {
        let snap = realm
            .jit_detail_stats_snapshot()
            .expect("jit stats snapshot enabled");
        let add_pair_runs = snap
            .compiled_fns
            .iter()
            .filter(|c| c.name == "addPair")
            .map(|c| c.run_count)
            .max()
            .unwrap_or(0);
        assert!(
            add_pair_runs > 0,
            "expected non-zero run_count for direct-called addPair, got {add_pair_runs}"
        );
    }
    Ok(())
}

/// 4. Tier-2 benefit gate keeps runtime-call-heavy functions out of Tier 2
///    while promoting numeric loop functions to Tier 2.
#[test]
fn tier2_benefit_gate_filters_runtime_heavy_functions() -> EcmaResult<()> {
    // Mostly allocations and closures without a loop, so the gate rejects it. Loops,
    // including `for..in`, may reach Tier 2.
    let runtime_heavy_src = r#"
        function heavy(k) {
            var a = [{}, [], {}];
            var f = function() { return a; };
            var b = [[], {}, []];
            return k;
        }
        var sum = 0;
        for (var i = 0; i < 6000; i++) {
            sum += heavy(i % 7);
        }
        sum;
    "#;
    let loop_src = r#"
        function numericLoop(n) {
            var x = 0;
            for (var i = 0; i < n; i++) {
                x = (x + i * 3) | 0;
            }
            return x;
        }
        var sum = 0;
        for (var i = 0; i < 300; i++) {
            sum = (sum + numericLoop(50)) | 0;
        }
        sum;
    "#;

    let mut heavy_realm = Realm::with_config(VmConfig::default())?;
    heavy_realm.set_jit_stats_enabled(true);
    let heavy_val = heavy_realm.eval(runtime_heavy_src)?;
    assert_eq!(heavy_realm.format_value(heavy_val), "17997");

    let mut loop_realm = Realm::with_config(VmConfig::default())?;
    let loop_val = loop_realm.eval(loop_src)?;
    assert_eq!(loop_realm.format_value(loop_val), "1102500");

    #[cfg(feature = "jit")]
    {
        // Look at `heavy` only: the top-level loop may reach Tier 2 through background OSR.
        let snap = heavy_realm
            .jit_detail_stats_snapshot()
            .expect("jit stats snapshot enabled");
        let heavy_tiers: Vec<_> = snap
            .compiled_fns
            .iter()
            .filter(|c| c.name == "heavy")
            .map(|c| c.tier)
            .collect();
        assert!(
            !heavy_tiers.is_empty()
                && heavy_tiers
                    .iter()
                    .all(|t| *t == ecmar::CompiledCodeKind::Baseline),
            "runtime-heavy function should compile and stay in Baseline, got {heavy_tiers:?}"
        );
        // Wait briefly for background Tier-2 compile on numericLoop if async.
        let mut tier2 = loop_realm.stats().jit_tier2_compiles;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        while tier2 == 0 && std::time::Instant::now() < deadline {
            let _ = loop_realm.eval("numericLoop(50)")?;
            tier2 = loop_realm.stats().jit_tier2_compiles;
            if tier2 == 0 {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        }
        assert!(
            tier2 >= 1,
            "expected numericLoop to promote to Tier 2, got jit_tier2_compiles={tier2}"
        );
    }
    Ok(())
}

/// 5. Eviction and recompilation produce identical results across all 6 execution modes.
#[test]
fn eviction_and_recompile_all_modes() -> EcmaResult<()> {
    let workload = r#"
        function work(n) {
            var acc = 0;
            for (var i = 0; i < n; i++) {
                acc = (acc + ((i * 7) ^ (i >> 1))) | 0;
            }
            return acc;
        }
        var total = 0;
        for (var r = 0; r < 120; r++) {
            total = (total + work(40)) | 0;
        }
        total;
    "#;

    let modes: [(&str, VmConfig, bool); 6] = [
        ("default", VmConfig::default(), true),
        (
            "sync",
            VmConfig {
                sync_jit: true,
                hot_threshold: 8,
                ..VmConfig::default()
            },
            true,
        ),
        (
            "nobase",
            VmConfig {
                baseline_threshold: u32::MAX,
                hot_threshold: 8,
                ..VmConfig::default()
            },
            true,
        ),
        ("nojit", VmConfig::default(), false),
        (
            "base",
            VmConfig {
                hot_threshold: u32::MAX,
                baseline_threshold: 4,
                ..VmConfig::default()
            },
            true,
        ),
        (
            "tight_cap",
            VmConfig {
                hot_threshold: 8,
                max_jit_code_bytes: 512 * 1024,
                ..VmConfig::default()
            },
            true,
        ),
    ];

    let mut baseline_result: Option<String> = None;
    for (name, cfg, jit_enabled) in modes {
        let mut realm = Realm::with_config(cfg)?;
        if !jit_enabled {
            realm.set_jit_enabled(false);
        }
        let val = realm.eval(workload)?;
        let out = realm.format_value(val);
        if let Some(expected) = &baseline_result {
            assert_eq!(&out, expected, "mode {name} disagreed with default result");
        } else {
            baseline_result = Some(out);
        }
        if name == "tight_cap" {
            let p = pressure_script("m", 40, 20);
            let _ = realm.eval(&p)?;
            let v_after = realm.eval("work(40)")?;
            let after = realm.format_value(v_after);
            let v_single = realm.eval("var t=0;for(var i=0;i<40;i++)t=(t+((i*7)^(i>>1)))|0;t")?;
            let single = realm.format_value(v_single);
            assert_eq!(after, single, "tight_cap wrong after eviction");
        }
    }
    Ok(())
}
