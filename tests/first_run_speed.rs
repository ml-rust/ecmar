//! Regression tests for Plan 45 Parts B & C:
//! - First-run loops enter optimised code in default background JIT mode with low runtime-call overhead.
//! - `String.prototype.charCodeAt` / `charAt` handle `i % 11` (ArithI32 Mod) and boxed `f64` indices
//!   without bouncing to `jit_call`.

#![cfg(feature = "jit")]
#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::time::{Duration, Instant};

use ecmar::{EcmaResult, Realm, VmConfig};

struct LoopCase {
    name: &'static str,
    setup: &'static str,
    body: &'static str,
    turns: u64,
    direct_helpers: &'static [&'static str],
}

const FIRST_LOOP_CASES: &[LoopCase] = &[
    LoopCase {
        name: "global write + Math",
        setup: "var gg = 0; const N = 300000;",
        body: "for (let i = 0; i < N; i++) gg = gg + Math.max(i & 7, 3); return gg;",
        turns: 300_000,
        direct_helpers: &[],
    },
    LoopCase {
        name: "local + Math",
        setup: "const N = 300000;",
        body: "let s = 0; for (let i = 0; i < N; i++) s += Math.max(i, 3); return s;",
        turns: 300_000,
        direct_helpers: &[],
    },
    LoopCase {
        name: "local only",
        setup: "const N = 300000;",
        body: "let s = 0; for (let i = 0; i < N; i++) s += i & 7; return s;",
        turns: 300_000,
        direct_helpers: &[],
    },
    LoopCase {
        name: "property + method",
        setup: "const N = 300000; const o = { a: 1, f(x) { return x + 1; } };",
        body: "let s = 0; for (let i = 0; i < N; i++) { o.a = i; s += o.f(i); } return s;",
        turns: 300_000,
        direct_helpers: &[],
    },
    LoopCase {
        name: "string",
        setup: "const N = 300000; const t = 'hello world';",
        body: "let s = 0; for (let i = 0; i < N; i++) s += t.charCodeAt(i % 11); return s;",
        turns: 300_000,
        direct_helpers: &[],
    },
    LoopCase {
        name: "array push",
        setup: "const N = 300000;",
        body: "const a = []; for (let i = 0; i < N / 4; i++) a.push(i); return a.length;",
        turns: 75_000,
        direct_helpers: &["jit_array_push_one"],
    },
    LoopCase {
        name: "closure call",
        setup: "const N = 300000; const f = x => x * 2;",
        body: "let s = 0; for (let i = 0; i < N; i++) s += f(i); return s;",
        turns: 300_000,
        direct_helpers: &[],
    },
    LoopCase {
        name: "map",
        setup: "const N = 300000; const m = new Map();",
        body: "let s = 0; for (let i = 0; i < N / 4; i++) { m.set(i & 63, i); s += m.get(i & 31); } return s;",
        turns: 75_000,
        direct_helpers: &["jit_map_get", "jit_map_set"],
    },
    LoopCase {
        name: "object literal",
        setup: "const N = 300000;",
        body: "let s = 0; for (let i = 0; i < N / 2; i++) { const q = { x: i, y: 2 }; s += q.x + q.y; } return s;",
        turns: 150_000,
        direct_helpers: &[],
    },
    LoopCase {
        name: "regexp",
        setup: "const N = 300000; const r = /b/;",
        body: "let s = 0; for (let i = 0; i < N / 8; i++) if (r.test('abc')) s++; return s;",
        turns: 37_500,
        direct_helpers: &["jit_regexp_test"],
    },
];

fn wait_for_opt_entry(realm: &mut Realm, script: &str) -> EcmaResult<()> {
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        let stats = realm.stats();
        if stats.opt_runs + stats.legacy_tier2_runs >= 1 {
            return Ok(());
        }
        assert!(
            Instant::now() < deadline,
            "background compile did not install optimised code within 60s (opt_compiles={}, legacy_tier2_compiles={})",
            stats.opt_compiles,
            stats.legacy_tier2_compiles
        );
        std::thread::sleep(Duration::from_millis(10));
        let _ = realm.eval(script)?;
    }
}

#[test]
fn first_run_loops_enter_optimised_code_low_runtime_calls() -> EcmaResult<()> {
    for case in FIRST_LOOP_CASES {
        let mut realm = Realm::with_config(VmConfig::default())?;
        realm.set_jit_stats_enabled(true);
        realm.eval(case.setup)?;
        let fn_src = format!("function run() {{ {} }} run();", case.body);
        let _ = realm.eval(&fn_src)?;

        let stats = realm.stats();
        if stats.opt_runs + stats.legacy_tier2_runs == 0 {
            wait_for_opt_entry(&mut realm, "run();")?;
        }
        let stats = realm.stats();
        assert!(
            stats.opt_runs + stats.legacy_tier2_runs >= 1,
            "{}: expected optimised code execution (opt_runs={}, legacy_tier2_runs={})",
            case.name,
            stats.opt_runs,
            stats.legacy_tier2_runs
        );

        let before_snap = realm
            .jit_detail_stats_snapshot()
            .expect("missing jit detail stats snapshot");
        let before_calls: u64 = before_snap
            .runtime_helper_calls
            .iter()
            .filter(|(name, _)| !case.direct_helpers.contains(name))
            .map(|(_, count)| *count)
            .sum();
        let _ = realm.eval("run();")?;
        let after_snap = realm
            .jit_detail_stats_snapshot()
            .expect("missing jit detail stats snapshot");
        let after_calls: u64 = after_snap
            .runtime_helper_calls
            .iter()
            .filter(|(name, _)| !case.direct_helpers.contains(name))
            .map(|(_, count)| *count)
            .sum();
        let delta_calls = after_calls.saturating_sub(before_calls);
        let limit = case.turns / 5;
        assert!(
            delta_calls < limit,
            "{}: too many runtime helper calls in optimised code: {} >= {} (breakdown: {:?})",
            case.name,
            delta_calls,
            limit,
            after_snap.runtime_helper_calls
        );
    }
    Ok(())
}

#[test]
fn char_code_at_mod_and_float_indices_stay_in_compiled_code() -> EcmaResult<()> {
    let correctness_src = r#"
function checkAll() {
  const t = "hello world";
  let sMod = 0;
  for (let i = 0; i < 2000; i++) sMod += t.charCodeAt(i % 11);

  let sHalf = 0;
  for (let i = 0; i < 20; i++) sHalf += t.charCodeAt(i * 0.5);

  let cMod = "";
  for (let i = 0; i < 22; i++) cMod += t.charAt(i % 11);

  const edgeCodes = [
    t.charCodeAt(-0.0),
    t.charCodeAt(-0.5),
    Number.isNaN(t.charCodeAt(-1.0)),
    t.charCodeAt(NaN),
    Number.isNaN(t.charCodeAt(Infinity)),
    Number.isNaN(t.charCodeAt(-Infinity)),
    t.charCodeAt(3.9),
    Number.isNaN(t.charCodeAt(2147483648.0)),
    t.charCodeAt(undefined),
  ].join(",");

  const edgeChars = [
    t.charAt(-0.0),
    t.charAt(-0.5),
    t.charAt(-1.0),
    t.charAt(NaN),
    t.charAt(Infinity),
    t.charAt(-Infinity),
    t.charAt(3.9),
    t.charAt(2147483648.0),
    t.charAt(undefined),
  ].join("|");

  return [sMod, sHalf, cMod, edgeCodes, edgeChars].join(";");
}
checkAll();
"#;

    let mut interp = Realm::with_config(VmConfig {
        hot_threshold: u32::MAX,
        baseline_threshold: u32::MAX,
        jit_loop_free_threshold: u32::MAX,
        ..VmConfig::default()
    })?;
    let expected_val = interp.eval(correctness_src)?;
    let expected = interp.format_value(expected_val);

    let mut jit = Realm::with_config(VmConfig {
        sync_jit: true,
        ..VmConfig::default()
    })?;
    jit.eval(correctness_src)?;
    let mut actual = String::new();
    for _ in 0..5 {
        let actual_val = jit.eval("checkAll();")?;
        actual = jit.format_value(actual_val);
    }
    assert_eq!(actual, expected);

    // Performance/runtime-call check in default background JIT mode.
    let perf_src = r#"
function runCharCodeAtMod() {
  let s = 0;
  const t = "hello world";
  for (let i = 0; i < 300000; i++) s += t.charCodeAt(i % 11);
  return s;
}
runCharCodeAtMod();
"#;
    let mut realm = Realm::with_config(VmConfig::default())?;
    realm.set_jit_stats_enabled(true);
    let _ = realm.eval(perf_src)?;
    if realm.stats().opt_runs + realm.stats().legacy_tier2_runs == 0 {
        wait_for_opt_entry(&mut realm, "runCharCodeAtMod();")?;
    }
    let stats = realm.stats();
    assert!(
        stats.opt_runs + stats.legacy_tier2_runs >= 1,
        "expected optimised code execution (opt_runs={}, legacy_tier2_runs={})",
        stats.opt_runs,
        stats.legacy_tier2_runs
    );

    let before = realm
        .jit_detail_stats_snapshot()
        .expect("missing jit detail stats snapshot");
    let before_call = before
        .runtime_helper_calls
        .get("jit_call")
        .copied()
        .unwrap_or(0);
    let before_total: u64 = before.runtime_helper_calls.values().sum();
    let _ = realm.eval("runCharCodeAtMod();")?;
    let after = realm
        .jit_detail_stats_snapshot()
        .expect("missing jit detail stats snapshot");
    let jit_call_count = after
        .runtime_helper_calls
        .get("jit_call")
        .copied()
        .unwrap_or(0)
        .saturating_sub(before_call);
    let runtime_calls_total = after
        .runtime_helper_calls
        .values()
        .sum::<u64>()
        .saturating_sub(before_total);
    assert!(
        jit_call_count < 60_000,
        "expected jit_call < 60000 for charCodeAt(i % 11), got {} (all: {:?})",
        jit_call_count,
        after.runtime_helper_calls
    );
    assert!(
        runtime_calls_total < 60_000,
        "expected runtime_calls_total < 60000 for charCodeAt(i % 11), got {} (all: {:?})",
        runtime_calls_total,
        after.runtime_helper_calls
    );
    Ok(())
}
