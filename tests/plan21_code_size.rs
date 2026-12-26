//! Regression tests for Plan 21 Item B: compact JIT code size and compile time.

#![cfg(feature = "jit")]
#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::{CompiledCodeKind, EcmaResult, Realm, VmConfig};

const SHORT_F0_SRC: &str = r#"
function f0(o, k) {
    var r = { id: o.id + 0, list: [] };
    if (k > 0) {
        r.list.push(o.name);
        r.cb = function(x) { return x.id + k; };
    } else {
        r.key = "k0";
    }
    for (var p in o) r[p] = o[p];
    return r.cb ? r.cb(r) : r.id;
}
var s = 0;
var o = { id: 1, name: "n", x: 2, y: {} };
for (var r = 0; r < 2000; r++) {
    s += f0(o, r % 7);
}
s
"#;

// Regression locks: down from 10,788 B (baseline) and 24,880 B (tier 2).
#[cfg(not(feature = "ic-check"))]
const MAX_BASELINE_CODE_BYTES: usize = 4250;
const MAX_TIER2_CODE_BYTES: usize = 22_000;
#[cfg(not(debug_assertions))]
const MAX_TIER2_COMPILE_NS: u64 = 10_000_000;

fn run_with_config(cfg: VmConfig) -> EcmaResult<(f64, ecmar::JitDetailStatsSnapshot)> {
    let mut realm = Realm::with_config(cfg)?;
    realm.set_jit_stats_enabled(true);
    let val = realm.eval(SHORT_F0_SRC)?;
    let sum = val.as_number().expect("expected numeric sum");
    let snap = realm
        .jit_detail_stats_snapshot()
        .expect("jit stats enabled");
    Ok((sum, snap))
}

#[test]
fn short_f0_baseline_code_size() -> EcmaResult<()> {
    let (_sum, snap) = run_with_config(VmConfig {
        sync_jit: true,
        baseline_threshold: 2,
        hot_threshold: 10_000_000,
        jit_loop_free_threshold: 10_000_000,
        ..VmConfig::default()
    })?;

    let entry = snap
        .compiled_fns
        .iter()
        .rfind(|c| c.name == "f0" && c.tier == CompiledCodeKind::Baseline)
        .expect("expected baseline compile for f0");

    #[cfg(not(feature = "ic-check"))]
    assert!(
        entry.code_bytes <= MAX_BASELINE_CODE_BYTES,
        "baseline f0 code_bytes={} exceeds limit {} bytes",
        entry.code_bytes,
        MAX_BASELINE_CODE_BYTES,
    );
    #[cfg(feature = "ic-check")]
    assert!(entry.code_bytes > 0);
    Ok(())
}

#[test]
fn short_f0_tier2_code_size_and_compile_time() -> EcmaResult<()> {
    let (_sum, snap) = run_with_config(VmConfig {
        sync_jit: true,
        sync_tier2_budget_ns_per_sec: u64::MAX,
        baseline_threshold: u32::MAX,
        hot_threshold: 10,
        jit_loop_free_threshold: 20,
        ..VmConfig::default()
    })?;

    let entry = snap
        .compiled_fns
        .iter()
        .rfind(|c| {
            c.name == "f0" && matches!(c.tier, CompiledCodeKind::Tier2 | CompiledCodeKind::Tier1)
        })
        .expect("expected Cranelift compile for f0");

    assert!(
        entry.code_bytes <= MAX_TIER2_CODE_BYTES,
        "tier2 f0 code_bytes={} exceeds limit {} bytes",
        entry.code_bytes,
        MAX_TIER2_CODE_BYTES,
    );
    #[cfg(not(debug_assertions))]
    assert!(
        entry.compile_ns <= MAX_TIER2_COMPILE_NS,
        "tier2 f0 compile_ns={} ({:.2} ms) exceeds limit {:.2} ms",
        entry.compile_ns,
        entry.compile_ns as f64 / 1_000_000.0,
        MAX_TIER2_COMPILE_NS as f64 / 1_000_000.0,
    );
    Ok(())
}

#[test]
fn short_f0_equivalence_across_tiers() -> EcmaResult<()> {
    let (interp_sum, _) = run_with_config(VmConfig {
        baseline_threshold: u32::MAX,
        hot_threshold: u32::MAX,
        jit_loop_free_threshold: u32::MAX,
        ..VmConfig::default()
    })?;

    let (baseline_sum, _) = run_with_config(VmConfig {
        sync_jit: true,
        baseline_threshold: 2,
        hot_threshold: u32::MAX,
        jit_loop_free_threshold: u32::MAX,
        ..VmConfig::default()
    })?;

    let (tier2_sum, _) = run_with_config(VmConfig {
        sync_jit: true,
        sync_tier2_budget_ns_per_sec: u64::MAX,
        baseline_threshold: u32::MAX,
        hot_threshold: 10,
        jit_loop_free_threshold: 20,
        ..VmConfig::default()
    })?;

    assert_eq!(interp_sum, baseline_sum, "interpreter vs baseline mismatch");
    assert_eq!(interp_sum, tier2_sum, "interpreter vs tier2 mismatch");
    Ok(())
}
