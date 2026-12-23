//! Full-GC trigger policy: a large live heap must not cause a GC per check.

use ecmar::{EcmaResult, Realm, VmConfig};

const RUNS: u64 = 20;
const PROMISES_PER_RUN: u32 = 1_500;

#[test]
fn pending_promise_growth_keeps_gc_runs_linear() -> EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        max_heap_bytes: 32 * 1024 * 1024,
        ..VmConfig::default()
    })?;
    realm.eval("var keep = [];")?;
    let script = format!(
        "for (let i = 0; i < {PROMISES_PER_RUN}; i++) {{ keep.push(new Promise(function () {{}})); }}"
    );

    let start = realm.stats().gc_runs;
    let mut per_run = Vec::new();
    for _ in 0..RUNS {
        let before = realm.stats().gc_runs;
        realm.eval(&script)?;
        per_run.push(realm.stats().gc_runs - before);
    }
    let total = realm.stats().gc_runs - start;

    // Roughly one GC per young-generation fill, never one per allocation.
    assert!(
        total <= RUNS * 4 + 16,
        "gc_runs grew too fast: total {total}, per run {per_run:?}"
    );
    // Later runs must not cost more than earlier ones (no quadratic growth).
    let half = per_run.len() / 2;
    let first: u64 = per_run.iter().take(half).sum();
    let second: u64 = per_run.iter().skip(half).sum();
    assert!(
        second <= first * 2 + 8,
        "gc_runs per run is growing: first half {first}, second half {second}"
    );
    let audit = realm.vm_mut().audit_side_bytes();
    assert!(audit.is_ok(), "{audit:?}");
    Ok(())
}
