//! Regression test for Plan 30 Part F: unprofiled Tier-2 call sites collect
//! IC feedback, trigger a recompile, and inline the newly profiled callee.
#![cfg(feature = "jit")]
#![allow(clippy::expect_used)]

use ecmar::{JsValue, Realm, VmConfig};

fn run_with_config(src: &str, cfg: VmConfig, enable_jit: bool) -> (JsValue, ecmar::VmStats) {
    let mut realm = Realm::with_config(cfg).expect("realm init");
    realm.set_jit_enabled(enable_jit);
    let val = realm.eval(src).expect("eval");
    let stats = realm.stats();
    (val, stats)
}

#[test]
fn unprofiled_branch_call_site_triggers_recompile_and_inlines() {
    let src = r#"
function rotr(v, n) {
    return (v >>> n) | (v << (32 - n));
}
function outer(x, branch) {
    let s = x | 0;
    for (let k = 0; k < 4; k++) {
        if (branch === 1) {
            s = (s + rotr(s, 7)) | 0;
        } else {
            s = (s + rotr(s, 13)) | 0;
        }
    }
    return s;
}
let out = 0;
// Warm branch 1 past Tier-2 compile while branch 2's CallIc is still Uninitialized.
for (let i = 0; i < 200; i++) {
    out = (out + outer(i ^ 0x12345678, 1)) | 0;
}
// Exercise branch 2 so its CallIc populates, bumps ic_epoch, and triggers a recompile.
for (let i = 0; i < 200; i++) {
    out = (out + outer(i ^ 0x87654321, 2)) | 0;
}
out;
"#;

    let jit_cfg = VmConfig {
        baseline_threshold: 10,
        hot_threshold: 40,
        sync_jit: true,
        ..VmConfig::default()
    };
    let (jit_val, stats) = run_with_config(src, jit_cfg, true);
    let (nojit_val, _) = run_with_config(src, VmConfig::default(), false);

    assert_eq!(
        jit_val.as_int(),
        nojit_val.as_int(),
        "JIT result {jit_val:?} did not match NOJIT result {nojit_val:?}"
    );
    assert!(
        stats.jit_calls_inlined >= 2,
        "expected both rotr call sites to be inlined after recompile, got stats: {stats:?}"
    );
    assert!(
        stats.jit_tier1_compiles + stats.jit_tier2_compiles >= 2,
        "expected outer to recompile after branch 2 populated CallIc, got stats: {stats:?}"
    );
}
