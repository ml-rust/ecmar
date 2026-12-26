//! JIT call-site inlining and refusal telemetry tests.
#![cfg(feature = "jit")]
#![allow(clippy::expect_used)]

use ecmar::{JsValue, Realm, VmConfig};

fn run_with_config(src: &str, cfg: VmConfig) -> (JsValue, ecmar::VmStats) {
    let mut realm = Realm::with_config(cfg).expect("realm init");
    let val = realm.eval(src).expect("eval");
    let stats = realm.stats();
    (val, stats)
}

#[test]
fn tiny_pure_helper_inlined_in_large_fn_after_baseline() {
    let mut src = String::from(
        r#"
function rotr(x, n) {
    return (x >>> n) | (x << (32 - n));
}
function largeCaller(seed) {
"#,
    );
    // Force reg_count > 64 so `is_large_fn == true`.
    for i in 0..70 {
        src.push_str(&format!("    let v{i} = (seed + {i}) | 0;\n"));
    }
    src.push_str(
        r#"
    let acc = seed | 0;
    for (let i = 0; i < 80; i++) {
        acc = (acc + rotr(acc ^ i, 7) + rotr(acc + i, 13)) | 0;
    }
    let sum = acc;
"#,
    );
    for i in 0..70 {
        src.push_str(&format!("    sum = (sum + v{i}) | 0;\n"));
    }
    src.push_str(
        r#"
    return sum | 0;
}
let out = 0;
for (let k = 0; k < 250; k++) {
    out = (out + largeCaller(k)) | 0;
}
out;
"#,
    );

    let cfg = VmConfig {
        baseline_threshold: 10,
        hot_threshold: 60,
        sync_jit: true,
        ..VmConfig::default()
    };
    let (val, stats) = run_with_config(&src, cfg);
    assert!(
        val.as_int().is_some(),
        "expected integer result, got {val:?}"
    );
    assert!(
        stats.jit_calls_inlined >= 1,
        "expected at least one inlined call site in large Tier-2 fn, got stats: {stats:?}"
    );
}

#[test]
fn non_pure_helper_refused_with_not_pure_reason() {
    let src = r#"
function impure(x) {
    try {
        return (x + 1) | 0;
    } catch (e) {
        return 0;
    }
}
function caller(seed) {
    let acc = seed | 0;
    for (let i = 0; i < 80; i++) {
        acc = (acc + impure(acc ^ i)) | 0;
    }
    return acc | 0;
}
let out = 0;
for (let k = 0; k < 250; k++) {
    out = (out + caller(k)) | 0;
}
out;
"#;

    let cfg = VmConfig {
        baseline_threshold: 10,
        hot_threshold: 60,
        sync_jit: true,
        ..VmConfig::default()
    };
    let (val, stats) = run_with_config(src, cfg);
    assert!(
        val.as_int().is_some(),
        "expected integer result, got {val:?}"
    );
    assert!(
        stats.jit_inline_refused_not_pure >= 1,
        "expected refused_not_pure >= 1, got stats: {stats:?}"
    );
    assert_eq!(
        stats.jit_calls_inlined, 0,
        "impure helper must not increment jit_calls_inlined, got stats: {stats:?}"
    );
}
