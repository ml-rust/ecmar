//! Plan 31 Part D1 tests: typed SSA optimising compiler (`src/jit/opt`) lowering,
//! guards/deopts, arithmetic, bitwise ops, comparisons, and interpreter parity.
#![cfg(feature = "jit")]
#![allow(clippy::expect_used, clippy::panic)]

use ecmar::{JsValue, Realm, VmConfig};

fn eval_with_cfg(src: &str, cfg: VmConfig, label: &str) -> (String, ecmar::VmStats) {
    let mut realm = Realm::with_config(cfg).expect("realm init");
    let val: JsValue = realm.eval(src).unwrap_or_else(|e| panic!("{label}: {e:?}"));
    (realm.format_value(val), realm.stats())
}

fn sync_tier2_cfg() -> VmConfig {
    VmConfig {
        baseline_threshold: u32::MAX,
        hot_threshold: 20,
        sync_jit: true,
        ..VmConfig::default()
    }
}

fn nojit_cfg() -> VmConfig {
    VmConfig {
        baseline_threshold: u32::MAX,
        hot_threshold: u32::MAX,
        ..VmConfig::default()
    }
}

fn assert_matches_interp(src: &str, expected: &str) {
    let (interp, _) = eval_with_cfg(src, nojit_cfg(), "NOJIT");
    let (opt, opt_stats) = eval_with_cfg(src, sync_tier2_cfg(), "Tier2-OPT");
    let (default, _) = eval_with_cfg(src, VmConfig::default(), "default");
    assert_eq!(interp, expected, "interpreter mismatch for:\n{src}");
    assert_eq!(opt, interp, "Tier-2 opt mismatch for:\n{src}");
    assert_eq!(default, interp, "default mismatch for:\n{src}");
    let _ = opt_stats;
}

#[test]
fn count_loop_wrapping_i32_matches_interpreter() {
    let src = r#"
        function count() {
            let s = 0;
            for (let i = 0; i < 400; i++) {
                s = (s + i) | 0;
            }
            return s;
        }
        let out = 0;
        for (let k = 0; k < 40; k++) out = count();
        out;
    "#;
    let (interp, _) = eval_with_cfg(src, nojit_cfg(), "NOJIT");
    let (opt, stats) = eval_with_cfg(src, sync_tier2_cfg(), "Tier2-OPT");
    assert_eq!(interp, "79800");
    assert_eq!(opt, "79800");
    assert!(
        stats.jit_tier2_compiles > 0,
        "expected Tier-2 compilation for hot count() loop"
    );
}

#[test]
fn check_int_deopt_overflow_and_mid_loop_matches_interpreter() {
    let src = r#"
        let calls = 0;
        function addOne(x) {
            return x + 1;
        }
        function addWithSideEffect(a, b) {
            calls = calls + 1;
            return a + b;
        }
        let r1 = 0;
        for (let i = 0; i < 50; i++) r1 = addOne(i);
        // Overflow 2147483647 + 1 -> 2147483648
        let r2 = addOne(2147483647);
        // First-pass type change inside warm function
        let r3 = addOne(1.5);
        // Mid-loop type change with side effect counted exactly once per call
        let r4 = 0;
        for (let i = 0; i < 50; i++) {
            r4 = addWithSideEffect(i === 35 ? 2147483647 : i, 1);
        }
        [r1, r2, r3, r4, calls].join(",");
    "#;
    assert_matches_interp(src, "50,2147483648,2.5,50,50");
}

#[test]
fn float_arith_bitwise_and_comparisons_match_interpreter() {
    let src = r#"
        function arith(a, b) {
            let x = a + b;
            let y = a - b;
            let z = a * b;
            let d = a / b;
            let m = a % b;
            let n = -a;
            return x + y + z + d + m + n;
        }
        function bits(a, b) {
            let r = (a | b) ^ (a & b);
            r = (r << (b & 31)) | 0;
            r = r >> 1;
            let u = ((-1) >>> 0);
            let nb = ~a;
            return r + u + nb;
        }
        function cmps(a, b) {
            let c = 0;
            if (a < b) c += 1;
            if (a <= b) c += 2;
            if (a > b) c += 4;
            if (a >= b) c += 8;
            if (a === b) c += 16;
            if (a !== b) c += 32;
            return c;
        }
        let sa = 0, sb = 0, sc = 0;
        for (let i = 1; i <= 50; i++) {
            sa += arith(i + 0.5, 2.0);
            sb += bits(i, i % 7);
            sc += cmps(i, 25);
        }
        let special = (NaN !== NaN ? 1 : 0) + (-0 === 0 ? 2 : 0) + (NaN === NaN ? 4 : 0);
        [sa.toFixed(2), sb, sc, special].join(",");
    "#;
    let (interp, _) = eval_with_cfg(src, nojit_cfg(), "NOJIT");
    let (opt, _) = eval_with_cfg(src, sync_tier2_cfg(), "Tier2-OPT");
    let (default, _) = eval_with_cfg(src, VmConfig::default(), "default");
    assert_eq!(opt, interp);
    assert_eq!(default, interp);
}

#[test]
fn overflow_add_2147483647_plus_1() {
    let src = r#"
        function bump(n) {
            return n + 1;
        }
        let last = 0;
        for (let i = 0; i < 60; i++) {
            last = bump(i);
        }
        let ovf = bump(2147483647);
        last + "," + ovf;
    "#;
    assert_matches_interp(src, "60,2147483648");
}
