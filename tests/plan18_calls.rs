//! Tests for Plan 18 Item C: short uncompiled-JS call path from JIT,
//! baseline-tier direct call targets, and `try`-only direct call targets
//! with pooled `FrameExtras` cleanup.

use ecmar::{EcmaResult, Realm, VmConfig};

fn modes() -> [(&'static str, VmConfig); 4] {
    [
        ("default", VmConfig::default()),
        (
            "baseline_only",
            VmConfig {
                baseline_threshold: 5,
                hot_threshold: u32::MAX,
                jit_loop_free_threshold: u32::MAX,
                ..VmConfig::default()
            },
        ),
        (
            "sync_jit",
            VmConfig {
                sync_jit: true,
                hot_threshold: 20,
                baseline_threshold: 5,
                jit_loop_free_threshold: 20,
                ..VmConfig::default()
            },
        ),
        (
            "interpreter",
            VmConfig {
                hot_threshold: u32::MAX,
                baseline_threshold: u32::MAX,
                jit_loop_free_threshold: u32::MAX,
                max_jit_code_bytes: 0,
                ..VmConfig::default()
            },
        ),
    ]
}

fn assert_eval_str(src: &str, expected: &str) -> EcmaResult<()> {
    for (name, cfg) in modes() {
        let mut realm = Realm::with_config(cfg)?;
        let val = realm.eval(src)?;
        let got = realm.format_value(val);
        assert_eq!(got, expected, "mode={name} for:\n{src}");
    }
    Ok(())
}

#[test]
fn compiled_caller_calls_uncompiled_sloppy_and_strict_this() -> EcmaResult<()> {
    let src = r#"
        function sloppyThis(x) {
            return (this === globalThis ? 1 : 0) + x;
        }
        function strictThis(x) {
            "use strict";
            return (this === undefined ? 10 : 0) + x;
        }
        function driver(fn, n) {
            let acc = 0;
            for (let i = 0; i < n; i++) {
                acc += fn(1);
            }
            return acc;
        }
        // Warm driver first while callees are cold.
        let s1 = driver(sloppyThis, 50);
        let s2 = driver(strictThis, 50);
        s1 + ":" + s2;
    "#;
    assert_eval_str(src, "100:550")
}

#[test]
fn compiled_caller_calls_uncompiled_rest_and_arguments() -> EcmaResult<()> {
    let src = r#"
        function withRest(a, ...rest) {
            let sum = a;
            for (let i = 0; i < rest.length; i++) sum += rest[i];
            return sum;
        }
        function withArgs() {
            let sum = 0;
            for (let i = 0; i < arguments.length; i++) sum += arguments[i];
            return sum;
        }
        function caller(fn, n) {
            let total = 0;
            for (let i = 0; i < n; i++) {
                total += fn(1, 2, 3, 4);
            }
            return total;
        }
        caller(withRest, 300) + ":" + caller(withArgs, 300);
    "#;
    assert_eval_str(src, "3000:3000")
}

#[test]
fn compiled_caller_calls_baseline_callee_normal_bailout_and_error() -> EcmaResult<()> {
    let src = r#"
        function addPair(a, b) {
            let s = a + b;
            return s;
        }
        function mayBail(x, obj) {
            let y = x + 1;
            if (obj) return y + obj.v;
            return y;
        }
        function mayThrow(x) {
            let y = x + 2;
            if (x === 99) throw new TypeError("boom");
            return y;
        }
        function run(n) {
            let acc = 0;
            for (let i = 0; i < n; i++) {
                acc += addPair(i, 1);
            }
            let b = 0;
            for (let i = 0; i < 40; i++) {
                b += mayBail(i, i === 30 ? { v: 100 } : null);
            }
            let caught = 0;
            let t = 0;
            for (let i = 0; i < 100; i++) {
                try {
                    t += mayThrow(i);
                } catch (e) {
                    if (e instanceof TypeError && e.message === "boom") {
                        caught += 1;
                    }
                }
            }
            return acc + ":" + b + ":" + t + ":" + caught;
        }
        run(500);
    "#;
    assert_eval_str(src, "125250:920:5049:1")
}

#[test]
fn compiled_caller_direct_calls_try_catch_finally_callee() -> EcmaResult<()> {
    let src = r#"
        function tryNormal(x) {
            let r = 0;
            try {
                r = x + 3;
            } catch (e) {
                r = -1;
            } finally {
                r += 1;
            }
            return r;
        }
        function tryThrowCatch(x) {
            let r = 0;
            try {
                if ((x & 1) === 0) throw x;
                r = x + 1;
            } catch (e) {
                r = e + 2;
            } finally {
                r += 1;
            }
            return r;
        }
        function run(n) {
            let a = 0;
            let b = 0;
            for (let i = 0; i < n; i++) {
                a += tryNormal(i);
                b += tryThrowCatch(i);
            }
            return a + ":" + b;
        }
        run(10500);
    "#;
    // tryNormal(i) = i + 4 -> sum_{0..10500} = 10499*10500/2 + 4*10500 = 55119750 + 42000 = 55161750
    // tryThrowCatch(i): even -> i+3, odd -> i+2 -> sum = 55119750 + 5250*3 + 5250*2 = 55119750 + 26250 = 55146000
    assert_eval_str(src, "55161750:55146000")
}

#[test]
fn compiled_caller_handles_uncompiled_hotness_promotion() -> EcmaResult<()> {
    let src = r#"
        function promoted(x) {
            return x * 2 + 1;
        }
        function outer(n) {
            let s = 0;
            for (let i = 0; i < n; i++) {
                s += promoted(i);
            }
            return s;
        }
        outer(2000);
    "#;
    assert_eval_str(src, "4000000")
}

#[test]
fn compiled_caller_cross_realm_error_is_materialized() -> EcmaResult<()> {
    let src = r#"
        function fail() {
            throw new RangeError("bad");
        }
        function callFail(fn) {
            return fn();
        }
        let ok = false;
        for (let i = 0; i < 60; i++) {
            try {
                callFail(fail);
            } catch (e) {
                ok = e instanceof RangeError && e.message === "bad";
            }
        }
        ok;
    "#;
    assert_eval_str(src, "true")
}
