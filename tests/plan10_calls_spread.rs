//! Integration tests for Plan 10 item C (`bind`, `call`, `apply`, spread, and inline rest).

use ecmar::{EcmaError, EcmaResult, Realm, VmConfig};

fn run_with_config(source: &str, config: VmConfig) -> EcmaResult<String> {
    let mut realm = Realm::with_config(config)?;
    let value = realm.eval(source)?;
    Ok(realm.format_value(value))
}

fn modes() -> [(&'static str, VmConfig); 4] {
    [
        (
            "hot_50",
            VmConfig {
                hot_threshold: 50,
                ..VmConfig::default()
            },
        ),
        (
            "hot_50_sync",
            VmConfig {
                hot_threshold: 50,
                sync_jit: true,
                ..VmConfig::default()
            },
        ),
        (
            "nojit",
            VmConfig {
                hot_threshold: u32::MAX,
                baseline_threshold: u32::MAX,
                jit_loop_free_threshold: u32::MAX,
                max_jit_code_bytes: 0,
                ..VmConfig::default()
            },
        ),
        (
            "nobase_sync_hot_50",
            VmConfig {
                hot_threshold: 50,
                sync_jit: true,
                baseline_threshold: u32::MAX,
                ..VmConfig::default()
            },
        ),
    ]
}

fn assert_all_modes(script: &str, expected: &str) -> EcmaResult<()> {
    for (mode, config) in modes() {
        let got = run_with_config(script, config)?;
        if got != expected {
            return Err(EcmaError::TypeError(format!(
                "mode {mode}: expected {expected:?}, got {got:?}"
            )));
        }
    }
    Ok(())
}

#[test]
fn bind_args_zero_one_two_and_chained() -> EcmaResult<()> {
    let script = r#"
        function add3(a, b, c) {
            return a + b + c;
        }
        var b0 = add3.bind(null);
        var b1 = add3.bind(null, 10);
        var b2 = add3.bind(null, 10, 20);
        var c1 = add3.bind({ v: 1 }, 5).bind({ v: 2 }, 15);
        var s = 0;
        for (var i = 0; i < 300; i++) {
            s += b0(i, 1, 2) + b1(i, 3) + b2(i) + c1(i);
        }
        var g = Math.max.bind(null, 10);
        var m = 0;
        for (var j = 0; j < 200; j++) {
            m += g(j % 20);
        }
        s + "," + m;
    "#;
    // Per iteration: (i+3) + (i+13) + (i+30) + (i+20) = 4*i + 66.
    // sum_{i=0..299} (4*i + 66) = 4 * 299 * 300 / 2 + 66 * 300 = 179400 + 19800 = 199200.
    // For j % 20 in 0..19: max(10, x) sum = 11*10 + (11+..+19) = 110 + 135 = 245; * 10 = 2450.
    assert_all_modes(script, "199200,2450")
}

#[test]
fn bind_this_sloppy_strict_and_chained_winner() -> EcmaResult<()> {
    let script = r#"
        function sloppy() {
            return this === globalThis ? "global" : typeof this + ":" + (this && this.v !== undefined ? this.v : String(this));
        }
        function strictFn() {
            "use strict";
            return this === null ? "null" : (this === undefined ? "undef" : typeof this + ":" + (this && this.v !== undefined ? this.v : String(this)));
        }
        var sNull = sloppy.bind(null);
        var sUndef = sloppy.bind(undefined);
        var sPrim = sloppy.bind(7);
        var stNull = strictFn.bind(null);
        var stUndef = strictFn.bind(undefined);
        var stPrim = strictFn.bind(7);
        var obj1 = { v: 1 };
        var obj2 = { v: 2 };
        var chained = strictFn.bind(obj1).bind(obj2);
        var out = [];
        for (var i = 0; i < 150; i++) {
            if (i === 149) {
                out.push(sNull(), sUndef(), sPrim(), stNull(), stUndef(), stPrim(), chained());
            } else {
                sNull();
                sUndef();
                sPrim();
                stNull();
                stUndef();
                stPrim();
                chained();
            }
        }
        out.join("|");
    "#;
    assert_all_modes(
        script,
        "global|global|object:7|null|undef|number:7|object:1",
    )
}

#[test]
fn call_and_apply_inline_vec_nullish_and_array_like() -> EcmaResult<()> {
    let script = r#"
        function sum() {
            var total = 0;
            for (var i = 0; i < arguments.length; i++) total += arguments[i];
            return total;
        }
        function add2(a, b) { return a + b; }
        var vecArr = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        var like = { length: 3, 0: 10, 1: 20, 2: 30 };
        var s = 0;
        for (var i = 0; i < 200; i++) {
            s += add2.call(null, i, 2);
            s += add2.apply(null, [i, 3]);
            s += sum.apply(null, vecArr);
            s += sum.apply(null, null);
            s += sum.apply(null, undefined);
            s += sum.apply(null, like);
        }
        s;
    "#;
    // Per iteration: (i+2) + (i+3) + 55 + 0 + 0 + 60 = 2*i + 120.
    // sum_{i=0..199} (2*i + 120) = 199*200 + 24000 = 39800 + 24000 = 63800.
    assert_all_modes(script, "63800")
}

#[test]
fn apply_more_than_1000_arguments() -> EcmaResult<()> {
    let script = r#"
        function countAndSum() {
            var s = 0;
            for (var i = 0; i < arguments.length; i++) s += arguments[i];
            return arguments.length * 10000 + s;
        }
        var big = new Array(1200);
        for (var i = 0; i < 1200; i++) big[i] = 1;
        var res = 0;
        for (var k = 0; k < 10; k++) {
            res = countAndSum.apply(null, big);
        }
        res;
    "#;
    assert_all_modes(script, "12001200")
}

#[test]
fn patched_function_call_and_apply() -> EcmaResult<()> {
    let script = r#"
        function f(a, b) { return a + b; }
        var origCall = Function.prototype.call;
        var origApply = Function.prototype.apply;
        var s = 0;
        for (var i = 0; i < 200; i++) {
            if (i === 100) {
                Function.prototype.call = function (t, x, y) { return x + y + 10; };
                Function.prototype.apply = function (t, arr) { return arr[0] + arr[1] + 20; };
            }
            s += f.call(null, 1, 2) + f.apply(null, [3, 4]);
        }
        Function.prototype.call = origCall;
        Function.prototype.apply = origApply;
        s;
    "#;
    // 100 * (3 + 7) + 100 * (13 + 27) = 1000 + 4000 = 5000.
    assert_all_modes(script, "5000")
}

#[test]
fn spread_rest_inline_and_vec_arrays() -> EcmaResult<()> {
    let script = r#"
        function collect(...r) {
            var s = 0;
            for (var i = 0; i < r.length; i++) s += r[i];
            return s + r.length * 1000;
        }
        var small = [1, 2, 3];
        var big = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        var total = 0;
        for (var i = 0; i < 200; i++) {
            total += collect(...small) + collect(...big);
        }
        total;
    "#;
    // Per iteration: 3006 + 10055 = 13061; * 200 = 2612200.
    assert_all_modes(script, "2612200")
}

#[test]
fn spread_holes_invoke_array_prototype_getter() -> EcmaResult<()> {
    let script = r#"
        var getterHits = 0;
        Object.defineProperty(Array.prototype, "1", {
            configurable: true,
            get: function () {
                getterHits++;
                return 40;
            }
        });
        function add3(a, b, c) { return a + b + c; }
        var holey = [1, , 3];
        var s = 0;
        for (var i = 0; i < 120; i++) {
            s += add3(...holey);
        }
        delete Array.prototype["1"];
        s + "," + getterHits;
    "#;
    assert_all_modes(script, "5280,120")
}

#[test]
fn spread_patched_symbol_iterator_mid_loop() -> EcmaResult<()> {
    let script = r#"
        function take(...r) {
            return r[0] + r[1];
        }
        var orig = Array.prototype[Symbol.iterator];
        var a = [1, 2];
        var s = 0;
        for (var i = 0; i < 200; i++) {
            if (i === 100) {
                Array.prototype[Symbol.iterator] = function () {
                    var idx = 0;
                    var vals = [10, 20];
                    return {
                        next: function () {
                            if (idx < vals.length) return { value: vals[idx++], done: false };
                            return { value: undefined, done: true };
                        }
                    };
                };
            }
            s += take(...a);
        }
        Array.prototype[Symbol.iterator] = orig;
        s;
    "#;
    // 100 * 3 + 100 * 30 = 3300.
    assert_all_modes(script, "3300")
}

#[cfg(feature = "jit")]
#[test]
fn bound_call_fast_path_low_slow_entries() -> EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        hot_threshold: 50,
        sync_jit: true,
        ..VmConfig::default()
    })?;
    realm.eval(
        r#"
function f(a, b) {
  return a + b;
}
const g = f.bind(null, 1);
function run(n) {
  let sum = 0;
  for (let i = 0; i < n; i++) {
    sum += g(i);
  }
  return sum;
}
for (let w = 0; w < 100; w++) {
  run(20);
}
"#,
    )?;
    let before = realm.stats().jit_slow_bound_call;
    let out = realm.eval("run(2000)")?;
    let after = realm.stats().jit_slow_bound_call;
    let delta = after.saturating_sub(before);
    assert_eq!(realm.format_value(out), "2001000");
    assert!(
        delta < 20,
        "expected < 20 slow bound call entries (< 1% of 2000), got {delta}"
    );
    Ok(())
}

#[cfg(feature = "jit")]
#[test]
fn recreated_bind_and_apply_low_slow_entries() -> EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        hot_threshold: 50,
        sync_jit: true,
        ..VmConfig::default()
    })?;
    realm.eval(
        r#"
function outer(base, n) {
  function f(a, b) {
    return a + b;
  }
  const g = f.bind(null, base);
  let s = 0;
  for (let i = 0; i < n; i++) {
    s += g(i) + f.apply(null, [i, base]);
  }
  return s;
}
for (let w = 0; w < 60; w++) {
  outer(1, 30);
}
"#,
    )?;
    let before_bound = realm.stats().jit_slow_bound_call;
    let before_apply = realm.stats().jit_slow_apply;
    let r1 = realm.eval("outer(1, 2000)")?;
    let r2 = realm.eval("outer(5, 2000)")?;
    let delta_bound = realm
        .stats()
        .jit_slow_bound_call
        .saturating_sub(before_bound);
    let delta_apply = realm.stats().jit_slow_apply.saturating_sub(before_apply);
    // 2 * sum_{i=0}^{1999} (i + 1) = 2 * 2001000 = 4002000
    assert_eq!(realm.format_value(r1), "4002000");
    // 2 * sum_{i=0}^{1999} (i + 5) = 2 * 2009000 = 4018000
    assert_eq!(realm.format_value(r2), "4018000");
    assert!(
        delta_bound < 40,
        "expected < 40 slow bound call entries (< 1% of 4000), got {delta_bound}"
    );
    assert!(
        delta_apply < 40,
        "expected < 40 slow apply entries (< 1% of 4000), got {delta_apply}"
    );
    Ok(())
}
