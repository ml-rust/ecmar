//! Errors thrown by optimized code reach the right handler.

#![allow(clippy::panic, clippy::unwrap_used)]

use ecmar::{Realm, VmConfig};

fn check(src: &str, expected: &str) {
    let mut realm = Realm::with_config(VmConfig {
        sync_jit: true,
        baseline_threshold: u32::MAX,
        hot_threshold: 8,
        jit_loop_free_threshold: 4,
        ..VmConfig::default()
    })
    .unwrap();
    let v = realm.eval(src).unwrap();
    assert_eq!(realm.format_value(v), expected);
}

/// `f5` throws outside its own `try`, so only the `try` in `f4` may catch the error.
#[test]
fn throw_outside_try_reaches_the_caller() {
    let src = r#"
        function run(depth) {
            function checkLocals(tag, i, d, s, o, a, seed) {
                if (i !== seed * 10 + 1) throw new Error(tag + ":i:" + i);
                if (d !== seed + 0.5) throw new Error(tag + ":d:" + d);
                if (s !== "str-" + seed) throw new Error(tag + ":s:" + s);
                if (o.k !== seed * 3) throw new Error(tag + ":o:" + o.k);
                if (a.length !== 3 || a[0] !== seed || a[1] !== seed + 1 || a[2] !== seed + 2) {
                    throw new Error(tag + ":a:" + a);
                }
            }
            function f5(doThrow) {
                var i = 51, d = 5.5, s = "str-5", o = { k: 15 }, a = [5, 6, 7];
                var caught = "none";
                if (depth === 5) {
                    try {
                        if (doThrow) throw new Error("boom5");
                    } catch (e) {
                        caught = e.message;
                    }
                    checkLocals("f5", i, d, s, o, a, 5);
                    return caught;
                }
                if (doThrow) throw new Error("boom5");
                checkLocals("f5", i, d, s, o, a, 5);
                return caught;
            }
            function f4(doThrow) {
                var i = 41, d = 4.5, s = "str-4", o = { k: 12 }, a = [4, 5, 6];
                var r;
                if (depth === 4) {
                    try { r = f5(doThrow); } catch (e) { r = "c4:" + e.message; }
                } else {
                    r = f5(doThrow);
                }
                checkLocals("f4", i, d, s, o, a, 4);
                return r;
            }
            function f3(doThrow) {
                var i = 31, d = 3.5, s = "str-3", o = { k: 9 }, a = [3, 4, 5];
                var r;
                r = f4(doThrow);
                checkLocals("f3", i, d, s, o, a, 3);
                return r;
            }
            function f2(doThrow) {
                var i = 21, d = 2.5, s = "str-2", o = { k: 6 }, a = [2, 3, 4];
                var r;
                r = f3(doThrow);
                checkLocals("f2", i, d, s, o, a, 2);
                return r;
            }
            function f1(doThrow) {
                var i = 11, d = 1.5, s = "str-1", o = { k: 3 }, a = [1, 2, 3];
                var r;
                r = f2(doThrow);
                checkLocals("f1", i, d, s, o, a, 1);
                return r;
            }
            function f0(doThrow) {
                var i = 1, d = 0.5, s = "str-0", o = { k: 0 }, a = [0, 1, 2];
                var r;
                r = f1(doThrow);
                checkLocals("f0", i, d, s, o, a, 0);
                return r;
            }
            for (var w = 0; w < 3000; w++) {
                f0(false);
            }
            return f0(true);
        }
        var out = [];
        for (var n = 0; n < 8; n++) out.push(run(4));
        out.join();
    "#;
    // When the optimized code is installed varies between runs.
    for _ in 0..3 {
        check(src, &["c4:boom5"; 8].join(","));
    }
}

#[test]
fn throw_in_a_hot_setter() {
    check(
        "var c = 0, o = { set p(v) { if (v % 100 == 0) throw 1; } };
         for (var k = 0; k < 9000; k++) { try { o.p = k; } catch (e) { c++; } }
         c",
        "90",
    );
}
