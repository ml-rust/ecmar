//! Tests for Plan 22 Item C inline / lightweight JIT operations.
//!
//! Verifies semantic equivalence across interpreter, Baseline, and Cranelift,
//! plus `jit_detail_stats_snapshot().single_op_counts` staying zero for the
//! lowered hot ops on a Cranelift function.

#![allow(clippy::expect_used, clippy::unwrap_used)]

#[cfg(feature = "jit")]
mod plan22_item_c_tests {
    use ecmar::{Realm, VmConfig};

    fn interp_realm() -> Realm {
        let mut r = Realm::with_config(VmConfig {
            hot_threshold: u32::MAX,
            baseline_threshold: u32::MAX,
            jit_loop_free_threshold: u32::MAX,
            ..VmConfig::default()
        })
        .expect("interp realm");
        r.set_jit_enabled(false);
        r
    }

    fn baseline_realm() -> Realm {
        Realm::with_config(VmConfig {
            sync_jit: true,
            baseline_threshold: 2,
            hot_threshold: u32::MAX,
            jit_loop_free_threshold: u32::MAX,
            ..VmConfig::default()
        })
        .expect("baseline realm")
    }

    fn cranelift_realm() -> Realm {
        let mut r = Realm::with_config(VmConfig {
            sync_jit: true,
            baseline_threshold: u32::MAX,
            hot_threshold: 2,
            jit_loop_free_threshold: 2,
            ..VmConfig::default()
        })
        .expect("cranelift realm");
        r.set_jit_stats_enabled(true);
        r
    }

    fn assert_all_modes_eq(src: &str) {
        let mut interp = interp_realm();
        let mut base = baseline_realm();
        let mut clift = cranelift_realm();
        let i_v = interp.eval(src).expect("interp eval");
        let b_v = base.eval(src).expect("baseline eval");
        let c_v = clift.eval(src).expect("cranelift eval");
        let i_s = interp.format_value(i_v);
        let b_s = base.format_value(b_v);
        let c_s = clift.format_value(c_v);
        assert_eq!(i_s, b_s, "interpreter vs baseline mismatch");
        assert_eq!(i_s, c_s, "interpreter vs cranelift mismatch");
    }

    #[test]
    fn eq_eq_and_bang_eq_all_modes() {
        assert_all_modes_eq(
            r#"
            function check(a, b) {
                var e = a == b ? 1 : 0;
                var n = a != b ? 1 : 0;
                return e * 2 + n;
            }
            var o1 = { x: 1 };
            var o2 = { x: 1 };
            var prim = { valueOf() { return 42; } };
            var s1 = "abc";
            var s2 = "a" + "bc";
            var out = [];
            for (var i = 0; i < 60; i++) {
                var row = [
                    check(null, undefined),
                    check(null, null),
                    check(undefined, undefined),
                    check(null, 0),
                    check(undefined, false),
                    check(3, 3),
                    check(3, 4),
                    check(1.5, 1.5),
                    check(NaN, NaN),
                    check(-0, 0),
                    check(true, true),
                    check(true, false),
                    check(o1, o1),
                    check(o1, o2),
                    check(s1, s2),
                    check(s1, "abd"),
                    check("1", 1),
                    check("0", false),
                    check(prim, 42),
                    check(prim, 43),
                ];
                if (i === 59) out = row;
            }
            out.join(",");
            "#,
        );
    }

    #[test]
    fn jump_if_undef_and_nullish_all_modes() {
        assert_all_modes_eq(
            r#"
            function defParam(a = 7, b = 11) {
                return a + b;
            }
            function nullishAndOpt(o, x, y) {
                var v = x ?? y ?? 99;
                var p = o?.inner?.val ?? -1;
                return v + p;
            }
            var acc = 0;
            for (var i = 0; i < 80; i++) {
                acc += defParam(undefined, undefined);
                acc += defParam(3, undefined);
                acc += defParam(null, 5);
                acc += nullishAndOpt({ inner: { val: i } }, undefined, 1);
                acc += nullishAndOpt({ inner: null }, null, 2);
                acc += nullishAndOpt(null, 0, 5);
                acc += nullishAndOpt(undefined, false, 6);
                acc += nullishAndOpt(undefined, "", 8);
            }
            acc;
            "#,
        );
    }

    #[test]
    fn unary_pos_not_neg_all_modes() {
        assert_all_modes_eq(
            r#"
            function unaries(x) {
                var p = +x;
                var n = -x;
                var b = !x ? 1 : 0;
                var isNegZero = Object.is(n, -0) ? 1 : 0;
                var isNaNP = Number.isNaN(p) ? 1 : 0;
                var isNaNN = Number.isNaN(n) ? 1 : 0;
                return [
                    isNaNP ? "NaN" : String(p),
                    isNegZero ? "-0" : (isNaNN ? "NaN" : String(n)),
                    String(b)
                ].join(":");
            }
            var vals = [
                0,
                -0,
                1,
                -5,
                -2147483648,
                3.5,
                NaN,
                true,
                false,
                null,
                undefined,
                "42",
                "bad",
                { valueOf() { return 9; } },
                {},
            ];
            var out = "";
            for (var r = 0; r < 50; r++) {
                var parts = [];
                for (var i = 0; i < vals.length; i++) {
                    parts.push(unaries(vals[i]));
                }
                if (r === 49) out = parts.join("|");
            }
            out;
            "#,
        );
    }

    #[test]
    fn closures_and_context_across_gc_stress() {
        let src = r#"
            function run(n) {
                var fns = [];
                for (let i = 0; i < n; i++) {
                    let captured = i * 3;
                    {
                        let inner = i + 1;
                        fns.push(function (k) {
                            return captured + inner + k;
                        });
                    }
                }
                var sum = 0;
                for (var j = 0; j < fns.length; j++) {
                    sum += fns[j](j);
                }
                return sum;
            }
            run(60);
        "#;
        assert_all_modes_eq(src);

        let mut rt = cranelift_realm();
        rt.eval(
            r#"
            function run(n) {
                var fns = [];
                for (let i = 0; i < n; i++) {
                    let captured = i * 3;
                    {
                        let inner = i + 1;
                        fns.push(function (k) {
                            return captured + inner + k;
                        });
                    }
                }
                var sum = 0;
                for (var j = 0; j < fns.length; j++) {
                    sum += fns[j](j);
                }
                return sum;
            }
            "#,
        )
        .expect("define run");
        let warm = rt.eval("run(60)").expect("warm");
        rt.collect_garbage();
        let stressed = rt.eval("run(60)").expect("gc stress");
        rt.collect_garbage();
        assert_eq!(warm.as_number(), stressed.as_number());
    }

    #[test]
    fn for_in_has_key_skips_deleted_property() {
        assert_all_modes_eq(
            r#"
            function collect() {
                var o = { a: 1, b: 2, c: 3, d: 4 };
                var seen = [];
                for (var k in o) {
                    if (k === "a") delete o.c;
                    seen.push(k);
                }
                return seen.join(",");
            }
            var res = "";
            for (var i = 0; i < 80; i++) {
                res = collect();
            }
            res;
            "#,
        );
    }

    #[test]
    fn try_finally_normal_throw_and_override() {
        assert_all_modes_eq(
            r#"
            function normalPath(x) {
                var log = 0;
                try {
                    log += x;
                } finally {
                    log += 10;
                }
                return log;
            }
            function catchPath(flag) {
                var log = 0;
                try {
                    log += 1;
                    if (flag) throw 5;
                    log += 2;
                } catch (e) {
                    log += e;
                } finally {
                    log += 10;
                }
                return log;
            }
            function finallyOverride(flag) {
                try {
                    if (flag) throw new Error("boom");
                    return 1;
                } finally {
                    return 99;
                }
            }
            var acc = 0;
            for (var i = 0; i < 80; i++) {
                acc += normalPath(i);
                acc += catchPath((i & 1) === 0);
                acc += finallyOverride((i & 3) === 0);
            }
            acc;
            "#,
        );
    }

    #[test]
    fn cranelift_hot_ops_avoid_exec_single_op() {
        let mut rt = cranelift_realm();
        let res = rt.eval(
            r#"
            function makeFn(k) {
                return function (x) { return x + k; };
            }
            function hot(a, b, o, flag) {
                var s = 0;
                if (a == b) s += 1;
                if (a != b) s += 2;
                if (o == null) s += 3;
                var d = a ?? 5;
                s += d;
                s += (+b) + (-b) + (!flag ? 1 : 0);
                var f = makeFn(a);
                {
                    let scoped = a + 1;
                    s += f(scoped);
                }
                try {
                    s += 1;
                } finally {
                    s += 2;
                }
                var obj = { x: 1, y: 2, z: 3 };
                for (var k in obj) {
                    s += obj[k];
                }
                return s;
            }
            var acc = 0;
            for (var i = 0; i < 200; i++) {
                acc += hot(i, i & 3, i & 1 ? null : {}, (i & 2) === 0);
            }
            acc;
            "#,
        );
        assert!(res.is_ok(), "eval failed: {res:?}");

        let snap = rt
            .jit_detail_stats_snapshot()
            .expect("missing jit detail stats snapshot");
        let zero_ops = [
            "EqEq",
            "BangEq",
            "JumpIfUndef",
            "JumpIfNullish",
            "MakeClosure",
            "PushContext",
            "PopContext",
            "ForInHasKey",
            "PushTry",
            "PopTry",
        ];
        for op in zero_ops {
            let count = snap.single_op_counts.get(op).copied().unwrap_or(0);
            assert_eq!(
                count, 0,
                "expected single_op_counts[{op}] == 0, got {count}; all={:?}",
                snap.single_op_counts
            );
        }
    }
}
