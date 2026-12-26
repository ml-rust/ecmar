//! Tests for Plan 22 Item B detailed JIT exit, single-op, reentry, and IC miss counters.

#![allow(clippy::expect_used, clippy::unwrap_used)]

#[cfg(feature = "jit")]
mod plan22_item_b_tests {
    use ecmar::{Realm, VmConfig};

    fn new_jit_realm() -> Option<Realm> {
        let cfg = VmConfig {
            sync_jit: true,
            ..VmConfig::default()
        };
        let mut realm = Realm::with_config(cfg).ok()?;
        realm.set_jit_stats_enabled(true);
        Some(realm)
    }

    #[test]
    fn populates_single_op_and_typed_counters() {
        let Some(mut realm) = new_jit_realm() else {
            return;
        };
        let eval_res = realm.eval(
            r#"
            function makeAdder(k) {
                return function (x) {
                    return x + k;
                };
            }
            function work(a, b) {
                var c = 0;
                if (a == b) c = 1;
                var fn = makeAdder(a);
                var s = (a + b) | 0;
                return c + s + fn(1);
            }
            var acc = 0;
            for (var i = 0; i < 400; i++) {
                acc += work(i, i & 3);
                acc += work(i, "x");
            }
            acc;
            "#,
        );
        assert!(eval_res.is_ok(), "eval failed: {eval_res:?}");

        let snap = realm
            .jit_detail_stats_snapshot()
            .expect("missing jit detail stats snapshot");
        let summary = snap.format_summary();
        let has_single_op = !snap.single_op_counts.is_empty();
        if has_single_op {
            assert!(
                summary.contains("jit_single_op op="),
                "summary missing jit_single_op: {summary}"
            );
        }
        // Whenever EqEq/AddInt/Add/Pos/Not/Neg/JumpIfUndef/JumpIfNullish go through
        // jit_exec_single_op, typed counts must also be recorded.
        let typed_ops = [
            "EqEq",
            "BangEq",
            "AddInt",
            "Add",
            "In",
            "Pos",
            "Not",
            "Neg",
            "JumpIfUndef",
            "JumpIfNullish",
        ];
        let saw_typed_op = typed_ops
            .iter()
            .any(|name| snap.single_op_counts.contains_key(*name));
        if saw_typed_op {
            assert!(
                !snap.single_op_typed_counts.is_empty(),
                "expected single_op_typed_counts to populate when typed op exited: {:?}",
                snap.single_op_counts
            );
            assert!(
                summary.contains("jit_single_op_typed sig="),
                "summary missing jit_single_op_typed: {summary}"
            );
        }
    }

    #[test]
    fn populates_no_direct_target_and_reentry_breakdowns() {
        let Some(mut realm) = new_jit_realm() else {
            return;
        };
        let eval_res = realm.eval(
            r#"
            function makeClosure(k) {
                return function (x) {
                    return x + k;
                };
            }
            var box = {
                _v: 1,
                get v() {
                    return this._v + 1;
                },
                set v(n) {
                    this._v = n;
                }
            };
            function callee(a, b) {
                return a + (b || 0);
            }
            function caller(fn, arr) {
                var sum = 0;
                for (var i = 0; i < 60; i++) {
                    sum += callee(i);
                    sum += fn(i);
                    box.v = i;
                    sum += box.v;
                }
                arr.forEach(function (x) {
                    sum += x;
                });
                return sum;
            }
            var c = makeClosure(7);
            var arr = [1, 2, 3, 4];
            var total = 0;
            for (var j = 0; j < 200; j++) {
                total += caller(c, arr);
            }
            total;
            "#,
        );
        assert!(eval_res.is_ok(), "eval failed: {eval_res:?}");

        let stats = realm.stats();
        let snap = realm
            .jit_detail_stats_snapshot()
            .expect("missing jit detail stats snapshot");
        let summary = snap.format_summary();

        if stats.jit_exit_call_no_direct_target > 0 {
            assert!(
                !snap.no_direct_target_by_reason.is_empty(),
                "no_direct_target_by_reason empty despite jit_exit_call_no_direct_target={}",
                stats.jit_exit_call_no_direct_target
            );
            let sum: u64 = snap.no_direct_target_by_reason.values().sum();
            assert_eq!(sum, stats.jit_exit_call_no_direct_target);
            assert!(
                summary.contains("jit_exit_no_direct_target reason="),
                "summary missing jit_exit_no_direct_target: {summary}"
            );
        }

        if stats.jit_exit_reentry_from_jit > 0 {
            assert!(
                !snap.reentry_by_caller.is_empty(),
                "reentry_by_caller empty despite jit_exit_reentry_from_jit={}",
                stats.jit_exit_reentry_from_jit
            );
            let sum: u64 = snap.reentry_by_caller.values().sum();
            assert_eq!(sum, stats.jit_exit_reentry_from_jit);
            assert!(
                summary.contains("jit_exit_reentry caller="),
                "summary missing jit_exit_reentry: {summary}"
            );
        }
    }

    #[test]
    fn populates_ic_miss_reasons() {
        let Some(mut realm) = new_jit_realm() else {
            return;
        };
        let eval_res = realm.eval(
            r#"
            function readX(o) {
                return o.x;
            }
            var objs = [
                { x: 1 },
                { a: 1, x: 2 },
                { a: 1, b: 2, x: 3 },
                { a: 1, b: 2, c: 3, x: 4 },
                { a: 1, b: 2, c: 3, d: 4, x: 5 },
                { a: 1, b: 2, c: 3, d: 4, e: 5, x: 6 },
                { a: 1, b: 2, c: 3, d: 4, e: 5, f: 6, x: 7 },
                { a: 1, b: 2, c: 3, d: 4, e: 5, f: 6, g: 7, x: 8 },
                { a: 1, b: 2, c: 3, d: 4, e: 5, f: 6, g: 7, h: 8, x: 9 },
                { a: 1, b: 2, c: 3, d: 4, e: 5, f: 6, g: 7, h: 8, j: 9, x: 10 }
            ];
            var dict = { x: 10 };
            for (var k = 0; k < 120; k++) {
                dict["p" + k] = k;
            }
            delete dict.p10;
            var s = 0;
            function readDict(o) { return o.x; }
            for (var i = 0; i < 200; i++) {
                s += readX(objs[i % objs.length]);
            }
            s += readDict(dict);
            s;
            "#,
        );
        assert!(eval_res.is_ok(), "eval failed: {eval_res:?}");

        let snap = realm
            .jit_detail_stats_snapshot()
            .expect("missing jit detail stats snapshot");
        let ic = &snap.ic_miss_by_reason;
        assert!(
            ic.get("uninitialized").copied().unwrap_or(0) > 0,
            "expected uninitialized IC misses, got: {ic:?}"
        );
        assert!(
            ic.get("shape_miss").copied().unwrap_or(0) > 0,
            "expected shape_miss IC misses, got: {ic:?}"
        );
        assert!(
            ic.get("megamorphic").copied().unwrap_or(0) > 0,
            "expected megamorphic IC misses, got: {ic:?}"
        );
        assert!(
            ic.get("dict_mode").copied().unwrap_or(0) > 0,
            "expected dict_mode IC misses, got: {ic:?}"
        );
        let summary = snap.format_summary();
        assert!(
            summary.contains("jit_ic_miss reason="),
            "summary missing jit_ic_miss: {summary}"
        );
    }
}
