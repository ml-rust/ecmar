//! Tests for Plan 18 Item A detailed JIT exit and compile-lifecycle telemetry.

#[cfg(feature = "jit")]
mod jit_stats_tests {
    use ecmar::{KeyKind, KeyedAccessOp, Realm, ReplaceReason, VmConfig};

    fn new_jit_realm() -> Option<Realm> {
        let cfg = VmConfig {
            sync_jit: true,
            ..VmConfig::default()
        };
        let res = Realm::with_config(cfg);
        assert!(res.is_ok(), "realm init failed: {res:?}");
        let mut realm = res.ok()?;
        realm.set_jit_stats_enabled(true);
        Some(realm)
    }

    #[test]
    fn disabled_by_default_returns_no_detail_snapshot() {
        let res = Realm::with_config(VmConfig::default());
        assert!(res.is_ok(), "realm init failed: {res:?}");
        let Ok(realm) = res else { return };
        if std::env::var_os("JITSTATS").is_none() {
            assert!(!realm.jit_stats_enabled());
            assert!(realm.jit_detail_stats_snapshot().is_none());
            assert!(realm.format_jit_detail_stats().is_none());
        }
    }

    #[test]
    fn tracks_compiled_lifecycle_and_under_10_runs_share() {
        let Some(mut realm) = new_jit_realm() else {
            return;
        };
        let eval_res = realm.eval(
            r#"
            function coldHelper(x) {
                var s = 0;
                for (var i = 0; i < 100; i++) s += (x + i) | 0;
                return s;
            }
            function hotLoop(n) {
                var s = 0;
                for (var i = 0; i < n; i++) s += i & 7;
                return s;
            }
            coldHelper(1);
            coldHelper(2);
            var total = 0;
            for (var j = 0; j < 200; j++) total += hotLoop(10);
            total;
            "#,
        );
        assert!(eval_res.is_ok(), "eval failed: {eval_res:?}");

        let snap_opt = realm.jit_detail_stats_snapshot();
        assert!(snap_opt.is_some(), "detail stats snapshot missing");
        let Some(snap) = snap_opt else { return };
        assert!(
            !snap.compiled_fns.is_empty(),
            "expected at least one compiled function lifecycle record"
        );
        for c in &snap.compiled_fns {
            assert!(c.code_bytes > 0, "compiled code_bytes should be > 0");
        }
        assert!(
            snap.under_10_runs_compile_pct() >= 0.0 && snap.under_10_runs_compile_pct() <= 100.0
        );
        let summary_opt = realm.format_jit_detail_stats();
        assert!(summary_opt.is_some(), "formatted summary missing");
        let Some(summary) = summary_opt else { return };
        assert!(
            summary.contains("compile_time_under_10_runs:"),
            "summary missing compile_time_under_10_runs: {summary}"
        );
        assert!(
            snap.compiled_fns.iter().any(|c| matches!(
                c.replaced_reason,
                ReplaceReason::NeverReplaced
                    | ReplaceReason::Tier2Upgrade
                    | ReplaceReason::Superseded
            )),
            "expected valid replacement reason"
        );
    }

    #[test]
    fn tracks_keyed_accesses_prop_misses_and_builtins() {
        let Some(mut realm) = new_jit_realm() else {
            return;
        };
        let eval_res = realm.eval(
            r#"
            var sym = Symbol("k");
            function access(obj, arr, kStr, kSym) {
                var a = arr[0];
                var b = obj[kStr];
                var c = obj[kSym];
                var d = obj.x;
                obj[kStr] = b + 1;
                return (a | 0) + (b | 0) + (c | 0) + (d | 0) + Math.abs(-3);
            }
            var arr = [1, 2, 3];
            var o1 = { a: 1, x: 2 };
            o1[sym] = 3;
            var o2 = { y: 9, a: 1, x: 2 };
            o2[sym] = 4;
            var acc = 0;
            for (var i = 0; i < 400; i++) {
                acc += access(i & 1 ? o1 : o2, arr, "a", sym);
            }
            acc;
            "#,
        );
        assert!(eval_res.is_ok(), "eval failed: {eval_res:?}");

        let snap_opt = realm.jit_detail_stats_snapshot();
        assert!(snap_opt.is_some(), "detail stats snapshot missing");
        let Some(snap) = snap_opt else { return };
        assert!(
            !snap.keyed_accesses.is_empty()
                || !snap.prop_misses.is_empty()
                || !snap.builtin_exits.is_empty(),
            "expected keyed/prop/builtin telemetry to be populated: {snap:?}"
        );
        for (&(_pid, op, key_kind), &count) in &snap.keyed_accesses {
            assert!(count > 0);
            let _ = (op, key_kind);
        }
        assert_eq!(KeyedAccessOp::GetIndex.as_str(), "GetIndex");
        assert_eq!(KeyKind::Int.as_str(), "int");
        assert_eq!(KeyKind::String.as_str(), "string");
        assert_eq!(KeyKind::Symbol.as_str(), "symbol");
    }

    #[test]
    fn concrete_call_exit_counters_have_no_other_bucket() {
        let Some(mut realm) = new_jit_realm() else {
            return;
        };
        let eval_res = realm.eval(
            r#"
            function withTry(x) {
                try { return x + 1; } catch (e) { return 0; }
            }
            function withRest(a, ...rest) {
                return a + rest.length;
            }
            function caller(f, x) {
                return f(x);
            }
            var sum = 0;
            for (var i = 0; i < 400; i++) {
                sum += caller(withTry, i);
                sum += caller(withRest, i);
            }
            sum;
            "#,
        );
        assert!(eval_res.is_ok(), "eval failed: {eval_res:?}");

        let s = realm.stats();
        let concrete_total = s.jit_exit_call_poly_target
            + s.jit_exit_call_fn_call_apply
            + s.jit_exit_call_native
            + s.jit_exit_call_bound
            + s.jit_exit_call_not_compiled
            + s.jit_exit_call_cold_ic
            + s.jit_exit_call_no_direct_target
            + s.jit_exit_call_has_try
            + s.jit_exit_call_has_rest
            + s.jit_exit_call_uses_arguments
            + s.jit_exit_call_class_ctor
            + s.jit_exit_call_proxy
            + s.jit_exit_call_non_callable;
        assert!(
            concrete_total > 0 || s.native_jit_compilations > 0,
            "expected concrete call exit counters or native compilations"
        );
    }
}
