//! Tests for Plan 23 Item C per-target-function JIT→runtime call counters
//! and hot-loop `try/finally` correctness across execution modes.

#![allow(clippy::expect_used, clippy::unwrap_used)]

#[cfg(feature = "jit")]
mod plan23_runtime_counter_tests {
    use ecmar::{Realm, VmConfig};

    fn new_jit_realm(stats: bool) -> Option<Realm> {
        let cfg = VmConfig {
            sync_jit: true,
            ..VmConfig::default()
        };
        let mut realm = Realm::with_config(cfg).ok()?;
        realm.set_jit_stats_enabled(stats);
        Some(realm)
    }

    #[test]
    fn runtime_helper_calls_populate_and_format() {
        let Some(mut realm) = new_jit_realm(true) else {
            return;
        };
        let res = realm.eval(
            r#"
            function makeClosure(k) {
                return function (x) {
                    return x + k;
                };
            }
            function hot(o, i) {
                var a = [];
                a.push(i);
                var fn = makeClosure(i);
                var s = o.id + fn(1);
                var t = 0;
                try {
                    t = s + a.length;
                } finally {
                    t += 1;
                }
                return t;
            }
            var obj = { id: 3 };
            var acc = 0;
            for (var i = 0; i < 600; i++) {
                acc += hot(obj, i);
            }
            acc;
            "#,
        );
        assert!(res.is_ok(), "eval failed: {res:?}");

        let snap = realm
            .jit_detail_stats_snapshot()
            .expect("missing jit detail stats snapshot");
        assert!(
            !snap.runtime_helper_calls.is_empty(),
            "expected runtime_helper_calls to be non-empty"
        );
        let total: u64 = snap.runtime_helper_calls.values().copied().sum();
        assert!(total > 0, "expected positive runtime helper call count");
        let saw_known_helper = snap.runtime_helper_calls.keys().any(|k| {
            matches!(
                *k,
                "jit_make_closure"
                    | "jit_array_push_one"
                    | "jit_new_array"
                    | "jit_push_try"
                    | "jit_pop_try"
                    | "jit_call"
                    | "jit_get_prop"
            )
        });
        assert!(
            saw_known_helper,
            "expected known jit_* helper in {:?}",
            snap.runtime_helper_calls
        );

        let summary = snap.format_summary();
        assert!(
            summary.contains("jit_runtime_call fn="),
            "summary missing jit_runtime_call line: {summary}"
        );
        let expected_total = format!("jit_runtime_calls_total={total}");
        assert!(
            summary.contains(&expected_total),
            "summary missing '{expected_total}': {summary}"
        );
    }

    #[test]
    fn runtime_helper_calls_disabled_when_stats_off() {
        let Some(mut realm) = new_jit_realm(false) else {
            return;
        };
        let res = realm.eval(
            "function f(x){ return x + 1; } var s = 0; for (var i = 0; i < 200; i++) s += f(i); s;",
        );
        assert!(res.is_ok(), "eval failed: {res:?}");
        assert!(realm.jit_detail_stats_snapshot().is_none());
    }
}

#[test]
fn try_finally_matches_across_modes() {
    use ecmar::{Realm, VmConfig};

    let script = r#"
        var log = 0;
        function normalTryFinally(x) {
            try {
                if (x < 0) return -x;
                return x + 1;
            } finally {
                log += 1;
            }
        }
        function throwingTryFinally(x) {
            try {
                if ((x & 3) === 0) throw x;
                return x * 2;
            } finally {
                log += 2;
            }
        }
        var sum = 0;
        var caught = 0;
        for (var i = 0; i < 500; i++) {
            sum += normalTryFinally(i);
            try {
                sum += throwingTryFinally(i);
            } catch (e) {
                caught += e;
            }
        }
        log + ':' + sum + ':' + caught;
    "#;

    let run = |cfg: VmConfig, enable_jit: bool| -> String {
        let mut realm = Realm::with_config(cfg).expect("realm creation failed");
        #[cfg(feature = "jit")]
        realm.set_jit_enabled(enable_jit);
        #[cfg(not(feature = "jit"))]
        let _ = enable_jit;
        let val = realm.eval(script).expect("script eval failed");
        realm.format_value(val)
    };

    let interp = run(VmConfig::default(), false);
    let default_jit = run(VmConfig::default(), true);
    let sync_jit = run(
        VmConfig {
            sync_jit: true,
            ..VmConfig::default()
        },
        true,
    );

    assert_eq!(default_jit, interp, "default JIT mismatch for try/finally");
    assert_eq!(sync_jit, interp, "sync JIT mismatch for try/finally");
}
