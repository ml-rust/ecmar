//! Regression tests for Plan 29 Part A (self-reporting direct-call tier-up threshold).

#![allow(clippy::expect_used, clippy::unwrap_used)]

#[cfg(feature = "jit")]
mod direct_call_tier_up_tests {
    use ecmar::{CompiledCodeKind, EcmaResult, Realm, VmConfig};

    #[test]
    fn callee_reaches_tier2_via_direct_calls_only() -> EcmaResult<()> {
        let mut realm = Realm::with_config(VmConfig {
            sync_jit: true,
            hot_threshold: 4,
            baseline_threshold: 2,
            jit_loop_free_threshold: 16,
            ..VmConfig::default()
        })?;
        realm.set_jit_stats_enabled(true);

        // Use a small try/finally so `callee` is never inlined into `caller`
        // while still taking the direct native-to-native call fast path.
        let src = r#"
function callee(x, y) {
    let a = (x + y) | 0;
    try {
        a = (a ^ (x * 3)) | 0;
        a = (a + (y * 7)) | 0;
    } finally {
        a = (a + 1) | 0;
    }
    return a;
}
function caller(n) {
    let acc = 0;
    for (let i = 0; i < n; i++) {
        acc = (acc + callee(i, i + 1)) | 0;
    }
    return acc;
}
caller(256);
"#;
        let first = realm.eval(src)?;
        let second = realm.eval("caller(256)")?;
        assert_eq!(first.as_number(), second.as_number());

        let snap = realm
            .jit_detail_stats_snapshot()
            .expect("JIT stats must be enabled");
        let callee_tier2 = snap
            .compiled_fns
            .iter()
            .any(|c| c.name == "callee" && c.tier == CompiledCodeKind::Tier2);
        assert!(
            callee_tier2,
            "expected `callee` to reach Tier2 via direct calls; compiled_fns={:?}",
            snap.compiled_fns
                .iter()
                .map(|c| (&c.name, c.tier, c.run_count))
                .collect::<Vec<_>>()
        );
        Ok(())
    }

    #[test]
    fn many_dummy_functions_do_not_break_direct_call_entries() -> EcmaResult<()> {
        let mut realm = Realm::with_config(VmConfig {
            sync_jit: true,
            ..VmConfig::default()
        })?;
        realm.set_jit_stats_enabled(true);

        let mut src = String::with_capacity(5_000 * 32 + 128);
        for i in 0..5_000 {
            src.push_str(&format!("function d{i}(x) {{ return x + {i}; }}\n"));
        }
        src.push_str("function hot(x) { return (x * 3 + 1) | 0; }\n");
        realm.eval(&src)?;

        let mut sum = 0.0;
        for i in 0..200 {
            let v = realm.eval(&format!("hot({i})"))?;
            sum += v.as_number().expect("hot must return a number");
        }
        assert!(sum > 0.0);

        let snap = realm
            .jit_detail_stats_snapshot()
            .expect("JIT stats must be enabled");
        assert!(
            !snap.compiled_fns.iter().any(|c| c.name.starts_with('d')),
            "dummy functions must never be compiled or promoted"
        );
        Ok(())
    }
}
