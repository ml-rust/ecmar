//! Tests for Plan 22 Item A.5: cold in-loop TypedArray index sites in functions
//! OSR-compiled or promoted during an earlier loop keep the native fast path.

#![allow(clippy::expect_used, clippy::unwrap_used)]

#[cfg(feature = "jit")]
mod plan22_typed_array_tests {
    use ecmar::{EcmaResult, KeyedAccessOp, Realm, VmConfig};

    const SCRIPT: &str = r#"
function run() {
    var N = 20000;
    var a = new Uint8Array(N);
    var b = new Uint8Array(N);
    var c = new Int32Array(N);
    var p = 0;
    var seed = 1;
    while (p < N) {
        seed = (Math.imul(seed, 1103515245) + 12345) | 0;
        var v = (seed >>> 16) & 255;
        a[p] = v;
        b[p] = v;
        p++;
    }
    for (var i = 0; i < N; i++) {
        c[i] = ((i * 13) ^ (i >> 2)) | 0;
    }
    for (var k = 0; k < N; k++) {
        if (b[k] !== a[k]) return -1;
    }
    var sum = 0;
    for (var j = 0; j < N; j++) {
        sum = (sum * 31 + c[j]) | 0;
    }
    return sum;
}
run();
"#;

    #[test]
    fn multi_loop_typed_array_matches_across_modes_and_avoids_slow_get_index() -> EcmaResult<()> {
        let modes: [(&str, VmConfig, bool); 4] = [
            ("nojit", VmConfig::default(), false),
            (
                "base",
                VmConfig {
                    hot_threshold: u32::MAX,
                    baseline_threshold: 4,
                    ..VmConfig::default()
                },
                true,
            ),
            (
                "sync",
                VmConfig {
                    sync_jit: true,
                    hot_threshold: 8,
                    ..VmConfig::default()
                },
                true,
            ),
            (
                "nobase",
                VmConfig {
                    sync_jit: true,
                    baseline_threshold: u32::MAX,
                    hot_threshold: 8,
                    ..VmConfig::default()
                },
                true,
            ),
        ];

        let mut expected: Option<i32> = None;
        for (name, cfg, jit_enabled) in modes {
            let mut realm = Realm::with_config(cfg)?;
            if !jit_enabled {
                realm.set_jit_enabled(false);
            }
            if name == "sync" {
                realm.set_jit_stats_enabled(true);
            }
            let val = realm.eval(SCRIPT)?;
            let got = val.as_int().expect("expected int result");
            assert_ne!(got, -1, "{name}: Uint8Array compare mismatch");
            if let Some(exp) = expected {
                assert_eq!(got, exp, "{name}: result mismatch");
            } else {
                expected = Some(got);
            }
            if name == "sync" {
                let snap = realm
                    .jit_detail_stats_snapshot()
                    .expect("expected jit detail stats snapshot");
                let slow_gets: u64 = snap
                    .keyed_accesses
                    .iter()
                    .filter(|((_, op, _), _)| *op == KeyedAccessOp::GetIndex)
                    .map(|(_, &count)| count)
                    .sum();
                assert!(
                    slow_gets < 500,
                    "expected cold in-loop TypedArray reads to stay on fast path, got slow_gets={slow_gets}"
                );
            }
        }
        Ok(())
    }
}
