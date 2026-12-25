//! Tests for Plan 22 Item D: single entry pointer (`DirectCallTarget`) for Baseline and Tier 2,
//! plus epoch-cached `JitContext` reuse across JIT entries.

#![allow(clippy::expect_used, clippy::unwrap_used)]

#[cfg(feature = "jit")]
mod plan22_item_d_tests {
    use ecmar::{Realm, VmConfig};

    fn make_200_baseline_callees_src() -> String {
        let mut s = String::from("(function() {\n  var fns = [\n");
        for i in 0..200 {
            s.push_str(&format!("    function(x) {{ return (x + {i}) | 0; }},\n"));
        }
        s.push_str(
            r#"  ];
  function run(iters) {
    var acc = 0;
    for (var r = 0; r < iters; r++) {
      for (var i = 0; i < 200; i++) {
        acc = (acc + fns[i](r)) | 0;
      }
    }
    return acc;
  }
  return run(15);
})()
"#,
        );
        s
    }

    fn run_interpreter(src: &str) -> String {
        let mut realm = Realm::with_config(VmConfig::default()).expect("interpreter realm");
        realm.set_jit_enabled(false);
        let val = realm.eval(src).expect("interpreter eval");
        realm.format_value(val)
    }

    #[test]
    fn hot_caller_calls_200_baseline_callees_via_direct_target() {
        let src = make_200_baseline_callees_src();
        let expected = run_interpreter(&src);

        let cfg = VmConfig {
            baseline_threshold: 10,
            hot_threshold: 200,
            sync_jit: true,
            ..VmConfig::default()
        };
        let mut realm = Realm::with_config(cfg).expect("jit realm");
        realm.set_jit_stats_enabled(true);

        let val = realm.eval(&src).expect("jit eval");
        let actual = realm.format_value(val);
        assert_eq!(actual, expected, "Baseline direct-call result mismatch");

        let snap = realm
            .jit_detail_stats_snapshot()
            .expect("jit_detail_stats_snapshot");
        let baseline_only = snap
            .no_direct_target_by_reason
            .get("baseline_only")
            .copied()
            .unwrap_or(0);
        assert_eq!(
            baseline_only,
            0,
            "expected 0 baseline_only no_direct_target exits, got {baseline_only}; summary:\n{}",
            snap.format_summary()
        );
    }

    #[test]
    fn baseline_to_tier2_upgrade_and_eviction_recompile_via_direct_target() {
        let mut src = String::from("(function() {\n");
        for i in 0..48 {
            src.push_str(&format!(
                "  function f{i}(x) {{ var s = x | 0; for (var k = 0; k < 4; k++) {{ s = (s + {i} + k) | 0; }} return s; }}\n"
            ));
        }
        src.push_str("  function callAll(n) { var acc = 0; for (var r = 0; r < n; r++) {\n");
        for i in 0..48 {
            src.push_str(&format!("    acc = (acc + f{i}(r)) | 0;\n"));
        }
        src.push_str("  } return acc; }\n");
        // Phase 1: Baseline; Phase 2: Tier-2 upgrade; Phase 3+: pressure/eviction/recompile.
        src.push_str(
            r#"  var a = callAll(15);
  var b = callAll(80);
  var c = callAll(120);
  var d = callAll(80);
  return [a, b, c, d].join(",");
})()
"#,
        );

        let expected = run_interpreter(&src);

        let cfg = VmConfig {
            baseline_threshold: 8,
            hot_threshold: 40,
            max_jit_code_bytes: 512 * 1024,
            sync_jit: true,
            ..VmConfig::default()
        };
        let mut realm = Realm::with_config(cfg).expect("jit realm");
        realm.set_jit_stats_enabled(true);

        let val = realm.eval(&src).expect("jit eval");
        let actual = realm.format_value(val);
        assert_eq!(
            actual, expected,
            "result mismatch across Baseline -> Tier-2 upgrade and eviction/recompile"
        );
    }
}
