//! Plan 21 Item C — Inline `ArrayPush`, `needs_gc_safepoint` fast guard,
//! inline `NewObject` / `NewArray` under tight heap limits, and cross-tier parity.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::{EcmaError, EcmaResult, Realm, VmConfig};

fn interp_config() -> VmConfig {
    VmConfig {
        hot_threshold: u32::MAX,
        baseline_threshold: u32::MAX,
        sync_jit: true,
        ..VmConfig::default()
    }
}

fn baseline_config() -> VmConfig {
    VmConfig {
        hot_threshold: u32::MAX,
        baseline_threshold: 4,
        sync_jit: true,
        ..VmConfig::default()
    }
}

fn cranelift_config() -> VmConfig {
    VmConfig {
        hot_threshold: 8,
        baseline_threshold: 4,
        sync_jit: true,
        ..VmConfig::default()
    }
}

fn eval_with_config(cfg: VmConfig, src: &str) -> EcmaResult<String> {
    let mut realm = Realm::with_config(cfg)?;
    let val = realm.eval(src)?;
    Ok(realm.format_value(val))
}

#[test]
fn inline_array_push_free_cap_growth_sparse_and_barrier() -> EcmaResult<()> {
    let src = r#"
        (function() {
            function pushSmall(n) {
                var sum = 0;
                for (var i = 0; i < n; i++) {
                    var a = [1];
                    var l1 = a.push(2);
                    var l2 = a.push(3);
                    var l3 = a.push(4);
                    sum += l1 + l2 + l3 + a[0] + a[1] + a[2] + a[3];
                }
                return sum;
            }

            function pushGrow(n) {
                var a = [];
                for (var i = 0; i < n; i++) {
                    a.push(i);
                }
                var sum = 0;
                for (var i = 0; i < a.length; i++) {
                    sum += a[i];
                }
                return a.length + ':' + sum;
            }

            function pushSparse() {
                var a = [];
                a[100] = 7;
                var l = a.push(9);
                return l + ':' + a[100] + ':' + a[101] + ':' + (0 in a);
            }

            var small = pushSmall(200);
            var grown = pushGrow(5000);
            var sparse = pushSparse();
            return small + '|' + grown + '|' + sparse;
        })()
    "#;

    let expected = eval_with_config(interp_config(), src)?;
    let got_base = eval_with_config(baseline_config(), src)?;
    let got_jit = eval_with_config(cranelift_config(), src)?;
    assert_eq!(got_base, expected);
    assert_eq!(got_jit, expected);
    // 5000 * 4999 / 2 = 12497500
    assert!(expected.contains("|5000:12497500|102:7:9:false"));
    Ok(())
}

#[test]
fn inline_array_push_frozen_and_non_extensible_throw_type_error() -> EcmaResult<()> {
    let cases = [
        r#"
            (function() {
                var a = [1];
                Object.freeze(a);
                function go(arr, v) { return arr.push(v); }
                for (var i = 0; i < 40; i++) go([1], i);
                go(a, 2);
            })()
        "#,
        r#"
            (function() {
                var a = [1];
                Object.preventExtensions(a);
                function go(arr, v) { return arr.push(v); }
                for (var i = 0; i < 40; i++) go([1], i);
                go(a, 2);
            })()
        "#,
    ];

    for src in cases {
        for cfg in [interp_config(), baseline_config(), cranelift_config()] {
            let mut realm = Realm::with_config(cfg)?;
            let err = realm.eval(src).expect_err("expected TypeError");
            assert!(
                matches!(err, EcmaError::TypeError(_)),
                "expected TypeError, got {err:?}"
            );
        }
    }
    Ok(())
}

#[test]
fn inline_array_push_young_into_old_survives_gc() -> EcmaResult<()> {
    let mut realm = Realm::with_config(cranelift_config())?;
    realm.eval(
        r#"
        function pushObj(arr, v) {
            return arr.push({ tag: v, nest: [v, v + 1] });
        }
        var oldArr = [];
        // Warm pushObj so it compiles with Cranelift.
        for (var i = 0; i < 50; i++) {
            var tmp = [];
            pushObj(tmp, i);
        }
        // Keep oldArr alive so subsequent GC promotes it to Old.
        globalThis.kept = oldArr;
        "#,
    )?;
    // Promote `oldArr` into the old generation.
    realm.collect_garbage();

    let out = realm.eval(
        r#"
        var arr = globalThis.kept;
        for (var i = 0; i < 4; i++) {
            pushObj(arr, 1000 + i);
        }
        // Allocate garbage to trigger minor collections.
        var sink = 0;
        for (var j = 0; j < 2000; j++) {
            var junk = { a: j, b: [j, j + 1, j + 2] };
            sink += junk.a;
        }
        arr.length + ':' + arr[0].tag + ':' + arr[1].nest[1] + ':' + arr[3].tag + ':' + (sink > 0)
        "#,
    )?;
    assert_eq!(realm.format_value(out), "4:1000:1002:1003:true");
    realm.collect_garbage();
    let after = realm.eval(
        r#"
        var arr = globalThis.kept;
        arr.length + ':' + arr[0].tag + ':' + arr[1].nest[1] + ':' + arr[3].tag
        "#,
    )?;
    assert_eq!(realm.format_value(after), "4:1000:1002:1003");
    Ok(())
}

#[test]
fn inline_new_object_and_array_under_tight_heap_limit() -> EcmaResult<()> {
    let cfg = VmConfig {
        max_heap_bytes: 2 * 1024 * 1024,
        hot_threshold: 8,
        baseline_threshold: 4,
        sync_jit: true,
        ..VmConfig::default()
    };
    let mut realm = Realm::with_config(cfg)?;
    let val = realm.eval(
        r#"
        (function() {
            function makePair(i) {
                var o = { a: i, b: i + 1 };
                var a = [o.a, o.b, i + 2];
                return o.a + a[2];
            }
            var total = 0;
            for (var i = 0; i < 20000; i++) {
                total += makePair(i);
            }
            return total;
        })()
        "#,
    )?;
    // sum_{i=0}^{19999} (2*i + 2) = 20000 * 20001 = 400020000
    assert_eq!(realm.format_value(val), "400020000");
    Ok(())
}

#[test]
fn short_f0_and_calls_push_pop_match_across_tiers() -> EcmaResult<()> {
    let src = r#"
        (function() {
            function f0(a, b) {
                var o = { x: a, y: b };
                return o.x + o.y + 1;
            }
            function pushPop(n) {
                var a = [];
                var s = 0;
                for (var i = 0; i < n; i++) {
                    a.push(i);
                    s += a.pop();
                }
                return s + ':' + a.length;
            }
            var r0 = 0;
            for (var i = 0; i < 300; i++) {
                r0 += f0(i, i + 1);
            }
            return r0 + '|' + pushPop(500);
        })()
    "#;

    let interp = eval_with_config(interp_config(), src)?;
    let base = eval_with_config(baseline_config(), src)?;
    let jit = eval_with_config(cranelift_config(), src)?;
    assert_eq!(base, interp);
    assert_eq!(jit, interp);
    Ok(())
}
