//! Integration tests for Plan 11 Item D (background compile validation and discard counters).

#![cfg(feature = "jit")]

use ecmar::{EcmaResult, Realm, VmConfig, VmStats};

fn assert_discard_sum_invariant(stats: &VmStats) {
    let sum = stats.jit_bg_discard_cell_changed
        + stats.jit_bg_discard_fn_replaced
        + stats.jit_bg_discard_ic_base_moved
        + stats.jit_bg_discard_callee_changed
        + stats.jit_bg_discard_evicted
        + stats.jit_bg_discard_superseded
        + stats.jit_bg_discard_no_room
        + stats.jit_bg_discard_unsupported;
    assert_eq!(
        stats.jit_bg_discarded, sum,
        "jit_bg_discarded ({}) must equal sum of 8 reason counters ({sum})",
        stats.jit_bg_discarded
    );
}

#[test]
fn unrelated_set_prototype_of_has_zero_bg_discards() -> EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        sync_jit: false,
        hot_threshold: 64,
        ..Default::default()
    })?;
    let src = r#"
        var F = [];
        for (var i = 0; i < 60; i++) {
            F.push(new Function("o", "n",
                "var s=0;for(var i=0;i<n;i++){s=(s+o.a*" + i + "+o.b)|0;if(s&1)s^=o.c;}return s;"));
        }
        var o = { a: 1, b: 2, c: 3 };
        var s = 0;
        for (var r = 0; r < 400; r++) {
            for (var i = 0; i < 60; i++) {
                s = (s + F[i](o, 60)) | 0;
            }
            var q = {};
            Object.setPrototypeOf(q, { y: 1 });
        }
        s;
    "#;
    let _ = realm.eval(src)?;
    // Give background worker threads a brief chance to finish and drain.
    for _ in 0..50 {
        std::thread::sleep(std::time::Duration::from_millis(2));
        let _ = realm.eval("0");
    }
    let stats = realm.stats();
    assert_discard_sum_invariant(&stats);
    assert_eq!(
        stats.jit_bg_discard_cell_changed, 0,
        "unrelated Object.setPrototypeOf must not cause cell_changed discards"
    );
    assert_eq!(
        stats.jit_bg_discarded, 0,
        "unrelated Object.setPrototypeOf must produce 0 total bg discards, got {stats:?}"
    );
    Ok(())
}

#[test]
fn steady_hot_fn_has_no_superseded_bg_discards() -> EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        sync_jit: false,
        hot_threshold: 32,
        ..Default::default()
    })?;
    let src = r#"
        function hot(o, n) {
            let s = 0;
            for (let i = 0; i < n; i++) {
                s = (s + o.a + o.b) | 0;
            }
            return s;
        }
        let o = { a: 3, b: 7 };
        let total = 0;
        for (let r = 0; r < 200; r++) {
            total = (total + hot(o, 200)) | 0;
        }
        total;
    "#;
    let r1 = realm.eval(src)?;
    for _ in 0..50 {
        std::thread::sleep(std::time::Duration::from_millis(2));
        let _ = realm.eval("hot({a: 3, b: 7}, 200)");
    }
    let stats = realm.stats();
    assert_discard_sum_invariant(&stats);
    assert_eq!(
        stats.jit_bg_discard_superseded, 0,
        "steady hot function must not enqueue superseded bg compiles"
    );
    assert_eq!(r1.as_number(), Some(400_000.0));
    Ok(())
}

#[test]
fn mutating_used_prototype_keeps_correctness_and_invariant() -> EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        sync_jit: false,
        hot_threshold: 32,
        ..Default::default()
    })?;
    let src = r#"
        let base = { x: 1, y: 2 };
        let obj = Object.create(base);
        function readChain(o, n) {
            let s = 0;
            for (let i = 0; i < n; i++) {
                s = (s + o.x + o.y) | 0;
            }
            return s;
        }
        let total = 0;
        for (let r = 0; r < 120; r++) {
            if (r === 20 || r === 60) {
                base.z = r;
            }
            total = (total + readChain(obj, 200)) | 0;
        }
        total;
    "#;
    let res = realm.eval(src)?;
    assert_eq!(res.as_number(), Some(72_000.0));
    for _ in 0..50 {
        std::thread::sleep(std::time::Duration::from_millis(2));
        let _ = realm.eval("0");
    }
    let stats = realm.stats();
    assert_discard_sum_invariant(&stats);
    Ok(())
}

#[test]
fn discard_reason_counters_sum_to_total() -> EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        sync_jit: false,
        hot_threshold: 16,
        ..Default::default()
    })?;
    let _ = realm.eval(
        "function f(n) { let s = 0; for (let i = 0; i < n; i++) s += i; return s; } f(1000);",
    )?;
    let stats = realm.stats();
    assert_discard_sum_invariant(&stats);
    Ok(())
}
