//! Differential IC verification tests enabled with `--features ic-check`.

#![cfg(feature = "ic-check")]

use ecmar::{EcmaResult, Realm, VmConfig};

fn run_workload(hot_threshold: u32) -> EcmaResult<f64> {
    let cfg = VmConfig {
        hot_threshold,
        ..VmConfig::default()
    };
    let mut realm = Realm::with_config(cfg)?;
    let val = realm.eval(
        r#"
        var gBase = 7;
        function readOwn(o) { return o.x + o.y; }
        function readProto(o) { return o.p + o.q; }
        function readGlobal(n) { return gBase + n; }
        function readPoly(o) { return o.k; }

        var protoRoot = { q: 11 };
        var protoMid = Object.create(protoRoot);
        protoMid.p = 5;

        var mono = { x: 2, y: 3 };
        var child = Object.create(protoMid);
        var s0 = { k: 1 };
        var s1 = { a: 0, k: 2 };
        var s2 = { b: 0, c: 0, k: 3 };
        var s3 = { d: 0, e: 0, f: 0, k: 4 };
        var s4 = { g: 0, h: 0, i: 0, j: 0, k: 5 };
        var poly = [s0, s1, s2, s3, s4];

        var total = 0;
        var garbage = [];
        for (var i = 0; i < 600; i++) {
            total += readOwn(mono);
            total += readProto(child);
            total += readGlobal(i & 3);
            total += readPoly(poly[i % poly.length]);

            if ((i & 31) === 0) {
                gBase = (i & 64) === 0 ? 7 : 9;
                garbage.push({ x: i, y: i + 1, arr: [i, i + 2, i + 3] });
                if (garbage.length > 16) {
                    garbage.length = 0;
                }
            }
            if (i === 300) {
                protoMid.p = 13;
            }
            if (i === 450) {
                child.p = 17;
            }
        }
        total;
        "#,
    )?;
    let _ = realm.eval("if (typeof gc === 'function') { gc(); }");
    Ok(val.as_number().unwrap_or(f64::NAN))
}

#[test]
fn ic_check_passes_across_tiers_and_gc() -> EcmaResult<()> {
    let interp = run_workload(u32::MAX)?;
    let baseline = run_workload(50)?;
    let tiered = run_workload(5)?;

    assert!(interp.is_finite());
    assert_eq!(baseline, interp);
    assert_eq!(tiered, interp);
    Ok(())
}
