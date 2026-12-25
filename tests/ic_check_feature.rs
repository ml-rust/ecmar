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

#[test]
fn ic_check_false_report_repro() -> EcmaResult<()> {
    let script = r#"
        class C {
            constructor() {
                this._cd = { control: { untouched: true }, m() { return true; } };
            }
            get u() {
                return !!this._cd?.control?.untouched;
            }
        }
        var c = new C(), n = 0;
        for (var i = 0; i < 4000; i++) {
            if (c.u) n++;
        }
        n;
    "#;

    let mut default_realm = Realm::with_config(VmConfig::default())?;
    let default_val = default_realm.eval(script)?;
    assert_eq!(default_val.as_number(), Some(4000.0));

    let mut sync_realm = Realm::with_config(VmConfig {
        sync_jit: true,
        ..VmConfig::default()
    })?;
    let sync_val = sync_realm.eval(script)?;
    assert_eq!(sync_val.as_number(), Some(4000.0));
    Ok(())
}

fn run_extended_ic_workload(hot_threshold: u32) -> EcmaResult<f64> {
    let cfg = VmConfig {
        hot_threshold,
        ..VmConfig::default()
    };
    let mut realm = Realm::with_config(cfg)?;
    let val = realm.eval(
        r#"
        function Base(v) {
            this.v = v;
        }
        Base.prototype.getV = function() { return this.v; };

        class Sub extends Base {
            constructor(v, w) {
                super(v);
                this.w = w;
            }
        }

        var dictObj = { dropMe: 1, a: 2, b: 3, c: 4 };
        delete dictObj.dropMe;

        function readDict(o) { return o.a + o.b + o.c; }
        function callHost(arr, s, x) {
            arr.push(x & 3);
            if (arr.length > 8) arr.length = 0;
            return Math.max(x & 7, s.charCodeAt(0) & 7);
        }
        function addWithThis(x, y) { return this.base + x + y; }
        var boundCtx1 = { base: 10 };
        var boundCtx2 = { base: 20 };
        var boundFixed = addWithThis.bind(boundCtx1, 3);
        function callBound(fn, x) { return fn(x); }
        function checkInstance(o, ctor) { return o instanceof ctor ? 1 : 0; }
        function makeBase(v) { return new Base(v); }
        function makeSub(v, w) { return new Sub(v, w); }

        var sampleBase = new Base(1);
        var sampleSub = new Sub(2, 3);
        var plain = {};
        var arr = [];
        var total = 0;

        for (var i = 0; i < 400; i++) {
            total += readDict(dictObj);
            total += callHost(arr, "abc", i);
            total += callBound(boundFixed, i & 7);
            if ((i & 63) === 0) {
                var dynamicBound = addWithThis.bind(i & 64 ? boundCtx1 : boundCtx2, 4);
                total += callBound(dynamicBound, i & 3);
            }
            total += checkInstance(sampleBase, Base);
            total += checkInstance(sampleSub, Base);
            total += checkInstance(plain, Base);
            var b = makeBase(i & 7);
            var s = makeSub(i & 3, i & 1);
            total += b.getV() + s.getV() + s.w;
            if (i === 200) {
                dictObj.a = 5;
            }
        }
        total;
        "#,
    )?;
    Ok(val.as_number().unwrap_or(f64::NAN))
}

#[test]
fn ic_check_covers_dict_host_bound_instanceof_construct() -> EcmaResult<()> {
    let interp = run_extended_ic_workload(u32::MAX)?;
    let baseline = run_extended_ic_workload(50)?;
    let tiered = run_extended_ic_workload(5)?;

    assert!(interp.is_finite());
    assert_eq!(baseline, interp);
    assert_eq!(tiered, interp);
    Ok(())
}
