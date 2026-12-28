//! Integration tests for conservative JIT native-stack GC root scanning,
//! exception unwinding across compiled frames, guard exits/deopts preserving
//! typed locals, recursion stack-limit recovery, and low-heap GC pressure.

use ecmar::{EcmaResult, Realm, VmConfig};

fn jit_modes() -> [(&'static str, VmConfig); 4] {
    [
        ("default", VmConfig::default()),
        (
            "sync",
            VmConfig {
                sync_jit: true,
                ..VmConfig::default()
            },
        ),
        (
            "nobase",
            VmConfig {
                sync_jit: true,
                baseline_threshold: u32::MAX,
                hot_threshold: 8,
                ..VmConfig::default()
            },
        ),
        (
            "noopt",
            VmConfig {
                sync_jit: true,
                baseline_threshold: 8,
                hot_threshold: u32::MAX,
                jit_loop_free_threshold: 8,
                ..VmConfig::default()
            },
        ),
    ]
}

fn eval_str(cfg: VmConfig, src: &str) -> EcmaResult<String> {
    let mut realm = Realm::with_config(cfg)?;
    let val = realm.eval(src)?;
    Ok(realm.format_value(val))
}

#[test]
fn exception_five_compiled_frames_deep_all_depths_and_locals() -> EcmaResult<()> {
    let src = r#"
        function runCase(catchDepth) {
            function makeLocals(seed) {
                return {
                    i: seed * 10 + 1,
                    d: seed + 0.5,
                    s: "str-" + seed,
                    o: { k: seed * 3 },
                    a: [seed, seed + 1, seed + 2]
                };
            }
            function checkLocals(tag, i, d, s, o, a, seed) {
                if (i !== seed * 10 + 1) throw new Error(tag + ":i:" + i);
                if (d !== seed + 0.5) throw new Error(tag + ":d:" + d);
                if (s !== "str-" + seed) throw new Error(tag + ":s:" + s);
                if (o.k !== seed * 3) throw new Error(tag + ":o:" + o.k);
                if (a.length !== 3 || a[0] !== seed || a[1] !== seed + 1 || a[2] !== seed + 2) {
                    throw new Error(tag + ":a:" + a);
                }
            }
            function f5(doThrow) {
                var i = 51, d = 5.5, s = "str-5", o = { k: 15 }, a = [5, 6, 7];
                var caught = "none";
                if (catchDepth === 5) {
                    try {
                        if (doThrow) throw new Error("boom5");
                    } catch (e) {
                        caught = e.message;
                    }
                    checkLocals("f5", i, d, s, o, a, 5);
                    return caught;
                }
                if (doThrow) throw new Error("boom5");
                checkLocals("f5", i, d, s, o, a, 5);
                return caught;
            }
            function f4(doThrow) {
                var i = 41, d = 4.5, s = "str-4", o = { k: 12 }, a = [4, 5, 6];
                var r;
                if (catchDepth === 4) {
                    try { r = f5(doThrow); } catch (e) { r = "c4:" + e.message; }
                } else {
                    r = f5(doThrow);
                }
                checkLocals("f4", i, d, s, o, a, 4);
                return r;
            }
            function f3(doThrow) {
                var i = 31, d = 3.5, s = "str-3", o = { k: 9 }, a = [3, 4, 5];
                var r;
                if (catchDepth === 3) {
                    try { r = f4(doThrow); } catch (e) { r = "c3:" + e.message; }
                } else {
                    r = f4(doThrow);
                }
                checkLocals("f3", i, d, s, o, a, 3);
                return r;
            }
            function f2(doThrow) {
                var i = 21, d = 2.5, s = "str-2", o = { k: 6 }, a = [2, 3, 4];
                var r;
                if (catchDepth === 2) {
                    try { r = f3(doThrow); } catch (e) { r = "c2:" + e.message; }
                } else {
                    r = f3(doThrow);
                }
                checkLocals("f2", i, d, s, o, a, 2);
                return r;
            }
            function f1(doThrow) {
                var i = 11, d = 1.5, s = "str-1", o = { k: 3 }, a = [1, 2, 3];
                var r;
                if (catchDepth === 1) {
                    try { r = f2(doThrow); } catch (e) { r = "c1:" + e.message; }
                } else {
                    r = f2(doThrow);
                }
                checkLocals("f1", i, d, s, o, a, 1);
                return r;
            }
            function f0(doThrow) {
                var i = 1, d = 0.5, s = "str-0", o = { k: 0 }, a = [0, 1, 2];
                var r;
                if (catchDepth === 0) {
                    try { r = f1(doThrow); } catch (e) { r = "c0:" + e.message; }
                } else {
                    r = f1(doThrow);
                }
                checkLocals("f0", i, d, s, o, a, 0);
                return r;
            }
            for (var w = 0; w < 80; w++) {
                f0(false);
            }
            return f0(true);
        }
        var out = [];
        for (var d = 0; d <= 5; d++) {
            out.push(runCase(d));
        }
        out.join("|");
    "#;

    let expected = "c0:boom5|c1:boom5|c2:boom5|c3:boom5|c4:boom5|boom5";
    for (name, cfg) in jit_modes() {
        let got = eval_str(cfg, src)?;
        assert_eq!(got, expected, "mode {name} failed");
    }
    Ok(())
}

#[test]
fn guard_exits_preserve_all_local_kinds() -> EcmaResult<()> {
    let src = r#"
        var results = [];
        function fmt(i, d, s, o, a, r) {
            return [i, d, s, o.v, a[0], r].join(",");
        }

        // 1. Int overflow guard exit.
        function overflowExit(x, y) {
            var i = 7, d = 2.5, s = "ovf", o = { v: 9 }, a = [3, 4];
            var r = x + y;
            return fmt(i, d, s, o, a, r);
        }
        for (var k = 0; k < 80; k++) overflowExit(100, 200);
        results.push(overflowExit(2147483647, 1));

        // 2. Double guard exit (int -> double input).
        function doubleExit(x) {
            var i = 8, d = 3.25, s = "dbl", o = { v: 10 }, a = [5, 6];
            var r = x * 2;
            return fmt(i, d, s, o, a, r);
        }
        for (var k = 0; k < 80; k++) doubleExit(3);
        results.push(doubleExit(1.5));

        // 3. Shape change guard exit.
        function shapeExit(obj) {
            var i = 9, d = 4.5, s = "shp", o = { v: 11 }, a = [7, 8];
            var r = obj.x;
            return fmt(i, d, s, o, a, r);
        }
        var s1 = { x: 42 };
        var s2 = { y: 1, x: 99 };
        for (var k = 0; k < 80; k++) shapeExit(s1);
        results.push(shapeExit(s2));

        // 4. Bounds / hole guard exit.
        function holeExit(arr, idx) {
            var i = 10, d = 5.5, s = "hol", o = { v: 12 }, a = [9, 10];
            var r = arr[idx];
            return fmt(i, d, s, o, a, r === undefined ? "U" : r);
        }
        var packed = [1, 2, 3];
        var holey = [1, , 3];
        for (var k = 0; k < 80; k++) holeExit(packed, 1);
        results.push(holeExit(holey, 1));
        results.push(holeExit(packed, 10));

        // 5. Array kind guard exit (int array -> object/float array).
        function kindExit(arr) {
            var i = 11, d = 6.5, s = "knd", o = { v: 13 }, a = [11, 12];
            var r = arr[0] + arr[1];
            return fmt(i, d, s, o, a, r);
        }
        for (var k = 0; k < 80; k++) kindExit([2, 3]);
        results.push(kindExit([2.5, 3.5]));

        // 6. Callee change guard exit.
        function calleeA(n) { return n + 1; }
        function calleeB(n) { return n * 10; }
        function calleeExit(fn, n) {
            var i = 12, d = 7.5, s = "cal", o = { v: 14 }, a = [13, 14];
            var r = fn(n);
            return fmt(i, d, s, o, a, r);
        }
        for (var k = 0; k < 80; k++) calleeExit(calleeA, 5);
        results.push(calleeExit(calleeB, 5));

        // 7. Global change guard exit.
        globalThis.__jitGuardGlobal = 100;
        function globalExit() {
            var i = 13, d = 8.5, s = "glb", o = { v: 15 }, a = [15, 16];
            var r = globalThis.__jitGuardGlobal;
            return fmt(i, d, s, o, a, r);
        }
        for (var k = 0; k < 80; k++) globalExit();
        globalThis.__jitGuardGlobal = "changed";
        results.push(globalExit());

        // 8. Private brand guard exit.
        class BrandBox {
            #v;
            constructor(v) { this.#v = v; }
            read(other) {
                var i = 14, d = 9.5, s = "prv", o = { v: 16 }, a = [17, 18];
                var r = "err";
                try {
                    r = other.#v;
                } catch (e) {
                    r = e.name;
                }
                return fmt(i, d, s, o, a, r);
            }
        }
        var box = new BrandBox(77);
        for (var k = 0; k < 80; k++) box.read(box);
        results.push(box.read({}));

        results.join("|");
    "#;

    let expected = [
        "7,2.5,ovf,9,3,2147483648",
        "8,3.25,dbl,10,5,3",
        "9,4.5,shp,11,7,99",
        "10,5.5,hol,12,9,U",
        "10,5.5,hol,12,9,U",
        "11,6.5,knd,13,11,6",
        "12,7.5,cal,14,13,50",
        "13,8.5,glb,15,15,changed",
        "14,9.5,prv,16,17,TypeError",
    ]
    .join("|");

    for (name, cfg) in jit_modes() {
        let got = eval_str(cfg, src)?;
        assert_eq!(got, expected, "mode {name} failed");
    }
    Ok(())
}

#[test]
fn recursion_stack_limit_recovers_cleanly() -> EcmaResult<()> {
    let src = r#"
        function dive(n) {
            var tmp = { n: n };
            return dive(n + 1) + tmp.n;
        }
        var errName = "";
        try {
            dive(0);
        } catch (e) {
            errName = e.name;
        }
        function add(a, b) { return a + b; }
        var sum = 0;
        for (var i = 0; i < 100; i++) sum += add(i, 1);
        errName + ":" + sum;
    "#;

    for (name, cfg) in jit_modes() {
        let mut c = cfg;
        c.max_call_depth = 128;
        let got = eval_str(c, src)?;
        assert_eq!(got, "RangeError:5050", "mode {name} failed");
    }
    Ok(())
}

#[test]
fn low_heap_gc_pressure_in_hot_compiled_loops() -> EcmaResult<()> {
    let src = r#"
        function makePair(i) {
            return { a: i, b: [i, i + 1], s: "v" + (i & 15) };
        }
        function step(acc, i) {
            var p = makePair(i);
            var q = makePair(i + 7);
            return acc + p.a + p.b[1] + q.b[0] + q.s.length;
        }
        var total = 0;
        for (var i = 0; i < 3000; i++) {
            total = step(total, i);
        }
        total;
    "#;

    let interp_cfg = VmConfig {
        max_heap_bytes: 2 * 1024 * 1024,
        hot_threshold: u32::MAX,
        baseline_threshold: u32::MAX,
        jit_loop_free_threshold: u32::MAX,
        max_jit_code_bytes: 0,
        ..VmConfig::default()
    };
    let expected = eval_str(interp_cfg, src)?;

    for (name, mut cfg) in jit_modes() {
        cfg.max_heap_bytes = 2 * 1024 * 1024;
        let got = eval_str(cfg, src)?;
        assert_eq!(got, expected, "mode {name} failed");
    }
    Ok(())
}
