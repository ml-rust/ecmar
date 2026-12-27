//! Plan 31 Parts D2/D3 tests: typed SSA optimising compiler (`src/jit/opt`) support for
//! globals, closure context reads, dense arrays, typed arrays, monomorphic property reads/writes,
//! LICM/GVN/BCE soundness, and guard deoptimization parity with the interpreter.
#![cfg(feature = "jit")]
#![allow(clippy::expect_used, clippy::panic)]

use ecmar::{JsValue, Realm, VmConfig};

fn eval_with_cfg(src: &str, cfg: VmConfig, label: &str) -> (String, ecmar::VmStats) {
    let mut realm = Realm::with_config(cfg).expect("realm init");
    let val: JsValue = realm.eval(src).unwrap_or_else(|e| panic!("{label}: {e:?}"));
    (realm.format_value(val), realm.stats())
}

fn sync_tier2_cfg() -> VmConfig {
    VmConfig {
        baseline_threshold: u32::MAX,
        hot_threshold: 20,
        sync_jit: true,
        ..VmConfig::default()
    }
}

fn nojit_cfg() -> VmConfig {
    VmConfig {
        baseline_threshold: u32::MAX,
        hot_threshold: u32::MAX,
        ..VmConfig::default()
    }
}

fn assert_matches_interp(src: &str, expected: &str) {
    let (interp, _) = eval_with_cfg(src, nojit_cfg(), "NOJIT");
    let (opt, _) = eval_with_cfg(src, sync_tier2_cfg(), "Tier2-OPT");
    let (default, _) = eval_with_cfg(src, VmConfig::default(), "default");
    assert_eq!(interp, expected, "interpreter mismatch for:\n{src}");
    assert_eq!(opt, interp, "Tier-2 opt mismatch for:\n{src}");
    assert_eq!(default, interp, "default mismatch for:\n{src}");
}

#[test]
fn array_and_typed_array_sum_loops_match_interpreter() {
    let src = r#"
        const objs = [];
        for (let i = 0; i < 64; i++) objs.push({ id: i, cat: i & 7, stock: (i * 31) % 11 });
        const ints = objs.map(o => o.stock);
        const dbls = ints.map(x => x + 0.5);
        const f64 = new Float64Array(dbls);
        const i32 = new Int32Array(ints);
        const small = [1, 2, 3, 4];

        function sumWrapped() {
            const a = ints;
            let s = 0;
            for (let i = 0; i < a.length; i++) s = (s + a[i]) | 0;
            return s;
        }
        function sumInt() {
            const a = ints;
            let s = 0;
            for (let i = 0; i < a.length; i++) s += a[i];
            return s;
        }
        function sumFixed() {
            const a = ints, n = a.length;
            let s = 0;
            for (let i = 0; i < n; i++) s += a[i];
            return s;
        }
        function sumDbl() {
            const a = dbls;
            let s = 0;
            for (let i = 0; i < a.length; i++) s += a[i];
            return s;
        }
        function sumF64() {
            const a = f64;
            let s = 0;
            for (let i = 0; i < a.length; i++) s += a[i];
            return s;
        }
        function sumI32() {
            const a = i32;
            let s = 0;
            for (let i = 0; i < a.length; i++) s += a[i];
            return s;
        }
        function sumInline() {
            const a = small;
            let s = 0;
            for (let i = 0; i < a.length; i++) s = (s + a[i]) | 0;
            return s;
        }
        function writeArr() {
            const a = ints;
            for (let i = 0; i < a.length; i++) a[i] = a[i] + 0;
            return a[1];
        }

        let acc = 0;
        for (let k = 0; k < 40; k++) {
            acc = sumWrapped() + sumInt() + sumFixed() + sumDbl() + sumF64() + sumI32() + sumInline() + writeArr();
        }
        acc;
    "#;
    let (interp, _) = eval_with_cfg(src, nojit_cfg(), "NOJIT");
    let (opt, stats) = eval_with_cfg(src, sync_tier2_cfg(), "Tier2-OPT");
    assert_eq!(opt, interp);
    assert!(
        stats.jit_tier2_compiles > 0,
        "expected Tier-2 compilation for hot array/TypedArray loops"
    );
}

#[test]
fn monomorphic_object_reads_and_writes_match_interpreter() {
    let src = r#"
        const objs = [];
        for (let i = 0; i < 64; i++) objs.push({ id: i, cat: i & 7, stock: (i * 31) % 11 });
        class P { constructor() { this.items = objs; this.min = 3; this.n = 0; } }
        const p = new P();

        function sameObj() {
            const o = objs[3];
            let s = 0;
            for (let i = 0; i < 64; i++) s = (s + o.stock) | 0;
            return s;
        }
        function fieldOfEach() {
            const a = objs;
            let s = 0;
            for (let i = 0; i < a.length; i++) s += a[i].stock;
            return s;
        }
        function twoFields() {
            const a = objs;
            let s = 0;
            for (let i = 0; i < a.length; i++) if (a[i].cat === 1 && a[i].stock >= 3) s++;
            return s;
        }
        function thisItemsMin() {
            const t = p;
            let s = 0;
            for (let i = 0; i < t.items.length; i++) if (t.items[i].stock >= t.min) s++;
            return s;
        }
        function fieldWrite() {
            const t = p;
            t.n = 0;
            for (let i = 0; i < 64; i++) t.n += 1;
            return t.n;
        }

        let r = 0;
        for (let k = 0; k < 40; k++) {
            r = sameObj() + fieldOfEach() + twoFields() + thisItemsMin() + fieldWrite();
        }
        r;
    "#;
    let (interp, _) = eval_with_cfg(src, nojit_cfg(), "NOJIT");
    let (opt, stats) = eval_with_cfg(src, sync_tier2_cfg(), "Tier2-OPT");
    assert_eq!(opt, interp);
    assert!(
        stats.jit_tier2_compiles > 0,
        "expected Tier-2 compilation for hot monomorphic property loops"
    );
}

#[test]
fn check_seq_and_hole_deopt_first_pass_and_mid_loop() {
    assert_matches_interp(
        r#"
        let sideEffects = 0;
        function sumArr(a) {
            sideEffects++;
            let s = 0;
            for (let i = 0; i < a.length; i++) {
                s += a[i];
            }
            return s;
        }
        const dense = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let total = 0;
        for (let i = 0; i < 40; i++) total += sumArr(dense);

        // First-pass hole in sparse array
        const sparse = [1, 2, , 4];
        sparse[2] === undefined;
        let holeRes = 0;
        // Prototype provides missing element at index 2
        Object.prototype[2] = 100;
        holeRes = sumArr(sparse);
        delete Object.prototype[2];

        // Mid-loop element mutation creating a hole after warmup
        const mutArr = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let midRes = 0;
        for (let i = 0; i < 5; i++) {
            if (i === 2) delete mutArr[3];
            midRes += sumArr(mutArr);
        }
        total + "|" + holeRes + "|" + midRes + "|" + sideEffects;
        "#,
        "2200|107|NaN|46",
    );
}

#[test]
fn check_bounds_and_typed_array_deopt() {
    assert_matches_interp(
        r#"
        function readAt(a, i) {
            return a[i];
        }
        function writeAt(a, i, v) {
            a[i] = v;
            return a[i];
        }
        const a = [10, 20, 30, 40];
        const f64 = new Float64Array([1.5, 2.5, 3.5, 4.5]);
        let r1 = 0;
        for (let k = 0; k < 40; k++) {
            r1 += readAt(a, k & 3);
            writeAt(f64, k & 3, (k & 3) + 0.5);
        }
        const oob = readAt(a, 10);
        const neg = readAt(a, -1);
        const wrongTa = readAt(new Uint8Array([7, 8, 9]), 1);
        r1 + "|" + oob + "|" + neg + "|" + wrongTa + "|" + f64[2];
        "#,
        "1000|undefined|undefined|8|2.5",
    );
}

#[test]
fn check_shape_and_writable_deopt_first_pass_and_mid_loop() {
    assert_matches_interp(
        r#"
        let calls = 0;
        function readX(o) {
            calls++;
            return o.x;
        }
        function incX(o) {
            o.x = o.x + 1;
            return o.x;
        }
        const o1 = { x: 1, y: 2 };
        let r1 = 0;
        for (let i = 0; i < 40; i++) {
            r1 += readX(o1);
            incX(o1);
        }
        // Shape change on first pass
        const o2 = { y: 2, x: 99 };
        const r2 = readX(o2);
        // Frozen object fails CheckShapeWritable
        const frozen = Object.freeze({ x: 5, y: 6 });
        const r3 = incX(frozen);
        r1 + "|" + r2 + "|" + r3 + "|" + frozen.x + "|" + calls;
        "#,
        "820|99|5|5|41",
    );
}

#[test]
fn loop_mutations_prevent_stale_licm_and_gvn() {
    assert_matches_interp(
        r#"
        function growCheck() {
            const a = [1, 2, 3, 4];
            let s = 0;
            for (let i = 0; i < a.length; i++) {
                s += a[i];
                if (i === 1) a.push(5);
            }
            return s;
        }
        function propMutate() {
            const o = { v: 1 };
            let s = 0;
            for (let i = 0; i < 10; i++) {
                s += o.v;
                o.v = o.v + 1;
            }
            return s;
        }
        function elemMutate() {
            const a = [1, 2, 3, 4, 5, 6, 7, 8];
            let s = 0;
            for (let i = 0; i < a.length; i++) {
                a[i] = i + 10;
                s += a[i];
            }
            return s;
        }
        let g = 0, p = 0, e = 0;
        for (let k = 0; k < 40; k++) {
            g = growCheck();
            p = propMutate();
            e = elemMutate();
        }
        g + "|" + p + "|" + e;
        "#,
        "15|55|108",
    );
}

#[test]
fn globals_and_closure_context_reads_match_interpreter() {
    assert_matches_interp(
        r#"
        var gVar = 10;
        const gConst = 20;
        let gLet = 30;
        function makeReader(captured) {
            let localCap = captured;
            return function() {
                let s = 0;
                for (let i = 0; i < 20; i++) {
                    s += gVar + gConst + gLet + localCap;
                }
                return s;
            };
        }
        const reader = makeReader(5);
        let res = 0;
        for (let k = 0; k < 40; k++) res = reader();
        gVar = 1;
        gLet = 2;
        res + "|" + reader();
        "#,
        "1300|560",
    );
}
