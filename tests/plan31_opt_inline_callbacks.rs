//! Plan 31 Part D4 tests: graph-level call inlining (`CheckCallee`), inline string strict
//! equality, dense-array `for..of`, and array callback loops (`forEach`, `reduce`, `map`,
//! `filter`) with deoptimization parity against the interpreter (`NOJIT`).
#![cfg(feature = "jit")]
#![allow(clippy::expect_used, clippy::panic)]

use ecmar::{JsValue, Realm, VmConfig};

fn eval_with_cfg(src: &str, cfg: VmConfig, label: &str) -> String {
    let mut realm = Realm::with_config(cfg).expect("realm init");
    let val: JsValue = realm.eval(src).unwrap_or_else(|e| panic!("{label}: {e:?}"));
    realm.format_value(val)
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
    let interp = eval_with_cfg(src, nojit_cfg(), "NOJIT");
    let opt = eval_with_cfg(src, sync_tier2_cfg(), "Tier2-OPT");
    let default = eval_with_cfg(src, VmConfig::default(), "default");
    assert_eq!(interp, expected, "interpreter mismatch for:\n{src}");
    assert_eq!(opt, interp, "Tier-2 opt mismatch for:\n{src}");
    assert_eq!(default, interp, "default mismatch for:\n{src}");
}

#[test]
fn inline_small_function_and_check_callee_deopts() {
    let src = r#"
        const ints = [];
        for (let i = 0; i < 64; i++) ints.push((i * 31) % 11);

        let fnAdd = (a, b) => a + b;
        function sumViaCall(f) {
            let s = 0;
            for (let i = 0; i < ints.length; i++) s = f(s, ints[i]);
            return s;
        }
        let warm = 0;
        for (let i = 0; i < 60; i++) warm += sumViaCall(fnAdd);

        // First-pass CheckCallee deopt with a different callee.
        const sub = (a, b) => a - b;
        const firstPass = sumViaCall(sub);

        // Mid-loop CheckCallee deopt with side-effect-once verification.
        let sideEffects = 0;
        let current = (a, b) => a + b;
        function sumWithSwap() {
            let s = 0;
            for (let i = 0; i < ints.length; i++) {
                sideEffects++;
                if (i === 20) current = (a, b) => a + b + 1;
                s = current(s, ints[i]);
            }
            return s;
        }
        let swapRes = 0;
        for (let i = 0; i < 40; i++) {
            current = (a, b) => a + b;
            swapRes += sumWithSwap();
        }

        // Nested CheckCallee deopt inside an inlined callee.
        let innerFn = (x) => x + 1;
        function outer(x) { return innerFn(x) + 10; }
        function runNested() {
            let s = 0;
            for (let i = 0; i < 40; i++) {
                if (i === 25) innerFn = (x) => x * 2;
                s += outer(i);
            }
            return s;
        }
        let nestedRes = 0;
        for (let i = 0; i < 40; i++) {
            innerFn = (x) => x + 1;
            nestedRes += runNested();
        }

        `${warm}|${firstPass}|${swapRes}|${sideEffects}|${nestedRes}`;
    "#;
    let interp = eval_with_cfg(src, nojit_cfg(), "NOJIT");
    assert_matches_interp(src, &interp);
}

#[test]
fn string_strict_eq_and_float64_array_parity() {
    let src = r#"
        const ints = [];
        for (let i = 0; i < 120; i++) ints.push((i * 31) % 11);
        const strs = ints.map(x => 'k' + x);
        const longStrs = ints.map(x => 'long_prefix_' + x);
        const dbls = ints.map(x => x + 0.5);
        const f64 = new Float64Array(dbls);

        function countK3() {
            const a = strs;
            let s = 0;
            for (let i = 0; i < a.length; i++) if (a[i] === 'k3') s++;
            return s;
        }
        function countNotK3() {
            const a = strs;
            let s = 0;
            for (let i = 0; i < a.length; i++) if (a[i] !== 'k3') s++;
            return s;
        }
        function countLong() {
            const a = longStrs;
            let s = 0;
            for (let i = 0; i < a.length; i++) if (a[i] === 'long_prefix_3') s++;
            return s;
        }
        function sumF64() {
            const a = f64;
            let s = 0;
            for (let i = 0; i < a.length; i++) s += a[i];
            return s;
        }

        let r1 = 0, r2 = 0, r3 = 0, r4 = 0;
        for (let i = 0; i < 60; i++) {
            r1 += countK3();
            r2 += countNotK3();
            r3 += countLong();
            r4 += sumF64();
        }
        `${r1}|${r2}|${r3}|${r4}`;
    "#;
    let interp = eval_with_cfg(src, nojit_cfg(), "NOJIT");
    assert_matches_interp(src, &interp);
}

#[test]
fn for_of_dense_and_deopt_edge_cases() {
    let src = r#"
        const ints = [];
        for (let i = 0; i < 80; i++) ints.push((i * 17) % 13);

        function sumForOf(a) {
            let s = 0;
            for (const x of a) s += x;
            return s;
        }
        let dense = 0;
        for (let i = 0; i < 60; i++) dense += sumForOf(ints);

        // Hole in array forces deopt back to interpreter semantics (hole -> undefined -> NaN).
        const holed = [1, 2, , 4];
        const holeRes = sumForOf(holed);

        // Patched Array.prototype[Symbol.iterator] invalidates iteration_intact_ptr.
        const origIter = Array.prototype[Symbol.iterator];
        Array.prototype[Symbol.iterator] = function() {
            let i = 0;
            const self = this;
            return { next() { return i < self.length ? { value: self[i++] * 2, done: false } : { value: undefined, done: true }; } };
        };
        const patchedRes = sumForOf([1, 2, 3, 4]);
        Array.prototype[Symbol.iterator] = origIter;

        `${dense}|${holeRes}|${patchedRes}`;
    "#;
    let interp = eval_with_cfg(src, nojit_cfg(), "NOJIT");
    assert!(
        interp.ends_with("|NaN|20"),
        "unexpected interp result: {interp}"
    );
    assert_matches_interp(src, &interp);
}

#[test]
fn array_callbacks_foreach_reduce_map_filter_and_deopts() {
    let src = r#"
        const objs = [];
        for (let i = 0; i < 80; i++) objs.push({ id: i, cat: i & 7, stock: (i * 31) % 11 });
        const ints = objs.map(o => o.stock);
        class P { constructor() { this.items = objs; this.min = 3; } }
        const p = new P();

        function testForEach() {
            let s = 0;
            ints.forEach(x => { s += x; });
            return s;
        }
        function testReduce() {
            return ints.reduce((s, x) => s + x, 0);
        }
        function testMap() {
            return ints.map(x => x + 1).length;
        }
        function testFilter() {
            return objs.filter(o => o.cat === 1).length;
        }
        function testFilterThis() {
            return (function() { return this.items.filter(o => o.stock >= this.min).length; }).call(p);
        }

        let fe = 0, rd = 0, mp = 0, fl = 0, ft = 0;
        for (let i = 0; i < 60; i++) {
            fe += testForEach();
            rd += testReduce();
            mp += testMap();
            fl += testFilter();
            ft += testFilterThis();
        }

        // Edge case: holey array.
        const holed = [1, , 3, 4];
        let holeFe = 0;
        holed.forEach(x => { holeFe += x; });
        const holeMap = holed.map(x => x + 1).length;

        // Edge case: patched Array.prototype.map.
        const origMap = Array.prototype.map;
        Array.prototype.map = function(fn) { return [42, this.length]; };
        const patchedMap = testMap();
        Array.prototype.map = origMap;

        // Edge case: custom Symbol.species.
        class SubArr extends Array {}
        const sub = new SubArr(1, 2, 3);
        const subMapped = sub.map(x => x * 2);
        const speciesOk = (subMapped instanceof SubArr) ? 1 : 0;

        // Edge case: mid-loop length mutation.
        const mut = [1, 2, 3, 4];
        let mutSum = 0;
        mut.forEach((x, i) => { mutSum += x; if (i === 1) mut.push(99); });

        `${fe}|${rd}|${mp}|${fl}|${ft}|${holeFe}|${holeMap}|${patchedMap}|${speciesOk}|${mutSum}`;
    "#;
    let interp = eval_with_cfg(src, nojit_cfg(), "NOJIT");
    assert_matches_interp(src, &interp);
}
