//! Regression tests for Plan 13 Item A: script cache semantics and page-object leaks.
//!
//! These tests must pass both before the script cache exists (baseline `6c11f56`)
//! and after Plan 13 Items B-E land.

#![allow(clippy::panic, clippy::unwrap_used)]

use ecmar::{EcmaResult, Realm, VmConfig};

fn new_realm(config: VmConfig, jit_enabled: bool) -> EcmaResult<Realm> {
    let mut realm = Realm::with_config(config)?;
    if !jit_enabled {
        realm.set_jit_enabled(false);
    }
    #[cfg(feature = "gc-verify-edges")]
    realm.set_verify_minor_gc_edges(true);
    Ok(realm)
}

fn modes() -> [(&'static str, VmConfig, bool); 4] {
    [
        (
            "nojit",
            VmConfig {
                hot_threshold: u32::MAX,
                baseline_threshold: u32::MAX,
                jit_loop_free_threshold: u32::MAX,
                max_jit_code_bytes: 0,
                ..VmConfig::default()
            },
            false,
        ),
        (
            "default_jit",
            VmConfig {
                hot_threshold: 50,
                sync_jit: false,
                ..VmConfig::default()
            },
            true,
        ),
        (
            "sync_jit",
            VmConfig {
                hot_threshold: 50,
                sync_jit: true,
                ..VmConfig::default()
            },
            true,
        ),
        (
            "nobase_sync_jit",
            VmConfig {
                hot_threshold: 50,
                sync_jit: true,
                baseline_threshold: u32::MAX,
                ..VmConfig::default()
            },
            true,
        ),
    ]
}

fn run_value(source: &str, config: VmConfig, jit_enabled: bool) -> EcmaResult<String> {
    let mut realm = new_realm(config, jit_enabled)?;
    let value = realm.eval(source)?;
    realm.drain_microtasks()?;
    Ok(realm.format_value(value))
}

fn assert_all_modes(source: &str, expected: &str) -> EcmaResult<()> {
    for (mode, config, jit_enabled) in modes() {
        let actual = run_value(source, config, jit_enabled)
            .unwrap_or_else(|err| panic!("mode {mode} failed: {err:?}"));
        assert_eq!(actual, expected, "mode {mode} mismatch");
    }
    Ok(())
}

/// 1. Template objects of tagged templates:
///    distinct across separate evaluations, identical and frozen inside one evaluation.
#[test]
fn tagged_template_objects_distinct_across_loads_same_within() -> EcmaResult<()> {
    let script = r#"
        (() => {
            function tag(strings, v) { return strings; }
            function make(x) { return tag`head\n${x}tail`; }
            const a = make(1);
            const b = make(2);
            return {
                t: a,
                sameWithin: a === b,
                frozen: Object.isFrozen(a),
                rawFrozen: Object.isFrozen(a.raw),
                cooked: a[0] + "|" + a[1],
                raw: a.raw[0] + "|" + a.raw[1],
            };
        })()
    "#;

    // Check via indirect eval inside one realm across all modes.
    let indirect_driver = format!(
        r#"
        (() => {{
            const src = {src:?};
            const r1 = (0, eval)(src);
            const r2 = (0, eval)(src);
            return [
                r1.sameWithin, r1.frozen,
                r2.sameWithin, r2.frozen,
                r1.t !== r2.t,
                r1.t.raw !== r2.t.raw,
                r1.cooked === "head\n|tail",
                r2.cooked === "head\n|tail",
                r1.raw === "head\\n|tail",
                r2.raw === "head\\n|tail",
            ].join(",");
        }})()
        "#,
        src = script
    );
    let expected = "true,true,true,true,true,true,true,true,true,true";
    assert_all_modes(&indirect_driver, expected)?;

    // Check via separate realm.eval calls across all modes.
    for (mode, config, jit_enabled) in modes() {
        let mut realm = new_realm(config, jit_enabled)?;
        let v1 = realm.eval(script)?;
        realm.vm_mut().set_global("__tpl_r1", v1);
        let v2 = realm.eval(script)?;
        realm.vm_mut().set_global("__tpl_r2", v2);
        let check = realm.eval(
            r#"
            [
                __tpl_r1.sameWithin, __tpl_r1.frozen,
                __tpl_r2.sameWithin, __tpl_r2.frozen,
                __tpl_r1.t !== __tpl_r2.t,
                __tpl_r1.t.raw !== __tpl_r2.t.raw,
                __tpl_r1.cooked === "head\n|tail",
                __tpl_r2.cooked === "head\n|tail",
                __tpl_r1.raw === "head\\n|tail",
                __tpl_r2.raw === "head\\n|tail",
            ].join(",")
            "#,
        )?;
        assert_eq!(realm.format_value(check), expected, "mode {mode} mismatch");
    }
    Ok(())
}

/// 2. RegExp literals: fresh object per evaluation and per call, independent lastIndex.
#[test]
fn regexp_literals_fresh_per_load_and_call() -> EcmaResult<()> {
    let script = r#"
        (() => {
            function make() {
                return /foo/g;
            }
            const r1 = make();
            const r2 = make();
            const m1 = r1.exec("foo bar foo");
            const after1 = r1.lastIndex;
            const before2 = r2.lastIndex;
            const m2 = r2.exec("foo bar foo");
            let count = 0;
            for (let i = 0; i < 200; i++) {
                const r = make();
                if (r.exec("xxfooyy")[0] === "foo" && r.lastIndex === 5) count++;
            }
            return {
                r: r1,
                distinctInside: r1 !== r2,
                matchOk: m1[0] === "foo" && m2[0] === "foo" && after1 === 3 && before2 === 0,
                loopOk: count === 200,
            };
        })()
    "#;

    let indirect_driver = format!(
        r#"
        (() => {{
            const src = {src:?};
            const a = (0, eval)(src);
            const b = (0, eval)(src);
            a.r.lastIndex = 7;
            return [
                a.distinctInside, a.matchOk, a.loopOk,
                b.distinctInside, b.matchOk, b.loopOk,
                a.r !== b.r,
                a.r.lastIndex === 7,
                b.r.lastIndex === 3,
            ].join(",");
        }})()
        "#,
        src = script
    );
    let expected = "true,true,true,true,true,true,true,true,true";
    assert_all_modes(&indirect_driver, expected)?;

    for (mode, config, jit_enabled) in modes() {
        let mut realm = new_realm(config, jit_enabled)?;
        let v1 = realm.eval(script)?;
        realm.vm_mut().set_global("__re_a", v1);
        let v2 = realm.eval(script)?;
        realm.vm_mut().set_global("__re_b", v2);
        let check = realm.eval(
            r#"
            __re_a.r.lastIndex = 7;
            [
                __re_a.distinctInside, __re_a.matchOk, __re_a.loopOk,
                __re_b.distinctInside, __re_b.matchOk, __re_b.loopOk,
                __re_a.r !== __re_b.r,
                __re_a.r.lastIndex === 7,
                __re_b.r.lastIndex === 3,
            ].join(",")
            "#,
        )?;
        assert_eq!(realm.format_value(check), expected, "mode {mode} mismatch");
    }
    Ok(())
}

/// 3. Lazily compiled bodies work identically on repeated loads with independent captures.
#[test]
fn lazily_compiled_bodies_independent_closures() -> EcmaResult<()> {
    let script = r#"
        (() => {
            function makeCounter(seed) {
                let n = seed;
                function uncalledHelper(a, b) {
                    let acc = a + b;
                    if (acc > 10) { acc += 1; } else { acc -= 1; }
                    if (acc > 20) { acc += 2; } else { acc -= 2; }
                    if (acc > 30) { acc += 3; } else { acc -= 3; }
                    return acc;
                }
                function inner(step) {
                    function leaf(x) {
                        return x * 2;
                    }
                    let sum = 0;
                    for (let i = 0; i < 60; i++) {
                        sum += leaf(i & 7);
                    }
                    n += step;
                    return n + (sum === 404 ? 0 : -1);
                }
                return { inc: inner, helper: uncalledHelper };
            }
            return makeCounter;
        })()
    "#;

    let driver = format!(
        r#"
        (() => {{
            const src = {src:?};
            const mk1 = (0, eval)(src);
            const mk2 = (0, eval)(src);
            const c1 = mk1(10);
            const c2 = mk2(100);
            const r1a = c1.inc(5);
            const r2a = c2.inc(7);
            const r1b = c1.inc(3);
            const r2b = c2.inc(1);
            const h2 = c2.helper(12, 13);
            return [
                mk1 !== mk2,
                c1.inc !== c2.inc,
                r1a === 15,
                r2a === 107,
                r1b === 18,
                r2b === 108,
                h2 === 25,
            ].join(",");
        }})()
        "#,
        src = script
    );
    let expected = "true,true,true,true,true,true,true";
    assert_all_modes(&driver, expected)?;

    // Also test via realm.eval where load 1 skips the lazy helper and load 2 calls it.
    for (mode, config, jit_enabled) in modes() {
        let mut realm = new_realm(config, jit_enabled)?;
        let mk1 = realm.eval(script)?;
        realm.vm_mut().set_global("__lazy_mk1", mk1);
        let mk2 = realm.eval(script)?;
        realm.vm_mut().set_global("__lazy_mk2", mk2);
        let check = realm.eval(
            r#"
            (() => {
                const c1 = __lazy_mk1(10);
                const c2 = __lazy_mk2(100);
                const r1 = c1.inc(5);
                const r2 = c2.inc(7);
                const h1 = c1.helper(1, 2);
                const h2 = c2.helper(20, 20);
                return [r1, r2, h1, h2, c1.inc(1), c2.inc(1)].join(",");
            })()
            "#,
        )?;
        assert_eq!(
            realm.format_value(check),
            "15,107,-3,46,16,108",
            "mode {mode} mismatch"
        );
    }
    Ok(())
}

/// 4. Redeclared let / const / class throw SyntaxError on second load; var succeeds.
#[test]
fn redeclared_lexical_bindings_throw_var_succeeds() -> EcmaResult<()> {
    for (mode, config, jit_enabled) in modes() {
        // Via realm.eval
        let mut realm = new_realm(config, jit_enabled)?;
        realm.eval("let lx = 1;")?;
        let err = realm.eval("let lx = 1;").unwrap_err();
        assert!(
            err.to_string().contains("SyntaxError")
                || err.to_string().contains("already been declared"),
            "mode {mode} let redecl expected SyntaxError, got: {err:?}"
        );

        realm.eval("const lc = 2;")?;
        let err = realm.eval("const lc = 2;").unwrap_err();
        assert!(
            err.to_string().contains("SyntaxError")
                || err.to_string().contains("already been declared"),
            "mode {mode} const redecl expected SyntaxError, got: {err:?}"
        );

        realm.eval("class LK {}")?;
        let err = realm.eval("class LK {}").unwrap_err();
        assert!(
            err.to_string().contains("SyntaxError")
                || err.to_string().contains("already been declared"),
            "mode {mode} class redecl expected SyntaxError, got: {err:?}"
        );

        let v1 = realm.eval("var vy = 1; vy;")?;
        let v2 = realm.eval("var vy = 1; vy;")?;
        assert_eq!(realm.format_value(v1), "1", "mode {mode}");
        assert_eq!(realm.format_value(v2), "1", "mode {mode}");

        // Indirect eval creates its own lexical environment per ECMA-262 §19.2.1.1,
        // so repeated let/const/class in separate indirect evals must all succeed.
        let js_check = realm.eval(
            r#"
            (() => {
                const l1 = (0, eval)("let ix = 1; ix;");
                const l2 = (0, eval)("let ix = 1; ix;");
                const c1 = (0, eval)("const ic = 2; ic;");
                const c2 = (0, eval)("const ic = 2; ic;");
                const k1 = (0, eval)("class IK {} typeof IK;");
                const k2 = (0, eval)("class IK {} typeof IK;");
                const var1 = (0, eval)("var iv = 3; iv;");
                const var2 = (0, eval)("var iv = 3; iv;");
                return [l1 === 1, l2 === 1, c1 === 2, c2 === 2, k1 === "function", k2 === "function", var1 === 3, var2 === 3].join(",");
            })()
            "#,
        )?;
        assert_eq!(
            realm.format_value(js_check),
            "true,true,true,true,true,true,true,true",
            "mode {mode} indirect eval lexical isolation mismatch"
        );
    }
    Ok(())
}

/// 5. Global variable caches must observe mutated/replaced globals across script loads.
#[test]
fn global_caches_respect_global_swaps() -> EcmaResult<()> {
    let hot_global_reader = r#"
        (() => {
            let acc = 0;
            for (let i = 0; i < 150; i++) {
                acc += __p13_g;
            }
            return acc;
        })()
    "#;

    for (mode, config, jit_enabled) in modes() {
        let mut realm = new_realm(config, jit_enabled)?;

        // Load 1: int global
        realm.eval("globalThis.__p13_g = 2;")?;
        let r1 = realm.eval(hot_global_reader)?;
        assert_eq!(realm.format_value(r1), "300", "mode {mode} load 1");

        // Load 2: replaced with different int
        realm.eval("globalThis.__p13_g = 5;")?;
        let r2 = realm.eval(hot_global_reader)?;
        assert_eq!(realm.format_value(r2), "750", "mode {mode} load 2");

        // Load 3: delete and redefine as getter
        realm.eval(
            "delete globalThis.__p13_g; Object.defineProperty(globalThis, '__p13_g', { get() { return 7; }, configurable: true });",
        )?;
        let r3 = realm.eval(hot_global_reader)?;
        assert_eq!(realm.format_value(r3), "1050", "mode {mode} load 3");

        // Load 4: replace via set_global
        realm.eval("delete globalThis.__p13_g;")?;
        realm
            .vm_mut()
            .set_global("__p13_g", ecmar::JsValue::from_f64(1.5));
        let r4 = realm.eval(hot_global_reader)?;
        assert_eq!(realm.format_value(r4), "225", "mode {mode} load 4");

        // Also test repeated indirect eval after global swaps.
        let indirect = format!(
            r#"
            (() => {{
                const src = {src:?};
                globalThis.__p13_g = 3;
                const a = (0, eval)(src);
                globalThis.__p13_g = 11;
                const b = (0, eval)(src);
                globalThis.__p13_g = 4;
                const c = (0, eval)(src);
                return [a, b, c].join(",");
            }})()
            "#,
            src = hot_global_reader
        );
        let r5 = realm.eval(&indirect)?;
        assert_eq!(
            realm.format_value(r5),
            "450,1650,600",
            "mode {mode} indirect"
        );
    }
    Ok(())
}

/// 6. Direct eval sees locals; indirect eval and new Function see globals and isolate locals.
#[test]
fn direct_eval_vs_indirect_eval_vs_new_function() -> EcmaResult<()> {
    let script = r#"
        (() => {
            globalThis.__p13_outer = 1000;
            function directEvalStrict() {
                "use strict";
                return eval("(() => this)() === undefined");
            }
            function directEvalSloppy() {
                return eval("(function(){ return this; })() === globalThis");
            }
            function indirectEvalGlobal() {
                return (0, eval)("typeof __p13_outer === 'number' ? __p13_outer : -1");
            }
            const ds = directEvalStrict();
            const dl = directEvalSloppy();
            globalThis.__p13_outer = 2000;
            const ind1 = indirectEvalGlobal();
            globalThis.__p13_outer = 3000;
            const ind2 = indirectEvalGlobal();

            const body = "return a + b + __p13_outer;";
            const f1 = new Function("a", "b", body);
            const f2 = new Function("a", "b", body);
            const fv1 = f1(1, 2);
            globalThis.__p13_outer = 4000;
            const fv2 = f2(10, 20);

            return [
                ds === true,
                dl === true,
                ind1 === 2000,
                ind2 === 3000,
                f1 !== f2,
                fv1 === 3003,
                fv2 === 4030,
            ].join(",");
        })()
    "#;
    assert_all_modes(script, "true,true,true,true,true,true,true")
}

/// 7. Strictness and script-vs-module compilation-flag separation.
#[test]
fn strictness_and_module_flag_separation() -> EcmaResult<()> {
    let body = "function who() { return this; } who() === undefined;";

    for (mode, config, jit_enabled) in modes() {
        let mut realm = new_realm(config, jit_enabled)?;

        // Sloppy vs strict alternating with identical inner body.
        let sloppy1 = realm.eval(body)?;
        let strict1 = realm.eval(&format!("\"use strict\"; {body}"))?;
        let sloppy2 = realm.eval(body)?;
        let strict2 = realm.eval(&format!("\"use strict\"; {body}"))?;
        assert_eq!(realm.format_value(sloppy1), "false", "mode {mode} sloppy1");
        assert_eq!(realm.format_value(strict1), "true", "mode {mode} strict1");
        assert_eq!(realm.format_value(sloppy2), "false", "mode {mode} sloppy2");
        assert_eq!(realm.format_value(strict2), "true", "mode {mode} strict2");

        // Undeclared assignment in function: succeeds in sloppy, throws ReferenceError in strict.
        realm.eval("(function(){ __p13_strict_probe = 42; })()")?;
        let strict_assign =
            realm.eval("\"use strict\"; (function(){ __p13_strict_probe_strict = 42; })()");
        assert!(
            strict_assign.is_err(),
            "mode {mode} strict assign should throw"
        );

        // Script vs module separation (module is always strict with lexical top-level).
        let mod_src = "export const mval = (() => { return this === undefined; })();";
        realm.eval_module("file:///p13_mod_a.mjs", mod_src)?;
        // Second module load with same text under a different URL.
        realm.eval_module("file:///p13_mod_b.mjs", mod_src)?;

        // Script reading top-level global vs strict function returning undefined this.
        let same_src = "(function() { return this === undefined; })()";
        let as_script = realm.eval(same_src)?;
        assert_eq!(
            realm.format_value(as_script),
            "false",
            "mode {mode} script this"
        );
        let as_strict_script = realm.eval(&format!("\"use strict\"; {same_src}"))?;
        assert_eq!(
            realm.format_value(as_strict_script),
            "true",
            "mode {mode} strict script this"
        );
    }
    Ok(())
}

/// 8. CRITICAL page-object leak test: loading a hot script 20 times must keep 0 dropped
///    page root objects, class prototypes, or constructors alive after two full GCs.
#[test]
fn page_objects_do_not_leak_across_20_reloads() -> EcmaResult<()> {
    let page_script = r#"
        (() => {
            class BaseWidget {
                constructor(id) {
                    this.id = id;
                }
                baseScore() {
                    return this.id * 2;
                }
            }
            class PageWidget extends BaseWidget {
                constructor(id, label) {
                    super(id);
                    this.label = label;
                    this.extra = { n: id + 1 };
                }
                compute(x) {
                    return this.baseScore() + this.extra.n + x;
                }
            }
            const page = {
                id: 0,
                payload: new Array(64).fill(1),
                map: new Map(),
                set: new Set(),
                Widget: PageWidget,
                proto: PageWidget.prototype,
            };
            const boundCompute = PageWidget.prototype.compute.bind({
                id: 3,
                extra: { n: 4 },
                baseScore() { return 6; },
            });
            const closure = () => page.payload.length;
            page.map.set("k", page);
            page.set.add(page);
            page.closure = closure;
            page.bound = boundCompute;

            let total = 0;
            for (let i = 0; i < 200; i++) {
                const w = new PageWidget(i, "item");
                if (w instanceof PageWidget && w instanceof BaseWidget) {
                    total += w.compute(1) + boundCompute(i & 3);
                }
            }
            page.total = total + closure();
            return page;
        })()
    "#;

    let driver = format!(
        r#"
        (() => {{
            const src = {src:?};
            const refs = [];
            for (let i = 0; i < 20; i++) {{
                let page = (0, eval)(src);
                refs.push(new WeakRef(page));
                refs.push(new WeakRef(page.proto));
                refs.push(new WeakRef(page.Widget));
                page = null;
            }}
            globalThis.__p13_leak_refs = refs;
            return refs.length;
        }})()
        "#,
        src = page_script
    );

    for (mode, config, jit_enabled) in modes() {
        let mut realm = new_realm(config, jit_enabled)?;
        let count = realm.eval(&driver)?;
        assert_eq!(realm.format_value(count), "60", "mode {mode} ref count");

        let _ = realm.vm_mut().collect_garbage();
        let _ = realm.vm_mut().collect_garbage();

        let alive = realm.eval(
            r#"
            (() => {
                const refs = globalThis.__p13_leak_refs;
                let n = 0;
                for (let i = 0; i < refs.length; i++) {
                    if (refs[i].deref() !== undefined) n++;
                }
                return n;
            })()
            "#,
        )?;
        assert_eq!(
            alive.as_number(),
            Some(0.0),
            "mode {mode} leaked page objects/prototypes/constructors"
        );
    }
    Ok(())
}

/// 9. Reloaded class prototypes with monomorphic and polymorphic hot loops across all 4 modes.
#[test]
fn reloaded_class_prototypes_hot_loop_all_modes() -> EcmaResult<()> {
    let mono_script = r#"
        (() => {
            class Point {
                constructor(x, y) {
                    this.x = x;
                    this.y = y;
                }
                sum() {
                    return this.x + this.y;
                }
            }
            let acc = 0;
            for (let i = 0; i < 2000; i++) {
                acc += new Point(i, i + 1).sum();
            }
            return acc;
        })()
    "#;

    let poly_script = r#"
        (() => {
            class Point2 {
                constructor(x, y) {
                    this.x = x;
                    this.y = y;
                }
                sum() {
                    return this.x + this.y;
                }
            }
            class Point3 {
                constructor(x, y, z) {
                    this.x = x;
                    this.y = y;
                    this.z = z;
                }
                sum() {
                    return this.x + this.y + this.z;
                }
            }
            function addSum(p) {
                return p.sum();
            }
            let acc = 0;
            for (let i = 0; i < 1000; i++) {
                acc += addSum(new Point2(i, i + 1));
                acc += addSum(new Point3(i, i + 1, i + 2));
            }
            return acc;
        })()
    "#;

    // sum_{i=0}^{1999} (2i + 1) = 2000^2 = 4_000_000
    // sum_{i=0}^{999} (2i + 1 + 3i + 3) = sum_{i=0}^{999} (5i + 4) = 5*1000*999/2 + 4000 = 2_501_500
    for (mode, config, jit_enabled) in modes() {
        let mut realm = new_realm(config, jit_enabled)?;
        for load in 1..=3 {
            let v = realm.eval(mono_script)?;
            assert_eq!(
                realm.format_value(v),
                "4000000",
                "mode {mode} mono load {load}"
            );
            let p = realm.eval(poly_script)?;
            assert_eq!(
                realm.format_value(p),
                "2501500",
                "mode {mode} poly load {load}"
            );
        }
    }
    Ok(())
}

/// 10. Second load of the same script hits `ScriptCache`, avoids growing `fn_ids_total`,
///     and leaves `script_cache_misses` unchanged.
#[test]
fn script_cache_hits_and_reuses_protos_on_second_load() -> EcmaResult<()> {
    let script = r#"
        (() => {
            function compute(n) {
                let s = 0;
                for (let i = 0; i < n; i++) s += (i * 3) ^ 7;
                return s;
            }
            return compute(100);
        })()
    "#;
    let mut realm = new_realm(VmConfig::default(), false)?;
    let r1 = realm.eval(script)?;
    let s1 = realm.stats();
    let v1 = realm.format_value(r1);
    assert_eq!(s1.script_cache_hits, 0);
    assert_eq!(s1.script_cache_misses, 1);
    assert!(s1.script_cache_bytes > 0);

    let r2 = realm.eval(script)?;
    let s2 = realm.stats();
    assert_eq!(realm.format_value(r2), v1);
    assert_eq!(s2.script_cache_hits, 1);
    assert_eq!(s2.script_cache_misses, 1);
    assert_eq!(s2.fn_ids_total, s1.fn_ids_total);
    assert_eq!(s2.script_cache_bytes, s1.script_cache_bytes);
    Ok(())
}

/// 11. Loading many unique scripts under a small heap limit triggers eviction and keeps
///     `script_cache_bytes` bounded without OOM.
#[test]
fn script_cache_evicts_under_small_heap_limit() -> EcmaResult<()> {
    let max_heap_bytes = 2 * 1024 * 1024;
    let cfg = VmConfig {
        max_heap_bytes,
        ..VmConfig::default()
    };
    let mut realm = new_realm(cfg, false)?;
    let cap = (64 * 1024 * 1024).min(realm.max_heap_bytes() / 8);
    let pad = "a".repeat(4096);
    for i in 0..100 {
        let src = format!(
            "/* {pad} */ (() => {{ function f_{i}(x) {{ return x + {i}; }} return f_{i}(1); }})()"
        );
        let v = realm.eval(&src)?;
        assert_eq!(realm.format_value(v), (i + 1).to_string());
    }
    let s = realm.stats();
    assert!(
        s.script_cache_evictions > 0,
        "expected script cache evictions under small heap cap, got stats={s:?}"
    );
    assert!(
        s.script_cache_bytes <= cap as u64,
        "expected script_cache_bytes ({}) <= cap ({cap})",
        s.script_cache_bytes
    );
    Ok(())
}

/// 12. Reloading a class-based hot loop after GC preserves >= 90% IC hit rate
///     and hits `ScriptCache` on the second load.
#[test]
fn reload_ic_hit_rate_above_90_percent() -> EcmaResult<()> {
    let body = r#"
        (() => {
            class Vec2 {
                constructor(x, y) { this.x = x; this.y = y; }
                dot(o) { return this.x * o.x + this.y * o.y; }
                scale(k) { this.x *= k; this.y *= k; return this; }
            }
            const a = new Vec2(1, 2);
            const b = new Vec2(3, 4);
            let sum = 0;
            for (let i = 0; i < 10000; i++) {
                sum += a.dot(b);
                b.scale(1);
            }
            return sum;
        })()
    "#;
    let body_lit = format!("{body:?}");
    let driver = format!(
        "globalThis.__plan13_vec2_src = {body_lit}; (0, eval)(globalThis.__plan13_vec2_src)"
    );
    let reload = "(0, eval)(globalThis.__plan13_vec2_src)";

    let mut realm = new_realm(VmConfig::default(), cfg!(feature = "jit"))?;
    let r1 = realm.eval(&driver)?;
    let v1 = realm.format_value(r1);
    assert_eq!(v1, "110000");

    let _ = realm.vm_mut().collect_garbage();
    let _ = realm.vm_mut().collect_garbage();

    let before = realm.stats();
    let r2 = realm.eval(reload)?;
    let after = realm.stats();
    assert_eq!(realm.format_value(r2), v1);

    let hits = after.ic_hits.saturating_sub(before.ic_hits);
    let misses = after.ic_misses.saturating_sub(before.ic_misses);
    let total = hits + misses;
    let cache_hits = after
        .script_cache_hits
        .saturating_sub(before.script_cache_hits);
    assert!(
        cache_hits >= 1,
        "expected script_cache_hits delta >= 1, got {cache_hits}"
    );
    assert!(
        total > 0 && hits * 100 >= total * 90,
        "expected reload IC hit rate >= 90%, got hits={hits} misses={misses} total={total}"
    );
    Ok(())
}
