//! Regression tests for sloppy-mode function declarations inside `try`, `catch`,
//! and `finally` blocks (Annex B.3.3 / B.3.5) across default, sync JIT
//! (`hot_threshold = 50`), and interpreter (`NOJIT`) modes.

use ecmar::{EcmaError, EcmaResult, Realm, VmConfig};

fn modes() -> [(&'static str, VmConfig); 3] {
    [
        ("default", VmConfig::default()),
        (
            "sync_jit",
            VmConfig {
                sync_jit: true,
                hot_threshold: 50,
                ..VmConfig::default()
            },
        ),
        (
            "interpreter",
            VmConfig {
                hot_threshold: u32::MAX,
                baseline_threshold: u32::MAX,
                jit_loop_free_threshold: u32::MAX,
                max_jit_code_bytes: 0,
                ..VmConfig::default()
            },
        ),
    ]
}

fn assert_eval_str(src: &str, expected: &str) -> EcmaResult<()> {
    for (name, cfg) in modes() {
        let mut realm = Realm::with_config(cfg)?;
        let val = realm.eval(src)?;
        let got = realm.format_value(val);
        assert_eq!(got, expected, "mode={name} for:\n{src}");
    }
    Ok(())
}

fn assert_eval_syntax_error(src: &str) -> EcmaResult<()> {
    for (name, cfg) in modes() {
        let mut realm = Realm::with_config(cfg)?;
        let res = realm.eval(src);
        assert!(
            matches!(res, Err(EcmaError::SyntaxError(_))),
            "mode={name} expected SyntaxError, got {res:?} for:\n{src}"
        );
    }
    Ok(())
}

#[test]
fn repro_cases_match_node() -> EcmaResult<()> {
    let cases = [
        (
            "try1",
            "(function(){try{function f(){return 1}f()}catch(e){}return typeof f})()",
            "function",
        ),
        (
            "try2",
            "(function(){try{let x=2;function f(){return x}}catch(e){return e.name}return f()})()",
            "2",
        ),
        (
            "try3",
            "(function(){try{f();function f(){return 1}}catch(e){return e.name+e.message}return f()})()",
            "1",
        ),
        (
            "try4",
            "try{function gg(){return 1}gg()}catch(e){}typeof gg",
            "function",
        ),
        (
            "try5",
            "try{let k=3;function g2(){return k}g2()}catch(e){String(e)}",
            "3",
        ),
        (
            "try6",
            "(function(){'use strict';try{function f(){return 1}return f()}catch(e){return e.name}})()",
            "1",
        ),
        (
            "try7",
            "try{function m(e){return z.matches}let z={matches:5};m()}catch(e){String(e)}",
            "5",
        ),
        (
            "try8",
            "(()=>{try{function a(){return b()}function b(){return 7}return a()}catch(e){return String(e)}finally{function c(){}}})()",
            "7",
        ),
        (
            "sw",
            "(function(){switch(1){case 1:function q(){return 4}}return q()})()",
            "4",
        ),
        (
            "lab",
            "(function(){if(1){function f(){return 1}}{function f(){return 2}}return f()})()",
            "2",
        ),
    ];

    for (label, code, expected) in cases {
        let script = format!("String((0, eval)({code:?}))");
        for (mode, cfg) in modes() {
            let mut realm = Realm::with_config(cfg)?;
            let val = realm.eval(&script)?;
            let got = realm.format_value(val);
            assert_eq!(got, expected, "case={label} mode={mode}");
        }
    }
    Ok(())
}

#[test]
fn try_catch_finally_preinit_and_hoisting() -> EcmaResult<()> {
    // In try: ready at start, reads block let/const, outer var updated when decl runs.
    assert_eval_str(
        r#"
        (function () {
            var before = typeof f;
            var insideBefore, insideAfter;
            try {
                insideBefore = typeof f;
                const x = 10;
                insideAfter = f();
                function f() { return x + 1; }
            } catch (e) {
                return "ERR:" + e;
            }
            return [before, insideBefore, insideAfter, typeof f, f()].join(",");
        })()
        "#,
        "undefined,function,11,function,11",
    )?;

    // In catch: captures catch param e, ready at start, reads block let, outer var updated.
    assert_eval_str(
        r#"
        (function () {
            var before = typeof f;
            var r;
            try {
                throw 42;
            } catch (e) {
                var cBefore = typeof f;
                let bonus = 3;
                r = f();
                function f() { return e + bonus; }
                var cAfter = typeof f;
            }
            return [before, cBefore, cAfter, r, typeof f, f()].join(",");
        })()
        "#,
        "undefined,function,function,45,function,45",
    )?;

    // In finally: ready at start, reads block const, outer var updated.
    assert_eval_str(
        r#"
        (function () {
            var before = typeof f;
            var r;
            try {
                void 0;
            } finally {
                var fBefore = typeof f;
                const v = 9;
                r = f();
                function f() { return v; }
                var fAfter = typeof f;
            }
            return [before, fBefore, fAfter, r, typeof f, f()].join(",");
        })()
        "#,
        "undefined,function,function,9,function,9",
    )?;
    Ok(())
}

#[test]
fn finally_unwind_paths_hoist_function() -> EcmaResult<()> {
    // return unwinds through finally
    assert_eval_str(
        r#"
        (function () {
            var saved;
            function inner() {
                var b = typeof f;
                try {
                    return b;
                } finally {
                    function f() { return 2; }
                    saved = typeof f + ":" + f();
                }
            }
            return inner() + "|" + saved;
        })()
        "#,
        "undefined|function:2",
    )?;

    // return unwinds through finally declaring f, outer var inside same function updated
    assert_eval_str(
        r#"
        (function () {
            var holder;
            function inner() {
                try {
                    return 7;
                } finally {
                    let x = 3;
                    holder = f;
                    function f() { return x + 4; }
                }
            }
            return inner() + ":" + holder();
        })()
        "#,
        "7:7",
    )?;

    // break unwinds through finally
    assert_eval_str(
        r#"
        (function () {
            for (var i = 0; i < 3; i++) {
                try {
                    if (i === 1) break;
                } finally {
                    function f() { return i * 10; }
                }
            }
            return typeof f + ":" + f();
        })()
        "#,
        "function:10",
    )?;

    // continue unwinds through finally
    assert_eval_str(
        r#"
        (function () {
            var sum = 0;
            for (var i = 0; i < 3; i++) {
                try {
                    continue;
                } finally {
                    function f() { return i; }
                    sum += f();
                }
            }
            return sum + ":" + typeof f + ":" + f();
        })()
        "#,
        "3:function:3",
    )?;
    Ok(())
}

#[test]
fn nested_try_in_try_catch_finally() -> EcmaResult<()> {
    assert_eval_str(
        r#"
        (function () {
            try {
                try {
                    function a() { return b() + 1; }
                    function b() { return 2; }
                    throw a();
                } catch (e) {
                    function c() { return e + d(); }
                    function d() { return 4; }
                    return c();
                } finally {
                    function eFn() { return 10; }
                }
            } finally {
                function g() { return eFn() + c(); }
            }
        })()
        "#,
        "7",
    )?;

    assert_eval_str(
        r#"
        (function () {
            try {
                try {
                    function a() { return 1; }
                } finally {
                    function b() { return 2; }
                }
            } catch (e) {
                function c() { return 3; }
            } finally {
                try {
                    function d() { return 4; }
                } catch (e2) {
                    function eFn() { return 5; }
                }
            }
            return a() + b() + d() + typeof c + typeof eFn;
        })()
        "#,
        "7undefinedundefined",
    )?;
    Ok(())
}

#[test]
fn loops_with_try_finally_break_continue() -> EcmaResult<()> {
    assert_eval_str(
        r#"
        (function () {
            var i = 0;
            var total = 0;
            while (i < 4) {
                i++;
                try {
                    if (i === 2) continue;
                    if (i === 4) break;
                    total += 1;
                } finally {
                    function mark() { return i; }
                    total += mark();
                }
            }
            return total + ":" + mark();
        })()
        "#,
        "12:4",
    )?;
    Ok(())
}

#[test]
fn generators_and_async_functions_with_try() -> EcmaResult<()> {
    assert_eval_str(
        r#"
        (function () {
            function* gen() {
                try {
                    yield f();
                    function f() { return 5; }
                } catch (e) {
                    yield -1;
                } finally {
                    function g() { return 6; }
                }
                yield f() + g();
            }
            var it = gen();
            return [it.next().value, it.next().value].join(",");
        })()
        "#,
        "5,11",
    )?;

    assert_eval_str(
        r#"
        (function () {
            var out = "";
            async function run() {
                try {
                    let v = await Promise.resolve(3);
                    out += f(v);
                    function f(x) { return x * 2; }
                } catch (e) {
                    out += "err";
                } finally {
                    function g() { return 9; }
                    out += ":" + g();
                }
                out += ":" + f(4) + ":" + g();
            }
            run();
            return "started";
        })()
        "#,
        "started",
    )?;
    Ok(())
}

#[test]
fn catch_param_interaction() -> EcmaResult<()> {
    // Direct redeclaration of simple catch param is a SyntaxError.
    assert_eval_syntax_error("try {} catch (f) { function f() {} }")?;
    assert_eval_syntax_error("(function () { try {} catch (f) { function f() {} } })()")?;

    // Nested block inside catch (f): Annex B.3.5 allows hoisting to outer var f,
    // while catch (f) still shadows f inside the catch block.
    assert_eval_str(
        r#"
        (function () {
            var f = 0;
            var innerType;
            try {
                throw 123;
            } catch (f) {
                {
                    function f() { return 99; }
                }
                innerType = typeof f;
            }
            return innerType + ":" + typeof f + ":" + f();
        })()
        "#,
        "number:function:99",
    )?;
    Ok(())
}

#[test]
fn param_and_outer_let_collisions() -> EcmaResult<()> {
    // Parameter wins over Annex B hoisting.
    assert_eval_str(
        r#"
        (function g(f) {
            try {
                function f() { return 2; }
            } catch (e) {}
            return typeof f;
        })(1)
        "#,
        "number",
    )?;

    // Outer let blocks Annex B hoisting.
    assert_eval_str(
        r#"
        {
            let f = 1;
            try {
                function f() { return 2; }
            } catch (e) {}
            f
        }
        "#,
        "1",
    )?;
    Ok(())
}

#[test]
fn direct_indirect_eval_and_top_level_script() -> EcmaResult<()> {
    // Top-level script
    assert_eval_str(
        r#"
        try {
            let x = 8;
            function topFn() { return x; }
            topFn();
        } catch (e) {}
        finally {
            function finFn() { return 12; }
        }
        topFn() + finFn()
        "#,
        "20",
    )?;

    // Direct eval
    assert_eval_str(
        r#"
        (function () {
            eval("try { function df() { return 3; } } catch (e) {}");
            return typeof df + ":" + df();
        })()
        "#,
        "function:3",
    )?;

    // Indirect eval
    assert_eval_str(
        r#"
        (0, eval)("try { function idf() { return 4; } } catch (e) {}");
        typeof idf + ":" + idf()
        "#,
        "function:4",
    )?;
    Ok(())
}
