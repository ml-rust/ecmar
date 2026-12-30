//! Which bindings `var` declarations of direct `eval` code may not repeat.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::Realm;

/// Evaluates `src` and returns its value as a string, or the name of the error.
fn run(src: &str) -> String {
    let mut realm = Realm::new().unwrap();
    let code =
        format!("var r; try {{ r = String((0, eval)({src:?})); }} catch (e) {{ r = e.name; }} r");
    let value = realm.eval(&code).expect(src);
    realm.format_value(value)
}

#[test]
fn eval_in_parameters_ignores_body_declarations() {
    for (src, expected) in [
        (
            "((a = eval('var x = 1; x')) => { let x = 2; return a + x; })()",
            "3",
        ),
        (
            "(function (a = eval('var x = 1; x')) { const x = 2; return a + x; })()",
            "3",
        ),
        (
            "(function (a = eval('var x = 1; x')) { class x {} return a; })()",
            "1",
        ),
        (
            "(function* (a = eval('var x = 1; x')) { let x = 2; yield a + x; })().next().value",
            "3",
        ),
        (
            "((a = eval('var x = 1'), g = () => x) => { let x = 2; return g() + x; })()",
            "3",
        ),
        (
            "((a = eval('var arguments = 1'), g = () => arguments) => { let arguments = 2; return g() + arguments; })()",
            "3",
        ),
    ] {
        assert_eq!(run(src), expected, "{src}");
    }
}

#[test]
fn eval_in_parameters_may_not_repeat_them() {
    for src in [
        "(function (x, a = eval('var x')) {})()",
        "(function (a = eval('var x'), x) {})()",
        "(function (a = eval('var x'), { x }) {})(undefined, {})",
        "((a = eval('var a')) => {})()",
        "(function (a = eval('var arguments')) {})()",
        "(function (a = eval('function arguments() {}')) {})()",
        "({ m(a = eval('var arguments')) { let arguments; } }).m()",
        "(function (x, a = eval('eval(\"var x\")')) {})()",
    ] {
        assert_eq!(run(src), "SyntaxError", "{src}");
    }
    let block = "(function (x, a = eval('{ function x() {} }')) { return x; })(4)";
    assert_eq!(run(block), "4");
}

#[test]
fn eval_in_a_body_may_redeclare_parameters() {
    for (src, expected) in [
        (
            "(function (b, a = 1) { eval('var b = 3'); return b; })(5)",
            "3",
        ),
        (
            "(function (b, a = 1) { { eval('var b = 3'); } return b; })(5)",
            "3",
        ),
        (
            "(function (b, a = 1) { eval('function b() {}'); return typeof b; })(5)",
            "function",
        ),
        (
            "(function ({ b }) { eval('var b = 3'); return b; })({ b: 5 })",
            "3",
        ),
        (
            "(function ({ b }) { eval('var b'); return b; })({ b: 5 })",
            "5",
        ),
        ("(function (...b) { eval('var b = 3'); return b; })(5)", "3"),
        (
            "(function (a = 1) { eval('var arguments = 3'); return arguments; })()",
            "3",
        ),
        (
            "(function (b, a = 1) { eval('eval(\"var b = 3\")'); return b; })(5)",
            "3",
        ),
        (
            "(function (b, a = 1) { var f = () => { eval('var b = 3'); return b; }; return f() + b; })(5)",
            "8",
        ),
    ] {
        assert_eq!(run(src), expected, "{src}");
    }
}

#[test]
fn lexical_declarations_in_a_body_still_conflict() {
    for src in [
        "(function () { let x; eval('var x'); })()",
        "(function (a = 1) { class x {} eval('var x'); })()",
        "(function (a = 1) { let arguments; eval('var arguments'); })()",
        "(function () { let arguments; eval('var arguments'); })()",
        "(function () { const [arguments] = [1]; eval('var arguments'); })()",
        "(function () { const x = 1; { eval('var x'); } })()",
        "(function () { { let x; eval('var x'); } })()",
        "(function () { let x; try { throw 1 } catch (x) { eval('var x'); } })()",
        "(function () { let x; eval('eval(\"var x\")'); })()",
        "(function () { let x; eval('{ eval(\"function x() {}\") }'); })()",
    ] {
        assert_eq!(run(src), "SyntaxError", "{src}");
    }
    let arrow = "(function () { let x = 1; (() => { eval('var x = 2'); })(); return x; })()";
    assert_eq!(run(arrow), "1");
}

#[test]
fn strict_code_declares_its_own_variables() {
    for src in [
        "'use strict'; (function (a = eval('var b = 1'), b = 2) { return b; })()",
        "(function (b, a = eval('\"use strict\"; var b = 1')) { return b; })(2)",
        "(function () { let b = 2; eval('\"use strict\"; var b = 1'); return b; })()",
    ] {
        assert_eq!(run(src), "2", "{src}");
    }
}
