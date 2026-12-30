//! Direct `eval` inside a class `static` block may not refer to `arguments`.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::Realm;

/// Evaluates `src` and returns its value as a string.
fn run(src: &str) -> String {
    let mut realm = Realm::new().unwrap();
    let value = realm.eval(src).expect(src);
    realm.format_value(value)
}

/// Runs `eval(code)` at `$` in `template` and returns the result or the error name.
fn eval_in(template: &str, code: &str) -> String {
    let body = template.replace('$', &format!("eval({code:?})"));
    run(&format!(
        "var r; try {{ {body}; r = String(r); }} catch (e) {{ r = e.name; }} r"
    ))
}

#[test]
fn arguments_is_a_syntax_error() {
    for template in [
        "class C { static { r = $; } }",
        "class C { static { r = (() => $)(); } }",
        "class C { static x = 1; static { r = $; } }",
        "class C { static { r = $; } static x = 1; }",
        "class C { static { class D { [r = $]() {} } } }",
        "class C { static { class D extends (r = $, Object) {} } }",
        "class C { static x = class { static { r = $; } }; }",
        "class C { static x = $; static {} }",
        "class C { static x = $; }",
        "new class { x = $; }",
    ] {
        for code in ["arguments", "typeof arguments", "() => arguments"] {
            assert_eq!(eval_in(template, code), "SyntaxError", "{template} {code}");
        }
    }
}

#[test]
fn functions_have_their_own_arguments() {
    for template in [
        "class C { static { r = (function () { return $; })(1, 2); } }",
        "class C { static { r = ({ m() { return $; } }).m(1, 2); } }",
        "class C { static #m() { return $; } static { r = C.#m(1, 2); } }",
        "class C { static { new class { constructor() { r = $; } }(1, 2); } }",
    ] {
        assert_eq!(eval_in(template, "arguments.length"), "2", "{template}");
    }
    let block = "class C { static { r = $; } }";
    let inner = "(function () { return arguments.length; })(1, 2)";
    assert_eq!(eval_in(block, inner), "2");
}

#[test]
fn other_code_still_runs_in_static_blocks() {
    let block = "class B { static q = 5; } class C extends B { static { r = $; } }";
    for (code, expected) in [
        ("({ arguments: 7 }).arguments", "7"),
        ("'arguments'", "arguments"),
        ("super.q", "5"),
        ("new.target", "undefined"),
        ("this === C", "true"),
        ("var a = 1; let b = 2; a + b", "3"),
    ] {
        assert_eq!(eval_in(block, code), expected, "{code}");
    }
    let indirect = "var r; class C { static { r = (0, eval)('typeof arguments'); } } r";
    assert_eq!(run(indirect), "undefined");
}
