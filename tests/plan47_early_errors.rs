//! Regression tests for Plan 47 Part A early errors:
//! 1. Unary operator before `**` inside preparser-eligible function bodies.
//! 2. Reserved words (`enum`, `debugger`) used as identifiers inside preparser-eligible bodies.
//! 3. Strict-mode legacy octal number and string object literal keys in preparser-eligible bodies.
//! 4. Function body top-level lexical redeclarations (`let c; let c`) and lex vs var/function
//!    collisions (`{ var q; } let q`) across all function body forms, with and without parameters.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::{EcmaError, Realm};

fn eval_result(src: &str) -> Result<(), EcmaError> {
    let mut realm = Realm::new().expect("failed to create realm");
    realm.eval(src).map(|_| ())
}

fn assert_syntax_error(src: &str) {
    let res = eval_result(src);
    assert!(
        matches!(res, Err(EcmaError::SyntaxError(_))),
        "expected SyntaxError for {src:?}, got {res:?}"
    );
}

fn assert_ok(src: &str) {
    let res = eval_result(src);
    assert!(res.is_ok(), "expected Ok for {src:?}, got {res:?}");
}

#[test]
fn unary_before_exponentiation_is_syntax_error() {
    let cases = [
        "function f(a) { return -a ** 2; }",
        "function f(a) { return +a ** 2; }",
        "function f(a, b) { return !a ** b; }",
        "function f(a) { return ~a ** 2; }",
        "function f(a) { return typeof a ** 2; }",
        "function f(a) { return void a**2; }",
        "function f(a) { return delete a**2; }",
        "function f() { return -1**2; }",
        "function f(a) { return -a() ** 2; }",
        "function f(a) { return !a.b ** 2; }",
        "function f(a, b) { return a ** -b ** 2; }",
        "var f = function(a) { return -a ** 2; };",
        "\"use strict\"; function f(a) { return -a ** 2; }",
        "\"use strict\"; function f(a, b) { return !a ** b; }",
        "\"use strict\"; function f(a) { return typeof a ** 2; }",
        "\"use strict\"; function f() { return -1**2; }",
    ];
    for src in cases {
        assert_syntax_error(src);
    }

    let valid = [
        "function f(a) { return (-a)**2; }",
        "function f(a) { return a++ ** 2; }",
        "function f(a) { return ++a ** 2; }",
        "function f(a) { return new a() ** 2; }",
        "function f(a) { return -(a ** 2); }",
        "\"use strict\"; function f(a) { return (-a)**2; }",
        "\"use strict\"; function f(a) { return a++ ** 2; }",
        "\"use strict\"; function f(a) { return ++a ** 2; }",
        "\"use strict\"; function f(a) { return new a() ** 2; }",
    ];
    for src in valid {
        assert_ok(src);
    }
}

#[test]
fn reserved_words_as_identifiers_are_syntax_error() {
    let cases = [
        "function f() { var enum; }",
        "function f() { enum = 1; }",
        "function f(a) { var enum = a; return enum; }",
        "function f() { return enum; }",
        "var f = function() { var enum; };",
        "\"use strict\"; function f() { var enum; }",
        "\"use strict\"; function f() { enum = 1; }",
        "function f() { var debugger; }",
        "function f() { debugger = 1; }",
    ];
    for src in cases {
        assert_syntax_error(src);
    }

    let valid = [
        "function f(o) { return o.enum; }",
        "function f() { return { enum: 1 }; }",
        "\"use strict\"; function f(o) { return o.enum; }",
        "\"use strict\"; function f() { return { enum: 1 }; }",
    ];
    for src in valid {
        assert_ok(src);
    }
}

#[test]
fn strict_octal_object_keys_are_syntax_error() {
    let cases = [
        "\"use strict\"; function F(a, b) { return { 010: 1 }; }",
        "\"use strict\"; function F(a, b) { return { \"\\01\": 1 }; }",
        "\"use strict\"; function F() { return { 010: 1 }; }",
        "\"use strict\"; function F() { return { \"\\01\": 1 }; }",
        "\"use strict\"; var F = function(a, b) { return { 010: 1 }; };",
        "\"use strict\"; var F = function(a, b) { return { \"\\01\": 1 }; };",
        "\"use strict\"; function F(a, b) { return { a: 1, 07: 2 }; }",
        "\"use strict\"; function F(a, b) { return { a: 1, \"\\07\": 2 }; }",
    ];
    for src in cases {
        assert_syntax_error(src);
    }

    let valid = [
        "function F(a, b) { return { 010: 1 }; }",
        "function F(a, b) { return { \"\\01\": 1 }; }",
        "\"use strict\"; function F(a, b) { return { 0: 1, 10: 2, \"\\x01\": 3 }; }",
    ];
    for src in valid {
        assert_ok(src);
    }
}

#[test]
fn function_body_lexical_redeclarations_and_var_collisions() {
    let cases = [
        // Sloppy & strict function declarations, with and without params.
        "function f() { let c; let c; }",
        "function f(a) { let c; let c; }",
        "function f() { const c = 1; let c = 2; }",
        "function f() { class C {} let C; }",
        "function f() { { var q; } let q; }",
        "function f(a) { { var q; } let q; }",
        "function f() { let q; { var q; } }",
        "function f() { var q; let q; }",
        "function f() { function q() {} let q; }",
        "function f() { let q; function q() {} }",
        "\"use strict\"; function f() { let c; let c; }",
        "\"use strict\"; function f(a) { let c; let c; }",
        "\"use strict\"; function f() { { var q; } let q; }",
        "\"use strict\"; function f() { let q; { var q; } }",
        // Function expressions.
        "var f = function() { let c; let c; };",
        "var f = function(a) { { var q; } let q; };",
        "\"use strict\"; var f = function() { { var q; } let q; };",
        // Arrow functions.
        "var f = () => { let c; let c; };",
        "var f = () => { { var q; } let q; };",
        "var f = (a) => { let q; { var q; } };",
        // Object literal methods / getters / setters.
        "var o = { m() { let c; let c; } };",
        "var o = { m() { { var q; } let q; } };",
        "var o = { get x() { let c; let c; } };",
        "var o = { set x(v) { { var q; } let q; } };",
        // Class methods / constructors.
        "class C { m() { let c; let c; } }",
        "class C { m() { { var q; } let q; } }",
        "class C { constructor() { let c; let c; } }",
        // Dynamic Function body.
        "new Function(\"let c; let c;\");",
        "new Function(\"{ var q; } let q;\");",
    ];
    for src in cases {
        assert_syntax_error(src);
    }

    let valid = [
        "function f() { function a() {} function a() {} }",
        "function f() { var a; var a; }",
        "function f() { var a; function a() {} }",
        "function f(a) { var a; }",
        "function f() { { let a; } let a; }",
        "function f() { { let a; } var a; }",
        "function f() { let a; { let a; } }",
        "function f() { { function a() {} } let a; }",
        "\"use strict\"; function f() { var a; var a; }",
        "\"use strict\"; function f() { { let a; } let a; }",
    ];
    for src in valid {
        assert_ok(src);
    }
}

#[test]
fn strict_call_assignment_and_update_remain_syntax_error() {
    let cases = [
        "\"use strict\"; function f() { a() = 1; }",
        "\"use strict\"; function f() { a()++; }",
        "\"use strict\"; a() = 1;",
        "\"use strict\"; a()++;",
    ];
    for src in cases {
        assert_syntax_error(src);
    }
}
