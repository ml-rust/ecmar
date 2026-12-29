//! `var` and `function` declarations of a sloppy direct `eval` belong to the calling function.

#![allow(clippy::panic, clippy::unwrap_used)]

use ecmar::{Realm, VmConfig};

fn check(src: &str, expected: &str) {
    let configs = [
        VmConfig::default(),
        VmConfig {
            hot_threshold: 20,
            sync_jit: true,
            ..VmConfig::default()
        },
    ];
    for (i, config) in configs.into_iter().enumerate() {
        let mut realm = Realm::with_config(config).unwrap();
        let v = realm
            .eval(src)
            .unwrap_or_else(|e| panic!("config {i}: {src}: {e}"));
        assert_eq!(realm.format_value(v), expected, "config {i}: {src}");
    }
}

/// Runs each `(body, expected)` as the body of a sloppy function.
fn check_bodies(cases: &[(&str, &str)]) {
    for (body, expected) in cases {
        check(&format!("(function () {{ {body} }})()"), expected);
    }
}

#[test]
fn declarations_do_not_leak_to_the_global_object() {
    check_bodies(&[
        (
            "eval('var x = 1'); return x + typeof globalThis.x;",
            "1undefined",
        ),
        (
            "eval('function g() { return 2; }'); return g() + typeof globalThis.g;",
            "2undefined",
        ),
        (
            "eval('for (var i = 0; i < 3; i++) {} var {a, b: [c]} = {a: 1, b: [2]}; for (var k in {z: 1}) {} for (var v of [9]) {}');
             return [i, a, c, k, v, typeof globalThis.i, typeof globalThis.c, typeof globalThis.k].join();",
            "3,1,2,z,9,undefined,undefined,undefined",
        ),
        (
            "eval('{ function g() { return 3; } }'); return g() + typeof globalThis.g;",
            "3undefined",
        ),
        (
            "return typeof x + eval('typeof x; var x = 1; x') + typeof x;",
            "undefined1number",
        ),
        ("eval('var x'); return 'x' in globalThis;", "false"),
    ]);
    check(
        "var r = []; for (var n = 0; n < 300; n++) { (function (n) { eval('var q = n'); r.push(q); })(n); }
         r.length + ':' + r[299] + typeof q",
        "300:299undefined",
    );
}

#[test]
fn declarations_shadow_outer_bindings_only() {
    check(
        "var x = 'global'; function f() { eval('var x = 1'); x++; return x; } f() + x",
        "2global",
    );
    check_bodies(&[
        (
            "let x = 'o'; function f() { var a = x; eval('var x = 1'); return a + x; } return f() + x;",
            "o1o",
        ),
        (
            "function f() { eval('var x = 1'); { let x = 2; with ({}) { return x; } } } return f();",
            "2",
        ),
        (
            "eval('var x = 1'); function g() { var x = 2; return function () { return x; }; } return g()();",
            "2",
        ),
        (
            "eval('var x = 1'); return (function (x) { return (() => x)(); })(3) + x;",
            "4",
        ),
        ("eval('var x = 1; var x; '); eval('var x'); return x;", "1"),
        (
            "return (function f() { eval('var f = 1'); return f; })();",
            "1",
        ),
        (
            "return (function f() { eval('f = 1'); return typeof f; })();",
            "function",
        ),
    ]);
}

#[test]
fn closures_see_the_declared_variables() {
    check_bodies(&[
        (
            "var get = () => typeof x; var a = get(); eval('var x = 1'); return a + get();",
            "undefinednumber",
        ),
        (
            "eval('var x = 1'); var inc = function () { return () => ++x; }; inc()(); inc()(); return x;",
            "3",
        ),
        (
            "function mk(n) { eval('var x = n'); return { get: () => x, set(v) { x = v; } }; }
             var a = mk(1), b = mk(2); a.set(5); return a.get() + ',' + b.get();",
            "5,2",
        ),
        (
            "var f = eval('var x = 7; (function () { return x; })'); return f();",
            "7",
        ),
        (
            "eval('eval(\"var x = 4\")'); return x + typeof globalThis.x;",
            "4undefined",
        ),
        (
            "var f = () => { eval('var x = 1'); return x; }; return f() + typeof x;",
            "1undefined",
        ),
    ]);
}

#[test]
fn generators_and_async_functions_keep_the_variables() {
    check_bodies(&[
        (
            "function* g() { eval('var x = 1'); yield x; x++; yield x; } return [...g(), typeof x].join();",
            "1,2,undefined",
        ),
        (
            "function* g(a = eval('var y = 5'), b = y) { yield b; yield y; } return [...g(), typeof y].join();",
            "5,5,undefined",
        ),
    ]);
    let mut realm = Realm::with_config(VmConfig::default()).unwrap();
    realm
        .eval(
            "var out = []; (async function () {
               eval('var x = 1'); await 0; x++; out.push(x); await 0; out.push(typeof x);
             })();",
        )
        .unwrap();
    realm.drain_microtasks().unwrap();
    let v = realm.eval("out.join() + typeof x").unwrap();
    assert_eq!(realm.format_value(v), "2,numberundefined");
}

#[test]
fn calls_have_no_receiver_and_names_can_be_deleted() {
    check_bodies(&[
        (
            "eval('function g() { \"use strict\"; return this; }'); return g() === undefined;",
            "true",
        ),
        (
            "eval('var g = function () { \"use strict\"; return this; }'); return g?.() === undefined;",
            "true",
        ),
        (
            "var o = { g() { return this === o; } }; eval('var g = 1'); with (o) { return g(); }",
            "true",
        ),
        (
            "eval('var x = 1'); return delete x + typeof x;",
            "trueundefined",
        ),
        (
            "var x = 1; return eval('var x = 2; delete x') + ',' + x;",
            "false,2",
        ),
    ]);
}

#[test]
fn undeclared_names_keep_working_next_to_eval() {
    check_bodies(&[
        ("eval(''); return typeof nope;", "undefined"),
        (
            "eval(''); try { nope; } catch (e) { return e.name; }",
            "ReferenceError",
        ),
        ("eval(''); leaked = 5; return globalThis.leaked;", "5"),
        (
            "eval(''); return Math.max(1, 2) + toStringNope(); function toStringNope() { return 1; }",
            "3",
        ),
        (
            "eval(''); return typeof hasOwnProperty + typeof constructor;",
            "functionfunction",
        ),
    ]);
}

#[test]
fn parameter_scope_is_separate_from_the_body() {
    check_bodies(&[
        (
            "return (function (a = eval('var x = 1'), get = () => x) { var x = 2; return get() + ',' + x; })();",
            "1,2",
        ),
        (
            "var x = 'o'; return (function (get = () => x, b = eval('1')) { eval('var x = 2'); return get() + x; })();",
            "o2",
        ),
        (
            "return (function (a = eval('var x = 1')) { return x + typeof globalThis.x; })();",
            "1undefined",
        ),
    ]);
}

#[test]
fn catch_parameters_and_with_objects_come_first() {
    check_bodies(&[
        (
            "try { throw 1; } catch (e) { eval('var e = 2'); var a = e; } return a + typeof e;",
            "2undefined",
        ),
        (
            "var o = { x: 1 }; with (o) { eval('var x = 2'); } return o.x + typeof x;",
            "2undefined",
        ),
        (
            "var o = {}; with (o) { eval('var x = 2'); } return typeof o.x + x;",
            "undefined2",
        ),
        ("with ({ x: 2 }) { let x = 1; return x; }", "1"),
        (
            "with ({ x: 2 }) { return (function () { var x = 1; return (() => x)(); })(); }",
            "1",
        ),
    ]);
}

#[test]
fn a_lexical_binding_in_between_is_an_error() {
    check_bodies(&[
        (
            "try { let x = 1; { eval('var x = 2'); } } catch (e) { return e.name; }",
            "SyntaxError",
        ),
        (
            "{ let x = 1; { try { eval('{ function x() {} }'); } catch (e) { return e.name; } return x; } }",
            "1",
        ),
        (
            "{ let x = 1; { eval('\"use strict\"; var x = 2'); return x; } }",
            "1",
        ),
    ]);
}
