//! Direct `eval` reads and writes the variables visible at the call.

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
        let v = realm.eval(src).unwrap();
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
fn reads_every_kind_of_visible_binding() {
    check_bodies(&[
        (
            "return (function (a = eval('1'), b = eval('a + 1')) { return a + b; })();",
            "3",
        ),
        ("var x = 1; return eval('x');", "1"),
        ("{ let x = 1; { let x = 2; return eval('x'); } }", "2"),
        ("{ let x = 1; { let x = 2; } return eval('x'); }", "1"),
        ("const x = 3; return eval('typeof x + x');", "number3"),
        ("function f() { return 4; } return eval('f()');", "4"),
        ("class C { static x = 5; } return eval('C.x');", "5"),
        ("try { throw 6; } catch (e) { return eval('e'); }", "6"),
        (
            "return (function (a, [b], ...c) { return eval('a + b + c[0]'); })(1, [2], 4);",
            "7",
        ),
        ("return ((a) => eval('a'))(8);", "8"),
        (
            "return (function f() { return eval('typeof f'); })();",
            "function",
        ),
        (
            "var x = 9; return (() => (function () { return eval('x'); })())();",
            "9",
        ),
        ("var x = 10; return eval(...['x']);", "10"),
        ("'use strict'; var x = 11; return eval('x');", "11"),
        (
            "var r = []; for (let i = 0; i < 3; i++) r.push(eval('i')); return r.join();",
            "0,1,2",
        ),
        ("var x = 12; return eval('eval(\"x\")');", "12"),
    ]);
}

#[test]
fn parameter_read_from_a_block_with_its_own_context() {
    check_bodies(&[
        (
            "return (function (a) { { let y = 1; var g = () => y; return eval('a'); } })(5);",
            "5",
        ),
        (
            "return (function (a) {
                { let y = 1; var g = () => y; eval('a = 6'); }
                return [a, arguments[0], g()].join();
            })(5);",
            "6,6,1",
        ),
    ]);
}

#[test]
fn writes_reach_the_variable_and_not_the_global_object() {
    check_bodies(&[
        ("var x = 1; return eval('let x = 2; x') + ',' + x;", "2,1"),
        (
            "var x = 1; return eval('let x = 2; function g() { return x; } g()') + ',' + x;",
            "2,1",
        ),
        (
            "var x = 1; eval('x = 2'); return x + typeof globalThis.x;",
            "2undefined",
        ),
        ("var x = 1; eval('x++; x += 5'); return x;", "7"),
        (
            "var x = 1; (function () { eval('x = 3'); })(); return x;",
            "3",
        ),
        (
            "var x = 1; var g = () => x; eval('x = 4'); return g();",
            "4",
        ),
        ("var x = 1; eval('[x] = [5]'); return x;", "5"),
        ("var x = 1; eval('for (x of [6]);'); return x;", "6"),
        ("var x = 1; eval('eval(\"x = 7\")'); return x;", "7"),
        // Only a variable of the function itself is redeclared.
        (
            "var x = 1; eval('var x = 8'); return x + typeof globalThis.x;",
            "8undefined",
        ),
        ("var x = 1; eval('var x'); return x;", "1"),
        (
            "var f = 1; eval('function f() { return 9; }'); return f();",
            "9",
        ),
    ]);
}

#[test]
fn constants_and_uninitialized_bindings_throw() {
    let name = "catch (e) { return e.name; }";
    check_bodies(&[
        (
            &format!("try {{ (function (a = eval('b'), b) {{}})(); }} {name}"),
            "ReferenceError",
        ),
        (
            &format!("const x = 1; try {{ eval('x = 2'); }} {name}"),
            "TypeError",
        ),
        (
            &format!("try {{ eval('x'); }} {name} let x = 1;"),
            "ReferenceError",
        ),
        (
            &format!("try {{ eval('x = 1'); }} {name} let x = 1;"),
            "ReferenceError",
        ),
        // The name of a function expression is read-only, which only strict code reports.
        (
            "return (function f() { eval('f = 1'); return typeof f; })();",
            "function",
        ),
        (
            &format!(
                "return (function f() {{ 'use strict'; try {{ eval('f = 1'); }} {name} }})();"
            ),
            "TypeError",
        ),
        (
            &format!(
                "return (function f() {{ try {{ eval('\"use strict\"; f = 1'); }} {name} }})();"
            ),
            "TypeError",
        ),
    ]);
}

#[test]
fn closures_made_by_eval_keep_the_bindings() {
    check_bodies(&[
        (
            "var x = 1; var g = eval('(() => x)'); x = 2; return g();",
            "2",
        ),
        (
            "var x = 1; var s = eval('(v => { x = v; })'); s(3); return x;",
            "3",
        ),
        (
            "var gs = []; for (let i = 0; i < 3; i++) gs.push(eval('(() => i)'));
             return gs.map(g => g()).join();",
            "0,1,2",
        ),
    ]);
}

#[test]
fn eval_in_a_with_statement_sees_the_object_first() {
    check_bodies(&[
        (
            "with ({ x: 2 }) { return (function (x) { return eval('x'); })(5); }",
            "5",
        ),
        ("var x = 1; with ({ x: 2 }) { return eval('x'); }", "2"),
        (
            "var x = 1, o = { x: 2 }; with (o) { eval('x = 3'); } return [x, o.x].join();",
            "1,3",
        ),
        ("var x = 1; with ({ y: 2 }) { return eval('x + y'); }", "3"),
        ("with ({ x: 2 }) { return eval('let x = 4; x'); }", "4"),
    ]);
}

#[test]
fn generators_async_functions_and_classes() {
    check(
        "var g = (function* (a) { let b = 1; yield eval('a + b'); eval('b = 5'); yield b; })(2);
         [g.next().value, g.next().value].join()",
        "3,5",
    );
    let mut realm = Realm::new().unwrap();
    realm
        .eval("var out; (async function (a) { let b = 1; await 0; out = eval('a + b'); })(2);")
        .unwrap();
    realm.drain_microtasks().unwrap();
    let v = realm.eval("out").unwrap();
    assert_eq!(realm.format_value(v), "3");
    check(
        "class A { m() { return 1; } }
         class B extends A {
             constructor(v) { eval('super()'); this.v = v; }
             m() { let k = 3; return eval('super.m() + k + this.v'); }
         }
         new B(4).m()",
        "8",
    );
    check(
        "class C {
             #p = 2;
             m() { { let k = 3, g = () => k; return eval('this.#p + k'); } }
             static n() { return eval('C') === C; }
         }
         [new C().m(), C.n()].join()",
        "5,true",
    );
}

#[test]
fn repeated_calls_in_a_hot_function() {
    check(
        "function f(n) { let s = 0; for (let i = 0; i < n; i++) { eval('s += i'); } return s; }
         var t = 0; for (var k = 0; k < 60; k++) t += f(10); t",
        "2700",
    );
}
