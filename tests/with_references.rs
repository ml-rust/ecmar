//! Names found on a `with` object are read from and written to that object.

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

#[test]
fn updates_write_to_the_object_they_read() {
    for (op, value, result) in [("x++", 3, 2), ("++x", 3, 3), ("x--", 1, 2), ("--x", 1, 1)] {
        let expected = format!("{result},{value},0");
        // The outer binding is a local variable, a global and another `with` object.
        check(
            &format!(
                "(function () {{
                    var x = 0, r;
                    var scope = {{ get x() {{ delete this.x; return 2; }} }};
                    with (scope) {{ r = {op}; }}
                    return [r, scope.x, x].join();
                }})()"
            ),
            &expected,
        );
        check(
            &format!(
                "var x = 0, r;
                var scope = {{ get x() {{ delete this.x; return 2; }} }};
                with (scope) {{ r = {op}; }}
                [r, scope.x, x].join()"
            ),
            &expected,
        );
        check(
            &format!(
                "var r, outer = {{ x: 0 }};
                var scope = {{ get x() {{ delete this.x; return 2; }} }};
                with (outer) {{ with (scope) {{ r = {op}; }} }}
                [r, scope.x, outer.x].join()"
            ),
            &expected,
        );
    }
}

#[test]
fn updates_fall_back_to_the_outer_binding() {
    check(
        "(function () {
            var a = 1, b = 5n, hidden = 7;
            const c = 1;
            var scope = { y: 1, hidden: 0, [Symbol.unscopables]: { hidden: true } };
            var seen = [];
            with (scope) {
                seen.push(a++, ++a, b--, y++, hidden++);
                try { c++; } catch (e) { seen.push(e.name); }
                try { missing++; } catch (e) { seen.push(e.name); }
                (() => { a++; y++; })();
            }
            return [seen, a, b, scope.y, hidden, scope.hidden].join();
        })()",
        "1,3,5,1,7,TypeError,ReferenceError,4,4,3,8,0",
    );
}

#[test]
fn proxies_see_each_step() {
    let log = |body: &str| {
        format!(
            "var log = [];
            var scope = new Proxy({{ p: 1, f() {{ return this === scope; }} }}, {{
                has(t, k) {{ if (k in t) log.push('has ' + String(k)); return k in t; }},
                get(t, k, r) {{ if (k !== Symbol.unscopables) log.push('get ' + k); return t[k]; }},
                set(t, k, v) {{ log.push('set ' + k); t[k] = v; return true; }},
            }});
            var out;
            with (scope) {{ out = {body}; }}
            [out].concat(log).join()"
        )
    };
    check(&log("p"), "1,has p,has p,get p");
    check(&log("typeof p"), "number,has p,has p,get p");
    check(&log("f()"), "true,has f,has f,get f");
    check(&log("p = 2"), "2,has p,has p,set p");
    check(&log("p += 2"), "3,has p,has p,get p,has p,set p");
    check(&log("p++"), "1,has p,has p,get p,has p,set p");
}

#[test]
fn deleted_bindings() {
    // `Symbol.unscopables` is read between finding the binding and using it.
    let run = |strict: &str, body: &str| {
        format!(
            "var scope = {{ x: 1, get [Symbol.unscopables]() {{ delete scope.x; }} }}, f;
            with (scope) {{ f = function () {{ {strict} {body} }}; }}
            var r;
            try {{ r = String(f()); }} catch (e) {{ r = e.name; }}
            r + ',' + scope.x"
        )
    };
    for (body, sloppy) in [
        ("return x;", "undefined,undefined"),
        ("return typeof x;", "undefined,undefined"),
        ("return x = 5;", "5,5"),
        ("x += 5;", "undefined,NaN"),
    ] {
        check(&run("", body), sloppy);
        check(&run("'use strict';", body), "ReferenceError,undefined");
    }
}

#[test]
fn hot_loops() {
    check(
        "(function () {
            var n = 0, scope = { x: 0 };
            function step() { with (scope) { x++; n++; x += 2; --x; } }
            for (var i = 0; i < 500; i++) step();
            return [scope.x, n].join();
        })()",
        "1000,500",
    );
}
