//! Sloppy code may use a call as an assignment target. It throws at runtime.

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

const TARGETS: [&str; 9] = [
    "f() = g()",
    "(f()) = g()",
    "f() += g()",
    "f()++",
    "--f()",
    "o.f() = g()",
    "for (f() in [1]) g()",
    "for (f() of [1]) g()",
    "r = f() = g()",
];

#[test]
fn sloppy_call_targets_call_then_throw() {
    for target in TARGETS {
        // The call runs once. Its result is not converted and nothing after it runs.
        check(
            &format!(
                "(function () {{
                    var log = [], r = 'kept';
                    function f() {{
                        log.push('f');
                        return {{ valueOf() {{ log.push('valueOf'); return 1; }} }};
                    }}
                    function g() {{ log.push('g'); return 1; }}
                    var o = {{ f }};
                    try {{ {target}; }} catch (e) {{ log.push(e instanceof ReferenceError); }}
                    return [log, r].join();
                }})()"
            ),
            "f,true,kept",
        );
    }
}

#[test]
fn code_around_the_target_still_runs() {
    check(
        "var n = 0;
        function f() { n++; }
        function never(run) { if (run) f() = 1; return 'ok'; }
        [never(false), n].join()",
        "ok,0",
    );
    // An error from the call itself wins, and iterators are closed.
    check(
        "var log = [];
        function bad() { throw new RangeError(); }
        function f() {}
        var it = {
            [Symbol.iterator]() { return this; },
            next() { return { value: 1, done: false }; },
            return() { log.push('closed'); return {}; },
        };
        try { bad() = 1; } catch (e) { log.push(e.name); }
        try { for (f() of it) {} } catch (e) { log.push(e.name); }
        log.join()",
        "RangeError,closed,ReferenceError",
    );
}

#[test]
fn hot_loops_keep_throwing() {
    check(
        "var calls = 0, errors = 0;
        function f() { calls++; }
        function run(i) { if (i % 2) f() = i; else f()++; }
        for (var i = 0; i < 500; i++) {
            try { run(i); } catch (e) { if (e instanceof ReferenceError) errors++; }
        }
        [calls, errors].join()",
        "500,500",
    );
}

#[test]
fn other_call_targets_are_early_errors() {
    let strict = TARGETS.map(|target| format!("'use strict'; {target};"));
    let sloppy = [
        "f() &&= 1",
        "f() ||= 1",
        "f() ??= 1",
        "[f()] = [1]",
        "({ a: f() } = {})",
        "f?.() = 1",
        "f`` = 1",
        "f()`` = 1",
        "new f() = 1",
        "import('x') = 1",
        "class A { m() { f() = 1; } }",
        "class B extends Object { constructor() { super() = 1; } }",
        "({ m() { 'use strict'; f()++; } })",
    ];
    for body in strict.iter().map(String::as_str).chain(sloppy) {
        // The code before the target must not run.
        let body = body.replace('\'', "\\'");
        let (directive, rest) = match body.strip_prefix("\\'use strict\\'; ") {
            Some(rest) => ("\\'use strict\\'; ", rest),
            None => ("", body.as_str()),
        };
        check(
            &format!(
                "var ran = false, name = 'none';
                try {{ (0, eval)('{directive}ran = true; {rest}'); }} catch (e) {{ name = e.name; }}
                [name, ran].join()"
            ),
            "SyntaxError,false",
        );
    }
}
