//! Recursion and stack-limit tests using real OS thread stack bounds
//! with default `VmConfig::default()` (`max_native_stack_bytes == 0`).

#![allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]

use ecmar::{EcmaError, Realm, VmConfig};

const CASES: &[(&str, &str)] = &[
    ("plain", "function f(n) { return f(n + 1) + 1; } f(0);"),
    (
        "map",
        "function r(n) { return [n].map(function(x) { return r(x + 1); })[0] + 1; } r(0);",
    ),
    (
        "proxy",
        "var p = new Proxy({}, { get: function(t, k) { return p[k]; } }); p.a;",
    ),
    (
        "json_stringify",
        "var a = []; for (var i = 0; i < 10000; i++) a = [a]; JSON.stringify(a);",
    ),
    (
        "json_parse",
        "var s = '['.repeat(10000) + ']'.repeat(10000); JSON.parse(s);",
    ),
    ("eval_nest", "function e() { return eval('e()'); } e();"),
    (
        "apply",
        "function f(n) { return f.apply(null, [n + 1]) + 1; } f(0);",
    ),
    (
        "regexp",
        "function f(n) { return 'a'.replace(/a/, function() { return f(n + 1); }); } f(0);",
    ),
    (
        "getter",
        "var o = { get x() { return o.x; } }; o.x;",
    ),
];

fn is_catchable_stack_error(err: &EcmaError) -> bool {
    match err {
        EcmaError::RangeError(_) | EcmaError::SyntaxError(_) => true,
        EcmaError::Thrown(msg) => msg.contains("RangeError") || msg.contains("SyntaxError"),
        _ => false,
    }
}

fn run_case_on_thread(stack_bytes: usize, name: &'static str, src: &'static str) {
    let handle = std::thread::Builder::new()
        .name(format!("rec-limit-{stack_bytes}-{name}"))
        .stack_size(stack_bytes)
        .spawn(move || {
            let cfg = VmConfig::default();
            assert_eq!(cfg.max_native_stack_bytes, 0);
            let mut realm = Realm::with_config(cfg).expect("create realm");

            // Verify direct eval returns a catchable RangeError / SyntaxError.
            let direct = realm.eval(src);
            match &direct {
                Err(err) if is_catchable_stack_error(err) => {}
                other => panic!(
                    "expected catchable RangeError/SyntaxError for {name} on {stack_bytes}B stack, got: {other:?}"
                ),
            }

            // Verify the same failure is catchable inside JS try/catch.
            let wrapped = format!(
                "var __ok = false; try {{ {src} }} catch (e) {{ __ok = (e instanceof RangeError) || (e instanceof SyntaxError); }} __ok;"
            );
            let val = realm
                .eval(&wrapped)
                .expect("wrapped try/catch must not propagate stack overflow");
            assert_eq!(
                realm.format_value(val),
                "true",
                "expected JS catchable RangeError/SyntaxError for {name} on {stack_bytes}B stack"
            );
        })
        .expect("spawn thread");
    handle.join().unwrap_or_else(|_| {
        panic!("thread aborted or panicked for {name} on {stack_bytes}B stack")
    });
}

#[test]
fn recursion_limits_default_config_1mb_2mb_8mb_no_abort() {
    for &mb in &[1usize, 2, 8] {
        let stack_bytes = mb * 1024 * 1024;
        for &(name, src) in CASES {
            run_case_on_thread(stack_bytes, name, src);
        }
    }
}
