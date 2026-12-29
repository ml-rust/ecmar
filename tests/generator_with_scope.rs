//! A suspended generator keeps its `with` scope.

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
fn generators_keep_the_with_scope_across_yield() {
    check_bodies(&[
        (
            "function* g() { with ({ x: 1 }) { yield x; yield x; } yield typeof x; } return [...g()].join();",
            "1,1,undefined",
        ),
        (
            "var g; with ({ x: 1 }) { g = function* () { yield x; yield x; }; } return [...g()].join();",
            "1,1",
        ),
        (
            "function* g() { with ({ x: 1 }) { try { yield x; with ({ x: 2 }) { yield x; throw 0; } }
             catch (e) { yield x; } finally { yield x; } } } return [...g()].join();",
            "1,2,1,1",
        ),
        (
            "function* g() { with ({ x: 1 }) { try { yield x; } finally { yield x; } } }
             var it = g(); it.next(); return it.return(9).value + ',' + it.next().value;",
            "1,9",
        ),
    ]);
}
