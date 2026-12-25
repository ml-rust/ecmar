//! Native stack guard and deep recursion tests (Plan 23 §B1).

#![allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]

use ecmar::{Realm, VmConfig};
use std::collections::BTreeMap;

const DEPTH_JS: &str = r#"
var __results = [];
var __nonRange = [];
function t(n, mk) {
    var lo = 1, hi = 20000;
    while (lo < hi) {
        var m = (lo + hi + 1) >> 1;
        var ok = true;
        try {
            mk(m);
        } catch (e) {
            ok = false;
            if (!(e instanceof RangeError)) {
                __nonRange.push(n + ":" + String(e));
            }
        }
        if (ok) lo = m;
        else hi = m - 1;
    }
    __results.push(n + "=" + lo);
}
t("plain", function f(n) { return n ? f(n - 1) + 1 : 0; });
t("map", function r(n) { return n ? [n].map(function(x) { return r(x - 1); })[0] + 1 : 0; });
t("apply", function f(n) { return n ? f.apply(null, [n - 1]) + 1 : 0; });
t("getter", function f(n) { return n ? ({ get a() { return f(n - 1); } }).a + 1 : 0; });
t("new", function f(n) { return n ? new (function() { this.a = f(n - 1); })().a + 1 : 0; });
t("replace", function f(n) { return n ? "a".replace(/a/, function() { return f(n - 1); }).length : 0; });
t("json", function(n) { var a = []; for (var i = 0; i < n; i++) a = [a]; return JSON.stringify(a).length; });
t("toString", function f(n) { return n ? "" + { toString() { return "" + f(n - 1); } } : 0; });
__results.join(",") + "|" + __nonRange.join(";");
"#;

fn run_depth_suite(stack_bytes: usize) -> (BTreeMap<String, usize>, Vec<String>) {
    let handle = std::thread::Builder::new()
        .name(format!("stack-depth-{stack_bytes}"))
        .stack_size(stack_bytes)
        .spawn(move || {
            let cfg = VmConfig {
                max_native_stack_bytes: stack_bytes,
                ..VmConfig::default()
            };
            let mut realm = Realm::with_config(cfg).expect("create realm");
            let val = realm.eval(DEPTH_JS).expect("eval depth suite");
            realm.format_value(val)
        })
        .expect("spawn thread");
    let raw = handle.join().expect("depth thread must not abort or panic");
    let (counts_str, errs_str) = raw.split_once('|').expect("result format");
    let mut counts = BTreeMap::new();
    for pair in counts_str.split(',') {
        let (k, v) = pair.split_once('=').expect("pair format");
        counts.insert(k.to_owned(), v.parse::<usize>().expect("depth integer"));
    }
    let non_range = if errs_str.is_empty() {
        Vec::new()
    } else {
        errs_str.split(';').map(str::to_owned).collect()
    };
    (counts, non_range)
}

#[test]
fn depth_all_cases_1mb_2mb_8mb_no_abort() {
    let expected_cases = [
        "plain", "map", "apply", "getter", "new", "replace", "json", "toString",
    ];
    for &mb in &[1usize, 2, 8] {
        let stack_bytes = mb * 1024 * 1024;
        let (counts, non_range) = run_depth_suite(stack_bytes);
        assert!(
            non_range.is_empty(),
            "expected all overflows on {mb} MB to be RangeError, got: {non_range:?}"
        );
        for case in expected_cases {
            let depth = counts.get(case).copied().unwrap_or(0);
            assert!(
                depth >= 1,
                "{case} on {mb} MB produced invalid depth {depth}"
            );
        }
        if mb == 8 {
            let plain = counts["plain"];
            let map = counts["map"];
            #[cfg(not(debug_assertions))]
            {
                assert!(plain >= 5_000, "plain on 8 MB reached only {plain}");
                assert!(map >= 3_000, "map on 8 MB reached only {map}");
            }
            #[cfg(debug_assertions)]
            {
                assert!(plain >= 150, "plain (debug) on 8 MB reached only {plain}");
                assert!(map >= 150, "map (debug) on 8 MB reached only {map}");
            }
        }
    }
}
