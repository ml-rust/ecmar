//! Regression tests for Plan 23 lone-surrogate `+` concatenation and
//! `Object.prototype` indexed setter invalidation across `SetIndex`/`ArrayPush`
//! in `DEFAULT`, `NOJIT=1`, `BASE=1`, `SYNC=1`, and `NOBASE=1` modes.

#![allow(clippy::panic, clippy::expect_used, clippy::unwrap_used)]

use ecmar::{Realm, VmConfig};

fn run_in_mode(label: &str, cfg: VmConfig, enable_jit: bool, source: &str) -> String {
    let mut realm = Realm::with_config(cfg).unwrap_or_else(|e| panic!("{label}: {e}"));
    #[cfg(feature = "jit")]
    realm.set_jit_enabled(enable_jit);
    #[cfg(not(feature = "jit"))]
    let _ = enable_jit;
    let val = realm
        .eval(source)
        .unwrap_or_else(|e| panic!("{label}: {e}"));
    realm.format_value(val)
}

fn for_each_mode(check: impl Fn(&str, VmConfig, bool)) {
    check("DEFAULT", VmConfig::default(), true);
    check("NOJIT=1", VmConfig::default(), false);
    check(
        "BASE=1",
        VmConfig {
            baseline_threshold: 1,
            ..VmConfig::default()
        },
        true,
    );
    check(
        "SYNC=1",
        VmConfig {
            hot_threshold: 50,
            sync_jit: true,
            ..VmConfig::default()
        },
        true,
    );
    check(
        "NOBASE=1",
        VmConfig {
            baseline_threshold: u32::MAX,
            hot_threshold: 50,
            sync_jit: true,
            ..VmConfig::default()
        },
        true,
    );
}

#[test]
fn lone_surrogate_add_int_preserves_code_units_all_modes() {
    let script = r#"
function addRight(a) { return a + 1; }
function addLeft(a) { return 1 + a; }
function addBoth(a, b) { return a + b; }
var res = [];
for (var r = 0; r < 200; r++) {
    res[0] = addRight("\uD800");
    res[1] = addLeft("\uD800");
    res[2] = addBoth("\uD800", 1);
    res[3] = addBoth(1, "\uD800");
    res[4] = addRight("\uDC00");
    res[5] = addLeft("\uDC00");
}
res.map(function (s) {
    var codes = [];
    for (var i = 0; i < s.length; i++) codes.push(s.charCodeAt(i).toString(16));
    return codes.join(",");
}).join("|");
"#;
    let expected = "d800,31|31,d800|d800,31|31,d800|dc00,31|31,dc00";
    for_each_mode(|label, cfg, enable_jit| {
        let got = run_in_mode(label, cfg, enable_jit, script);
        assert_eq!(got, expected, "lone surrogate add mismatch in {label}");
    });
}

#[test]
fn object_proto_indexed_setter_fires_on_set_index_and_array_push_all_modes() {
    let script = r#"
function rep(f, n) { var r; for (var i = 0; i < (n || 300); i++) r = f(i); return r; }
function wr(a, i, v) { a[i] = v; return a.length; }
var out;
try {
    var log = [];
    rep(function (i) { return wr([1], 1, i); });
    [1].forEach(function () {
        Object.defineProperty(Object.prototype, 1, {
            set: function (v) { log.push(v); },
            get: function () { return "G"; },
            configurable: true
        });
        rep(function (i) { return wr([1], 1, i); }, 5);
    });
    delete Object.prototype[1];
    out = log.join(",") + wr([1], 1, 5);
} catch (e) {
    delete Object.prototype[1];
    out = "E:" + e.name;
}
out;
"#;
    let expected = "E:RangeError";
    for_each_mode(|label, cfg, enable_jit| {
        let got = run_in_mode(label, cfg, enable_jit, script);
        assert_eq!(got, expected, "object proto setter mismatch in {label}");
    });
}
