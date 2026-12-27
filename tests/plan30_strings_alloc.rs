//! Plan 30 Part E tests: small-int string cache (`String(0..1023)`), loop leaf
//! string `Add` helpers, safe chained string `+` -> `OpCode::ConcatN` with
//! spec-exact `ToPrimitive` ordering, `Array.prototype.join`, `new Array(0..=8)`
//! holes, `new Map()` reuse across GC cycles, and steady-state `jit_i32_to_str`
//! counter verification.
#![cfg(feature = "jit")]
#![allow(clippy::expect_used, clippy::panic)]

use ecmar::{JsValue, Realm, VmConfig};

fn configs() -> [(&'static str, VmConfig); 4] {
    [
        ("default", VmConfig::default()),
        (
            "SYNC=1",
            VmConfig {
                baseline_threshold: 10,
                hot_threshold: 40,
                sync_jit: true,
                ..VmConfig::default()
            },
        ),
        (
            "NOBASE=1",
            VmConfig {
                baseline_threshold: u32::MAX,
                hot_threshold: 40,
                sync_jit: true,
                ..VmConfig::default()
            },
        ),
        (
            "NOJIT=1",
            VmConfig {
                baseline_threshold: u32::MAX,
                hot_threshold: u32::MAX,
                ..VmConfig::default()
            },
        ),
    ]
}

fn eval_string(src: &str, cfg: VmConfig, label: &str) -> String {
    let mut realm = Realm::with_config(cfg).expect("realm init");
    let val: JsValue = realm.eval(src).unwrap_or_else(|e| panic!("{label}: {e:?}"));
    realm.format_value(val)
}

fn assert_same_across_modes(src: &str, expected: &str) {
    let mut results = Vec::new();
    for (name, cfg) in configs() {
        results.push((name, eval_string(src, cfg, name)));
    }
    for (name, got) in &results {
        assert_eq!(
            got, expected,
            "mode {name} diverged: got {got}, expected {expected}"
        );
    }
}

#[test]
fn small_int_strings_and_gc_survival() {
    let src = r#"
function toStr(n) {
    return String(n);
}

let ok = true;
for (let i = 0; i < 1024; i++) {
    if (toStr(i) !== ("" + i)) {
        ok = false;
        break;
    }
}

// Allocate enough garbage to trigger GC cycles and verify cached entries survive.
for (let g = 0; g < 60; g++) {
    const tmp = [];
    for (let j = 0; j < 200; j++) {
        tmp.push({ a: j, b: "str-" + j });
    }
}

let afterGcOk = true;
for (let i = 0; i < 1024; i++) {
    if (toStr(i) !== String(i) || toStr(i) !== ("" + i)) {
        afterGcOk = false;
        break;
    }
}

// Warm up hot JIT path for boundary values too.
let edges = [];
for (let r = 0; r < 60; r++) {
    if (r === 59) {
        edges = [
            toStr(-1),
            toStr(0),
            toStr(1023),
            toStr(1024),
            toStr(2147483647),
            toStr(-2147483648),
        ];
    } else {
        toStr(r);
    }
}

JSON.stringify([ok, afterGcOk, edges.join("|")]);
"#;

    assert_same_across_modes(
        src,
        r#"[true,true,"-1|0|1023|1024|2147483647|-2147483648"]"#,
    );
}

#[test]
fn chained_add_concat_and_toprimitive_ordering() {
    let src = r#"
function fmtTag(tag, n) {
    return "<" + tag + " " + n + ">";
}
function fmtTask(cat, n) {
    return "task-" + cat + "-" + n;
}
function fmtWrap(open, text, tag) {
    return open + text + "</" + tag + ">";
}
function fmtItems(len, bonus) {
    return "items:" + len + "/" + bonus;
}

let last = "";
for (let i = 0; i < 80; i++) {
    last = fmtTag("div", i) + ";" + fmtTask("ui", i) + ";" + fmtWrap("<b>", "hi", "b") + ";" + fmtItems(i, i + 1);
}

// Side-effecting RHS must NOT run before LHS ToPrimitive.
const log = [];
const sideRes = ({ toString() { log.push("a"); return "A"; } }) + "-" + (log.push("b"), "B");

// Non-string-leading numeric addition must keep left-associative arithmetic.
const numFirst = 1 + 2 + "x";

// Multiple ToPrimitive objects must evaluate left-to-right.
const log2 = [];
const twoObj = ({ toString() { log2.push("first"); return "F"; } }) + " " + ({ toString() { log2.push("second"); return "S"; } });

JSON.stringify([last, sideRes, log.join(","), numFirst, twoObj, log2.join(",")]);
"#;

    assert_same_across_modes(
        src,
        r#"["<div 79>;task-ui-79;<b>hi</b>;items:79/80","A-B","a,b","3x","F S","first,second"]"#,
    );
}

#[test]
fn array_join_new_array_holes_and_map_reuse_gc() {
    let src = r#"
// Array.prototype.join short & long strings, custom separator, empty separator, holes.
const shortJoined = ["a", "b", "c"].join("-");
const emptySep = ["x", "y", "z"].join("");
const withHoles = [1, , undefined, null, 2].join(",");
const longParts = [];
for (let i = 0; i < 120; i++) {
    longParts.push("item" + i);
}
const longJoined = longParts.join("|");
const longOk = longParts.length === 120 && longJoined.startsWith("item0|item1|") && longJoined.endsWith("|item119");

// new Array(0..=8) holes check.
let holesOk = true;
for (let n = 0; n <= 8; n++) {
    const a = new Array(n);
    if (a.length !== n) {
        holesOk = false;
        break;
    }
    if (Object.keys(a).length !== 0) {
        holesOk = false;
        break;
    }
    for (let k = 0; k < n; k++) {
        if (k in a) {
            holesOk = false;
            break;
        }
    }
}

// new Map() reuse across GC cycles must never leak entries from discarded Maps.
let mapOk = true;
for (let c = 0; c < 60; c++) {
    const oldMap = new Map();
    for (let k = 0; k < 20; k++) {
        oldMap.set("k" + k, k + c);
    }
    if (oldMap.size !== 20 || oldMap.get("k5") !== 5 + c) {
        mapOk = false;
        break;
    }
    const fresh = new Map();
    if (fresh.size !== 0 || fresh.has("k0") || fresh.has("k5")) {
        mapOk = false;
        break;
    }
    fresh.set("only", c);
    if (fresh.size !== 1 || fresh.get("only") !== c) {
        mapOk = false;
        break;
    }
}

JSON.stringify([shortJoined, emptySep, withHoles, longOk, holesOk, mapOk]);
"#;

    assert_same_across_modes(src, r#"["a-b-c","xyz","1,,,,2",true,true,true]"#);
}

#[test]
fn steady_state_small_int_str_zero_helper_calls() {
    let cfg = VmConfig {
        baseline_threshold: 10,
        hot_threshold: 40,
        sync_jit: true,
        ..VmConfig::default()
    };
    let mut realm = Realm::with_config(cfg).expect("realm init");
    realm.set_jit_stats_enabled(true);

    let warmup = r#"
function cachedStr(n) {
    return String(n);
}
let total = 0;
for (let w = 0; w < 60; w++) {
    for (let i = 0; i < 64; i++) {
        total += cachedStr(i).length;
    }
}
"#;
    let _ = realm.eval(warmup).expect("warmup eval");
    let before = realm
        .jit_detail_stats_snapshot()
        .expect("detail stats enabled");
    let before_i32 = *before
        .runtime_helper_calls
        .get("jit_i32_to_str")
        .unwrap_or(&0);

    let steady = r#"
let steadyTotal = 0;
for (let r = 0; r < 10; r++) {
    for (let i = 0; i < 1024; i++) {
        steadyTotal += cachedStr(i).length;
    }
}
steadyTotal;
"#;
    let _ = realm.eval(steady).expect("steady eval");
    let after = realm
        .jit_detail_stats_snapshot()
        .expect("detail stats enabled");
    let after_i32 = *after
        .runtime_helper_calls
        .get("jit_i32_to_str")
        .unwrap_or(&0);

    let delta_i32 = after_i32 - before_i32;
    assert_eq!(
        delta_i32, 0,
        "expected 0 steady-state jit_i32_to_str calls for String(0..1023), got {delta_i32}"
    );
}
