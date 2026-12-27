//! Plan 30 Part D tests: cached shape key lists for `for..in`/`Object.keys`,
//! fused 5..=8 property object literals, object spread, and steady-state
//! runtime-helper counter checks.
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

fn json_str_array(items: &[&str]) -> String {
    let mut out = String::from("[");
    for (i, s) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('"');
        out.push_str(s);
        out.push('"');
    }
    out.push(']');
    out
}

#[test]
fn fused_5_to_8_prop_object_literals_and_proto_setter() {
    let src = r#"
function mk5(x) { return { p1: x, p2: x + 1, p3: x + 2, p4: x + 3, p5: x + 4 }; }
function mk6(x) { return { p1: x, p2: x + 1, p3: x + 2, p4: x + 3, p5: x + 4, p6: x + 5 }; }
function mk7(x) { return { p1: x, p2: x + 1, p3: x + 2, p4: x + 3, p5: x + 4, p6: x + 5, p7: x + 6 }; }
function mk8(x) { return { p1: x, p2: x + 1, p3: x + 2, p4: x + 3, p5: x + 4, p6: x + 5, p7: x + 6, p8: x + 7 }; }

let sum = 0;
for (let i = 0; i < 80; i++) {
    const a = mk5(i);
    const b = mk6(i);
    const c = mk7(i);
    const d = mk8(i);
    sum += a.p5 + b.p6 + c.p7 + d.p8;
}

const k5 = Object.keys(mk5(1)).join(",");
const k8 = Object.keys(mk8(1)).join(",");

// DefineOwnProp on object literals must NOT invoke Object.prototype setters,
// while plain assignment (SetProp) MUST invoke them.
let setterCalls = 0;
Object.defineProperty(Object.prototype, "p5", {
    configurable: true,
    set(v) { setterCalls += v; },
    get() { return -1; }
});
let litVal = -999;
let assignVal = -999;
try {
    const obj = mk5(10);
    litVal = obj.p5;
    const target = {};
    target.p5 = 7;
    assignVal = target.p5;
} finally {
    delete Object.prototype.p5;
}

JSON.stringify([
    String(sum),
    k5,
    k8,
    String(litVal),
    String(setterCalls),
    String(assignVal),
]);
"#;

    let expected = json_str_array(&[
        "14400",
        "p1,p2,p3,p4,p5",
        "p1,p2,p3,p4,p5,p6,p7,p8",
        "14",
        "7",
        "-1",
    ]);
    assert_same_across_modes(src, &expected);
}

#[test]
fn object_spread_edge_cases() {
    let src = r#"
const sym = Symbol("s");

function spreadOne(a) { return { ...a }; }
function spreadOverride(a) { return { ...a, x: 1 }; }
function spreadTwo(a, b) { return { ...a, ...b }; }

const base = { a: 1, b: 2, x: 10 };
Object.defineProperty(base, "hidden", { value: 99, enumerable: false });
base[sym] = "symval";

let acc = 0;
for (let i = 0; i < 80; i++) {
    const o1 = spreadOne(base);
    const o2 = spreadOverride(base);
    const o3 = spreadTwo(base, { b: 20, c: i });
    acc += o1.a + o2.x + o3.b + o3.c;
}

const s1 = spreadOne(base);
const s2 = spreadOverride(base);
const s3 = spreadTwo({ a: 1, b: 2 }, { b: 3, c: 4 });

// Getter runs during spread and propagates thrown errors.
let getterRuns = 0;
const withGetter = {
    get v() {
        getterRuns += 1;
        return 42;
    }
};
const fromGetter = spreadOne(withGetter);

const throwing = {
    get boom() {
        throw new Error("spread-boom");
    }
};
let caught = "none";
try {
    spreadOne(throwing);
} catch (e) {
    caught = e.message;
}

// Dictionary-mode object spread.
const dict = {};
for (let i = 0; i < 40; i++) dict["k" + i] = i;
delete dict.k0;
delete dict.k5;
const dictCopy = spreadOne(dict);

// Shape mutation between hot calls.
const mut = { a: 1, b: 2 };
const m1 = spreadOne(mut);
mut.extra = 9;
const m2 = spreadOne(mut);

JSON.stringify([
    String(acc),
    String(s1.hidden),
    String(s1[sym]),
    String(s2.x),
    Object.keys(s3).join(",") + ":" + s3.b,
    String(getterRuns) + ":" + String(fromGetter.v),
    caught,
    String(Object.keys(dictCopy).length) + ":" + String(dictCopy.k1) + ":" + String("k0" in dictCopy),
    Object.keys(m1).join(",") + "|" + Object.keys(m2).join(","),
]);
"#;

    let expected = json_str_array(&[
        "4920",
        "undefined",
        "symval",
        "1",
        "a,b,c:3",
        "1:42",
        "spread-boom",
        "38:1:false",
        "a,b|a,b,extra",
    ]);
    assert_same_across_modes(src, &expected);
}

#[test]
fn for_in_and_object_keys_edge_cases() {
    let src = r#"
function sumForIn(o) {
    let s = 0;
    for (const k in o) {
        s += o[k];
    }
    return s;
}

function listForIn(o) {
    const out = [];
    for (const k in o) out.push(k);
    return out;
}

// Warm on plain objects.
const plain = { a: 1, b: 2, c: 3, d: 4 };
let warm = 0;
for (let i = 0; i < 80; i++) {
    warm += sumForIn(plain);
}

// Integer key ordering + non-enumerable skipped.
const ordered = { b: 1, "2": 2, a: 3, "0": 4, "1": 5 };
Object.defineProperty(ordered, "secret", { value: 99, enumerable: false });
const ordKeys = listForIn(ordered).join(",");
const objKeys = Object.keys(ordered).join(",");

// Delete and add during for..in.
const mutDel = { a: 1, b: 2, c: 3 };
const seenDel = [];
for (const k in mutDel) {
    seenDel.push(k + "=" + mutDel[k]);
    if (k === "a") {
        delete mutDel.b;
        mutDel.c = 30;
        mutDel.d = 40;
    }
}

// Object.setPrototypeOf between hot calls.
const proto = { p: 100 };
const withProto = { a: 1, b: 2 };
const beforeProto = sumForIn(withProto);
Object.setPrototypeOf(withProto, proto);
const afterProto = sumForIn(withProto);

// Enumerable property added to Object.prototype between hot calls invalidates for_in_proto_clean.
Object.prototype.leaked = 1000;
let leakedSum = 0;
try {
    leakedSum = sumForIn(plain);
} finally {
    delete Object.prototype.leaked;
}
const restoredSum = sumForIn(plain);

JSON.stringify([
    String(warm),
    ordKeys,
    objKeys,
    seenDel.join(","),
    String(beforeProto) + ":" + String(afterProto),
    String(leakedSum) + ":" + String(restoredSum),
]);
"#;

    let expected = json_str_array(&[
        "800",
        "0,1,2,b,a",
        "0,1,2,b,a",
        "a=1,c=30",
        "3:103",
        "1010:10",
    ]);
    assert_same_across_modes(src, &expected);
}

#[test]
fn hot_for_in_avoids_jit_runtime_op_and_5prop_literal_avoids_transitions() {
    let cfg = VmConfig {
        baseline_threshold: 10,
        hot_threshold: 40,
        sync_jit: true,
        ..VmConfig::default()
    };
    let mut realm = Realm::with_config(cfg).expect("realm init");
    realm.set_jit_stats_enabled(true);

    let warmup = r#"
const sample = { a: 1, b: 2, c: 3, d: 4, e: 5 };
function hotForIn(o) {
    let s = 0;
    for (let i = 0; i < 10; i++) {
        for (const k in o) {
            s += o[k];
        }
    }
    return s;
}
function hotLit5(x) {
    let s = 0;
    for (let i = 0; i < 10; i++) {
        const o = { a: x, b: i, c: x + i, d: 1, e: 2 };
        s += o.a + o.e;
    }
    return s;
}
let total = 0;
for (let w = 0; w < 60; w++) {
    total += hotForIn(sample) + hotLit5(w);
}
"#;
    let _ = realm.eval(warmup).expect("warmup eval");
    let before = realm
        .jit_detail_stats_snapshot()
        .expect("detail stats enabled");
    let before_rt = *before
        .runtime_helper_calls
        .get("jit_runtime_op")
        .unwrap_or(&0);
    let before_tr = *before
        .runtime_helper_calls
        .get("jit_set_prop_transition")
        .unwrap_or(&0);

    let steady = r#"
let steadyTotal = 0;
for (let r = 0; r < 40; r++) {
    steadyTotal += hotForIn(sample) + hotLit5(r);
}
steadyTotal;
"#;
    let _ = realm.eval(steady).expect("steady eval");
    let after = realm
        .jit_detail_stats_snapshot()
        .expect("detail stats enabled");
    let after_rt = *after
        .runtime_helper_calls
        .get("jit_runtime_op")
        .unwrap_or(&0);
    let after_tr = *after
        .runtime_helper_calls
        .get("jit_set_prop_transition")
        .unwrap_or(&0);

    let delta_rt = after_rt - before_rt;
    let delta_tr = after_tr - before_tr;
    assert!(
        delta_rt < 50,
        "expected near-zero steady-state jit_runtime_op (400 for..in loops), got {delta_rt}"
    );
    assert!(
        delta_tr < 50,
        "expected near-zero steady-state jit_set_prop_transition (400 5-prop literals), got {delta_tr}"
    );
}
