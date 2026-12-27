//! Plan 30 Part C tests: fast-path `new Map()`, `new Array(x)`, and
//! monomorphic JS constructor inline allocation.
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

fn serde_json_str(items: &[&str]) -> String {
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
fn new_map_fast_and_edge_cases() {
    let src = r#"
function makeMap(k, v) {
    const m = new Map();
    m.set(k, v);
    return m;
}

class SubMap extends Map {
    constructor(tag) {
        super();
        this.tag = tag;
    }
}

function testOverriddenMap(Ctor) {
    const OrigMap = Map;
    globalThis.Map = Ctor;
    try {
        return new Map();
    } finally {
        globalThis.Map = OrigMap;
    }
}

let sum = 0;
for (let i = 0; i < 80; i++) {
    const m = makeMap("k", i);
    sum += m.get("k");
}

const sub = new SubMap("ok");
sub.set("a", 42);

const over = testOverriddenMap(function FakeMap() {
    this.fake = 99;
});

JSON.stringify([
    String(sum),
    String(makeMap("x", 7).size),
    String(sub instanceof Map),
    String(sub instanceof SubMap),
    sub.tag + ":" + sub.get("a"),
    String(over instanceof Map),
    String(over.fake),
]);
"#;

    let expected = serde_json_str(&["3160", "1", "true", "true", "ok:42", "false", "99"]);
    assert_same_across_modes(src, &expected);
}

#[test]
fn new_array_fast_and_edge_cases() {
    let src = r#"
function makeArr(x) {
    return new Array(x);
}

class SubArr extends Array {
    constructor(n, tag) {
        super(n);
        this.tag = tag;
    }
}

function testOverriddenArray(Ctor, x) {
    const OrigArray = Array;
    globalThis.Array = Ctor;
    try {
        return new Array(x);
    } finally {
        globalThis.Array = OrigArray;
    }
}

let zeroLen = 0;
let sparseOk = 0;
let strOk = 0;
for (let i = 0; i < 80; i++) {
    const a0 = makeArr(0);
    if (a0.length === 0) zeroLen++;
    const a5 = makeArr(5);
    if (a5.length === 5 && !(0 in a5)) sparseOk++;
    const as = makeArr("hello");
    if (as.length === 1 && as[0] === "hello") strOk++;
}

let negErr = "";
try {
    makeArr(-1);
} catch (e) {
    negErr = e.name;
}

let fracErr = "";
try {
    makeArr(1.5);
} catch (e) {
    fracErr = e.name;
}

const sub = new SubArr(3, "s");
const over = testOverriddenArray(function FakeArr(x) {
    this.val = x;
}, 123);

JSON.stringify([
    String(zeroLen),
    String(sparseOk),
    String(strOk),
    negErr,
    fracErr,
    String(sub instanceof Array),
    String(sub instanceof SubArr),
    sub.length + ":" + sub.tag,
    String(over instanceof Array),
    String(over.val),
]);
"#;

    let expected = serde_json_str(&[
        "80",
        "80",
        "80",
        "RangeError",
        "RangeError",
        "true",
        "true",
        "3:s",
        "false",
        "123",
    ]);
    assert_same_across_modes(src, &expected);
}

#[test]
fn js_class_constructors_fast_and_edge_cases() {
    let src = r#"
class Base {
    baseField = 10;
    constructor(x) {
        this.x = x;
        this.nt = new.target.name;
    }
}

class Child extends Base {
    childField = 20;
    constructor(x, y) {
        super(x);
        this.y = y;
    }
}

class ReturnObj {
    constructor(v) {
        this.ignored = 1;
        return { custom: v };
    }
}

function makeMut(v) {
    return new MutCtor(v);
}

function MutCtor(v) {
    this.v = v;
}
MutCtor.prototype.kind = "v1";

let mutBefore = "";
let mutAfter = "";
let childSum = 0;
let retSum = 0;
for (let i = 0; i < 80; i++) {
    const c = new Child(i, i + 1);
    childSum += c.baseField + c.childField + c.x + c.y;
    const r = new ReturnObj(i);
    retSum += r.custom;
    const m = makeMut(i);
    if (i === 40) {
        mutBefore = m.kind;
        MutCtor.prototype = { kind: "v2" };
    }
    if (i === 79) {
        mutAfter = m.kind;
    }
}

const cLast = new Child(1, 2);
const rLast = new ReturnObj(7);

JSON.stringify([
    String(childSum),
    String(retSum),
    cLast.nt,
    String(rLast instanceof ReturnObj),
    String(rLast.ignored),
    mutBefore,
    mutAfter,
]);
"#;

    let expected = serde_json_str(&["8800", "3160", "Child", "false", "undefined", "v1", "v2"]);
    assert_same_across_modes(src, &expected);
}

#[test]
fn hot_construct_loop_avoids_jit_slow_construct() {
    let src = r#"
class Point {
    constructor(x, y) {
        this.x = x;
        this.y = y;
    }
}

function hot() {
    let acc = 0;
    for (let i = 0; i < 10; i++) {
        const m = new Map();
        m.set("k", i);
        const a = new Array(8);
        const p = new Point(i, i + 1);
        acc += m.get("k") + a.length + p.x + p.y;
    }
    return acc;
}
for (let w = 0; w < 60; w++) hot();
"#;

    let cfg = VmConfig {
        baseline_threshold: 10,
        hot_threshold: 40,
        sync_jit: true,
        ..VmConfig::default()
    };
    let mut realm = Realm::with_config(cfg).expect("realm init");
    realm.set_jit_stats_enabled(true);
    let _val = realm.eval(src).expect("warm eval");
    let before = realm.stats().jit_slow_construct;
    let _val2 = realm
        .eval("for (let r = 0; r < 40; r++) hot();")
        .expect("steady eval");
    let delta = realm.stats().jit_slow_construct - before;
    assert!(
        delta < 50,
        "expected near-zero steady-state jit_slow_construct (400*3=1200 news), got {delta}"
    );
}
