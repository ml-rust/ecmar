//! Adversarial cache-invalidation tests for dynamic string-key `GetIndex`
//! and `(Int, String)` fast-path + operand-pair telemetry in `jit_add_slow`.
#![cfg(feature = "jit")]
#![allow(clippy::expect_used, clippy::panic)]

use ecmar::{JsValue, Realm, VmConfig};

fn run_modes(src: &str) -> Vec<String> {
    let configs = [
        (
            "interp",
            VmConfig {
                baseline_threshold: 0,
                hot_threshold: u32::MAX,
                jit_loop_free_threshold: u32::MAX,
                ..VmConfig::default()
            },
        ),
        (
            "baseline",
            VmConfig {
                baseline_threshold: 5,
                hot_threshold: u32::MAX,
                jit_loop_free_threshold: u32::MAX,
                ..VmConfig::default()
            },
        ),
        (
            "jit_sync_hot",
            VmConfig {
                baseline_threshold: 5,
                hot_threshold: 20,
                sync_jit: true,
                ..VmConfig::default()
            },
        ),
        (
            "jit_sync_tight",
            VmConfig {
                baseline_threshold: 2,
                hot_threshold: 8,
                sync_jit: true,
                ..VmConfig::default()
            },
        ),
    ];
    let mut results = Vec::with_capacity(configs.len());
    for (name, cfg) in configs {
        let mut realm = Realm::with_config(cfg).expect("realm init");
        let val = realm
            .eval(src)
            .unwrap_or_else(|e| panic!("{name} failed: {e:?}"));
        results.push(realm.format_value(val));
    }
    results
}

fn assert_all_modes_equal(src: &str, expected: &str) {
    let results = run_modes(src);
    for (idx, got) in results.iter().enumerate() {
        assert_eq!(
            got, expected,
            "mode #{idx} diverged: got {got:?}, expected {expected:?}"
        );
    }
}

#[test]
fn dynamic_get_index_object_keys_and_for_in_cache_attacks() {
    let src = r#"
function readKey(obj, key) {
    return obj[key];
}

function readAllForIn(obj) {
    let out = [];
    for (let k in obj) {
        out.push(k + ":" + readKey(obj, k));
    }
    return out.join(",");
}

function readAllKeys(obj) {
    let ks = Object.keys(obj);
    let out = [];
    for (let i = 0; i < ks.length; i++) {
        out.push(ks[i] + "=" + readKey(obj, ks[i]));
    }
    return out.join(",");
}

let log = [];

// Warm up with Object.keys and for..in strings (atom-stamped).
let a = { x: 1, y: 2, z: 3 };
for (let i = 0; i < 60; i++) {
    readKey(a, "x");
    readKey(a, "y");
    readKey(a, "missing");
}
log.push(readAllKeys(a));
log.push(readAllForIn(a));

// 1. Add own property on a previously absent key.
let absentObj = { x: 10 };
let absentKey = "late" + "Prop";
for (let i = 0; i < 40; i++) {
    readKey(absentObj, absentKey);
}
log.push(String(readKey(absentObj, absentKey)));
absentObj[absentKey] = 42;
log.push(String(readKey(absentObj, absentKey)));

// 2. Add property on prototype for a previously absent key.
let base = {};
let child = Object.create(base);
child.x = 7;
let protoKey = "onProto";
for (let i = 0; i < 40; i++) {
    readKey(child, protoKey);
}
log.push(String(readKey(child, protoKey)));
base[protoKey] = 99;
log.push(String(readKey(child, protoKey)));

// Also test Object.prototype mutation on a plain object.
let plain = { x: 1 };
let opKey = "objProtoAdded";
for (let i = 0; i < 40; i++) {
    readKey(plain, opKey);
}
log.push(String(readKey(plain, opKey)));
Object.prototype[opKey] = 123;
log.push(String(readKey(plain, opKey)));
delete Object.prototype[opKey];
log.push(String(readKey(plain, opKey)));

// 3. Delete an own property (shape/dict transition).
let delObj = { a: 11, b: 22, c: 33 };
for (let i = 0; i < 40; i++) {
    readKey(delObj, "b");
}
log.push(String(readKey(delObj, "b")));
delete delObj.b;
log.push(String(readKey(delObj, "b")));

// 4. Redefine an own data property as a getter via Object.defineProperty.
let accObj = { p: 5, scale: 3 };
for (let i = 0; i < 40; i++) {
    readKey(accObj, "p");
}
log.push(String(readKey(accObj, "p")));
Object.defineProperty(accObj, "p", {
    get() { return this.scale * 10; },
    configurable: true,
});
log.push(String(readKey(accObj, "p")));

// 5. Change prototype via Object.setPrototypeOf.
let p1 = { inherited: "first" };
let p2 = { inherited: "second" };
let morph = Object.create(p1);
for (let i = 0; i < 40; i++) {
    readKey(morph, "inherited");
}
log.push(String(readKey(morph, "inherited")));
Object.setPrototypeOf(morph, p2);
log.push(String(readKey(morph, "inherited")));

// 6. Pass a Proxy and a dictionary-mode object to the same hot reader.
let proxy = new Proxy({ target: 1 }, {
    get(t, prop) {
        if (prop === "x") return 777;
        return t[prop];
    },
});
let dict = { k0: 0, k1: 1, k2: 2, x: 888 };
delete dict.k1;
for (let i = 0; i < 30; i++) {
    readKey(a, "x");
}
log.push(String(readKey(proxy, "x")));
log.push(String(readKey(dict, "x")));
log.push(String(readKey(a, "x")));

log.join("|");
"#;

    let expected = [
        "x=1,y=2,z=3",
        "x:1,y:2,z:3",
        "undefined",
        "42",
        "undefined",
        "99",
        "undefined",
        "123",
        "undefined",
        "22",
        "undefined",
        "5",
        "30",
        "first",
        "second",
        "777",
        "888",
        "1",
    ]
    .join("|");

    assert_all_modes_equal(src, &expected);
}

#[test]
fn add_slow_int_string_fast_path_and_stats() {
    let src = r#"
function mix(n, s) {
    return n + s;
}
function mixRev(s, n) {
    return s + n;
}
let out = "";
for (let i = 0; i < 50; i++) {
    out = mix(i, "x") + "|" + mixRev("y", -i);
}
out;
"#;
    assert_all_modes_equal(src, "49x|y-49");

    let cfg = VmConfig {
        baseline_threshold: 5,
        hot_threshold: 15,
        sync_jit: true,
        ..VmConfig::default()
    };
    let mut realm = Realm::with_config(cfg).expect("realm init");
    realm.set_jit_stats_enabled(true);
    let val: JsValue = realm.eval(src).expect("eval");
    assert_eq!(realm.format_value(val), "49x|y-49");
    let snap = realm
        .jit_detail_stats_snapshot()
        .expect("detail stats enabled");
    let summary = snap.format_summary();
    assert!(
        snap.jit_add_slow_pairs.contains_key(&("i32", "str"))
            || summary.contains("jit_add_slow_pair"),
        "expected (i32, str) pair in jit_add_slow_pairs, got: {:?}",
        snap.jit_add_slow_pairs
    );
}
