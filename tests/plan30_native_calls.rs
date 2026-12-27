//! Plan 30 Part B tests: direct native builtin calls and compiled Tier-2
//! Array callback loops (`filter`/`map`/`forEach`/`reduce`/`some`/`find`).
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
        let got = eval_string(src, cfg, name);
        results.push((name, got));
    }
    for (name, got) in &results {
        assert_eq!(
            got, expected,
            "mode {name} mismatch:\n  got: {got}\n  exp: {expected}"
        );
    }
}

#[test]
fn array_callbacks_spec_edge_cases() {
    let src = r#"
function runBasic(arr) {
    const mapped = arr.map((x, i) => x * 2 + i);
    const filtered = arr.filter((x) => x % 2 === 0);
    let feSum = 0;
    arr.forEach((x, i) => { feSum += x + i; });
    const red1 = arr.reduce((a, b) => a + b);
    const red2 = arr.reduce((a, b, i) => a + b * i, 10);
    const someT = arr.some((x) => x === 4);
    const someF = arr.some((x) => x === 99);
    const found = arr.find((x) => x > 3);
    const notFound = arr.find((x) => x > 99);
    return [mapped.join(','), filtered.join(','), feSum, red1, red2, someT, someF, found, String(notFound)].join('|');
}

// Warm up to Tier-2.
let outBasic = '';
for (let i = 0; i < 80; i++) {
    outBasic = runBasic([1, 2, 3, 4, 5]);
}

// Mutations during iteration: push, pop, shrink, delete.
function runMutate() {
    const a1 = [1, 2, 3, 4];
    const seen1 = [];
    a1.forEach((x, i) => {
        seen1.push(x);
        if (i === 0) a1.push(99);
    });

    const a2 = [1, 2, 3, 4];
    const f2 = a2.filter((x, i) => {
        if (i === 1) a2.length = 2;
        return true;
    });

    const a3 = [1, 2, 3, 4];
    const m3 = a3.map((x, i) => {
        if (i === 0) delete a3[2];
        return x * 10;
    });

    const a4 = [1, 2, 3, 4];
    const s4 = [];
    a4.forEach((x, i) => {
        s4.push(x);
        if (i === 0) a4.pop();
    });

    return [seen1.join(','), f2.join(','), (2 in m3), m3.length, m3.join(','), s4.join(',')].join('|');
}
let outMut = '';
for (let i = 0; i < 80; i++) outMut = runMutate();

// Sparse holes and find visiting undefined for holes.
function runSparse() {
    const sp = [1, , 3, , 5];
    const m = sp.map((x) => x + 1);
    const f = sp.filter(() => true);
    const seenFind = [];
    const fd = sp.find((x, i) => {
        seenFind.push(i + ':' + String(x));
        return x === undefined;
    });
    const r = [, 2, 3].reduce((a, b) => a + b);
    return [m.length, (1 in m), m.join(','), f.join(','), seenFind.join(','), String(fd), r].join('|');
}
let outSparse = '';
for (let i = 0; i < 80; i++) outSparse = runSparse();

// Inherited Array.prototype[1].
function runProto() {
    Array.prototype[1] = 42;
    try {
        const a = [10, , 30];
        return a.map((x) => x + 1).join(',') + '|' + a.filter((x) => x > 20).join(',') + '|' + a.reduce((p, c) => p + c, 0);
    } finally {
        delete Array.prototype[1];
    }
}
let outProto = '';
for (let i = 0; i < 80; i++) outProto = runProto();

// Subclass with Symbol.species.
class SubArr extends Array {
    static get [Symbol.species]() { return Array; }
}
class SubArrSelf extends Array {}
function runSpecies() {
    const s1 = new SubArr(1, 2, 3);
    const m1 = s1.map((x) => x * 2);
    const s2 = new SubArrSelf(1, 2, 3);
    const f2 = s2.filter((x) => x >= 2);
    return [m1 instanceof SubArr, m1 instanceof Array, m1.join(','), f2 instanceof SubArrSelf, f2.join(',')].join('|');
}
let outSpecies = '';
for (let i = 0; i < 80; i++) outSpecies = runSpecies();

// Exception mid-iteration.
function runThrow() {
    const log = [];
    try {
        [1, 2, 3, 4].forEach((x) => {
            log.push(x);
            if (x === 2) throw new Error('boom');
        });
    } catch (e) {
        return log.join(',') + ':' + e.message;
    }
    return 'no-throw';
}
let outThrow = '';
for (let i = 0; i < 80; i++) outThrow = runThrow();

// Empty reduce throws TypeError.
function runEmptyReduce() {
    try {
        [].reduce((a, b) => a + b);
        return 'no-throw';
    } catch (e) {
        return e.name;
    }
}
let outEmptyReduce = '';
for (let i = 0; i < 80; i++) outEmptyReduce = runEmptyReduce();

// Mutated Array.prototype.filter & Array.prototype.push.
const origFilter = Array.prototype.filter;
const origPush = Array.prototype.push;
let outMutProto = '';
try {
    function callFilter(a) { return a.filter((x) => x > 1); }
    for (let i = 0; i < 60; i++) callFilter([1, 2, 3]);
    Array.prototype.filter = function() { return [99]; };
    const r1 = callFilter([1, 2, 3]).join(',');
    Array.prototype.filter = origFilter;
    Array.prototype.push = function() { return 777; };
    const r2 = callFilter([1, 2, 3]).join(',');
    outMutProto = r1 + '|' + r2;
} finally {
    Array.prototype.filter = origFilter;
    Array.prototype.push = origPush;
}

JSON.stringify([outBasic, outMut, outSparse, outProto, outSpecies, outThrow, outEmptyReduce, outMutProto]);
"#;

    let expected = serde_json_str(&[
        "2,5,8,11,14|2,4|25|15|50|true|false|4|undefined",
        "1,2,3,4|1,2|false|4|10,20,,40|1,2,3",
        "5|false|2,,4,,6|1,3,5|0:1,1:undefined|undefined|5",
        "11,43,31|42,30|82",
        "false|true|2,4,6|true|2,3",
        "1,2:boom",
        "TypeError",
        "99|2,3",
    ]);
    assert_same_across_modes(src, &expected);
}

#[test]
fn map_and_direct_builtins_spec_edge_cases() {
    let src = r#"
function runMap(m) {
    m.set(NaN, 'nan');
    m.set(-0, 'zero');
    m.set('a', 1);
    return [m.get(NaN), m.get(0), m.get(-0), m.get('a'), String(m.get('missing'))].join(',');
}
let outMap = '';
for (let i = 0; i < 80; i++) outMap = runMap(new Map());

// Non-Map receiver throws TypeError.
function runMapErr(x) {
    try {
        Map.prototype.get.call(x, 'a');
        return 'no-throw';
    } catch (e) {
        return e.name;
    }
}
let outMapErr = '';
for (let i = 0; i < 80; i++) outMapErr = runMapErr({});

// Overridden Map.prototype.get / set.
const origGet = Map.prototype.get;
const origSet = Map.prototype.set;
let outMapOverride = '';
try {
    function getIt(m, k) { return m.get(k); }
    const mm = new Map([['k', 'v']]);
    for (let i = 0; i < 60; i++) getIt(mm, 'k');
    Map.prototype.get = function() { return 'over'; };
    outMapOverride = String(getIt(mm, 'k'));
} finally {
    Map.prototype.get = origGet;
    Map.prototype.set = origSet;
}

// Array.join / slice, String.indexOf / slice(1) / split, parseInt, hasOwnProperty.
function runMisc(arr, s, obj) {
    const j0 = arr.join();
    const j1 = arr.join('-');
    const sl0 = arr.slice().join(',');
    const sl1 = arr.slice(1).join(',');
    const sl2 = arr.slice(1, 3).join(',');
    const io = s.indexOf('bc');
    const ss1 = s.slice(2);
    const sp = s.split(',').join(';');
    const pi1 = parseInt('42');
    const pi2 = parseInt('ff', 16);
    const ho1 = obj.hasOwnProperty('x');
    const ho2 = obj.hasOwnProperty('toString');
    return [j0, j1, sl0, sl1, sl2, io, ss1, sp, pi1, pi2, ho1, ho2].join('|');
}
let outMisc = '';
for (let i = 0; i < 80; i++) outMisc = runMisc([10, 20, 30, 40], 'ab,cd,bc', { x: 1 });

// Array.isArray including Proxy to Array and revoked Proxy.
function runIsArray(v) {
    try {
        return String(Array.isArray(v));
    } catch (e) {
        return e.name;
    }
}
const px = new Proxy([], {});
const rev = Proxy.revocable([], {});
rev.revoke();
let outIsArr = '';
for (let i = 0; i < 80; i++) {
    outIsArr = [runIsArray([]), runIsArray({}), runIsArray('a'), runIsArray(px), runIsArray(rev.proxy)].join(',');
}

// String(x) including toString / Symbol.toPrimitive and overridden globalThis.String.
const oToStr = { toString() { return 'ts'; } };
const oPrim = { [Symbol.toPrimitive]() { return 'sp'; } };
function runStr(v) { return String(v); }
let outStr = '';
for (let i = 0; i < 80; i++) {
    outStr = [runStr('hi'), runStr(123), runStr(true), runStr(null), runStr(undefined), runStr(oToStr), runStr(oPrim)].join(',');
}
const origString = globalThis.String;
let outStrOverride = '';
try {
    globalThis.String = function() { return 'CUSTOM'; };
    outStrOverride = runStr(42);
} finally {
    globalThis.String = origString;
}

JSON.stringify([outMap, outMapErr, outMapOverride, outMisc, outIsArr, outStr, outStrOverride]);
"#;

    let expected = serde_json_str(&[
        "nan,zero,zero,1,undefined",
        "TypeError",
        "over",
        "10,20,30,40|10-20-30-40|10,20,30,40|20,30,40|20,30|6|,cd,bc|ab;cd;bc|42|255|true|false",
        "true,false,false,true,TypeError",
        "hi,123,true,null,undefined,ts,sp",
        "CUSTOM",
    ]);
    assert_same_across_modes(src, &expected);
}

#[test]
fn hot_native_calls_avoid_jit_exit_call_native() {
    let src = r#"
function hot() {
    const m = new Map();
    const arr = [1, 2, 3, 4, 5];
    const obj = { a: 1 };
    let acc = 0;
    for (let i = 0; i < 10; i++) {
        m.set(i & 7, i);
        acc += m.get(i & 7);
        acc += 'hello,world'.indexOf('world');
        acc += 'hello,world'.slice(6).length;
        acc += 'a,b,c'.split(',').length;
        acc += parseInt('12', 10);
        acc += arr.slice(1, 4).length;
        acc += arr.join('-').length;
        if (Array.isArray(arr)) acc += 1;
        if (obj.hasOwnProperty('a')) acc += 1;
        acc += String(i).length;
        acc += arr.reduce((a, b) => a + b, 0);
        acc += arr.filter((x) => x > 2).length;
        acc += arr.map((x) => x + 1).length;
        if (arr.some((x) => x === 3)) acc += 1;
        acc += arr.find((x) => x === 4);
        arr.forEach((x) => { acc += x; });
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
    let before = realm.stats().jit_exit_call_native;
    let _val2 = realm
        .eval("for (let r = 0; r < 40; r++) hot();")
        .expect("steady eval");
    let delta = realm.stats().jit_exit_call_native - before;
    assert!(
        delta < 50,
        "expected near-zero steady-state jit_exit_call_native (400*17=6800 calls), got {delta}"
    );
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
