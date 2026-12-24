//! Integration tests for Plan 12 Item B (unsigned 32-bit values).

#![allow(clippy::panic, clippy::unwrap_used)]
use ecmar::{EcmaResult, Realm, VmConfig};

fn run_console(source: &str, config: VmConfig, jit_enabled: bool) -> EcmaResult<String> {
    let mut realm = Realm::with_config(config)?;
    if !jit_enabled {
        realm.set_jit_enabled(false);
    }
    realm.eval(source)?;
    let lines: Vec<&str> = realm
        .console_output()
        .iter()
        .map(|entry| entry.message.as_str())
        .collect();
    Ok(lines.join("\n"))
}

fn modes() -> [(&'static str, VmConfig, bool); 4] {
    [
        (
            "nojit",
            VmConfig {
                hot_threshold: u32::MAX,
                baseline_threshold: u32::MAX,
                jit_loop_free_threshold: u32::MAX,
                max_jit_code_bytes: 0,
                ..VmConfig::default()
            },
            false,
        ),
        ("default_jit", VmConfig::default(), true),
        (
            "sync",
            VmConfig {
                hot_threshold: 20,
                sync_jit: true,
                ..VmConfig::default()
            },
            true,
        ),
        (
            "nobase_sync",
            VmConfig {
                hot_threshold: 20,
                baseline_threshold: u32::MAX,
                sync_jit: true,
                ..VmConfig::default()
            },
            true,
        ),
    ]
}

fn assert_all_modes(source: &str, expected: &str) {
    for (name, config, jit_enabled) in modes() {
        let got = run_console(source, config, jit_enabled)
            .unwrap_or_else(|err| panic!("mode {name} failed: {err:?}"));
        assert_eq!(got, expected, "mode {name} mismatch");
    }
}

#[test]
fn u32_neg_zero_and_special_doubles() {
    let src = r#"
function to_i32(x) { return x | 0; }
function to_u32(x) { return x >>> 0; }
for (var i = 0; i < 60; i++) {
    to_i32(1.5);
    to_u32(1.5);
}
console.log(Object.is((-0) >>> 0, 0));
console.log(Object.is(to_u32(-0), 0));
console.log(Object.is(to_i32(-0), 0));
var cases = [NaN, Infinity, -Infinity, -0, 0, -1, 4294967296, 9007199254740992, 1e20, -1e20, 4294967297.9, -1.9];
for (var k = 0; k < cases.length; k++) {
    console.log(to_i32(cases[k]) + ',' + to_u32(cases[k]));
}
"#;
    let expected = "\
true
true
true
0,0
0,0
0,0
0,0
0,0
-1,4294967295
0,0
0,0
1661992960,1661992960
-1661992960,2632974336
1,1
-1,4294967295";
    assert_all_modes(src, expected);
}

#[test]
fn u32_comparisons_division_and_mul_overflow() {
    let src = r#"
function cmp_all(n) {
    var lt = 0, le = 0, gt = 0, ge = 0, eq = 0, ne = 0;
    var a = 0x7fffffff >>> 0;
    var b = 0x80000000 >>> 0;
    var c = 0xffffffff >>> 0;
    var neg = -1;
    for (var i = 0; i < n; i++) {
        if (a < b) lt++;
        if (b <= c) le++;
        if (b > neg) gt++;
        if (c >= b) ge++;
        if (c === 4294967295) eq++;
        if (c !== -1) ne++;
    }
    return [lt, le, gt, ge, eq, ne].join(',');
}
function div_u32(n) {
    var x = 0xffffffff >>> 0;
    var s = 0;
    for (var i = 0; i < n; i++) {
        s = x / 2;
    }
    return s;
}
function mul_ovf(n) {
    var a = 0xffffffff >>> 0;
    var b = 0xffffffff >>> 0;
    var r = 0;
    for (var i = 0; i < n; i++) {
        r = (a * b) >>> 0;
    }
    return r;
}
function mul_small(n) {
    var a = 0x10000000 >>> 0;
    var r = 0;
    for (var i = 0; i < n; i++) {
        r = (a * 3) >>> 0;
    }
    return r;
}
console.log(cmp_all(100));
console.log(div_u32(100));
console.log(mul_ovf(100));
console.log(mul_small(100));
console.log(((0xffffffff * 0xffffffff) >>> 0));
"#;
    let expected = "\
100,100,100,100,100,100
2147483647.5
0
805306368
0";
    assert_all_modes(src, expected);
}

#[test]
fn u32_as_index() {
    let src = r#"
function test_idx(n) {
    var obj = {};
    var k = 0x80000000 >>> 0;
    var arr = [1, 2, 3];
    var ta = new Uint32Array(4);
    for (var i = 0; i < n; i++) {
        obj[k] = i;
    }
    return obj['2147483648'] + ',' + arr[k] + ',' + ta[k] + ',' + (arr[k] === undefined);
}
console.log(test_idx(100));
"#;
    assert_all_modes(src, "99,undefined,undefined,true");
}

#[test]
fn u32_typed_array_roundtrip_and_hot_loop() {
    let src = r#"
var A = new Uint32Array(64);
var vals = [0, 0x7fffffff, 0x80000000, 0xffffffff, -1, 0x100000001];
for (var i = 0; i < vals.length; i++) {
    A[i] = vals[i];
}
console.log(A[0] + ',' + A[1] + ',' + A[2] + ',' + A[3] + ',' + A[4] + ',' + A[5]);
var B = new Uint32Array(64);
function hot(n) {
    for (var i = 0; i < n; i++) {
        B[i & 63] = (B[(i + 1) & 63] + i) >>> 0;
    }
}
hot(20000);
console.log(Array.from(B.slice(0, 8)).join(',') + '|' + B[63]);
"#;
    let expected = "\
0,2147483647,2147483648,4294967295,4294967295,1
3174438,3174755,3175072,3175389,3175707,3176025,3176343,3176661|3174121";
    assert_all_modes(src, expected);
}

#[test]
fn u32_repro_loops_match_node() {
    let src = r#"
function l1(n){var x=5;for(var i=0;i<n;i++)x=((x>>7|x<<25)^i)|0;return x;}
function l2(n){var x=5;for(var i=0;i<n;i++)x=(x+0x1e3779b9)|0;return x;}
function l3(n){var x=5;for(var i=0;i<n;i++)x=(x+0x9e3779b9)>>>0;return x;}
function l4(n){var x=5;for(var i=0;i<n;i++)x=(x^0x9e3779b9)>>>0;return x;}
function l5(n){var x=5;for(var i=0;i<n;i++)x=((x>>>3)+(x>>>5)+i)|0;return x;}
function l6(n){var x=.5;for(var i=0;i<n;i++)x=x+1.5;return x;}
function rot(n){var x=5;for(var i=0;i<n;i++)x=((x>>>7|x<<25)^i)>>>0;return x;}
function uadd(n){var x=5;for(var i=0;i<n;i++)x=(x+0x9e3779b9)>>>0;return x;}
console.log(l1(20000));
console.log(l2(20000));
console.log(l3(20000));
console.log(l4(20000));
console.log(l5(20000));
console.log(l6(20000));
console.log(rot(20000));
console.log(uadd(20000));
"#;
    let expected = "\
-20099
-1375365851
2919601445
5
23701
30000.5
829148817
2919601445";
    assert_all_modes(src, expected);
}
