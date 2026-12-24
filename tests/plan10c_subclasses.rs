//! Integration tests for Plan 10c Item 1 (custom-prototype guards on native fast paths).

use ecmar::{EcmaError, EcmaResult, Realm, VmConfig};

fn run_with_config(source: &str, config: VmConfig) -> EcmaResult<String> {
    let mut realm = Realm::with_config(config)?;
    let value = realm.eval(source)?;
    Ok(realm.format_value(value))
}

fn modes() -> [(&'static str, VmConfig); 5] {
    [
        (
            "hot_50",
            VmConfig {
                hot_threshold: 50,
                ..VmConfig::default()
            },
        ),
        (
            "hot_50_sync",
            VmConfig {
                hot_threshold: 50,
                sync_jit: true,
                ..VmConfig::default()
            },
        ),
        (
            "nojit",
            VmConfig {
                hot_threshold: u32::MAX,
                baseline_threshold: u32::MAX,
                jit_loop_free_threshold: u32::MAX,
                max_jit_code_bytes: 0,
                ..VmConfig::default()
            },
        ),
        (
            "nobase_sync_hot_50",
            VmConfig {
                hot_threshold: 50,
                sync_jit: true,
                baseline_threshold: u32::MAX,
                ..VmConfig::default()
            },
        ),
        (
            "hot_4096",
            VmConfig {
                hot_threshold: 4096,
                ..VmConfig::default()
            },
        ),
    ]
}

fn assert_all_modes(script: &str, expected: &str) -> EcmaResult<()> {
    for (mode, config) in modes() {
        let got = run_with_config(script, config)?;
        if got != expected {
            return Err(EcmaError::TypeError(format!(
                "mode {mode}: expected {expected:?}, got {got:?}"
            )));
        }
    }
    Ok(())
}

#[test]
fn sub_destr() -> EcmaResult<()> {
    let script = r#"
class A extends Array { *[Symbol.iterator]() { yield 1; yield 2; } }
var s = 0;
for (var i = 0; i < 60000; i++) {
  var a = i % 3 ? [5, 6] : A.of(9, 9);
  var [p, q] = a;
  s += p * q;
}
s;
"#;
    assert_all_modes(script, "1240000")
}

#[test]
fn sub_forof() -> EcmaResult<()> {
    let script = r#"
class A extends Array { *[Symbol.iterator]() { yield 1; yield 2; } }
var s = 0;
for (var i = 0; i < 60000; i++) {
  var a = i % 3 ? [5, 6] : A.of(9, 9);
  for (var x of a) s += x;
}
s;
"#;
    assert_all_modes(script, "500000")
}

#[test]
fn sub_fn_destr() -> EcmaResult<()> {
    let script = r#"
class A extends Array { *[Symbol.iterator]() { yield 1; yield 2; } }
function f(a) { var [p, q] = a; return p * q; }
var s = 0, b = A.of(9, 9);
for (var i = 0; i < 60000; i++) s += f([5, 6]);
for (i = 0; i < 10; i++) s += f(b);
s;
"#;
    assert_all_modes(script, "1800020")
}

#[test]
fn sub_ret() -> EcmaResult<()> {
    let script = r#"
function f(a) { for (var x of a) return x; }
class A extends Array { *[Symbol.iterator]() { yield 1000; } }
var s = 0, b = A.of(9);
for (var i = 0; i < 40000; i++) s += f([5]);
for (i = 0; i < 10; i++) s += f(b);
s;
"#;
    assert_all_modes(script, "210000")
}

#[test]
fn sub_map() -> EcmaResult<()> {
    let script = r#"
function f(m) { var s = 0; for (var [k, v] of m) s += v; return s; }
class M extends Map { *[Symbol.iterator]() { yield [1, 1000]; } }
var s = 0, b = new M([[1, 1]]), o = new Map([[1, 2]]);
for (var i = 0; i < 40000; i++) s += f(o);
for (i = 0; i < 10; i++) s += f(b);
s;
"#;
    assert_all_modes(script, "90000")
}

#[test]
fn sub_set() -> EcmaResult<()> {
    let script = r#"
function f(m) { var s = 0; for (var v of m) s += v; return s; }
class M extends Set { *[Symbol.iterator]() { yield 1000; } }
var s = 0, b = new M([1]), o = new Set([2]);
for (var i = 0; i < 40000; i++) s += f(o);
for (i = 0; i < 10; i++) s += f(b);
s;
"#;
    assert_all_modes(script, "90000")
}

#[test]
fn sub_setown() -> EcmaResult<()> {
    let script = r#"
function f(m) { var [k] = m; return k; }
var s = 0, b = new Set([1]), o = new Set([2]);
Object.defineProperty(b, Symbol.iterator, { value: function* () { yield 1000; } });
for (var i = 0; i < 40000; i++) s += f(o);
for (i = 0; i < 10; i++) s += f(b);
s;
"#;
    assert_all_modes(script, "90000")
}

#[test]
fn sub_setproto() -> EcmaResult<()> {
    let script = r#"
class A extends Array { *[Symbol.iterator]() { yield 1; yield 2; } }
var s = 0, o = [1, 2];
Object.setPrototypeOf(o, { __proto__: Array.prototype, [Symbol.iterator]: function* () { yield 50; } });
function f(a) { var s = 0; for (var x of a) s += x; return s; }
for (var i = 0; i < 60000; i++) s += f([5, 6]);
for (i = 0; i < 10; i++) s += f(o);
s;
"#;
    assert_all_modes(script, "660500")
}

#[test]
fn sub_fn_spread() -> EcmaResult<()> {
    let script = r#"
class A extends Array { *[Symbol.iterator]() { yield 1; yield 2; } }
function f(a) { return [...a].length + Math.max(...a); }
var s = 0, b = A.of(9, 9, 9);
for (var i = 0; i < 60000; i++) s += f([5, 6]);
for (i = 0; i < 10; i++) s += f(b);
s;
"#;
    assert_all_modes(script, "480040")
}

#[test]
fn sub_fn_forof() -> EcmaResult<()> {
    let script = r#"
class A extends Array { *[Symbol.iterator]() { yield 1; yield 2; } }
function f(a) { var s = 0; for (var x of a) s += x; return s; }
var s = 0, b = A.of(9, 9);
for (var i = 0; i < 60000; i++) s += f([5, 6]);
for (i = 0; i < 10; i++) s += f(b);
s;
"#;
    assert_all_modes(script, "660030")
}

#[test]
fn sub_hole() -> EcmaResult<()> {
    let script = r#"
class A extends Array { get [1]() { return 7; } }
function f(a) { var [x, y, z] = a; return z === undefined ? 0 : z; }
Array.prototype[2] = 5;
var s = 0;
for (var i = 0; i < 40000; i++) s += f([1, 2]);
delete Array.prototype[2];
for (i = 0; i < 10; i++) s += f([1, 2]);
var h = [1, , 3];
Array.prototype[1] = 8;
for (i = 0; i < 40000; i++) { var [p, q] = h; s += q; }
s;
"#;
    assert_all_modes(script, "320000")
}

#[test]
fn sub_next() -> EcmaResult<()> {
    let script = r#"
var it = Object.getPrototypeOf([][Symbol.iterator]()), n = it.next;
function f(a) { var [x, y] = a; return x + y; }
var s = 0;
for (var i = 0; i < 40000; i++) s += f([1, 2]);
var c = 0;
it.next = function () { c++; return n.call(this); };
for (i = 0; i < 10; i++) s += f([1, 2]);
it.next = n;
s + " " + c;
"#;
    assert_all_modes(script, "120030 20")
}

#[test]
fn set_proto_null_and_restore() -> EcmaResult<()> {
    let script = r#"
function f(a) { var s = 0; for (var x of a) s += x; return s; }
var a = [1, 2, 3];
var s = 0;
for (var i = 0; i < 2000; i++) s += f(a);
Object.setPrototypeOf(a, null);
var threw = false;
try {
  f(a);
} catch (e) {
  threw = e instanceof TypeError;
}
Object.setPrototypeOf(a, Array.prototype);
var restored = f(a);
threw + ":" + restored + ":" + s;
"#;
    assert_all_modes(script, "true:6:12000")
}

#[test]
fn apply_and_spread_with_array_subclass() -> EcmaResult<()> {
    let script = r#"
class A extends Array {
  get [0]() { return 42; }
  *[Symbol.iterator]() { yield 40; yield 4; }
}
function add(x, y) { return x + y; }
function runApply(arr) { return add.apply(null, arr); }
function runSpread(arr) { return add(...arr); }
var sub = A.of(1, 2);
delete sub[0];
var plain = [3, 4];
var s1 = 0, s2 = 0;
for (var i = 0; i < 2000; i++) {
  s1 += runApply(plain);
  s2 += runSpread(plain);
}
s1 + ":" + runApply(sub) + ":" + s2 + ":" + runSpread(sub);
"#;
    assert_all_modes(script, "14000:44:14000:44")
}

#[test]
fn plain_array_map_set_stay_fast_after_subclass_exists() -> EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        hot_threshold: 50,
        sync_jit: true,
        ..VmConfig::default()
    })?;
    let setup = r#"
class A extends Array { *[Symbol.iterator]() { yield 1; } }
class M extends Map { *[Symbol.iterator]() { yield [1, 1]; } }
class S extends Set { *[Symbol.iterator]() { yield 1; } }
var _subA = A.of(9);
var _subM = new M([[1, 2]]);
var _subS = new S([3]);
var plainArr = [1, 2, 3, 4];
var plainMap = new Map([[1, 10], [2, 20]]);
var plainSet = new Set([5, 6, 7]);
function sumArr(a) { var s = 0; for (var x of a) s += x; return s; }
function sumMap(m) { var s = 0; for (var [k, v] of m) s += v; return s; }
function sumSet(st) { var s = 0; for (var x of st) s += x; return s; }
for (var i = 0; i < 200; i++) {
  sumArr(plainArr);
  sumMap(plainMap);
  sumSet(plainSet);
}
"#;
    realm.eval(setup)?;
    let b0 = realm.stats().jit_slow_iter_step;
    let o1 = realm.eval("var t = 0; for (var i = 0; i < 10000; i++) t += sumArr(plainArr); t;")?;
    let b1 = realm.stats().jit_slow_iter_step;
    let o2 = realm.eval("var t = 0; for (var i = 0; i < 10000; i++) t += sumMap(plainMap); t;")?;
    let b2 = realm.stats().jit_slow_iter_step;
    let o3 = realm.eval("var t = 0; for (var i = 0; i < 10000; i++) t += sumSet(plainSet); t;")?;
    let b3 = realm.stats().jit_slow_iter_step;
    let s1 = realm.format_value(o1);
    let s2 = realm.format_value(o2);
    let s3 = realm.format_value(o3);
    if (s1.as_str(), s2.as_str(), s3.as_str()) != ("100000", "300000", "180000") {
        return Err(EcmaError::TypeError(format!(
            "unexpected sums: arr={s1} map={s2} set={s3}"
        )));
    }
    let (da, dm, ds) = (b1 - b0, b2 - b1, b3 - b2);
    if da > 100 || dm > 100 || ds > 100 {
        let st = realm.stats();
        return Err(EcmaError::TypeError(format!(
            "expected plain Array/Map/Set fast path after subclass exists, slow steps arr={da} map={dm} set={ds} stats={st:?}"
        )));
    }
    Ok(())
}
