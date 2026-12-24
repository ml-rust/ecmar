//! Integration tests for Plan 11 Item A (prototype validity across hot paths).

use ecmar::{EcmaError, EcmaResult, Realm, VmConfig};

const CORRECT_JS: &str = include_str!("../.agents/prep/11-repro/correct.js");

const CORRECT_JS_EXPECTED: &str = "\
base:111,false,2
top method:112,false,2
shadow in middle:113,false,2
unshadow:112,false,2
getter:122,false,2
Object.prototype:129,true,2
delete:122,false,2
setter on chain:122,false,1
setter gone:122,false,2
chain change:34,false,2
chain back:122,false,2
own proto:45,false,2,122
own proto back:122,false,2
proxy proto:1122,false,2
dictionary proto:122,false,2
dictionary change:126,false,2
frozen:126,false,2
own prop:128,false,2
own prop gone:126,false,2
0,2,false,true
0,-1,-2,-3,-4,-5,-6,-7,-8,-9,-10,-11,-12,-13,-14,-15,-16,-17,-18,-19,-20,-21,-22,-23,-24,-25,-26,-27,-28,-29,-30,-31,-32,-33,-34,-35,-36,-37,-38,-39";

fn run_value(source: &str, config: VmConfig, jit_enabled: bool) -> EcmaResult<String> {
    let mut realm = Realm::with_config(config)?;
    if !jit_enabled {
        realm.set_jit_enabled(false);
    }
    let value = realm.eval(source)?;
    Ok(realm.format_value(value))
}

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
            "hot_50",
            VmConfig {
                hot_threshold: 50,
                sync_jit: false,
                ..VmConfig::default()
            },
            true,
        ),
        (
            "hot_50_sync",
            VmConfig {
                hot_threshold: 50,
                sync_jit: true,
                ..VmConfig::default()
            },
            true,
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
            false,
        ),
        (
            "nobase_sync_hot_50",
            VmConfig {
                hot_threshold: 50,
                sync_jit: true,
                baseline_threshold: u32::MAX,
                ..VmConfig::default()
            },
            true,
        ),
    ]
}

fn assert_all_modes(script: &str, expected: &str) -> EcmaResult<()> {
    for (mode, config, jit_enabled) in modes() {
        let got = run_value(script, config, jit_enabled)?;
        if got != expected {
            return Err(EcmaError::TypeError(format!(
                "mode {mode}: expected {expected:?}, got {got:?}"
            )));
        }
    }
    Ok(())
}

#[test]
fn correct_js_repro() -> EcmaResult<()> {
    for (mode, config, jit_enabled) in modes() {
        let got = run_console(CORRECT_JS, config, jit_enabled)?;
        if got != CORRECT_JS_EXPECTED {
            return Err(EcmaError::TypeError(format!(
                "mode {mode}: expected:\n{CORRECT_JS_EXPECTED}\ngot:\n{got}"
            )));
        }
    }
    Ok(())
}

#[test]
fn proto_prop_add_remove_redefine_attrs() -> EcmaResult<()> {
    let script = r#"
var X = { a: 1 };
var o = Object.create(X);
function read(obj) { return obj.a; }
var out = [];
function pump() { var v; for (var i = 0; i < 600; i++) v = read(o); return v; }
out.push(pump());
X.b = 10;
function readB(obj) { return obj.b === undefined ? -1 : obj.b; }
var out2 = [];
function pumpB() { var v; for (var i = 0; i < 600; i++) v = readB(o); return v; }
out2.push(pumpB());
delete X.b;
out2.push(pumpB());
Object.defineProperty(X, "a", { get() { return 2; }, configurable: true });
out.push(pump());
Object.defineProperty(X, "a", { value: 3, writable: true, enumerable: true, configurable: true });
out.push(pump());
Object.defineProperty(X, "a", { value: 4, writable: false, enumerable: false, configurable: true });
out.push(pump());
out.join(",") + "|" + out2.join(",") + "|" + Object.keys(X).length;
"#;
    assert_all_modes(script, "1,2,3,4|10,-1|0")
}

#[test]
fn proto_data_slot_write_and_inlined_method() -> EcmaResult<()> {
    let script = r#"
var X = { v: 1, m() { return 10; } };
var o = Object.create(X);
function f(obj) { return obj.v + obj.m(); }
function pump() { var s = 0; for (var i = 0; i < 600; i++) s = f(o); return s; }
var r = [];
r.push(pump());
X.v = 5;
r.push(pump());
X.m = function() { return 20; };
r.push(pump());
X.v = 7;
X.m = function() { return 30; };
r.push(pump());
r.join(",");
"#;
    assert_all_modes(script, "11,15,25,37")
}

#[test]
fn proto_of_proto_changes() -> EcmaResult<()> {
    let script = r#"
var A = { x: 1 };
var B = { x: 2 };
var X = Object.create(A);
var o = Object.create(X);
function f(obj) { return obj.x + (obj.y || 0); }
function pump() { var s = 0; for (var i = 0; i < 600; i++) s = f(o); return s; }
var r = [];
r.push(pump());
B.y = 10;
Object.setPrototypeOf(X, B);
r.push(pump());
Object.setPrototypeOf(X, A);
r.push(pump());
r.join(",");
"#;
    assert_all_modes(script, "1,12,1")
}

#[test]
fn non_proto_set_prototype_of() -> EcmaResult<()> {
    let script = r#"
var P = { k: 5 };
var Q = { k: 99 };
var o = Object.create(P);
var p = Object.create(P);
function f(obj) { return obj.k; }
function pump(obj) { var s = 0; for (var i = 0; i < 600; i++) s = f(obj); return s; }
var r = [];
r.push(pump(o), pump(p));
var unrelated = { a: 1 };
Object.setPrototypeOf(unrelated, { a: 2 });
r.push(pump(o), pump(p));
Object.setPrototypeOf(o, Q);
r.push(pump(o), pump(p));
Object.setPrototypeOf(o, P);
r.push(pump(o), pump(p));
r.join(",");
"#;
    assert_all_modes(script, "5,5,5,5,99,5,5,5")
}

#[test]
fn object_becomes_prototype_first_time() -> EcmaResult<()> {
    let script = r#"
var p = { v: 11 };
var s = 0;
for (var i = 0; i < 600; i++) s = p.v;
var r = [s];
var c = Object.create(p);
function f(obj) { return obj.v; }
function pump() { var x = 0; for (var i = 0; i < 600; i++) x = f(c); return x; }
r.push(pump());
p.v = 22;
r.push(pump());
p.w = 33;
function g(obj) { return obj.v + (obj.w || 0); }
for (var i = 0; i < 600; i++) s = g(c);
r.push(s);
r.join(",");
"#;
    assert_all_modes(script, "11,11,22,55")
}

#[test]
fn proto_becomes_dictionary_and_frozen() -> EcmaResult<()> {
    let script = r#"
var X = { v: 1, m() { return 10; } };
var o = Object.create(X);
function f(obj) { return obj.v + obj.m(); }
function pump() { var s = 0; for (var i = 0; i < 600; i++) s = f(o); return s; }
var r = [pump()];
for (var i = 0; i < 160; i++) X["p" + i] = i;
r.push(pump());
X.v = 2;
X.m = function() { return 20; };
r.push(pump());
Object.freeze(X);
r.push(pump());
function storeSloppy(obj) { obj.v = 99; return obj.v; }
function storeStrict(obj) { "use strict"; try { obj.v = 99; return "ok"; } catch (e) { return e.name; } }
var s1 = 0, s2 = "";
for (var i = 0; i < 600; i++) { s1 = storeSloppy(Object.create(X)); s2 = storeStrict(Object.create(X)); }
r.push(s1, s2);
r.join(",");
"#;
    assert_all_modes(script, "11,11,22,22,2,TypeError")
}

#[test]
fn proto_is_proxy() -> EcmaResult<()> {
    let script = r#"
var base = { v: 1 };
var o = Object.create(base);
function f(obj) { return obj.v + (obj.z || 0); }
function h(obj) { return "z" in obj ? 1 : 0; }
function pump() { var s = 0, k = 0; for (var i = 0; i < 600; i++) { s = f(o); k = h(o); } return s + ":" + k; }
var r = [pump()];
var pr = new Proxy(base, {
  get(t, k, rec) { return k === "z" ? 100 : Reflect.get(t, k, rec); },
  has(t, k) { return k === "z" ? true : Reflect.has(t, k); }
});
Object.setPrototypeOf(o, pr);
r.push(pump());
Object.setPrototypeOf(o, base);
r.push(pump());
r.join(",");
"#;
    assert_all_modes(script, "1:0,101:1,1:0")
}

#[test]
fn gc_reuses_proto_slot_and_clears_holder() -> EcmaResult<()> {
    let script = r#"
var out = [];
for (var j = 0; j < 60; j++) {
  var P = { v: j, w: 1 };
  var x = Object.create(P);
  function f(o) { return o.v + o.w; }
  var s = 0;
  for (var i = 0; i < 200; i++) s = f(x);
  P.v = -j;
  P.w = 2;
  s = f(x);
  out.push(s);
  var junk = [];
  for (var k = 0; k < 50; k++) junk.push({ a: k, b: j });
  junk = null;
  P = null;
  x = null;
}
out.length + ":" + out[0] + ":" + out[10] + ":" + out[59];
"#;
    assert_all_modes(script, "60:2:-8:-57")
}

#[test]
fn chain_depth_5_middle_mutation() -> EcmaResult<()> {
    let script = r#"
var p1 = { a: 1 };
var p2 = Object.create(p1); p2.b = 2;
var p3 = Object.create(p2); p3.c = 3;
var p4 = Object.create(p3); p4.d = 4;
var p5 = Object.create(p4); p5.e = 5;
var o = Object.create(p5);
function f(obj) { return obj.a + obj.b + obj.c + obj.d + obj.e + (obj.q || 0); }
function pump() { var s = 0; for (var i = 0; i < 600; i++) s = f(o); return s; }
var r = [pump()];
p3.q = 10; r.push(pump());
p3.a = 100; r.push(pump());
delete p3.a; r.push(pump());
Object.defineProperty(p3, "c", { get() { return 30; }, configurable: true }); r.push(pump());
var alt = { a: 1000, b: 2000 };
Object.setPrototypeOf(p3, alt); r.push(pump());
Object.setPrototypeOf(p3, p2); r.push(pump());
r.join(",");
"#;
    assert_all_modes(script, "15,25,124,25,52,3049,52")
}

#[test]
fn same_shape_different_prototypes() -> EcmaResult<()> {
    let script = r#"
var p1 = { v: 10 };
var p2 = { v: 20 };
var o1 = Object.create(p1); o1.x = 1;
var o2 = Object.create(p2); o2.x = 1;
function f(o) { return o.x + o.v; }
function pump() {
  var a = 0, b = 0;
  for (var i = 0; i < 600; i++) { a = f(o1); b = f(o2); }
  return a + ":" + b;
}
var r = [pump()];
p1.v = 100; r.push(pump());
p2.v = 200; r.push(pump());
p1.extra = 5;
function g(o) { return o.x + (o.extra || 0); }
var ga = 0, gb = 0;
for (var i = 0; i < 600; i++) { ga = g(o1); gb = g(o2); }
r.push(ga + ":" + gb);
r.join(",");
"#;
    assert_all_modes(script, "11:21,101:21,101:201,6:1")
}

#[test]
fn cached_absent_property_appears_and_disappears() -> EcmaResult<()> {
    let script = r#"
var top = {};
var mid = Object.create(top);
var o = Object.create(mid);
function read(obj) { return obj.missing === undefined ? -1 : obj.missing; }
function has(obj) { return "missing" in obj ? 1 : 0; }
function pump() { var s = 0, h = 0; for (var i = 0; i < 600; i++) { s = read(o); h = has(o); } return s + ":" + h; }
var r = [pump()];
mid.missing = 42; r.push(pump());
delete mid.missing; r.push(pump());
top.missing = 99; r.push(pump());
delete top.missing; r.push(pump());
r.join(",");
"#;
    assert_all_modes(script, "-1:0,42:1,-1:0,99:1,-1:0")
}

#[test]
fn in_instanceof_for_in_object_keys_mutations() -> EcmaResult<()> {
    let script = r#"
function A() {}
function B() {}
B.prototype = Object.create(A.prototype);
B.prototype.b = 1;
A.prototype.a = 2;
var o = new B();
o.own = 3;
function probe(obj) {
  var keys = [];
  for (var k in obj) keys.push(k);
  return ("z" in obj ? 1 : 0) + ":" + (obj instanceof A ? 1 : 0) + ":" + keys.sort().join(".") + ":" + Object.keys(obj).sort().join(".");
}
function pump() { var s = ""; for (var i = 0; i < 600; i++) s = probe(o); return s; }
var r = [pump()];
A.prototype.z = 9; r.push(pump());
delete A.prototype.z; r.push(pump());
Object.defineProperty(B.prototype, "hid", { value: 7, enumerable: false, configurable: true }); r.push(pump());
Object.defineProperty(B.prototype, "hid", { value: 7, enumerable: true, configurable: true }); r.push(pump());
delete B.prototype.hid; r.push(pump());
B.prototype.a = 22; r.push(pump());
delete B.prototype.a; r.push(pump());
Object.setPrototypeOf(B.prototype, { c: 4 }); r.push(pump());
Object.setPrototypeOf(B.prototype, A.prototype); r.push(pump());
r.join("|");
"#;
    assert_all_modes(
        script,
        "0:1:a.b.own:own|1:1:a.b.own.z:own|0:1:a.b.own:own|0:1:a.b.own:own|0:1:a.b.hid.own:own|0:1:a.b.own:own|0:1:a.b.own:own|0:1:a.b.own:own|0:0:b.c.own:own|0:1:a.b.own:own",
    )
}

#[test]
fn store_setter_and_readonly_on_chain() -> EcmaResult<()> {
    let script = r#"
var P = {};
var logVal = 0;
function putSloppy(o, v) { o.w = v; return Object.prototype.hasOwnProperty.call(o, "w") ? o.w : -1; }
function putStrict(o, v) { "use strict"; try { o.w = v; return Object.prototype.hasOwnProperty.call(o, "w") ? o.w : -1; } catch (e) { return e.name; } }
function pump() {
  logVal = 0;
  var a, b;
  for (var i = 0; i < 600; i++) { a = putSloppy(Object.create(P), 7); b = putStrict(Object.create(P), 8); }
  return a + ":" + b + ":" + logVal;
}
var r = [pump()];
Object.defineProperty(P, "w", { set(v) { logVal += v; }, configurable: true }); r.push(pump());
delete P.w; r.push(pump());
Object.defineProperty(P, "w", { value: 12, writable: false, configurable: true }); r.push(pump());
delete P.w; r.push(pump());
r.join(",");
"#;
    assert_all_modes(script, "7:8:0,-1:-1:9000,7:8:0,-1:TypeError:0,7:8:0")
}

#[test]
fn scalar_replacement_object_and_array_proto() -> EcmaResult<()> {
    let script = r#"
var hit = 0;
function makeObj(n) {
  var s = 0;
  for (var i = 0; i < n; i++) {
    var o = { a: i, b: i + 1 };
    o.c = 2;
    s += o.a + o.b + o.c;
  }
  return s;
}
function makeArr(n) {
  var s = 0;
  for (var i = 0; i < n; i++) {
    var a = [i, i + 1];
    s += a[0] + a[1];
  }
  return s;
}
var r = [makeObj(600), makeArr(600)];
Object.defineProperty(Object.prototype, "c", { set(v) { hit += v; }, configurable: true });
r.push(makeObj(600) + ":" + hit);
delete Object.prototype.c;
hit = 0;
Object.defineProperty(Object.prototype, "c", { value: 99, writable: false, configurable: true });
r.push(makeObj(600));
delete Object.prototype.c;
Object.defineProperty(Array.prototype, "1", { set(v) { hit += v; }, configurable: true });
r.push(makeArr(600));
delete Array.prototype["1"];
r.push(makeObj(600) + ":" + makeArr(600));
r.join(",");
"#;
    assert_all_modes(script, "361200,360000,NaN:1200,419400,360000,361200:360000")
}

#[test]
fn side_bag_builtin_proto_mutations() -> EcmaResult<()> {
    let script = r#"
function callFn() { return 1; }
function testFn() {
  var s = 0;
  for (var i = 0; i < 600; i++) s = (callFn.tag || 0);
  return s;
}
function testArr() {
  var a = [1, 2, 3];
  var s = 0;
  for (var i = 0; i < 600; i++) s = a.first();
  return s;
}
function testStr() {
  var s = 0;
  for (var i = 0; i < 600; i++) s = "abc".charCodeAt(1);
  return s;
}
Array.prototype.first = function() { return this[0]; };
var r = [testFn(), testArr(), testStr()];
Function.prototype.tag = 42;
Array.prototype.first = function() { return this[0] + 10; };
var origCharCodeAt = String.prototype.charCodeAt;
String.prototype.charCodeAt = function(i) { return origCharCodeAt.call(this, i) + 1; };
r.push(testFn(), testArr(), testStr());
delete Function.prototype.tag;
delete Array.prototype.first;
String.prototype.charCodeAt = origCharCodeAt;
r.push(testFn(), testStr());
r.join(",");
"#;
    assert_all_modes(script, "0,1,98,42,11,99,0,98")
}
