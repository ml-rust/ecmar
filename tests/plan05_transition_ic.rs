//! Integration tests for Plan 05 item F (polymorphic TransitionIcEntry / S2).

use ecmar::{EcmaResult, Realm, VmConfig};

fn run_with_config(source: &str, config: VmConfig) -> EcmaResult<String> {
    let mut realm = Realm::with_config(config)?;
    let value = realm.eval(source)?;
    Ok(realm.format_value(value))
}

fn modes() -> [(&'static str, VmConfig); 4] {
    [
        (
            "interpreter",
            VmConfig {
                hot_threshold: u32::MAX,
                baseline_threshold: u32::MAX,
                jit_loop_free_threshold: u32::MAX,
                max_jit_code_bytes: 0,
                ..VmConfig::default()
            },
        ),
        ("default", VmConfig::default()),
        (
            "sync_jit",
            VmConfig {
                sync_jit: true,
                ..VmConfig::default()
            },
        ),
        (
            "nobase_cranelift",
            VmConfig {
                sync_jit: true,
                hot_threshold: 50,
                baseline_threshold: u32::MAX,
                ..VmConfig::default()
            },
        ),
    ]
}

fn assert_all_modes(script: &str, expected: &str) -> EcmaResult<()> {
    for (mode, config) in modes() {
        let got = run_with_config(script, config)?;
        if got != expected {
            return Err(ecmar::EcmaError::TypeError(format!(
                "mode {mode}: expected {expected:?}, got {got:?}"
            )));
        }
    }
    Ok(())
}

#[test]
fn transition_ic_setter_on_class_proto_and_object_proto() -> EcmaResult<()> {
    let script = r#"
function make(proto, v) {
  const o = Object.create(proto);
  o.x = v;
  return o;
}
class C {}
let hitClass = 0;
for (let i = 0; i < 400; i++) {
  if (i === 200) {
    Object.defineProperty(C.prototype, 'x', {
      set(v) { hitClass += v; },
      configurable: true,
    });
  }
  const o = make(C.prototype, i);
  if (i >= 200) {
    if (Object.prototype.hasOwnProperty.call(o, 'x')) hitClass = -1;
  }
}
delete C.prototype.x;

function makePlain(v) {
  const o = {};
  o.y = v;
  return o;
}
let hitObj = 0;
for (let i = 0; i < 400; i++) {
  if (i === 200) {
    Object.defineProperty(Object.prototype, 'y', {
      set(v) { hitObj += v; },
      configurable: true,
    });
  }
  const o = makePlain(i);
  if (i >= 200) {
    if (Object.prototype.hasOwnProperty.call(o, 'y')) hitObj = -1;
  }
}
delete Object.prototype.y;
hitClass + ',' + hitObj;
"#;
    // sum(200..400) = 59900
    assert_all_modes(script, "59900,59900")
}

#[test]
fn transition_ic_readonly_on_proto_strict_and_sloppy() -> EcmaResult<()> {
    let script = r#"
function setSloppy(o, v) {
  o.k = v;
  return Object.prototype.hasOwnProperty.call(o, 'k');
}
function setStrict(o, v) {
  'use strict';
  try {
    o.k = v;
    return Object.prototype.hasOwnProperty.call(o, 'k') ? 'own' : 'noop';
  } catch (e) {
    return e instanceof TypeError ? 'TypeError' : e.name;
  }
}
const p1 = {};
let sloppyBefore = 0, sloppyAfter = 0;
for (let i = 0; i < 300; i++) {
  const o = Object.create(p1);
  if (i === 150) {
    Object.defineProperty(p1, 'k', { value: 1, writable: false, configurable: true });
  }
  const hasOwn = setSloppy(o, i);
  if (i < 150 && hasOwn) sloppyBefore++;
  if (i >= 150 && !hasOwn) sloppyAfter++;
}
const p2 = {};
let strictBefore = 0, strictAfter = 0;
for (let i = 0; i < 300; i++) {
  const o = Object.create(p2);
  if (i === 150) {
    Object.defineProperty(p2, 'k', { value: 1, writable: false, configurable: true });
  }
  const r = setStrict(o, i);
  if (i < 150 && r === 'own') strictBefore++;
  if (i >= 150 && r === 'TypeError') strictAfter++;
}
[sloppyBefore, sloppyAfter, strictBefore, strictAfter].join(',');
"#;
    assert_all_modes(script, "150,150,150,150")
}

#[test]
fn transition_ic_proto_replaced_with_proxy() -> EcmaResult<()> {
    let script = r#"
let base = {};
let trapped = 0;
const proxy = new Proxy({}, {
  set(target, prop, value, receiver) {
    trapped++;
    return true;
  },
});
function assign(o, v) {
  o.z = v;
}
let proto = base;
for (let i = 0; i < 300; i++) {
  const o = Object.create(proto);
  if (i === 150) {
    Object.setPrototypeOf(base, proxy);
  }
  assign(o, i);
}
trapped;
"#;
    assert_all_modes(script, "150")
}

#[test]
fn transition_ic_prevent_extensions_mid_ctor() -> EcmaResult<()> {
    let script = r#"
let lastRes = '';
function Ctor(freeze, v) {
  'use strict';
  this.a = v;
  if (freeze) Object.preventExtensions(this);
  try {
    this.b = v + 1;
    lastRes = 'ok:' + this.b;
  } catch (e) {
    lastRes = e instanceof TypeError ? 'TypeError' : e.name;
  }
}
let ok = 0, errs = 0;
for (let i = 0; i < 300; i++) {
  new Ctor(i >= 150, i);
  if (i < 150 && lastRes === 'ok:' + (i + 1)) ok++;
  if (i >= 150 && lastRes === 'TypeError') errs++;
}
ok + ',' + errs;
"#;
    assert_all_modes(script, "150,150")
}

#[test]
fn transition_ic_forty_properties_overflow_and_dict() -> EcmaResult<()> {
    let script = r#"
function build(seed) {
  const o = Object.create(proto);
  o.p00 = seed + 0;  o.p01 = seed + 1;  o.p02 = seed + 2;  o.p03 = seed + 3;
  o.p04 = seed + 4;  o.p05 = seed + 5;  o.p06 = seed + 6;  o.p07 = seed + 7;
  o.p08 = seed + 8;  o.p09 = seed + 9;  o.p10 = seed + 10; o.p11 = seed + 11;
  o.p12 = seed + 12; o.p13 = seed + 13; o.p14 = seed + 14; o.p15 = seed + 15;
  o.p16 = seed + 16; o.p17 = seed + 17; o.p18 = seed + 18; o.p19 = seed + 19;
  o.p20 = seed + 20; o.p21 = seed + 21; o.p22 = seed + 22; o.p23 = seed + 23;
  o.p24 = seed + 24; o.p25 = seed + 25; o.p26 = seed + 26; o.p27 = seed + 27;
  o.p28 = seed + 28; o.p29 = seed + 29; o.p30 = seed + 30; o.p31 = seed + 31;
  o.p32 = seed + 32; o.p33 = seed + 33; o.p34 = seed + 34; o.p35 = seed + 35;
  o.p36 = seed + 36; o.p37 = seed + 37; o.p38 = seed + 38; o.p39 = seed + 39;
  return o;
}
const proto = { tag: 1 };
let last;
for (let i = 0; i < 200; i++) {
  last = build(i);
}
Object.keys(last).length + ',' + last.p00 + ',' + last.p19 + ',' + last.p39;
"#;
    assert_all_modes(script, "40,199,218,238")
}

#[test]
fn transition_ic_reflect_construct_two_classes() -> EcmaResult<()> {
    let script = r#"
function Base(x) {
  this.x = x;
  this.y = x * 2;
}
class A {}
class B {}
let sumA = 0, sumB = 0;
for (let i = 0; i < 250; i++) {
  const a = Reflect.construct(Base, [i], A);
  const b = Reflect.construct(Base, [i], B);
  sumA += (a instanceof A) ? a.y : -100000;
  sumB += (b instanceof B) ? b.y : -100000;
}
sumA + ',' + sumB;
"#;
    // sum(2*0..2*249) = 62250
    assert_all_modes(script, "62250,62250")
}

#[test]
fn transition_ic_gc_clears_dead_proto_handle() -> EcmaResult<()> {
    let script = r#"
function init(proto, v) {
  const o = Object.create(proto);
  o.x = v;
  return o;
}
function runOld() {
  class Old {}
  Object.defineProperty(Old.prototype, 'x', { value: 1, writable: true, configurable: true });
  let last = null;
  for (let i = 0; i < 200; i++) {
    last = init(Old.prototype, i);
  }
  return last.x;
}
const r1 = runOld();
// Allocate enough garbage to force GC collection of Old and its prototype.
let garbage = [];
for (let i = 0; i < 2000; i++) {
  garbage.push({ a: i, b: i + 1, c: [i, i + 2] });
}
garbage = null;

let trapped = 0;
class Fresh {}
Object.defineProperty(Fresh.prototype, 'x', {
  set(v) { trapped += v; },
  configurable: true,
});
for (let i = 0; i < 200; i++) {
  init(Fresh.prototype, i);
}
r1 + ',' + trapped;
"#;
    // r1 = 199, sum(0..200) = 19900
    assert_all_modes(script, "199,19900")
}
