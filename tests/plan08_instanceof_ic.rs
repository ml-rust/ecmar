//! Integration tests for Plan 08 item F (inline `instanceof` IC and invalidation).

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
fn instanceof_hit_and_miss_monomorphic() -> EcmaResult<()> {
    let script = r#"
function A() {}
function B() {}
const a = new A();
const b = new B();
function check(x, C) {
  return x instanceof C;
}
let hits = 0;
let misses = 0;
for (let i = 0; i < 600; i++) {
  if (check(a, A)) hits++;
  if (check(b, A)) misses++;
}
hits + "," + misses;
"#;
    assert_all_modes(script, "600,0")
}

#[test]
fn instanceof_polymorphic_four_entries() -> EcmaResult<()> {
    let script = r#"
function A() {}
function B() {}
function C() {}
function D() {}
function E() {}
const a = new A();
const b = new B();
const c = new C();
const d = new D();
const e = new E();
function check(x, K) {
  return x instanceof K;
}
let sum = 0;
for (let i = 0; i < 400; i++) {
  if (check(a, A)) sum += 1;
  if (check(b, B)) sum += 2;
  if (check(c, C)) sum += 4;
  if (check(d, D)) sum += 8;
  if (check(e, A)) sum += 16;
  if (check(e, E)) sum += 32;
}
sum;
"#;
    assert_all_modes(script, "18800")
}

#[test]
fn instanceof_same_shape_different_prototypes() -> EcmaResult<()> {
    let script = r#"
function A() {}
function B() {}
const oa = Object.create(A.prototype);
oa.x = 1;
const ob = Object.create(B.prototype);
ob.x = 1;
function check(o, C) {
  return o instanceof C;
}
let ta = 0;
let tb = 0;
for (let i = 0; i < 600; i++) {
  if (check(oa, A)) ta++;
  if (check(ob, A)) tb++;
}
ta + "," + tb;
"#;
    assert_all_modes(script, "600,0")
}

#[test]
fn instanceof_ctor_prototype_reassigned_mid_loop() -> EcmaResult<()> {
    let script = r#"
function C() {}
const p1 = C.prototype;
const p2 = {};
const x = Object.create(p1);
const y = Object.create(p2);
function check(o) {
  return o instanceof C;
}
let beforeX = 0;
let beforeY = 0;
let afterX = 0;
let afterY = 0;
for (let i = 0; i < 600; i++) {
  if (i === 300) {
    C.prototype = p2;
  }
  if (i < 300) {
    if (check(x)) beforeX++;
    if (check(y)) beforeY++;
  } else {
    if (check(x)) afterX++;
    if (check(y)) afterY++;
  }
}
beforeX + "," + beforeY + "," + afterX + "," + afterY;
"#;
    assert_all_modes(script, "300,0,0,300")
}

#[test]
fn instanceof_set_prototype_of_obj_and_chain_mid_loop() -> EcmaResult<()> {
    let script = r#"
function Base() {}
function Sub() {}
function Alt() {}
const obj = new Sub();
function checkBase(o) {
  return o instanceof Base;
}
function checkAlt(o) {
  return o instanceof Alt;
}
let b0 = 0, b1 = 0, a0 = 0, a1 = 0;
for (let i = 0; i < 600; i++) {
  if (i === 200) {
    Object.setPrototypeOf(Sub.prototype, Base.prototype);
  }
  if (i === 400) {
    Object.setPrototypeOf(obj, Alt.prototype);
  }
  if (i < 200) {
    if (checkBase(obj)) b0++;
  } else if (i < 400) {
    if (checkBase(obj)) b1++;
    if (checkAlt(obj)) a0++;
  } else {
    if (checkAlt(obj)) a1++;
  }
}
b0 + "," + b1 + "," + a0 + "," + a1;
"#;
    assert_all_modes(script, "0,200,0,200")
}

#[test]
fn instanceof_symbol_has_instance_added_on_ctor() -> EcmaResult<()> {
    let script = r#"
function C() {}
const inst = new C();
const other = {};
function check(o) {
  return o instanceof C;
}
let before = 0;
let afterInst = 0;
let afterOther = 0;
for (let i = 0; i < 600; i++) {
  if (i === 300) {
    Object.defineProperty(C, Symbol.hasInstance, {
      value: function(v) { return v === other; },
      configurable: true
    });
  }
  if (i < 300) {
    if (check(inst)) before++;
  } else {
    if (check(inst)) afterInst++;
    if (check(other)) afterOther++;
  }
}
before + "," + afterInst + "," + afterOther;
"#;
    assert_all_modes(script, "300,0,300")
}

#[test]
fn instanceof_symbol_has_instance_added_on_ctor_proto_chain() -> EcmaResult<()> {
    let script = r#"
class Base {}
class Sub extends Base {}
const inst = new Sub();
function check(o) {
  return o instanceof Sub;
}
let before = 0;
let after = 0;
for (let i = 0; i < 600; i++) {
  if (i === 300) {
    Object.defineProperty(Base, Symbol.hasInstance, {
      value: function() { return false; },
      configurable: true
    });
  }
  if (i < 300) {
    if (check(inst)) before++;
  } else {
    if (check(inst)) after++;
  }
}
before + "," + after;
"#;
    assert_all_modes(script, "300,0")
}

#[test]
fn instanceof_bound_functions() -> EcmaResult<()> {
    let script = r#"
function C() {}
const B = C.bind(null);
const inst = new C();
const plain = {};
function check(o, K) {
  return o instanceof K;
}
let hits = 0;
let misses = 0;
for (let i = 0; i < 600; i++) {
  if (check(inst, B)) hits++;
  if (check(plain, B)) misses++;
}
hits + "," + misses;
"#;
    assert_all_modes(script, "600,0")
}

#[test]
fn instanceof_proxies_receiver_and_ctor() -> EcmaResult<()> {
    let script = r#"
function C() {}
const inst = new C();
const pRecv = new Proxy(inst, {});
const pCtor = new Proxy(C, {});
let calls = 0;
const pHas = new Proxy(C, {
  get(t, k) {
    if (k === Symbol.hasInstance) {
      return function(v) { calls++; return v === pRecv; };
    }
    return t[k];
  }
});
function check(o, K) {
  return o instanceof K;
}
let r1 = 0, r2 = 0, r3 = 0;
for (let i = 0; i < 400; i++) {
  if (check(pRecv, C)) r1++;
  if (check(inst, pCtor)) r2++;
  if (check(pRecv, pHas)) r3++;
}
r1 + "," + r2 + "," + r3 + "," + calls;
"#;
    assert_all_modes(script, "400,400,400,400")
}

#[test]
fn instanceof_primitives_on_left() -> EcmaResult<()> {
    let script = r#"
function C() {}
const inst = new C();
function check(o) {
  return o instanceof C;
}
let ok = 0;
let bad = 0;
for (let i = 0; i < 400; i++) {
  if (check(inst)) ok++;
  if (check(1)) bad++;
  if (check(null)) bad++;
  if (check("a")) bad++;
  if (check(undefined)) bad++;
  if (check(true)) bad++;
}
ok + "," + bad;
"#;
    assert_all_modes(script, "400,0")
}

#[test]
fn instanceof_define_property_prototype_and_has_instance() -> EcmaResult<()> {
    let script = r#"
function C() {}
const p2 = { tag: 2 };
const x = new C();
const y = Object.create(p2);
function check(o) {
  return o instanceof C;
}
let bX = 0, bY = 0, aX = 0, aY = 0;
for (let i = 0; i < 600; i++) {
  if (i === 300) {
    Object.defineProperty(C, "prototype", { value: p2 });
  }
  if (i < 300) {
    if (check(x)) bX++;
    if (check(y)) bY++;
  } else {
    if (check(x)) aX++;
    if (check(y)) aY++;
  }
}
bX + "," + bY + "," + aX + "," + aY;
"#;
    assert_all_modes(script, "300,0,0,300")
}
