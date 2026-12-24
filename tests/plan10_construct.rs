//! Integration tests for Plan 10 item A (`ConstructIc`, inline construct, and invalidation).

use ecmar::{EcmaError, EcmaResult, Realm, VmConfig};

fn run_with_config(source: &str, config: VmConfig) -> EcmaResult<String> {
    let mut realm = Realm::with_config(config)?;
    let value = realm.eval(source)?;
    Ok(realm.format_value(value))
}

fn modes() -> [(&'static str, VmConfig); 4] {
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
fn construct_class_and_function_fields() -> EcmaResult<()> {
    let script = r#"
class Point {
  constructor(x, y) {
    this.x = x;
    this.y = y;
  }
}
function Old(a, b, c) {
  this.a = a;
  this.b = b;
  this.c = c;
}
function Wide(i) {
  this.f0 = i;
  this.f1 = i + 1;
  this.f2 = i + 2;
  this.f3 = i + 3;
  this.f4 = i + 4;
  this.f5 = i + 5;
  this.f6 = i + 6;
  this.f7 = i + 7;
  this.f8 = i + 8;
  this.f9 = i + 9;
}
let s = 0;
let lastP = null;
let lastO = null;
let lastW = null;
for (let i = 0; i < 400; i++) {
  const p = new Point(i, 2);
  const o = new Old(i, 3, 4);
  const w = new Wide(i);
  s += p.x + p.y + o.a + o.b + o.c + w.f9;
  lastP = p;
  lastO = o;
  lastW = w;
}
[
  s,
  lastP instanceof Point,
  lastO instanceof Old,
  lastW instanceof Wide,
  Object.getPrototypeOf(lastP) === Point.prototype,
  Object.getPrototypeOf(lastO) === Old.prototype,
].join(",");
"#;
    assert_all_modes(script, "246600,true,true,true,true,true")
}

#[test]
fn construct_replaced_prototype_before_and_mid_loop() -> EcmaResult<()> {
    let script = r#"
function C(x) {
  this.x = x;
}
const p0 = { tag: "before" };
C.prototype = p0;
const p1 = { tag: "after" };
let tags = "";
let ok = true;
for (let i = 0; i < 300; i++) {
  if (i === 150) {
    C.prototype = p1;
  }
  const inst = new C(i);
  if (i < 150) {
    ok = ok && Object.getPrototypeOf(inst) === p0 && inst.tag === "before";
  } else {
    ok = ok && Object.getPrototypeOf(inst) === p1 && inst.tag === "after";
  }
  if (i === 0 || i === 149 || i === 150 || i === 299) {
    tags += inst.tag + ":" + inst.x + ";";
  }
}
ok + "|" + tags;
"#;
    assert_all_modes(script, "true|before:0;before:149;after:150;after:299;")
}

#[test]
fn construct_replaced_prototype_after_ic_settled() -> EcmaResult<()> {
    let script = r#"
function C(x) {
  this.x = x;
}
const p0 = { kind: "p0" };
const p1 = { kind: "p1" };
C.prototype = p0;
let ok = true;
for (let i = 0; i < 16; i++) {
  const inst = new C(i);
  ok = ok && Object.getPrototypeOf(inst) === p0 && inst.kind === "p0" && inst.x === i;
}
C.prototype = p1;
for (let i = 0; i < 16; i++) {
  const inst = new C(i);
  ok = ok && Object.getPrototypeOf(inst) === p1 && inst.kind === "p1" && inst.x === i;
}
C.prototype = null;
const fallback = new C(99);
ok = ok && Object.getPrototypeOf(fallback) === Object.prototype && fallback.x === 99;
ok;
"#;
    assert_all_modes(script, "true")
}

#[test]
fn construct_return_value_overrides() -> EcmaResult<()> {
    let script = r#"
const overrideObj = { kind: "obj" };
const overrideArr = [1, 2, 3];
function overrideFn() { return 42; }
const overrideProxy = new Proxy({ kind: "proxy" }, {});

function RetObj(x) { this.x = x; return overrideObj; }
function RetArr(x) { this.x = x; return overrideArr; }
function RetFn(x) { this.x = x; return overrideFn; }
function RetProxy(x) { this.x = x; return overrideProxy; }
function RetPrim(x) { this.x = x; return 123; }
function RetNull(x) { this.x = x; return null; }
function RetStr(x) { this.x = x; return "hi"; }

let ok = true;
for (let i = 0; i < 200; i++) {
  ok = ok && new RetObj(i) === overrideObj;
  ok = ok && new RetArr(i) === overrideArr;
  ok = ok && new RetFn(i) === overrideFn;
  ok = ok && new RetProxy(i) === overrideProxy;
  const rp = new RetPrim(i);
  const rn = new RetNull(i);
  const rs = new RetStr(i);
  ok = ok && rp instanceof RetPrim && rp.x === i;
  ok = ok && rn instanceof RetNull && rn.x === i;
  ok = ok && rs instanceof RetStr && rs.x === i;
}
String(ok);
"#;
    assert_all_modes(script, "true")
}

#[test]
fn construct_new_target_and_reflect_construct() -> EcmaResult<()> {
    let script = r#"
function Base(x) {
  this.x = x;
  this.isBase = new.target === Base;
  this.ntName = new.target ? new.target.name : "none";
}
function Other() {}
Other.prototype = { fromOther: true };

let directOk = true;
let reflectOk = true;
for (let i = 0; i < 250; i++) {
  const a = new Base(i);
  directOk = directOk && a.isBase && a.ntName === "Base" && a.x === i;
  const b = Reflect.construct(Base, [i + 1], Other);
  reflectOk = reflectOk && !b.isBase && b.ntName === "Other" && b.fromOther && b.x === i + 1;
}
directOk + "," + reflectOk;
"#;
    assert_all_modes(script, "true,true")
}

#[test]
fn construct_throws_halfway() -> EcmaResult<()> {
    let script = r#"
function MaybeThrow(i) {
  this.a = i;
  if (i === 120) {
    throw new Error("boom:" + i);
  }
  this.b = i * 2;
}
let caught = "";
let sum = 0;
for (let i = 0; i < 250; i++) {
  try {
    const obj = new MaybeThrow(i);
    sum += obj.a + obj.b;
  } catch (e) {
    caught = e.message;
  }
}
caught + "|" + sum;
"#;
    assert_all_modes(script, "boom:120|93015")
}

#[test]
fn construct_bound_and_proxy_traps() -> EcmaResult<()> {
    let script = r#"
function Target(a, b) {
  this.a = a;
  this.b = b;
}
const Bound = Target.bind(null, 10);
let trapCount = 0;
const Proxied = new Proxy(Target, {
  construct(target, args, newTarget) {
    trapCount++;
    const obj = Reflect.construct(target, args, newTarget);
    obj.trapped = true;
    return obj;
  },
});

let sum = 0;
let ok = true;
for (let i = 0; i < 200; i++) {
  const b = new Bound(i);
  const p = new Proxied(i, 5);
  ok = ok && b instanceof Target && b.a === 10 && b.b === i;
  ok = ok && p instanceof Target && p.trapped && p.a === i && p.b === 5;
  sum += b.a + b.b + p.a + p.b;
}
ok + "," + trapCount + "," + sum;
"#;
    assert_all_modes(script, "true,200,42800")
}

#[cfg(feature = "jit")]
#[test]
fn construct_fast_path_low_slow_entries() -> EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        hot_threshold: 50,
        sync_jit: true,
        ..VmConfig::default()
    })?;
    realm.eval(
        r#"
function P(a, b) {
  this.a = a;
  this.b = b;
}
function run(n) {
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const p = new P(i, 2);
    sum += p.a + p.b;
  }
  return sum;
}
for (let w = 0; w < 100; w++) {
  run(20);
}
"#,
    )?;
    let before = realm.stats().jit_slow_construct;
    let out = realm.eval("run(2000)")?;
    let after = realm.stats().jit_slow_construct;
    let delta = after.saturating_sub(before);
    assert_eq!(realm.format_value(out), "2003000");
    assert!(
        delta < 20,
        "expected < 20 slow construct entries (< 1% of 2000), got {delta}"
    );
    Ok(())
}
