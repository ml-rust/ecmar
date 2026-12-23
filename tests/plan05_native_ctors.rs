//! Integration tests for Plan 05 item H (constructors in native code / S1).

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
    for (name, config) in modes() {
        let got = run_with_config(script, config)?;
        assert_eq!(got, expected, "mode={name}");
    }
    Ok(())
}

#[test]
fn gc_inside_nested_constructors() -> EcmaResult<()> {
    let script = r#"
class Base {
  constructor(n) {
    this.n = n;
    this.tmp = new Array(16).fill(n);
  }
}
class Mid extends Base {
  constructor(n) {
    super(n);
    this.m = n + 1;
    this.extra = { k: n, s: "x" + n };
  }
}
class Leaf extends Mid {
  constructor(n) {
    super(n);
    this.l = n + 2;
  }
}
let sum = 0;
for (let i = 0; i < 600; i++) {
  const o = new Leaf(i);
  sum += o.n + o.m + o.l + o.extra.k + o.tmp[0];
}
String(sum);
"#;
    assert_all_modes(script, "900300")
}

#[test]
fn throw_inside_ctor_and_super() -> EcmaResult<()> {
    let script = r#"
class Base {
  constructor(x) {
    if (x === 3) throw new Error("base boom " + x);
    this.x = x;
  }
}
class Sub extends Base {
  constructor(x) {
    super(x);
    if (x === 5) throw new Error("sub boom " + x);
    this.y = x * 2;
  }
}
const log = [];
for (let i = 0; i < 400; i++) {
  const k = i % 7;
  try {
    const o = new Sub(k);
    if (i >= 393) log.push("ok:" + o.x + ":" + o.y);
  } catch (e) {
    if (i >= 393) log.push("err:" + e.message);
  }
}
log.join(",");
"#;
    assert_all_modes(
        script,
        "ok:1:2,ok:2:4,err:base boom 3,ok:4:8,err:sub boom 5,ok:6:12,ok:0:0",
    )
}

#[test]
fn this_escapes_before_ctor_returns() -> EcmaResult<()> {
    let script = r#"
const escaped = [];
class Esc {
  constructor(i) {
    this.a = i;
    escaped.push(this);
    this.b = i + 10;
  }
}
for (let i = 0; i < 400; i++) {
  const r = new Esc(i);
  if (r !== escaped[i]) throw new Error("mismatch");
}
escaped[399].b = 999;
escaped.length + ":" + escaped[0].a + ":" + escaped[0].b + ":" + escaped[399].b;
"#;
    assert_all_modes(script, "400:0:10:999")
}

#[test]
fn recursive_ctor_hits_range_error() -> EcmaResult<()> {
    let script = r#"
let count = 0;
function Rec(n) {
  this.n = n;
  count++;
  if (n > 0) this.child = new Rec(n - 1);
}
let res = "";
try {
  new Rec(100000);
  res = "no-error";
} catch (e) {
  res = e.name + ":" + (count > 0);
}
res;
"#;
    assert_all_modes(script, "RangeError:true")
}

#[test]
fn new_target_in_all_function_kinds() -> EcmaResult<()> {
    let script = r#"
function Fn() { return new.target ? new.target.name : "none"; }
class Base {
  constructor() { this.nt = new.target ? new.target.name : "none"; }
}
class Sub extends Base {
  constructor() {
    super();
    this.subNt = new.target ? new.target.name : "none";
    const arr = () => (new.target ? new.target.name : "none");
    this.arrNt = arr();
  }
}
class Other {}
let out = [];
for (let i = 0; i < 400; i++) {
  const f1 = Fn();
  const f2 = new Fn();
  const b = new Base();
  const s = new Sub();
  const r = Reflect.construct(Base, [], Other);
  if (i === 399) out = [f1, typeof f2, b.nt, s.nt, s.subNt, s.arrNt, r.nt];
}
out.join(",");
"#;
    assert_all_modes(script, "none,object,Base,Sub,Sub,Sub,Other")
}

#[test]
fn primitive_return_values() -> EcmaResult<()> {
    let script = r#"
class Base {
  constructor(v) {
    this.ok = true;
    return v;
  }
}
class Derived extends Base {
  constructor(v) {
    super(undefined);
    this.derived = true;
    return v;
  }
}
const vals = [undefined, 0, 1, "s", true, false, null, Symbol("x")];
const out = [];
for (let i = 0; i < 400; i++) {
  for (let j = 0; j < vals.length; j++) {
    const v = vals[j];
    const b = new Base(v);
    let d;
    try {
      const inst = new Derived(v);
      d = inst.derived ? "this" : "other";
    } catch (e) {
      d = e.name;
    }
    if (i === 399) out.push((b.ok ? "B" : "?") + ":" + d);
  }
}
out.join(",");
"#;
    assert_all_modes(
        script,
        "B:this,B:TypeError,B:TypeError,B:TypeError,B:TypeError,B:TypeError,B:TypeError,B:TypeError",
    )
}

#[test]
fn derived_ctor_returning_object_and_tdz() -> EcmaResult<()> {
    let script = r#"
class Base { constructor() { this.fromBase = true; } }
const plain = { kind: "plain" };
const arr = [1, 2, 3];
const px = new Proxy({ kind: "proxy" }, {});
class RetObjNoSuper extends Base {
  constructor(k) {
    if (k === 0) return plain;
    if (k === 1) return arr;
    return px;
  }
}
class RetObjAfterSuper extends Base {
  constructor(k) {
    super();
    if (k === 0) return plain;
    if (k === 1) return arr;
    return px;
  }
}
class ReadThisBeforeSuper extends Base {
  constructor() {
    this.x = 1;
    super();
  }
}
let ok = 0;
for (let i = 0; i < 400; i++) {
  if (new RetObjNoSuper(0) === plain) ok++;
  if (new RetObjNoSuper(1) === arr) ok++;
  if (new RetObjNoSuper(2) === px) ok++;
  if (new RetObjAfterSuper(0) === plain) ok++;
  if (new RetObjAfterSuper(1) === arr) ok++;
  if (new RetObjAfterSuper(2) === px) ok++;
}
let tdzErr = "";
for (let i = 0; i < 400; i++) {
  try { new ReadThisBeforeSuper(); } catch (e) { tdzErr = e.name; }
}
ok + ":" + tdzErr;
"#;
    assert_all_modes(script, "2400:ReferenceError")
}
