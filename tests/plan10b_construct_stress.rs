//! Integration tests for Plan 10b §3 Checks 2 and 3 (direct construct GC pressure and edge cases).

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
fn construct_gc_pressure_in_args() -> EcmaResult<()> {
    let script = r#"
function alloc(v) {
  const arr = [];
  for (let i = 0; i < 8; i++) {
    arr.push({ k: v + i, s: "item-" + (v + i) });
  }
  return arr[7];
}
class Pair {
  constructor(a, b) {
    this.a = a;
    this.b = b;
  }
}
function run(n) {
  let sum = 0;
  let last = null;
  for (let i = 0; i < n; i++) {
    const p = new Pair(alloc(i), alloc(i + 1));
    sum += p.a.k + p.b.k;
    last = p;
  }
  return sum + "," + (last instanceof Pair) + "," + last.a.s;
}
run(600);
"#;
    assert_all_modes(script, "368400,true,item-606")
}

#[test]
fn construct_gc_pressure_in_body() -> EcmaResult<()> {
    let script = r#"
class Holder {
  constructor(id) {
    this.id = id;
    const tmp = [];
    for (let j = 0; j < 10; j++) {
      tmp.push({ v: id + j, tag: "b" + j });
    }
    this.payload = tmp[id % 10];
    this.total = tmp[0].v + tmp[9].v;
  }
}
function run(n) {
  let sum = 0;
  let ok = true;
  for (let i = 0; i < n; i++) {
    const h = new Holder(i);
    ok = ok && h instanceof Holder && h.payload.v === i + (i % 10);
    sum += h.total;
  }
  return ok + "," + sum;
}
run(600);
"#;
    assert_all_modes(script, "true,364800")
}

#[test]
fn construct_gc_pressure_derived_super_and_fields() -> EcmaResult<()> {
    let script = r#"
function churn(seed) {
  let o = null;
  for (let i = 0; i < 6; i++) {
    o = { n: seed + i, prev: o, label: "s" + seed };
  }
  return o;
}
class Base {
  constructor(x) {
    this.x = x;
    this.baseBox = churn(x);
  }
}
class Derived extends Base {
  fieldA = churn(this.x + 10);
  fieldB = { val: this.x * 2 };
  constructor(x) {
    super(x);
    this.after = this.fieldA.n + this.fieldB.val;
  }
}
function run(n) {
  let sum = 0;
  let ok = true;
  for (let i = 0; i < n; i++) {
    const d = new Derived(i);
    ok = ok && d instanceof Derived && d instanceof Base;
    ok = ok && d.baseBox.n === i + 5 && d.fieldA.n === i + 15;
    sum += d.after;
  }
  return ok + "," + sum;
}
run(400);
"#;
    assert_all_modes(script, "true,245400")
}

#[test]
fn construct_throws_and_bails_halfway() -> EcmaResult<()> {
    let script = r#"
class Item {
  constructor(i, mode) {
    this.a = i;
    if (mode === 1) {
      throw new Error("half:" + i);
    }
    this.b = mode === 2 ? "str" + i : i + 1;
    if (mode === 3) {
      return { override: i };
    }
  }
}
let sum = 0;
let caught = 0;
let strs = 0;
let overrides = 0;
for (let i = 0; i < 400; i++) {
  const mode = i === 200 ? 1 : i === 250 ? 2 : i === 300 ? 3 : 0;
  try {
    const it = new Item(i, mode);
    if (mode === 2) {
      if (it.b === "str250") strs++;
    } else if (mode === 3) {
      if (it.override === 300 && !(it instanceof Item)) overrides++;
    } else {
      sum += it.a + it.b;
    }
  } catch (e) {
    if (e.message === "half:200") caught++;
  }
}
[sum, caught, strs, overrides].join(",");
"#;
    assert_all_modes(script, "158497,1,1,1")
}

#[test]
fn construct_more_properties_than_learned_count() -> EcmaResult<()> {
    let script = r#"
class Dynamic {
  constructor(i, extra) {
    this.a = i;
    this.b = i + 1;
    if (extra) {
      this.c = i + 2;
      this.d = i + 3;
      this.e = i + 4;
      this.f = i + 5;
      this.g = i + 6;
      this.h = i + 7;
      this.k = i + 8;
      this.m = i + 9;
    }
  }
}
let sum = 0;
let ok = true;
for (let i = 0; i < 400; i++) {
  const extra = i >= 220;
  const d = new Dynamic(i, extra);
  sum += d.a + d.b;
  if (extra) {
    sum += d.c + d.m;
    ok = ok && d.k === i + 8 && d.m === i + 9;
  } else {
    ok = ok && !("c" in d);
  }
}
ok + "," + sum;
"#;
    assert_all_modes(script, "true,273400")
}

#[test]
fn construct_prototype_replaced_inside_ctor() -> EcmaResult<()> {
    let script = r#"
const pA = { tag: "A" };
const pB = { tag: "B" };
function C(i) {
  this.i = i;
  if (i === 150) {
    C.prototype = pB;
  }
}
C.prototype = pA;
let ok = true;
let tags = "";
for (let i = 0; i < 300; i++) {
  const inst = new C(i);
  if (i <= 150) {
    ok = ok && Object.getPrototypeOf(inst) === pA;
  } else {
    ok = ok && Object.getPrototypeOf(inst) === pB;
  }
  if (i === 150 || i === 151) {
    tags += inst.tag + ":" + inst.i + ";";
  }
}
ok + "|" + tags;
"#;
    assert_all_modes(script, "true|A:150;B:151;")
}

#[test]
fn construct_stack_trace_inside_ctor() -> EcmaResult<()> {
    let script = r#"
class Traced {
  constructor(capture) {
    this.trace = capture ? new Error("trace").stack : "";
  }
}
let sawCtor = false;
for (let i = 0; i < 300; i++) {
  const t = new Traced(i === 250);
  if (i === 250) {
    sawCtor = typeof t.trace === "string" && t.trace.includes("Traced");
  }
}
String(sawCtor);
"#;
    assert_all_modes(script, "true")
}

#[test]
fn construct_deep_recursion_via_new() -> EcmaResult<()> {
    let script = r#"
class Node {
  constructor(n) {
    this.n = n;
    this.next = n > 0 ? new Node(n - 1) : null;
  }
}
let depthOk = true;
let overflowErr = 0;
let sum = 0;
for (let i = 0; i < 120; i++) {
  const head = new Node(80);
  if (i === 119) {
    let cur = head;
    let count = 0;
    while (cur !== null) {
      sum += cur.n;
      count++;
      cur = cur.next;
    }
    depthOk = count === 81 && head instanceof Node;
  }
  try {
    new Node(10500);
  } catch (e) {
    if (e instanceof RangeError) overflowErr++;
  }
}
depthOk + "," + sum + "," + overflowErr;
"#;
    assert_all_modes(script, "true,3240,120")
}

#[test]
fn construct_direct_eval_new_target() -> EcmaResult<()> {
    let script = r#"
function DirectEvalCtor(x) {
  this.x = x;
  this.same = eval("new.target") === DirectEvalCtor;
}
function NestedArrowEvalCtor(x) {
  this.x = x;
  const f = () => new.target === NestedArrowEvalCtor;
  this.same = f();
}
function PlainArrowCtor(x) {
  this.x = x;
  const add = (a) => a + 1;
  this.y = add(x);
}
let ok = true;
let sum = 0;
for (let i = 0; i < 250; i++) {
  const a = new DirectEvalCtor(i);
  const b = new NestedArrowEvalCtor(i);
  const c = new PlainArrowCtor(i);
  ok = ok && a.same && b.same && c.y === i + 1;
  sum += a.x + b.x + c.y;
}
ok + "," + sum;
"#;
    assert_all_modes(script, "true,93625")
}
