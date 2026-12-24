//! Integration tests for Plan 08 item D (per-block object shape facts and invalidation).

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

fn interp_cfg() -> VmConfig {
    let [(_, cfg), ..] = modes();
    cfg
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
fn same_object_multiple_reads_and_writes_in_block() -> EcmaResult<()> {
    let script = r#"
function sumAndWrite(o, k) {
  const s = o.x + o.y + o.z;
  o.x = k + 1;
  o.y = k + 2;
  o.z = k + 3;
  return s + o.x + o.y + o.z;
}
let total = 0;
for (let i = 0; i < 400; i++) {
  const o = { x: i, y: i + 10, z: i + 20 };
  total += sumAndWrite(o, i);
}
total;
"#;
    let expected = run_with_config(script, interp_cfg())?;
    assert_all_modes(script, &expected)
}

#[test]
fn aliasing_shape_change_invalidates_other_variable() -> EcmaResult<()> {
    let script = r#"
function testAlias(a) {
  const b = a;
  const x1 = a.x;
  b.y = 99;
  const y = a.y;
  const x2 = a.x;
  return x1 * 10000 + y * 100 + x2;
}
let total = 0;
for (let i = 0; i < 400; i++) {
  const o = { x: i % 50 };
  total += testAlias(o);
}
total;
"#;
    let expected = run_with_config(script, interp_cfg())?;
    assert_all_modes(script, &expected)
}

#[test]
fn plain_slot_store_keeps_shape_fact() -> EcmaResult<()> {
    let script = r#"
function update(o, a, b) {
  o.x = a;
  o.y = b;
  return o.x + o.y;
}
let total = 0;
const obj = { x: 0, y: 0 };
for (let i = 0; i < 400; i++) {
  total += update(obj, i, i * 2);
}
total;
"#;
    let expected = run_with_config(script, interp_cfg())?;
    assert_all_modes(script, &expected)
}

#[test]
fn helper_call_in_block_clears_shape_facts() -> EcmaResult<()> {
    let script = r#"
function mutateShape(o, flag) {
  if (flag === 1) {
    delete o.x;
    o.z = 7;
    o.x = 42;
  } else if (flag === 2) {
    for (let j = 0; j < 70; j++) {
      o["p" + j] = j;
    }
    o.x = 123;
  }
}
function readAcrossCall(o, flag) {
  const v1 = o.x;
  mutateShape(o, flag);
  const v2 = o.x;
  return v1 + v2;
}
let total = 0;
for (let i = 0; i < 400; i++) {
  const o = { x: 10, y: 20 };
  const flag = i === 300 ? 1 : (i === 350 ? 2 : 0);
  total += readAcrossCall(o, flag);
}
total;
"#;
    let expected = run_with_config(script, interp_cfg())?;
    assert_all_modes(script, &expected)
}

#[test]
fn multi_predecessor_join_clears_shape_facts() -> EcmaResult<()> {
    let script = r#"
function pick(cond, a, b) {
  let o;
  if (cond) {
    o = a;
  } else {
    o = b;
  }
  return o.x + o.y;
}
let total = 0;
const shapeA = { x: 1, y: 2 };
const shapeB = { y: 20, x: 10 };
for (let i = 0; i < 400; i++) {
  total += pick((i & 1) === 0, shapeA, shapeB);
}
total;
"#;
    let expected = run_with_config(script, interp_cfg())?;
    assert_all_modes(script, &expected)
}

#[test]
fn single_predecessor_block_preserves_shape_facts() -> EcmaResult<()> {
    let script = r#"
function branch(o, cond) {
  const a = o.x;
  if (cond) {
    return a + o.y;
  }
  return a + o.z;
}
let total = 0;
const obj = { x: 3, y: 7, z: 11 };
for (let i = 0; i < 400; i++) {
  total += branch(obj, (i & 1) === 0);
}
total;
"#;
    let expected = run_with_config(script, interp_cfg())?;
    assert_all_modes(script, &expected)
}

#[test]
fn barrier_cell_preserves_shape_facts() -> EcmaResult<()> {
    let script = r#"
function storeYoung(oldObj, i) {
  oldObj.a = { v: i };
  const b = oldObj.b;
  oldObj.c = { v: i + 1 };
  return b + oldObj.a.v + oldObj.c.v;
}
const oldObj = { a: { v: 0 }, b: 5, c: { v: 0 } };
let total = 0;
for (let i = 0; i < 600; i++) {
  // Allocate temporary garbage so minor GC promotes oldObj and fires barrier_cell.
  const tmp = { k: i, m: i + 1, n: i + 2 };
  total += storeYoung(oldObj, i) + (tmp.k & 1);
}
total;
"#;
    let expected = run_with_config(script, interp_cfg())?;
    assert_all_modes(script, &expected)
}

#[test]
fn large_function_high_registers_across_helper_and_deopt() -> EcmaResult<()> {
    let mut script = String::from(
        "function helper(x) { return x + 1; }\n\
         function big(n, flag) {\n",
    );
    // Declare 80 local variables so high locals occupy registers >= 64.
    for i in 0..80 {
        script.push_str(&format!("  let v{i} = {i};\n"));
    }
    script.push_str(
        "  for (let i = 0; i < n; i++) {\n\
           v70 = v70 + v71 + (i & 3);\n\
           v72 = helper(v72);\n\
           v75 = v75 + v79;\n\
           if (flag && i === 150) {\n\
             // Force a type change / deopt while high registers are live.\n\
             v73 = 'deopt';\n\
           }\n\
           if (typeof v73 === 'string') {\n\
             v74 = v74 + v73.length;\n\
           } else {\n\
             v74 = v74 + v73;\n\
           }\n\
         }\n\
         return v0 + v63 + v64 + v70 + v71 + v72 + v74 + v75 + v79;\n\
         }\n\
         big(200, false) + ':' + big(200, true);\n",
    );
    let expected = run_with_config(&script, interp_cfg())?;
    assert_all_modes(&script, &expected)
}
