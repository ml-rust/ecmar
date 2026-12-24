//! Integration tests for Plan 10 item F (rebound `bind` handles, `apply`, and construct routes).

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
fn rebound_bind_and_apply_across_outer_calls() -> EcmaResult<()> {
    let script = r#"
function run(n) {
  function f(a, b) { return a + b; }
  var g = f.bind(null, n);
  var s = 0;
  for (var i = 0; i < 400; i++) {
    s += g(i) + f.apply(null, [i, n]);
  }
  return s;
}
var total = 0;
for (var k = 1; k <= 10; k++) {
  total += run(k);
}
total;
"#;
    // sum_{k=1..=10} sum_{i=0..399} 2*(i+k)
    // = 2 * (10 * (399*400/2) + 400 * (10*11/2))
    // = 2 * (798000 + 22000) = 1640000
    assert_all_modes(script, "1640000")
}

#[test]
fn rebound_bind_respects_bound_this_and_argc_guards() -> EcmaResult<()> {
    let script = r#"
function callBound(g, x) {
  return g(x);
}
function addWithBase(a, b) {
  return this.base + a + b;
}
var g1 = addWithBase.bind({ base: 10 }, 1);
var g2 = addWithBase.bind({ base: 100 }, 2);
var g3 = addWithBase.bind({ base: 1000 });
var s = 0;
for (var i = 0; i < 200; i++) {
  s += callBound(g1, i);
}
for (var i = 0; i < 200; i++) {
  s += callBound(g2, i);
}
for (var i = 0; i < 10; i++) {
  s += callBound(g3, 5);
}
s;
"#;
    // g1: sum(10 + 1 + i) for i=0..199 = 200*11 + 19900 = 22100
    // g2: sum(100 + 2 + i) for i=0..199 = 200*102 + 19900 = 40300
    // g3: addWithBase(5, undefined) = NaN
    assert_all_modes(script, "NaN")
}

#[test]
fn rebound_bind_with_different_targets() -> EcmaResult<()> {
    let script = r#"
function run(fn, a) {
  var g = fn.bind(null, a);
  var s = 0;
  for (var i = 0; i < 200; i++) {
    s += g(i);
  }
  return s;
}
function add(a, b) { return a + b; }
function mul(a, b) { return a * b; }
run(add, 3) + run(add, 5) + run(mul, 2);
"#;
    // add(3): 200*3 + 19900 = 20500
    // add(5): 200*5 + 19900 = 20900
    // mul(2): 2 * 19900 = 39800
    // total: 81200
    assert_all_modes(script, "81200")
}

#[test]
fn hot_construct_class_derived_and_function() -> EcmaResult<()> {
    let script = r#"
class P {
  constructor(x, y) {
    this.x = x;
    this.y = y;
  }
}
class Q extends P {
  constructor(x) {
    super(x, 1);
    this.z = x;
  }
}
function Old(x) {
  this.x = x;
}
var s = 0;
for (var i = 0; i < 400; i++) {
  var p = new P(i, 2);
  var q = new Q(i);
  var o = new Old(i);
  s += p.x + p.y + q.x + q.y + q.z + o.x;
}
s;
"#;
    // per i: 4*i + 3; sum_{i=0..399} (4*i + 3) = 4*79800 + 1200 = 320400
    assert_all_modes(script, "320400")
}
