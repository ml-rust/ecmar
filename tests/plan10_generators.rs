//! Integration tests for Plan 10 item G (generators, async/await, and baseline JIT resumes).

use ecmar::{EcmaError, EcmaResult, Realm, VmConfig};

fn run_with_config(source: &str, config: VmConfig) -> EcmaResult<String> {
    let mut realm = Realm::with_config(config)?;
    let value = realm.eval(source)?;
    realm.drain_microtasks()?;
    Ok(realm.format_value(value))
}

fn run_global_with_config(source: &str, global: &str, config: VmConfig) -> EcmaResult<String> {
    let mut realm = Realm::with_config(config)?;
    let _ = realm.eval(source)?;
    realm.drain_microtasks()?;
    let value = realm.eval(global)?;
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

fn assert_global_all_modes(script: &str, global: &str, expected: &str) -> EcmaResult<()> {
    for (mode, config) in modes() {
        let got = run_global_with_config(script, global, config)?;
        if got != expected {
            return Err(EcmaError::TypeError(format!(
                "mode {mode}: expected {expected:?}, got {got:?}"
            )));
        }
    }
    Ok(())
}

#[test]
fn hot_generator_loop_20k_yields() -> EcmaResult<()> {
    let script = r#"
function* count(n) {
  for (var i = 0; i < n; i++) {
    yield i;
  }
}
var s = 0;
for (var x of count(20000)) {
  s += x;
}
s;
"#;
    // 19999 * 20000 / 2 = 199990000
    assert_all_modes(script, "199990000")
}

#[test]
fn generator_next_sends_values_back() -> EcmaResult<()> {
    let script = r#"
function* accum() {
  var total = 0;
  for (var i = 1; i <= 100; i++) {
    const x = yield total;
    total += x + i;
  }
  return total;
}
var g = accum();
var out = [];
var first = g.next();
out.push(first.value);
for (var i = 1; i <= 100; i++) {
  var step = g.next(i * 2);
  if (step.done) {
    out.push("done:" + step.value);
  }
}
out[0] + "," + out[1];
"#;
    // sum_{i=1..100} (2*i + i) = 3 * 5050 = 15150
    assert_all_modes(script, "0,done:15150")
}

#[test]
fn generator_return_in_try_finally() -> EcmaResult<()> {
    let script = r#"
function* normalFinally(log) {
  try {
    yield 1;
    yield 2;
  } finally {
    log.push("fin1");
  }
}
function* yieldingFinally(log) {
  try {
    yield 10;
    yield 20;
  } finally {
    log.push("fin2-a");
    yield 99;
    log.push("fin2-b");
  }
}
function* overrideFinally(log) {
  try {
    yield 100;
  } finally {
    log.push("fin3");
    return "override";
  }
}

var log = [];
var g1 = normalFinally(log);
var r1a = g1.next();
var r1b = g1.return("stop1");
var r1c = g1.next();

var g2 = yieldingFinally(log);
var r2a = g2.next();
var r2b = g2.return("stop2");
var r2c = g2.next();

var g3 = overrideFinally(log);
var r3a = g3.next();
var r3b = g3.return("stop3");

[
  log.join("|"),
  r1a.value, r1b.value, r1b.done, r1c.done,
  r2a.value, r2b.value, r2b.done, r2c.value, r2c.done,
  r3a.value, r3b.value, r3b.done
].join(",");
"#;
    assert_all_modes(
        script,
        "fin1|fin2-a|fin2-b|fin3,1,stop1,true,true,10,99,false,stop2,true,100,override,true",
    )
}

#[test]
fn generator_throw_caught_and_uncaught_through_finally() -> EcmaResult<()> {
    let script = r#"
function* caught(log) {
  try {
    yield 1;
    yield 2;
  } catch (e) {
    log.push("catch:" + e);
    yield 3;
  } finally {
    log.push("cfin");
  }
}
function* uncaught(log) {
  try {
    yield "a";
    yield "b";
  } finally {
    log.push("ufin");
  }
}
var log = [];
var g1 = caught(log);
var a = g1.next().value;
var b = g1.throw("boom").value;
var c = g1.next().done;

var g2 = uncaught(log);
var d = g2.next().value;
var threw = "";
try {
  g2.throw("fatal");
} catch (e) {
  threw = String(e);
}
var eDone = g2.next().done;
[log.join("|"), a, b, c, d, threw, eDone].join(",");
"#;
    assert_all_modes(script, "catch:boom|cfin|ufin,1,3,true,a,fatal,true")
}

#[test]
fn generator_yield_star_generator_and_array() -> EcmaResult<()> {
    let script = r#"
function* inner(n) {
  for (var i = 0; i < n; i++) {
    yield i;
  }
  return n * 10;
}
function* outer() {
  var ret = yield* inner(5);
  yield* [100, 200, 300];
  return ret + 1;
}
var g = outer();
var vals = [];
var ret = 0;
while (true) {
  var s = g.next();
  if (s.done) {
    ret = s.value;
    break;
  }
  vals.push(s.value);
}
vals.join(",") + "|" + ret;
"#;
    assert_all_modes(script, "0,1,2,3,4,100,200,300|51")
}

#[test]
fn async_await_multiple_try_catch_finally_and_reject() -> EcmaResult<()> {
    let script = r#"
var __res = "";
async function multiAwait() {
  var acc = 0;
  for (var i = 1; i <= 60; i++) {
    acc += await Promise.resolve(i);
  }
  return acc;
}
async function handleReject(log) {
  try {
    var a = await Promise.resolve(5);
    log.push("a:" + a);
    await Promise.reject("bad");
    log.push("unreachable");
  } catch (e) {
    log.push("err:" + e);
    return a + 7;
  } finally {
    log.push("fin");
  }
}
(async function () {
  var log = [];
  var sum = await multiAwait();
  var val = await handleReject(log);
  __res = sum + "|" + val + "|" + log.join(",");
})();
"#;
    // 60 * 61 / 2 = 1830
    assert_global_all_modes(script, "__res", "1830|12|a:5,err:bad,fin")
}

#[cfg(feature = "jit")]
#[test]
fn generator_fast_path_low_slow_entries() -> EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        hot_threshold: 50,
        sync_jit: true,
        ..VmConfig::default()
    })?;
    realm.eval(
        r#"
function* counter(n) {
  for (let i = 0; i < n; i++) {
    yield i;
  }
}
const warm = counter(200);
let ws = 0;
for (let i = 0; i < 200; i++) {
  ws += warm.next().value;
}
"#,
    )?;
    let before = realm.stats().jit_slow_gen_resume;
    let out = realm.eval(
        r#"
const g = counter(2000);
let sum = 0;
for (let i = 0; i < 2000; i++) {
  sum += g.next().value;
}
sum
"#,
    )?;
    let after = realm.stats().jit_slow_gen_resume;
    let delta = after.saturating_sub(before);
    assert_eq!(realm.format_value(out), "1999000");
    assert!(
        delta < 20,
        "expected < 20 slow generator resumes (< 1% of 2000 steps), got {delta}"
    );
    Ok(())
}
