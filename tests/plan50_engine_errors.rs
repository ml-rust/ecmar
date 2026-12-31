//! Plan 50 Part C: engine-thrown errors preserve throw-site stack frames across
//! interpreter, baseline JIT, Tier-2 JIT, inlined calls, direct calls, and promises.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::{Realm, ScriptOrigin, VmConfig};

#[derive(Clone, Copy, Debug)]
enum Mode {
    Interpreter,
    DefaultJit,
    SyncBaseline,
    SyncTier2,
    NoBaseHot8Sync,
}

impl Mode {
    const ALL: [Self; 5] = [
        Self::Interpreter,
        Self::DefaultJit,
        Self::SyncBaseline,
        Self::SyncTier2,
        Self::NoBaseHot8Sync,
    ];
}

fn config_for(mode: Mode) -> VmConfig {
    match mode {
        Mode::Interpreter | Mode::DefaultJit => VmConfig::default(),
        Mode::SyncBaseline => VmConfig {
            baseline_threshold: 2,
            hot_threshold: 1_000_000,
            sync_jit: true,
            ..VmConfig::default()
        },
        Mode::SyncTier2 => VmConfig {
            baseline_threshold: 2,
            hot_threshold: 8,
            sync_jit: true,
            sync_tier2_budget_ns_per_sec: u64::MAX,
            ..VmConfig::default()
        },
        Mode::NoBaseHot8Sync => VmConfig {
            baseline_threshold: u32::MAX,
            hot_threshold: 8,
            sync_jit: true,
            sync_tier2_budget_ns_per_sec: u64::MAX,
            ..VmConfig::default()
        },
    }
}

fn run_script(mode: Mode, source: &str, name: &str, drain_microtasks: bool) -> String {
    let mut realm = Realm::with_config(config_for(mode)).expect("failed to create realm");
    if matches!(mode, Mode::Interpreter) {
        realm.set_jit_enabled(false);
    }
    realm
        .eval_with_origin(source, ScriptOrigin::new(name))
        .expect("eval_with_origin failed");
    if drain_microtasks {
        realm.drain_microtasks().expect("drain_microtasks failed");
    }
    realm
        .console_output()
        .iter()
        .map(|entry| entry.message.as_str())
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn engine_errors_throw_site_frames_all_modes() {
    let source = "\
function inner(o){
  return o.a.b;
}
function outer(){ return inner({}); }
try { outer(); } catch(e) { console.log(e.stack); }
function own(){ throw new Error('own'); }
try { own(); } catch(e) { console.log(e.stack); }
Promise.resolve().then(()=>inner({})).catch(e=>console.log('P '+e.stack));";

    let baseline = run_script(Mode::Interpreter, source, "engine-errors.js", true);
    assert!(
        baseline.contains("at inner (engine-errors.js:2:"),
        "expected inner frame at line 2, got:\n{baseline}"
    );
    assert!(
        baseline.contains("at outer (engine-errors.js:4:"),
        "expected outer frame at line 4, got:\n{baseline}"
    );
    assert!(
        baseline.contains("at engine-errors.js:5:"),
        "expected top-level try frame at line 5, got:\n{baseline}"
    );
    assert!(
        baseline.contains("at own (engine-errors.js:6:"),
        "expected own frame at line 6, got:\n{baseline}"
    );
    assert!(
        baseline.contains("P TypeError:"),
        "expected promise rejection TypeError, got:\n{baseline}"
    );
    let promise_part = baseline
        .split("P TypeError:")
        .nth(1)
        .expect("missing promise output");
    assert!(
        promise_part.contains("at inner (engine-errors.js:2:"),
        "expected promise rejection inner frame at line 2, got:\n{promise_part}"
    );

    for mode in &Mode::ALL[1..] {
        let out = run_script(*mode, source, "engine-errors.js", true);
        assert_eq!(
            out, baseline,
            "mode {mode:?} stack output diverged from interpreter"
        );
    }
}

#[test]
fn hot_loop_engine_error_frames_match_interpreter() {
    let source = "\
function inner(o) {
  return o.a.b;
}
function outer(o) {
  return inner(o);
}
let acc = 0;
for (let i = 0; i < 40; i++) {
  try {
    acc += outer({ a: { b: 1 } });
  } catch (e) {}
}
try {
  outer({});
} catch (e) {
  console.log(acc + '\\n' + e.stack);
}";

    let baseline = run_script(Mode::Interpreter, source, "hot-errors.js", false);
    assert!(
        baseline.starts_with("40\n"),
        "expected acc == 40, got:\n{baseline}"
    );
    assert!(
        baseline.contains("at inner (hot-errors.js:2:"),
        "expected inner frame at line 2, got:\n{baseline}"
    );
    assert!(
        baseline.contains("at outer (hot-errors.js:5:"),
        "expected outer frame at line 5, got:\n{baseline}"
    );

    for mode in &Mode::ALL[1..] {
        let out = run_script(*mode, source, "hot-errors.js", false);
        assert_eq!(
            out, baseline,
            "mode {mode:?} hot-loop stack output diverged from interpreter"
        );
    }
}
