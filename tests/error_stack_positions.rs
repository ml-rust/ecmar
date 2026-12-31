//! Cross-tier parity tests for lazy `Error.prototype.stack`, V8 formatting,
//! `Error.captureStackTrace`, `Error.stackTraceLimit`, and `ScriptOrigin` line/column resolution.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::{Realm, ScriptOrigin, VmConfig};

#[derive(Clone, Copy, Debug)]
enum Mode {
    Interpreter,
    DefaultJit,
    SyncBaseline,
    SyncTier2,
    NoBaseHot50Sync,
}

impl Mode {
    const ALL: [Self; 5] = [
        Self::Interpreter,
        Self::DefaultJit,
        Self::SyncBaseline,
        Self::SyncTier2,
        Self::NoBaseHot50Sync,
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
        Mode::NoBaseHot50Sync => VmConfig {
            baseline_threshold: u32::MAX,
            hot_threshold: 50,
            sync_jit: true,
            sync_tier2_budget_ns_per_sec: u64::MAX,
            ..VmConfig::default()
        },
    }
}

fn run_with_origin(
    mode: Mode,
    source: &str,
    origin: ScriptOrigin,
    drain_microtasks: bool,
) -> String {
    let mut realm = Realm::with_config(config_for(mode)).expect("failed to create realm");
    if matches!(mode, Mode::Interpreter) {
        realm.set_jit_enabled(false);
    }
    realm
        .eval_with_origin(source, origin)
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

fn assert_all_modes_equal(
    name: &str,
    source: &str,
    origin: ScriptOrigin,
    drain_microtasks: bool,
) -> String {
    let baseline = run_with_origin(Mode::Interpreter, source, origin.clone(), drain_microtasks);
    for mode in &Mode::ALL[1..] {
        let actual = run_with_origin(*mode, source, origin.clone(), drain_microtasks);
        assert_eq!(
            actual, baseline,
            "{name}: stack mismatch in mode {mode:?}\n--- expected (Interpreter) ---\n{baseline}\n--- actual ({mode:?}) ---\n{actual}"
        );
    }
    baseline
}

#[test]
fn nested_functions_and_line_cols() {
    let src = "\
function baz() {
  return new Error('boom').stack;
}
function bar() {
  return baz();
}
function foo() {
  return bar();
}
console.log(foo());
";
    let out = assert_all_modes_equal("nested_functions", src, ScriptOrigin::new("app.js"), false);
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines[0], "Error: boom");
    assert_eq!(lines[1], "    at baz (app.js:2:10)");
    assert_eq!(lines[2], "    at bar (app.js:5:10)");
    assert_eq!(lines[3], "    at foo (app.js:8:10)");
    assert_eq!(lines[4], "    at app.js:10:13");
}

#[test]
fn hot_inlined_functions_parity() {
    let src = "\
function inner(flag) {
  if (flag) {
    return new Error('hot').stack;
  }
  return '';
}
function outer(flag) {
  return inner(flag);
}
let out = '';
for (let i = 0; i < 120; i++) {
  out = outer(i === 119);
}
console.log(out);
";
    let out = assert_all_modes_equal("hot_inlined", src, ScriptOrigin::new("hot.js"), false);
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines[0], "Error: hot");
    assert_eq!(lines[1], "    at inner (hot.js:3:12)");
    assert_eq!(lines[2], "    at outer (hot.js:8:10)");
    assert_eq!(lines[3], "    at hot.js:12:9");
}

#[test]
fn constructors_methods_static_object_and_getters() {
    let src = "\
class Box {
  constructor() {
    this.err = new Error('ctor');
  }
  meth() {
    return new Error('meth');
  }
  static smeth() {
    return new Error('smeth');
  }
  get prop() {
    return new Error('getter');
  }
}
const obj = {
  foo() {
    return new Error('obj');
  }
};
const b = new Box();
console.log(b.err.stack);
console.log(b.meth().stack);
console.log(Box.smeth().stack);
console.log(b.prop.stack);
console.log(obj.foo().stack);
";
    let out = assert_all_modes_equal(
        "ctor_methods_getters",
        src,
        ScriptOrigin::new("cls.js"),
        false,
    );
    assert!(
        out.contains("    at new Box (cls.js:3:16)"),
        "ctor frame missing:\n{out}"
    );
    assert!(
        out.contains("    at Box.meth (cls.js:6:12)"),
        "method frame missing:\n{out}"
    );
    assert!(
        out.contains("    at Box.smeth (cls.js:9:12)"),
        "static frame missing:\n{out}"
    );
    assert!(
        out.contains("    at get prop (cls.js:12:12)"),
        "getter frame missing:\n{out}"
    );
    assert!(
        out.contains("    at Object.foo (cls.js:17:12)"),
        "object method frame missing:\n{out}"
    );
}

#[test]
fn async_frame_prefix() {
    let src = "\
async function step() {
  await Promise.resolve();
  throw new Error('async-boom');
}
async function run() {
  try {
    await step();
  } catch (e) {
    console.log(e.stack);
  }
}
run();
";
    let out = assert_all_modes_equal("async_frame", src, ScriptOrigin::new("async.js"), true);
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines[0], "Error: async-boom");
    assert_eq!(lines[1], "    at step (async.js:3:9)");
    assert!(
        lines
            .iter()
            .any(|l| l.starts_with("    at async run (async.js:")),
        "expected awaited async caller frame:\n{out}"
    );
}

#[test]
fn eval_and_new_function_origins() {
    let src = "\
function runEval() {
  return eval('new Error(\"ev\").stack');
}
function runFn() {
  const f = new Function('return new Error(\"fn\").stack;');
  return f();
}
console.log(runEval());
console.log(runFn());
";
    let out = assert_all_modes_equal("eval_and_function", src, ScriptOrigin::new("ev.js"), false);
    assert!(
        out.contains("eval (eval at runEval (ev.js:2:10)"),
        "eval origin missing:\n{out}"
    );
    assert!(
        out.contains("eval at runFn (ev.js:5:13)"),
        "new Function origin missing:\n{out}"
    );
}

#[test]
fn array_map_callback_frame() {
    let src = "\
function cb() {
  return new Error('cb').stack;
}
const res = [1].map(cb);
console.log(res[0]);
";
    let out = assert_all_modes_equal("array_map_cb", src, ScriptOrigin::new("cb.js"), false);
    assert!(
        out.contains("    at cb (cb.js:2:10)"),
        "cb frame missing:\n{out}"
    );
    assert!(
        out.contains("    at Array.map (<anonymous>)"),
        "Array.map frame missing:\n{out}"
    );
    assert!(
        out.contains("    at cb.js:4:17"),
        "top frame missing:\n{out}"
    );
}

#[test]
fn capture_stack_trace_and_is_error() {
    let src = "\
function MyCustomError(msg) {
  this.name = 'MyCustomError';
  this.message = msg;
  Error.captureStackTrace(this, MyCustomError);
}
function caller() {
  return new MyCustomError('bad');
}
const e = caller();
console.log(Error.isError(e));
console.log(e.stack);
e.stack = 'custom';
console.log(e.stack);
";
    let out = assert_all_modes_equal(
        "capture_stack_trace",
        src,
        ScriptOrigin::new("cap.js"),
        false,
    );
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines[0], "false");
    assert_eq!(lines[1], "MyCustomError: bad");
    assert_eq!(lines[2], "    at caller (cap.js:7:10)");
    assert_eq!(lines[3], "    at cap.js:9:11");
    assert_eq!(lines[4], "custom");
}

#[test]
fn stack_trace_limit_variants() {
    let src = "\
console.log(Error.stackTraceLimit);
function d4() { return new Error('lim').stack; }
function d3() { return d4(); }
function d2() { return d3(); }
function d1() { return d2(); }

Error.stackTraceLimit = 2;
console.log(d1().split('\\n').length);

Error.stackTraceLimit = 0;
console.log(d1());

Error.stackTraceLimit = NaN;
console.log(d1());
";
    let out = assert_all_modes_equal("stack_trace_limit", src, ScriptOrigin::new("lim.js"), false);
    assert_eq!(out, "10\n3\nError: lim\nError: lim");
}

#[test]
fn utf16_emoji_column_and_custom_start_origin() {
    let src = "const s = '😀'; console.log(new Error('em').stack);";
    let origin = ScriptOrigin::new("inline.html").with_start(10, 5);
    let out = assert_all_modes_equal("utf16_start_origin", src, origin, false);
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines[0], "Error: em");
    // Column starts at 5 on line 10; '😀' occupies 2 UTF-16 code units.
    // `new` is at UTF-16 offset 28 -> 5 + 28 = 33.
    assert_eq!(lines[1], "    at inline.html:10:33");
}
