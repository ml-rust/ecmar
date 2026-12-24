//! Integration tests for Plan 10b Item F (non-iterable spread and duplicate private field init).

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
fn spread_non_iterable_throws_type_error() -> EcmaResult<()> {
    let script = r#"
function f(...args) { return args.length; }
class C { constructor(...args) { this.n = args.length; } }
class Base { constructor(x) { this.x = x; } }
class Sub extends Base { constructor(v) { super(...v); } }

function checkThrows(fn) {
  try {
    fn();
    return false;
  } catch (e) {
    return e instanceof TypeError;
  }
}

const results = [
  checkThrows(() => f(...5)),
  checkThrows(() => [...5]),
  checkThrows(() => [...null]),
  checkThrows(() => [...undefined]),
  checkThrows(() => Math.max(...null)),
  checkThrows(() => new C(...5)),
  checkThrows(() => new Sub(5)),
  checkThrows(() => f(...true)),
];

// Object spread ignores null/undefined/primitives and must NOT throw.
const obj = { ...5, ...null, ...undefined, a: 1 };

// Hot loop to exercise Cranelift JIT path for non-iterable spread.
let hotThrows = 0;
function callSpread(x) { return f(...x); }
for (let i = 0; i < 200; i++) {
  if (checkThrows(() => callSpread(5))) {
    hotThrows++;
  }
}

results.every(Boolean) && obj.a === 1 && Object.keys(obj).length === 1 && hotThrows === 200;
"#;
    assert_all_modes(script, "true")
}

#[test]
fn duplicate_private_field_throws_type_error() -> EcmaResult<()> {
    let script = r#"
class A {
  constructor(o) { return o; }
}
class B extends A {
  #z = 2;
  get z() { return this.#z; }
  static read(o) { return o.#z; }
}

function testOnce(o) {
  new B(o);
  let threw = false;
  try {
    new B(o);
  } catch (e) {
    threw = e instanceof TypeError;
  }
  return threw && B.read(o) === 2;
}

const o = {};
const basic = testOnce(o);

// Hot loop to exercise Cranelift JIT path for duplicate InitPrivate.
let hotOk = 0;
for (let i = 0; i < 200; i++) {
  if (testOnce({})) {
    hotOk++;
  }
}

// Dictionary-mode object duplicate private field init.
const dictObj = {};
for (let i = 0; i < 40; i++) {
  dictObj["p" + i] = i;
}
const dictOk = testOnce(dictObj);

basic && hotOk === 200 && dictOk;
"#;
    assert_all_modes(script, "true")
}

#[test]
fn duplicate_private_method_and_accessor_throw_type_error() -> EcmaResult<()> {
    let script = r#"
class A {
  constructor(o) { return o; }
}
class M extends A {
  #m() { return 7; }
  static call(o) { return o.#m(); }
}
class G extends A {
  get #v() { return 9; }
  set #v(x) {}
  static read(o) { return o.#v; }
}

const om = {};
new M(om);
let mThrew = false;
try {
  new M(om);
} catch (e) {
  mThrew = e instanceof TypeError;
}

const og = {};
new G(og);
let gThrew = false;
try {
  new G(og);
} catch (e) {
  gThrew = e instanceof TypeError;
}

mThrew && M.call(om) === 7 && gThrew && G.read(og) === 9;
"#;
    assert_all_modes(script, "true")
}
