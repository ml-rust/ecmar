//! Integration tests for Plan 10c Item 2 (`new.target` in class field initializers and static blocks).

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

fn assert_syntax_error(script: &str) -> EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig::default())?;
    match realm.eval(script) {
        Err(EcmaError::SyntaxError(_)) => Ok(()),
        Err(other) => Err(EcmaError::TypeError(format!(
            "expected SyntaxError for {script:?}, got {other:?}"
        ))),
        Ok(val) => Err(EcmaError::TypeError(format!(
            "expected SyntaxError for {script:?}, got value {}",
            realm.format_value(val)
        ))),
    }
}

#[test]
fn new_target_in_instance_and_private_fields() -> EcmaResult<()> {
    let script = r#"
class A {
  t = new.target;
  u = () => new.target;
  #p = new.target;
  #pu = () => new.target;
  getP() { return this.#p; }
  getPU() { return this.#pu(); }
}

class B extends A {
  constructor() {
    super();
    this.ctorNT = new.target;
  }
  bt = new.target;
  bu = () => new.target;
}

const a = new A();
const b = new B();
let ok = true;
for (let i = 0; i < 80; i++) {
  const ai = new A();
  const bi = new B();
  if (
    ai.t !== undefined ||
    ai.u() !== undefined ||
    ai.getP() !== undefined ||
    ai.getPU() !== undefined ||
    bi.t !== undefined ||
    bi.u() !== undefined ||
    bi.getP() !== undefined ||
    bi.getPU() !== undefined ||
    bi.bt !== undefined ||
    bi.bu() !== undefined ||
    bi.ctorNT !== B
  ) {
    ok = false;
  }
}
[
  ok,
  a.t === undefined,
  a.u() === undefined,
  a.getP() === undefined,
  a.getPU() === undefined,
  b.t === undefined,
  b.u() === undefined,
  b.bt === undefined,
  b.bu() === undefined,
  b.ctorNT === B,
].join(",");
"#;
    assert_all_modes(script, "true,true,true,true,true,true,true,true,true,true")
}

#[test]
fn new_target_in_static_fields_and_blocks() -> EcmaResult<()> {
    let script = r#"
class A {
  static t = new.target;
  static u = () => new.target;
  static #p = new.target;
  static getP() { return this.#p; }
  static {
    this.bt = new.target;
    this.bu = () => new.target;
  }
}

class B extends A {}

let ok = true;
for (let i = 0; i < 80; i++) {
  if (
    A.t !== undefined ||
    A.u() !== undefined ||
    A.getP() !== undefined ||
    A.bt !== undefined ||
    A.bu() !== undefined ||
    B.t !== undefined ||
    B.u() !== undefined ||
    B.bt !== undefined ||
    B.bu() !== undefined
  ) {
    ok = false;
  }
}
[
  ok,
  A.t === undefined,
  A.u() === undefined,
  A.getP() === undefined,
  A.bt === undefined,
  A.bu() === undefined,
].join(",");
"#;
    assert_all_modes(script, "true,true,true,true,true,true")
}

#[test]
fn new_target_via_direct_eval_in_fields_and_static_blocks() -> EcmaResult<()> {
    let script = r#"
class A {
  t = eval("new.target");
  u = () => eval("new.target");
  static st = eval("new.target");
  static su = () => eval("new.target");
  static {
    this.bt = eval("new.target");
    this.bu = () => eval("new.target");
  }
}

class B extends A {
  constructor() {
    super();
    this.ctorNT = eval("new.target");
  }
}

let ok = true;
for (let i = 0; i < 80; i++) {
  const ai = new A();
  const bi = new B();
  if (
    ai.t !== undefined ||
    ai.u() !== undefined ||
    bi.t !== undefined ||
    bi.u() !== undefined ||
    bi.ctorNT !== B
  ) {
    ok = false;
  }
}
[
  ok,
  A.st === undefined,
  A.su() === undefined,
  A.bt === undefined,
  A.bu() === undefined,
].join(",");
"#;
    assert_all_modes(script, "true,true,true,true,true")
}

#[test]
fn new_target_computed_key_and_extends_and_inner_fn() -> EcmaResult<()> {
    let script = r#"
function make() {
  class A {
    [new.target === undefined ? "plain" : "ctor"] = new.target;
    inner = function () { return new.target; };
    nested = class extends (new.target === undefined ? Object : Array) {};
  }
  return A;
}

const Plain = make();
const Ctor = new make();
const p = new Plain();
const c = new Ctor();
class Sub {}
[
  p.plain === undefined,
  c.ctor === undefined,
  p.inner() === undefined,
  new p.inner() === p.inner,
  p.nested.prototype instanceof Object,
  !(c.nested.prototype instanceof Array),
  c.nested.prototype instanceof Object,
  (function () { class X extends Sub { t = new.target; } return new X().t === undefined; })(),
].join(",");
"#;
    assert_all_modes(script, "true,true,true,true,true,true,true,true")
}

#[test]
fn new_target_syntax_errors_preserved() -> EcmaResult<()> {
    assert_syntax_error("new.target;")?;
    assert_syntax_error("class A { [new.target] = 1; }")?;
    assert_syntax_error("class A { [new.target]() {} }")?;
    assert_syntax_error("class A extends new.target {}")?;
    Ok(())
}
