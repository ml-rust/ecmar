//! Integration tests for Plan 05 item I (function holders / S3).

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
fn replace_function_prototype_call_while_hot() -> EcmaResult<()> {
    let script = r#"
function f(a, b) { return this.x + a + b; }
const origCall = Function.prototype.call;
const origApply = Function.prototype.apply;
const obj = { x: 10 };
let sum = 0;
let sameRead = true;
for (let i = 0; i < 400; i++) {
  if (i === 200) {
    Function.prototype.call = function(t, a, b) {
      return origApply.apply(this, [t, [a, b]]) + 100;
    };
  }
  const c = f.call;
  if (i < 200 && c !== origCall) sameRead = false;
  if (i >= 200 && c === origCall) sameRead = false;
  sum += f.call(obj, 1, 2);
}
Function.prototype.call = origCall;
sameRead + ":" + sum;
"#;
    assert_all_modes(script, "true:25200")
}

#[test]
fn add_own_call_on_function_while_hot() -> EcmaResult<()> {
    let script = r#"
function f(a, b) { return this.x + a + b; }
const obj = { x: 10 };
let sum = 0;
for (let i = 0; i < 400; i++) {
  if (i === 200) {
    f.call = function(_t, a, b) { return 1000 + a + b; };
  }
  sum += f.call(obj, 1, 2);
}
String(sum);
"#;
    assert_all_modes(script, "203200")
}

#[test]
fn change_parent_static_method_while_hot() -> EcmaResult<()> {
    let script = r#"
class Base { static stat(n) { return n + 1; } }
class Sub extends Base {}
let sum = 0;
for (let i = 0; i < 400; i++) {
  if (i === 200) {
    Base.stat = function(n) { return n + 100; };
  }
  sum += Sub.stat(i);
}
String(sum);
"#;
    assert_all_modes(script, "100000")
}

#[test]
fn delete_parent_static_method_while_hot() -> EcmaResult<()> {
    let script = r#"
class Base { static stat() { return 7; } }
class Sub extends Base {}
let before = 0;
let after = 0;
for (let i = 0; i < 400; i++) {
  if (i === 200) {
    delete Base.stat;
  }
  const fn = Sub.stat;
  if (i < 200) {
    before += fn();
  } else if (fn === undefined) {
    after += 1;
  }
}
before + ":" + after;
"#;
    assert_all_modes(script, "1400:200")
}

#[test]
fn set_prototype_of_subclass_while_hot() -> EcmaResult<()> {
    let script = r#"
class Base { static stat(n) { return n + 1; } }
class Other { static stat(n) { return n * 2; } }
class Sub extends Base {}
let sum = 0;
for (let i = 0; i < 400; i++) {
  if (i === 200) {
    Object.setPrototypeOf(Sub, Other);
  }
  sum += Sub.stat(i);
}
String(sum);
"#;
    assert_all_modes(script, "139900")
}
