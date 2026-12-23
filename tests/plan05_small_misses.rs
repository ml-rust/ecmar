//! Integration tests for Plan 05 item J (small-function destructuring and `super.m()` IC / S4).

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
                baseline_threshold: u32::MAX,
                hot_threshold: 8,
                jit_loop_free_threshold: 8,
                sync_jit: true,
                ..VmConfig::default()
            },
        ),
    ]
}

fn assert_all_modes(source: &str, expected: &str) -> EcmaResult<()> {
    for (name, config) in modes() {
        let got = run_with_config(source, config)?;
        assert_eq!(got, expected, "mode={name}");
    }
    Ok(())
}

#[test]
fn destructure_in_small_fn_dense_sparse_and_custom_iterator() -> EcmaResult<()> {
    let dense = r#"
function destrDense(a) { const [x, y] = a; return x + y; }
let s1 = 0;
const d = [1, 2];
for (let i = 0; i < 300; i++) s1 += destrDense(d);
s1;
"#;
    assert_all_modes(dense, "900")?;

    let sparse = r#"
function destrSparse(a) { const [x, y] = a; return String(x) + ":" + String(y); }
const sp = [1, , 3];
let last = "";
for (let i = 0; i < 300; i++) last = destrSparse(sp);
Array.prototype[1] = 42;
const afterProto = destrSparse(sp);
delete Array.prototype[1];
last + "|" + afterProto;
"#;
    assert_all_modes(sparse, "1:undefined|1:42")?;

    let custom_iter = r#"
function destrIter(a) { const [x, y] = a; return x * 10 + y; }
const arr = [1, 2];
let s3a = 0;
for (let i = 0; i < 200; i++) s3a += destrIter(arr);
Object.defineProperty(arr, Symbol.iterator, {
  value: function*() { yield 7; yield 9; },
  configurable: true
});
let s3b = 0;
for (let i = 0; i < 200; i++) s3b += destrIter(arr);
s3a + "|" + s3b;
"#;
    assert_all_modes(custom_iter, "2400|15800")?;
    Ok(())
}

#[test]
fn super_m_ic_invalidates_on_mutate() -> EcmaResult<()> {
    let script = r#"
class Base { m() { return 1; } }
class Sub extends Base { m() { return super.m(); } }
const q = new Sub();
let sum = 0;
for (let i = 0; i < 400; i++) {
  if (i === 200) Base.prototype.m = () => 5;
  sum += q.m();
}
sum;
"#;
    assert_all_modes(script, "1200")
}

#[test]
fn super_m_ic_invalidates_on_set_prototype_of() -> EcmaResult<()> {
    let script = r#"
class Base { m() { return 2; } }
class Sub extends Base { m() { return super.m(); } }
const Other = { m() { return 11; } };
const q = new Sub();
let sum = 0;
for (let i = 0; i < 400; i++) {
  if (i === 200) Object.setPrototypeOf(Sub.prototype, Other);
  sum += q.m();
}
sum;
"#;
    assert_all_modes(script, "2600")
}

#[test]
fn super_m_ic_invalidates_on_getter_replacement_preserving_receiver() -> EcmaResult<()> {
    let script = r#"
class Base { m() { return 3; } }
class Sub extends Base {
  constructor(v) { super(); this.v = v; }
  m() { return super.m(); }
}
const q = new Sub(7);
let sum = 0;
let recvOk = true;
for (let i = 0; i < 400; i++) {
  if (i === 200) {
    Object.defineProperty(Base.prototype, "m", {
      get() {
        if (this !== q) recvOk = false;
        const self = this;
        return function() { return self.v; };
      },
      configurable: true
    });
  }
  sum += q.m();
}
sum + ":" + recvOk;
"#;
    assert_all_modes(script, "2000:true")
}

#[test]
fn super_m_ic_invalidates_on_delete() -> EcmaResult<()> {
    let script = r#"
class Base { m() { return 4; } }
class Sub extends Base {
  m() {
    const f = super.m;
    return f ? f.call(this) : -1;
  }
}
const q = new Sub();
let sum = 0;
for (let i = 0; i < 400; i++) {
  if (i === 200) delete Base.prototype.m;
  sum += q.m();
}
sum;
"#;
    assert_all_modes(script, "600")
}
