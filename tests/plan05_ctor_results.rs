//! Integration tests for Plan 05 item D (constructor return value overrides / C4).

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

const CTOR_OVERRIDE_SCRIPT: &str = r#"
const obj = { ok: 1 };
const arr = [1, 2];
const fn_ = function () { return 1; };
const nat = Math.sin;
const re = /abc/;
const pr = Promise.resolve(1);
const map = new Map();
const set = new Set();
const ab = new ArrayBuffer(4);
const sab = new SharedArrayBuffer(4);
const dv = new DataView(ab);
const u8 = new Uint8Array(1);
const wm = new WeakMap();
const ws = new WeakSet();
const wr = new WeakRef({});
const fr = new FinalizationRegistry(() => {});
const px = new Proxy({}, {});
const gen = (function* () {})();
const iter = [][Symbol.iterator]();

const objKinds = [
  ["Object", obj],
  ["Array", arr],
  ["Function", fn_],
  ["NativeFn", nat],
  ["RegExp", re],
  ["Promise", pr],
  ["Map", map],
  ["Set", set],
  ["ArrayBuffer", ab],
  ["SharedArrayBuffer", sab],
  ["DataView", dv],
  ["TypedArray", u8],
  ["WeakMap", wm],
  ["WeakSet", ws],
  ["WeakRef", wr],
  ["FinalizationRegistry", fr],
  ["Proxy", px],
  ["Generator", gen],
  ["Iterator", iter],
];

const sym = Symbol("s");
const primKinds = [
  ["undefined", undefined],
  ["null", null],
  ["bool", true],
  ["number", 42],
  ["string", "str"],
  ["symbol", sym],
  ["bigint", 1n],
];

const N = 5000;
const out = [];

for (let k = 0; k < objKinds.length; k++) {
  const name = objKinds[k][0];
  const target = objKinds[k][1];
  function F() { this.tag = 1; return target; }
  class C { constructor() { this.tag = 1; return target; } }
  let bad = 0;
  for (let i = 0; i < N; i++) {
    if (new F() !== target) bad++;
    if (new C() !== target) bad++;
  }
  out.push(name + ":" + bad);
}

for (let k = 0; k < primKinds.length; k++) {
  const name = primKinds[k][0];
  const prim = primKinds[k][1];
  function F() { this.tag = 123; return prim; }
  class C { constructor() { this.tag = 123; return prim; } }
  let bad = 0;
  for (let i = 0; i < N; i++) {
    const a = new F();
    const b = new C();
    if (!(a instanceof F) || a.tag !== 123) bad++;
    if (!(b instanceof C) || b.tag !== 123) bad++;
  }
  out.push(name + ":" + bad);
}

out.join(",");
"#;

const EXPECTED_CTOR_OVERRIDE: &str = "Object:0,Array:0,Function:0,NativeFn:0,RegExp:0,Promise:0,Map:0,Set:0,ArrayBuffer:0,SharedArrayBuffer:0,DataView:0,TypedArray:0,WeakMap:0,WeakSet:0,WeakRef:0,FinalizationRegistry:0,Proxy:0,Generator:0,Iterator:0,undefined:0,null:0,bool:0,number:0,string:0,symbol:0,bigint:0";

#[test]
fn ctor_return_override_all_heap_kinds_and_primitives() -> EcmaResult<()> {
    for (mode, config) in modes() {
        let got = run_with_config(CTOR_OVERRIDE_SCRIPT, config)?;
        assert_eq!(got, EXPECTED_CTOR_OVERRIDE, "mode={mode}");
    }
    Ok(())
}

#[test]
fn class_ctor_returning_proxy_over_this() -> EcmaResult<()> {
    let source = r#"
class Obs {
  constructor() {
    this.v = 1;
    return new Proxy(this, { get: (t, k) => (k === "z" ? "trap" : t[k]) });
  }
}
let bad = 0;
for (let i = 0; i < 5000; i++) {
  if (new Obs().z !== "trap") bad++;
}
bad;
"#;
    for (mode, config) in modes() {
        let got = run_with_config(source, config)?;
        assert_eq!(got, "0", "mode={mode}");
    }
    Ok(())
}
