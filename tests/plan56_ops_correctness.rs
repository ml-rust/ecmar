//! Correctness tests for Plan 56 Part C: `Object.assign` and `Proxy` `get`
//! fast paths and semantic edge cases.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::{Realm, VmConfig};

#[derive(Clone, Copy, Debug)]
enum Mode {
    Interpreter,
    DefaultJit,
    SyncBaseline,
    SyncTier2,
}

impl Mode {
    const ALL: [Self; 4] = [
        Self::Interpreter,
        Self::DefaultJit,
        Self::SyncBaseline,
        Self::SyncTier2,
    ];
}

fn run_and_capture(mode: Mode, source: &str) -> String {
    let config = match mode {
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
    };
    let mut realm = Realm::with_config(config).expect("failed to create realm");
    if matches!(mode, Mode::Interpreter) {
        realm.set_jit_enabled(false);
    }
    realm.eval(source).expect("eval failed");
    realm
        .console_output()
        .iter()
        .map(|entry| entry.message.as_str())
        .collect::<Vec<_>>()
        .join("\n")
}

fn assert_all_modes(source: &str, expected: &str) {
    for mode in Mode::ALL {
        let actual = run_and_capture(mode, source);
        assert_eq!(actual, expected, "mismatch in mode {mode:?}");
    }
}

#[test]
fn object_assign_plain_and_multi_source() {
    let script = r#"
const a = { x: 1, y: 2 };
const b = { y: 3, z: 4 };
const empty = {};
let res;
for (let i = 0; i < 40; i++) {
  res = Object.assign({}, a, empty, b);
}
console.log(res.x, res.y, res.z, Object.keys(res).join(","));

// More than 8 properties (exceeds stack buffer in fast path)
const bigA = { p0: 0, p1: 1, p2: 2, p3: 3, p4: 4 };
const bigB = { p4: 40, p5: 5, p6: 6, p7: 7, p8: 8, p9: 9, p10: 10, p11: 11, p12: 12 };
const big = Object.assign({}, bigA, bigB);
console.log(big.p0, big.p4, big.p8, big.p12, Object.keys(big).length);

// Deleted properties on source and target
const delSrc = { a: 1, b: 2, c: 3 };
delete delSrc.b;
const delTarget = { b: 99, d: 4 };
delete delTarget.d;
const delOut = Object.assign(delTarget, delSrc);
console.log("b" in delOut, delOut.a, delOut.b, delOut.c, "d" in delOut);

// Null/undefined sources skipped; null/undefined target throws
const skip = Object.assign({ a: 1 }, null, undefined, { b: 2 });
console.log(skip.a, skip.b);
for (const bad of [null, undefined]) {
  try {
    Object.assign(bad, { a: 1 });
    console.log("no-throw");
  } catch (e) {
    console.log(e.name);
  }
}

// String source
const strOut = Object.assign({}, "ab");
console.log(strOut[0], strOut[1], strOut.length);

// Mapped arguments object after parameter mutation
function mapped(x, y) {
  x = 42;
  return Object.assign({}, arguments);
}
const argOut = mapped(1, 2);
console.log(argOut[0], argOut[1]);
"#;
    assert_all_modes(
        script,
        "\
1 3 4 x,y,z
0 40 8 12 13
true 1 99 3 false
1 2
TypeError
TypeError
a b undefined
42 2",
    );
}

#[test]
fn object_assign_getters_setters_and_frozen() {
    let script = r#"
// Getter mutating and deleting later key on source
const src = {
  get a() {
    delete this.b;
    this.c = 99;
    return 1;
  },
  b: 2,
};
const out = Object.assign({}, src);
console.log(out.a, "b" in out, "c" in out);

// Throwing getter stops assignment
const throwing = {
  ok: 1,
  get boom() { throw new RangeError("getter boom"); },
  never: 2,
};
const tgt = {};
try {
  Object.assign(tgt, throwing);
  console.log("no-throw");
} catch (e) {
  console.log(e.name, e.message, tgt.ok, "never" in tgt);
}

// Setter on target and prototype
const log = [];
const proto = {
  set p(v) { log.push("proto:" + v); },
};
const withProto = Object.create(proto);
Object.defineProperty(withProto, "own", {
  set(v) { log.push("own:" + v); },
  enumerable: true,
  configurable: true,
});
Object.assign(withProto, { p: 1, own: 2 });
console.log(log.join(","));

// Getter-only property on target throws TypeError
const getterOnly = Object.defineProperty({}, "x", {
  get() { return 1; },
  enumerable: true,
  configurable: true,
});
try {
  Object.assign(getterOnly, { x: 2 });
  console.log("no-throw");
} catch (e) {
  console.log(e.name);
}

// Frozen, sealed, non-extensible targets
const frozen = Object.freeze({ a: 1 });
try {
  Object.assign(frozen, { a: 2 });
  console.log("frozen-existing:no-throw");
} catch (e) {
  console.log("frozen-existing:" + e.name, frozen.a);
}
try {
  Object.assign(frozen, { b: 2 });
  console.log("frozen-new:no-throw");
} catch (e) {
  console.log("frozen-new:" + e.name);
}

const sealed = Object.seal({ a: 1 });
Object.assign(sealed, { a: 5 });
console.log("sealed-existing:" + sealed.a);
try {
  Object.assign(sealed, { b: 2 });
  console.log("sealed-new:no-throw");
} catch (e) {
  console.log("sealed-new:" + e.name);
}

const nonExt = Object.preventExtensions({ a: 1 });
Object.assign(nonExt, { a: 7 });
console.log("nonext-existing:" + nonExt.a);
try {
  Object.assign(nonExt, { b: 2 });
  console.log("nonext-new:no-throw");
} catch (e) {
  console.log("nonext-new:" + e.name);
}
"#;
    assert_all_modes(
        script,
        "\
1 false false
RangeError getter boom 1 false
proto:1,own:2
TypeError
frozen-existing:TypeError 1
frozen-new:TypeError
sealed-existing:5
sealed-new:TypeError
nonext-existing:7
nonext-new:TypeError",
    );
}

#[test]
fn object_assign_keys_and_proto_mutations() {
    let script = r#"
// Non-enumerable properties skipped
const ne = { a: 1 };
Object.defineProperty(ne, "hidden", { value: 99, enumerable: false });
const neOut = Object.assign({}, ne);
console.log(neOut.a, "hidden" in neOut);

// Symbol keys: enumerable copied, non-enumerable skipped
const sEnum = Symbol("e");
const sHidden = Symbol("h");
const symSrc = { [sEnum]: "yes" };
Object.defineProperty(symSrc, sHidden, { value: "no", enumerable: false });
const symOut = Object.assign({}, symSrc);
console.log(symOut[sEnum], sHidden in symOut);

// Array-index keys and sparse array holes
const arr = [];
arr[2] = "two";
arr[0] = "zero";
const arrOut = Object.assign({}, arr);
console.log(Object.keys(arrOut).join(","), arrOut[0], 1 in arrOut, arrOut[2]);

// __proto__ own data property invokes Object.prototype.__proto__ setter
const protoSrc = JSON.parse('{"__proto__":{"inherited":123},"own":4}');
const protoOut = Object.assign({}, protoSrc);
console.log(protoOut.own, protoOut.inherited, Object.hasOwn(protoOut, "__proto__"));

// Replaced Object.prototype with a setter
const savedDesc = Object.getOwnPropertyDescriptor(Object.prototype, "plan56Setter");
Object.defineProperty(Object.prototype, "plan56Setter", {
  set(v) { this._caught = v * 2; },
  configurable: true,
});
try {
  const sOut = Object.assign({}, { plan56Setter: 21 });
  console.log(sOut._caught, Object.hasOwn(sOut, "plan56Setter"));
} finally {
  if (savedDesc) {
    Object.defineProperty(Object.prototype, "plan56Setter", savedDesc);
  } else {
    delete Object.prototype.plan56Setter;
  }
}

// Target with replaced prototype via setPrototypeOf
const targetWithProto = { x: 1 };
const setterLog = [];
Object.setPrototypeOf(targetWithProto, {
  set y(v) { setterLog.push(v); },
});
Object.assign(targetWithProto, { x: 2, y: 3 });
console.log(targetWithProto.x, setterLog.join(","), Object.hasOwn(targetWithProto, "y"));
"#;
    assert_all_modes(
        script,
        "\
1 false
yes false
0,2 zero false two
4 123 false
42 false
2 3 false",
    );

    // Separate realm so freezing Object.prototype does not pollute anything else
    let frozen_proto_script = r#"
Object.prototype.roProp = 10;
Object.freeze(Object.prototype);
try {
  Object.assign({}, { roProp: 20 });
  console.log("no-throw");
} catch (e) {
  console.log(e.name);
}
"#;
    assert_all_modes(frozen_proto_script, "TypeError");
}

#[test]
fn object_assign_proxy_source_target_and_revoked() {
    let script = r#"
// Proxy as source
const srcLog = [];
const srcProxy = new Proxy(
  { a: 1, b: 2 },
  {
    ownKeys(t) { srcLog.push("ownKeys"); return Reflect.ownKeys(t); },
    getOwnPropertyDescriptor(t, k) {
      srcLog.push("desc:" + String(k));
      return Reflect.getOwnPropertyDescriptor(t, k);
    },
    get(t, k, r) {
      srcLog.push("get:" + String(k));
      return Reflect.get(t, k, r) * 10;
    },
  }
);
const fromProxy = Object.assign({}, srcProxy);
console.log(fromProxy.a, fromProxy.b, srcLog.join(","));

// Proxy as source that throws
const throwingProxy = new Proxy({ a: 1 }, {
  get() { throw new Error("proxy-get-boom"); },
});
try {
  Object.assign({}, throwingProxy);
  console.log("no-throw");
} catch (e) {
  console.log(e.name, e.message);
}

// Proxy as target
const setLog = [];
const tgtProxy = new Proxy({}, {
  set(t, k, v, r) {
    setLog.push(String(k) + "=" + v);
    return Reflect.set(t, k, v, r);
  },
});
Object.assign(tgtProxy, { x: 3, y: 4 });
console.log(setLog.join(","), tgtProxy.x, tgtProxy.y);

// Revoked Proxy as source and target
const rev = Proxy.revocable({ a: 1 }, {});
rev.revoke();
try {
  Object.assign({}, rev.proxy);
  console.log("src-no-throw");
} catch (e) {
  console.log("src:" + e.name);
}
try {
  Object.assign(rev.proxy, { a: 1 });
  console.log("tgt-no-throw");
} catch (e) {
  console.log("tgt:" + e.name);
}
"#;
    assert_all_modes(
        script,
        "\
10 20 ownKeys,desc:a,get:a,desc:b,get:b
Error proxy-get-boom
x=3,y=4 3 4
src:TypeError
tgt:TypeError",
    );
}

#[test]
fn proxy_get_traps_forwarding_and_prototypes() {
    let script = r#"
// Plain handler own data get trap with dot, string, symbol, int keys
const sym = Symbol("s");
const target = { a: 10, 0: "zero", [sym]: "symval" };
const p = new Proxy(target, {
  get(t, k, r) {
    if (k === "missing") return "fallback";
    return t[k];
  },
});
let sum = 0;
for (let i = 0; i < 40; i++) {
  sum += p.a;
}
console.log(sum, p["a"], p[0], p[sym], p.missing, p[new String("a")]);

// Forwarding proxy (empty handler) and null-prototype handler
const fwd = new Proxy({ x: 5, y: 6 }, {});
const nullHandler = new Proxy({ x: 7, y: 8 }, Object.create(null));
let fsum = 0;
for (let i = 0; i < 40; i++) {
  fsum += fwd.x + nullHandler.y;
}
console.log(fsum, fwd.y, nullHandler.x, fwd.absent);

// Handler with get trap on prototype
const handlerProto = {
  get(t, k) { return "proto:" + String(k); },
};
const hp = new Proxy({ x: 1 }, Object.create(handlerProto));
console.log(hp.x, hp.y);

// Handler is itself a Proxy
const metaHandler = new Proxy({}, {
  get(t, trapName) {
    if (trapName === "get") {
      return (innerT, k) => "meta:" + String(k);
    }
    return undefined;
  },
});
const mp = new Proxy({ a: 1 }, metaHandler);
console.log(mp.a);

// Nested Proxy target
const inner = new Proxy({ v: 1 }, { get(t, k) { return t[k] + 10; } });
const outer = new Proxy(inner, {});
console.log(outer.v);

// Target getter receives Proxy as receiver
const getterTarget = {
  val: 33,
  get selfVal() { return this === gp ? this.val * 2 : -1; },
};
const gp = new Proxy(getterTarget, {});
console.log(gp.selfVal);

// Deleted property on target
const delTarget = { a: 1, b: 2 };
delete delTarget.a;
const dp = new Proxy(delTarget, {});
console.log(dp.a, dp.b);

// Object.prototype mutated with a get trap
const hadGet = Object.getOwnPropertyDescriptor(Object.prototype, "get");
Object.prototype.get = function(t, k) { return "op:" + String(k); };
try {
  const opProxy = new Proxy({ a: 1 }, {});
  console.log(opProxy.a);
} finally {
  if (hadGet) {
    Object.defineProperty(Object.prototype, "get", hadGet);
  } else {
    delete Object.prototype.get;
  }
}

// Throwing get trap
const throwP = new Proxy({}, {
  get() { throw new URIError("trap boom"); },
});
try {
  void throwP.x;
  console.log("no-throw");
} catch (e) {
  console.log(e.name, e.message);
}

// Non-callable get trap throws TypeError
const badTrap = new Proxy({}, { get: 123 });
try {
  void badTrap.x;
  console.log("no-throw");
} catch (e) {
  console.log(e.name);
}

// Null / undefined get trap forwards
const nullTrap = new Proxy({ a: 4 }, { get: null });
const undefTrap = new Proxy({ a: 5 }, { get: undefined });
console.log(nullTrap.a, undefTrap.a);

// Revoked Proxy throws TypeError
const rev = Proxy.revocable({ a: 1 }, { get() { return 2; } });
rev.revoke();
try {
  void rev.proxy.a;
  console.log("no-throw");
} catch (e) {
  console.log(e.name);
}
"#;
    assert_all_modes(
        script,
        "\
400 10 zero symval fallback 10
520 6 7 undefined
proto:x proto:y
meta:a
11
66
undefined 2
op:a
URIError trap boom
TypeError
4 5
TypeError",
    );
}

#[test]
fn proxy_get_invariants() {
    let script = r#"
function check(name, fn) {
  try {
    console.log(name + ":" + String(fn()));
  } catch (e) {
    console.log(name + ":" + e.name);
  }
}

// Non-configurable, non-writable data property must return SameValue
const t1 = {};
Object.defineProperty(t1, "fixed", { value: 42, writable: false, configurable: false });
Object.defineProperty(t1, "nan", { value: NaN, writable: false, configurable: false });
Object.defineProperty(t1, "negZero", { value: -0, writable: false, configurable: false });
const p1 = new Proxy(t1, {
  get(t, k) {
    if (k === "fixed") return 42;
    if (k === "nan") return NaN;
    if (k === "negZero") return 0; // violates SameValue(-0, +0)
    return "dynamic"; // absent property with dynamic key
  },
});
check("fixed-ok", () => p1.fixed);
check("nan-ok", () => p1.nan);
check("negZero-fail", () => p1.negZero);
check("absent-dynamic", () => p1["unseen_" + "key"]);

const p1Bad = new Proxy(t1, { get() { return 99; } });
check("fixed-fail", () => p1Bad.fixed);

// Non-configurable accessor without getter must return undefined
const t2 = {};
Object.defineProperty(t2, "setOnly", { set() {}, configurable: false });
const p2Ok = new Proxy(t2, { get() { return undefined; } });
const p2Bad = new Proxy(t2, { get() { return 1; } });
check("setOnly-ok", () => p2Ok.setOnly);
check("setOnly-fail", () => p2Bad.setOnly);

// Non-configurable writable data property may return any value
const t3 = {};
Object.defineProperty(t3, "w", { value: 1, writable: true, configurable: false });
const p3 = new Proxy(t3, { get() { return 2; } });
check("nc-writable", () => p3.w);

// Configurable non-writable data property may return any value
const t4 = {};
Object.defineProperty(t4, "c", { value: 1, writable: false, configurable: true });
const p4 = new Proxy(t4, { get() { return 2; } });
check("c-readonly", () => p4.c);

// Frozen target enforces invariant even though shape flags are unchanged
const t5 = Object.freeze({ x: 10 });
const p5Ok = new Proxy(t5, { get() { return 10; } });
const p5Bad = new Proxy(t5, { get() { return 11; } });
check("frozen-ok", () => p5Ok.x);
check("frozen-fail", () => p5Bad.x);
"#;
    assert_all_modes(
        script,
        "\
fixed-ok:42
nan-ok:NaN
negZero-fail:TypeError
absent-dynamic:dynamic
fixed-fail:TypeError
setOnly-ok:undefined
setOnly-fail:TypeError
nc-writable:2
c-readonly:2
frozen-ok:10
frozen-fail:TypeError",
    );
}
