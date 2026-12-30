//! Guard regression tests for Plan 44 Part F: repeated class expression
//! construction (`emit_construct` Fast Path 1 for ES6 class constructors) and
//! `SetPropIc::Transition` across distinct `P.prototype` handles that share a
//! clean `Object.prototype` child shape.

#![cfg(feature = "jit")]
#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::{Realm, VmConfig};

#[derive(Clone, Copy, Debug)]
enum Mode {
    Interpreter,
    DefaultJit,
    SyncBaseline,
    SyncTier2,
    NoBaselineTier2,
}

impl Mode {
    const ALL: [Self; 5] = [
        Self::Interpreter,
        Self::DefaultJit,
        Self::SyncBaseline,
        Self::SyncTier2,
        Self::NoBaselineTier2,
    ];
}

fn run_and_capture(mode: Mode, source: &str) -> String {
    let config = match mode {
        Mode::Interpreter => VmConfig::default(),
        Mode::DefaultJit => VmConfig {
            baseline_threshold: 8,
            hot_threshold: 50,
            sync_jit: false,
            ..VmConfig::default()
        },
        Mode::SyncBaseline => VmConfig {
            baseline_threshold: 8,
            hot_threshold: u32::MAX,
            sync_jit: true,
            ..VmConfig::default()
        },
        Mode::SyncTier2 => VmConfig {
            baseline_threshold: 8,
            hot_threshold: 8,
            sync_jit: true,
            sync_tier2_budget_ns_per_sec: u64::MAX,
            ..VmConfig::default()
        },
        Mode::NoBaselineTier2 => VmConfig {
            baseline_threshold: u32::MAX,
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

fn assert_all_modes(name: &str, source: &str, expected: &str) {
    let interp = run_and_capture(Mode::Interpreter, source);
    assert_eq!(interp, expected, "[Interpreter] {name}");
    for mode in Mode::ALL.into_iter().skip(1) {
        let actual = run_and_capture(mode, source);
        assert_eq!(actual, expected, "[{mode:?}] {name}");
    }
}

#[test]
fn class_expr_distinct_prototypes() {
    let src = r#"
function make() {
    class P {
        constructor(a) {
            this.a = a;
            this.b = 1;
            this.c = null;
            this.d = [];
        }
    }
    return P;
}
var ctors = [];
var insts = [];
var sum = 0;
for (var r = 0; r < 60; r++) {
    var C = make();
    ctors.push(C);
    var last = null;
    for (var i = 0; i < 40; i++) {
        last = new C(i);
        sum += last.a + last.b;
    }
    insts.push(last);
}
var distinctProto = Object.getPrototypeOf(insts[0]) !== Object.getPrototypeOf(insts[59]);
var notCrossInst = !(insts[0] instanceof ctors[59]) && (insts[0] instanceof ctors[0]) && (insts[59] instanceof ctors[59]);
console.log(distinctProto + "," + notCrossInst + "," + sum);
"#;
    assert_all_modes("distinct_prototypes", src, "true,true,49200");
}

#[test]
fn class_expr_throwing_user_code() {
    let src = r#"
function make(shouldThrow) {
    class P {
        constructor(a) {
            this.a = a;
            this.b = 1;
            if (shouldThrow && a === 2) throw new Error("ctor_boom");
            this.c = null;
            this.d = [];
        }
    }
    return P;
}
// Warm up first
var sum = 0;
for (var r = 0; r < 30; r++) {
    var C = make(false);
    for (var i = 0; i < 20; i++) sum += new C(i).a;
}
// 1. Constructor throws
var ctorErr = "none";
try {
    var C1 = make(true);
    for (var i = 0; i < 5; i++) new C1(i);
} catch (e) {
    ctorErr = e.message;
}
// 2. Setter on P.prototype throws
var protoSetErr = "none";
var C2 = make(false);
Object.defineProperty(C2.prototype, "a", {
    set() { throw new Error("proto_set_boom"); },
    configurable: true,
});
try {
    new C2(10);
} catch (e) {
    protoSetErr = e.message;
}
// 3. Setter on Object.prototype throws
var objProtoSetErr = "none";
Object.defineProperty(Object.prototype, "b", {
    set() { throw new Error("obj_proto_set_boom"); },
    configurable: true,
});
try {
    var C3 = make(false);
    new C3(10);
} catch (e) {
    objProtoSetErr = e.message;
} finally {
    delete Object.prototype.b;
}
// Post-cleanup execution still works
var C4 = make(false);
var ok = new C4(7);
console.log(sum + "," + ctorErr + "," + protoSetErr + "," + objProtoSetErr + "," + ok.a + "," + ok.b);
"#;
    assert_all_modes(
        "throwing_user_code",
        src,
        "5700,ctor_boom,proto_set_boom,obj_proto_set_boom,7,1",
    );
}

#[test]
fn class_expr_changed_prototype() {
    let src = r#"
function make() {
    class P {
        constructor(a) {
            this.a = a;
            this.b = 1;
            this.c = null;
            this.d = [];
        }
    }
    return P;
}
// Warm up
var sum = 0;
for (var r = 0; r < 30; r++) {
    var C = make();
    for (var i = 0; i < 20; i++) sum += new C(i).a;
}
// 1. Define setter on P.prototype
var C1 = make();
var captured = 0;
Object.defineProperty(C1.prototype, "a", {
    set(v) { captured = v * 2; },
    configurable: true,
});
var i1 = new C1(21);
// 2. Define non-writable property on P.prototype (class ctor is strict mode -> TypeError)
var C2 = make();
Object.defineProperty(C2.prototype, "c", { value: 99, writable: false, configurable: true });
var roProtoErr = "none";
try {
    new C2(1);
} catch (e) {
    roProtoErr = e.name;
}
// 3. Object.setPrototypeOf(P.prototype, parentWithSetter)
var C3 = make();
var parentCaptured = 0;
var parent = {};
Object.defineProperty(parent, "d", {
    set(v) { parentCaptured = Array.isArray(v) ? 123 : -1; },
    configurable: true,
});
Object.setPrototypeOf(C3.prototype, parent);
var i3 = new C3(5);
// 4. Define non-writable property on Object.prototype
var objRoErr = "none";
Object.defineProperty(Object.prototype, "b", { value: 42, writable: false, configurable: true });
try {
    var C4 = make();
    new C4(5);
} catch (e) {
    objRoErr = e.name;
} finally {
    delete Object.prototype.b;
}
// Ensure unaffected class expression still creates own properties properly
var C5 = make();
var i5 = new C5(9);
console.log(
    sum + "," + captured + "," + Object.prototype.hasOwnProperty.call(i1, "a") + "," +
    roProtoErr + "," + parentCaptured + "," + Object.prototype.hasOwnProperty.call(i3, "d") + "," +
    objRoErr + "," + i5.a + "," + i5.b
);
"#;
    assert_all_modes(
        "changed_prototype",
        src,
        "5700,42,false,TypeError,123,false,TypeError,9,1",
    );
}

#[test]
fn class_expr_proxy_guards() {
    let src = r#"
function make() {
    class P {
        constructor(a) {
            this.a = a;
            this.b = 1;
            this.c = null;
            this.d = [];
        }
    }
    return P;
}
// Warm up
var sum = 0;
for (var r = 0; r < 30; r++) {
    var C = make();
    for (var i = 0; i < 20; i++) sum += new C(i).a;
}
// 1. Proxy in P.prototype's prototype chain
var C1 = make();
var sets = [];
var pxParent = new Proxy({}, {
    set(t, k, v, recv) {
        sets.push(String(k));
        return Reflect.set(t, k, v, recv);
    }
});
Object.setPrototypeOf(C1.prototype, pxParent);
var i1 = new C1(11);
// 2. Proxy wrapping constructor
var C2 = make();
var constructed = 0;
var PxCtor = new Proxy(C2, {
    construct(target, args, nt) {
        constructed++;
        return Reflect.construct(target, args, nt);
    }
});
var i2 = new PxCtor(22);
console.log(sum + "," + sets.join("|") + "," + i1.a + "," + constructed + "," + i2.a);
"#;
    assert_all_modes("proxy_guards", src, "5700,a|b|c|d,11,1,22");
}

#[test]
fn class_expr_16000_keys() {
    let src = r#"
function make() {
    class P {
        constructor(a) {
            this.a = a;
            this.b = 1;
            this.c = null;
            this.d = [];
        }
    }
    return P;
}
var sum = 0;
for (var r = 0; r < 25; r++) {
    var C = make();
    for (var i = 0; i < 20; i++) sum += new C(i).a;
}
var BigC = make();
var inst = new BigC(7);
for (var k = 0; k < 16000; k++) {
    inst["k" + k] = k;
}
// Also verify fresh instance of another class expression still works after 16k keys
var AfterC = make();
var after = new AfterC(13);
console.log(
    sum + "," + inst.a + "," + inst.k0 + "," + inst.k7999 + "," + inst.k15999 + "," +
    Object.keys(inst).length + "," + after.a + "," + after.b
);
"#;
    assert_all_modes("16000_keys", src, "4750,7,0,7999,15999,16004,13,1");
}
