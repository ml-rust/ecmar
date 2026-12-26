//! Plan 28 Part F tests: private method/field inlining, `super` calls (1 & 3 classes),
//! cache/guard invalidation attacks, and fast leaf `jit_push_try` / `jit_pop_try`.
#![cfg(feature = "jit")]
#![allow(clippy::expect_used, clippy::panic)]

use ecmar::{JsValue, Realm, VmConfig};

fn configs() -> [(&'static str, VmConfig); 4] {
    [
        ("default", VmConfig::default()),
        (
            "NOJIT",
            VmConfig {
                baseline_threshold: u32::MAX,
                hot_threshold: u32::MAX,
                ..VmConfig::default()
            },
        ),
        (
            "BASE=1",
            VmConfig {
                baseline_threshold: 10,
                hot_threshold: u32::MAX,
                sync_jit: true,
                ..VmConfig::default()
            },
        ),
        (
            "SYNC=1",
            VmConfig {
                baseline_threshold: 10,
                hot_threshold: 40,
                sync_jit: true,
                ..VmConfig::default()
            },
        ),
    ]
}

fn eval_int(src: &str, cfg: VmConfig, label: &str) -> i32 {
    let mut realm = Realm::with_config(cfg).expect("realm init");
    let val: JsValue = realm.eval(src).unwrap_or_else(|e| panic!("{label}: {e:?}"));
    val.as_int()
        .unwrap_or_else(|| panic!("{label}: expected int, got {val:?}"))
}

#[test]
fn private_members_and_super_calls_match_across_modes() {
    let src = r#"
class A {
    #s = 1;
    #h = 0;
    p = 1;
    constructor(s) { this.#s = s; }
    #m(delta) { this.#h = (this.#h + delta) | 0; return this.#h; }
    rd() { return this.#s; }
    wr() { this.#h = (this.#h + 1) | 0; }
    callM(delta) { return this.#m(delta); }
    area() { return this.#s; }
    hasS(o) { return #s in o; }
}
class B extends A { area() { return super.area() + 1; } }
class C extends A { area() { return super.area() + 2; } }
class D extends B { #f = 6; area() { return super.area() + this.#f; } }

const arrA = [];
const arrB = [];
const arrD = [];
for (let i = 0; i < 60; i++) {
    arrA.push(new A(i % 10));
    arrB.push(new B(i % 10));
    arrD.push(i % 3 === 0 ? new B(i % 10) : i % 3 === 1 ? new C(i % 10) : new D(i % 10));
}

let sum = 0;
for (let r = 0; r < 60; r++) {
    for (let j = 0; j < 60; j++) {
        sum = (sum + arrA[j].rd()) | 0;
        arrA[j].wr();
        sum = (sum + arrA[j].callM(2)) | 0;
        if (arrA[j].hasS(arrA[j])) sum = (sum + 1) | 0;
        sum = (sum + arrB[j].area()) | 0;
        sum = (sum + arrD[j].area()) | 0;
    }
}
sum;
"#;
    let mut expected = None;
    for (name, cfg) in configs() {
        let got = eval_int(src, cfg, name);
        match expected {
            None => expected = Some(got),
            Some(exp) => assert_eq!(got, exp, "mode {name} diverged"),
        }
    }
}

#[test]
fn private_brand_guard_throws_for_wrong_receiver_after_warmup() {
    let src = r#"
class A {
    #h = 0;
    #m(x) { this.#h = (this.#h + x) | 0; return this.#h; }
    callM(x) { return this.#m(x); }
    hasH(o) { return #h in o; }
}
const a = new A();
let acc = 0;
for (let i = 0; i < 200; i++) {
    acc = (acc + a.callM(1)) | 0;
    if (!a.hasH(a)) acc = -1;
}
let threw = false;
try {
    A.prototype.callM.call({});
} catch (e) {
    threw = e instanceof TypeError;
}
const wrongBrandHas = a.hasH({});
(acc === 20100 && threw && wrongBrandHas === false) ? 1 : 0;
"#;
    for (name, cfg) in configs() {
        assert_eq!(
            eval_int(src, cfg, name),
            1,
            "mode {name} failed brand attack"
        );
    }
}

#[test]
fn super_method_mutation_invalidates_inline_cache() {
    let src = r#"
class A {
    constructor(v) { this.v = v; }
    area() { return this.v; }
}
class B extends A { area() { return super.area() + 1; } }
class C extends A { area() { return super.area() + 2; } }
class D extends B { area() { return super.area() + 6; } }

const arr = [];
for (let i = 0; i < 30; i++) {
    arr.push(i % 3 === 0 ? new B(10) : i % 3 === 1 ? new C(10) : new D(10));
}
let before = 0;
for (let r = 0; r < 100; r++) {
    for (let j = 0; j < arr.length; j++) {
        before = (before + arr[j].area()) | 0;
    }
}
// Attack 1: replace A.prototype.area after warming up super calls.
A.prototype.area = function() { return this.v + 100; };
let after = 0;
for (let j = 0; j < arr.length; j++) {
    after = (after + arr[j].area()) | 0;
}
(before === 100 * 10 * (11 + 12 + 17) && after === 10 * (111 + 112 + 117)) ? 1 : 0;
"#;
    for (name, cfg) in configs() {
        assert_eq!(
            eval_int(src, cfg, name),
            1,
            "mode {name} missed A.prototype.area mutation"
        );
    }
}

#[test]
fn super_set_prototype_of_invalidates_inline_cache() {
    let src = r#"
class A {
    constructor(v) { this.v = v; }
    area() { return this.v; }
}
class B extends A { area() { return super.area() + 1; } }
class D extends B { area() { return super.area() + 6; } }

const b = new B(5);
const d = new D(5);
let before = 0;
for (let i = 0; i < 200; i++) {
    before = (before + b.area() + d.area()) | 0;
}
// Attack 2: reparent B.prototype after warming up super.area().
const otherProto = { area() { return this.v + 50; } };
Object.setPrototypeOf(B.prototype, otherProto);
const afterB = b.area();
const afterD = d.area();
(before === 200 * (6 + 12) && afterB === 56 && afterD === 62) ? 1 : 0;
"#;
    for (name, cfg) in configs() {
        assert_eq!(
            eval_int(src, cfg, name),
            1,
            "mode {name} missed Object.setPrototypeOf(B.prototype, otherProto)"
        );
    }
}

#[test]
fn hot_try_catch_finally_push_pop() {
    let src = r#"
function run(n) {
    let s = 0;
    for (let i = 0; i < n; i++) {
        try {
            if ((i & 15) === 0) throw i;
            s = (s + 1) | 0;
        } catch (e) {
            s = (s + 2) | 0;
        } finally {
            s = (s + 3) | 0;
        }
    }
    return s;
}
run(320);
"#;
    let mut expected = None;
    for (name, cfg) in configs() {
        let got = eval_int(src, cfg, name);
        match expected {
            None => expected = Some(got),
            Some(exp) => assert_eq!(got, exp, "mode {name} diverged"),
        }
    }
}
