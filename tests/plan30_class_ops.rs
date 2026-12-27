//! Plan 30 Part G tests: class operations — private field read/write,
//! private method calls, getters/setters (including brand checks), and
//! monomorphic/polymorphic `super.m()` calls across 1-level and 3-level
//! hierarchies with prototype and method mutations.
#![cfg(feature = "jit")]
#![allow(clippy::expect_used, clippy::panic)]

use ecmar::{JsValue, Realm, VmConfig};

fn configs() -> [(&'static str, VmConfig); 4] {
    [
        ("default", VmConfig::default()),
        (
            "SYNC=1",
            VmConfig {
                baseline_threshold: 10,
                hot_threshold: 40,
                sync_jit: true,
                ..VmConfig::default()
            },
        ),
        (
            "NOBASE=1",
            VmConfig {
                baseline_threshold: u32::MAX,
                hot_threshold: 40,
                sync_jit: true,
                ..VmConfig::default()
            },
        ),
        (
            "NOJIT=1",
            VmConfig {
                baseline_threshold: u32::MAX,
                hot_threshold: u32::MAX,
                ..VmConfig::default()
            },
        ),
    ]
}

fn eval_string(src: &str, cfg: VmConfig, label: &str) -> String {
    let mut realm = Realm::with_config(cfg).expect("realm init");
    let val: JsValue = realm.eval(src).unwrap_or_else(|e| panic!("{label}: {e:?}"));
    realm.format_value(val)
}

fn assert_same_across_modes(src: &str, expected: &str) {
    for (name, cfg) in configs() {
        let got = eval_string(src, cfg, name);
        assert_eq!(
            got, expected,
            "mode {name} diverged: got {got}, expected {expected}"
        );
    }
}

#[test]
fn private_field_read_write_method_call_and_accessors() {
    let src = r#"
class A {
    #s = 1;
    #h = 0;
    p = 1;
    constructor(s) { this.#s = s; }
    get size() { return this.#s; }
    set size(v) { this.#s = v > 100 ? 1 : v; }
    #t() { this.#h++; }
    t2() { this.p++; }
    rd() { return this.#s; }
    wr() { this.#h = this.#h + 1; }
    callp() { this.#t(); return 1; }
    callq() { this.t2(); return 1; }
    hits() { return this.#h; }
}

const arr = [];
for (let i = 0; i < 60; i++) arr.push(new A(i));

let rdSum = 0;
let getSum = 0;
let callpSum = 0;
let callqSum = 0;
for (let r = 0; r < 12; r++) {
    for (let j = 0; j < arr.length; j++) {
        const x = arr[j];
        rdSum = (rdSum + x.rd()) | 0;
        x.wr();
        callpSum = (callpSum + x.callp()) | 0;
        callqSum = (callqSum + x.callq()) | 0;
        getSum = (getSum + x.size) | 0;
        x.size = (x.size + 5) & 127;
    }
}

let hSum = 0;
let pSum = 0;
let endSizeSum = 0;
for (let j = 0; j < arr.length; j++) {
    hSum += arr[j].hits();
    pSum += arr[j].p;
    endSizeSum += arr[j].size;
}
`${rdSum},${callpSum},${callqSum},${getSum},${hSum},${pSum},${endSizeSum}`;
"#;
    let expected = eval_string(
        src,
        configs().into_iter().nth(3).expect("nojit").1,
        "NOJIT=1",
    );
    assert_same_across_modes(src, &expected);
}

#[test]
fn private_brand_check_throws_type_error_on_wrong_receiver() {
    let src = r#"
class A {
    #s = 42;
    #m() { return this.#s + 1; }
    rd() { return this.#s; }
    wr(v) { this.#s = v; }
    callm() { return this.#m(); }
    get size() { return this.#s; }
    set size(v) { this.#s = v; }
}
class Other {}

const a = new A();
const o = new Other();

function runOp(fn, recv, arg) {
    try {
        fn.call(recv, arg);
        return "ok";
    } catch (e) {
        return e instanceof TypeError ? "TypeError" : String(e);
    }
}

// Warm up on valid receiver so JIT compiles private ops.
let warm = 0;
for (let i = 0; i < 120; i++) {
    a.wr(i);
    warm += a.rd() + a.callm() + a.size;
    a.size = i;
}

const getDesc = Object.getOwnPropertyDescriptor(A.prototype, "size").get;
const setDesc = Object.getOwnPropertyDescriptor(A.prototype, "size").set;

const r1 = runOp(A.prototype.rd, o, 0);
const r2 = runOp(A.prototype.wr, o, 7);
const r3 = runOp(A.prototype.callm, o, 0);
const r4 = runOp(getDesc, o, 0);
const r5 = runOp(setDesc, o, 9);
`${warm > 0},${r1},${r2},${r3},${r4},${r5}`;
"#;
    assert_same_across_modes(
        src,
        "true,TypeError,TypeError,TypeError,TypeError,TypeError",
    );
}

#[test]
fn super_1_class_and_3_class_polymorphic_calls() {
    let src = r#"
class A {
    #s = 1;
    constructor(s) { this.#s = s; }
    get size() { return this.#s; }
    set size(v) { this.#s = v > 100 ? 1 : v; }
    area() { return this.#s; }
}
class B extends A {
    area() { return super.area() + 1; }
}
class C extends A {
    area() { return super.area() + 2; }
}
class D extends B {
    #f = 6;
    area() { return super.area() + this.#f; }
}

const b = [];
const d = [];
for (let i = 0; i < 60; i++) {
    b.push(new B(i % 25));
    d.push(i % 3 === 0 ? new B(i % 25) : i % 3 === 1 ? new C(i % 25) : new D(i % 25));
}

function runSuper1(arr) {
    let s = 0;
    for (let r = 0; r < 10; r++) {
        for (let j = 0; j < arr.length; j++) s = (s + arr[j].area()) | 0;
    }
    return s;
}

function runSuper3(arr) {
    let s = 0;
    for (let r = 0; r < 10; r++) {
        for (let j = 0; j < arr.length; j++) s = (s + arr[j].area()) | 0;
    }
    return s;
}

function runGetSet3(arr) {
    let s = 0;
    for (let r = 0; r < 10; r++) {
        for (let j = 0; j < arr.length; j++) {
            const x = arr[j];
            x.size = x.size + 1;
            s = (s + x.size) | 0;
        }
    }
    return s;
}

`${runSuper1(b)},${runSuper3(d)},${runGetSet3(d)}`;
"#;
    let expected = eval_string(
        src,
        configs().into_iter().nth(3).expect("nojit").1,
        "NOJIT=1",
    );
    assert_same_across_modes(src, &expected);
}

#[test]
fn super_observes_base_method_mutation_and_set_prototype_of() {
    let src = r#"
class Base {
    #v;
    constructor(v) { this.#v = v; this.n = v; }
    val() { return this.#v; }
    m() { return this.val() + 10; }
}
class Derived extends Base {
    m() { return super.m() + 1; }
}
class Deep extends Derived {
    m() { return super.m() + 100; }
}
class AltBase {
    m() { return this.n + 1000; }
}

const d1 = new Derived(5);
const d2 = new Deep(5);

function sumD1(x) {
    let s = 0;
    for (let i = 0; i < 80; i++) s += x.m();
    return s;
}
function sumD2(x) {
    let s = 0;
    for (let i = 0; i < 80; i++) s += x.m();
    return s;
}

// Warm both mono 1-level and 2-level super chains.
const before1 = sumD1(d1);
const before2 = sumD2(d2);

// Mutate Base.prototype.m directly.
Base.prototype.m = function() { return this.val() + 200; };
const afterMut1 = d1.m();
const afterMut2 = d2.m();

// Re-warm after mutation.
const afterMutSum1 = sumD1(d1);
const afterMutSum2 = sumD2(d2);

// Reparent Derived.prototype to AltBase.prototype.
Object.setPrototypeOf(Derived.prototype, AltBase.prototype);
const afterProto1 = d1.m();
const afterProto2 = d2.m();

`${before1},${before2},${afterMut1},${afterMut2},${afterMutSum1},${afterMutSum2},${afterProto1},${afterProto2}`;
"#;
    // before1: 80 * (5 + 10 + 1) = 1280
    // before2: 80 * (5 + 10 + 1 + 100) = 9280
    // afterMut1: 5 + 200 + 1 = 206
    // afterMut2: 5 + 200 + 1 + 100 = 306
    // afterMutSum1: 80 * 206 = 16480
    // afterMutSum2: 80 * 306 = 24480
    // afterProto1: 5 + 1000 + 1 = 1006
    // afterProto2: 5 + 1000 + 1 + 100 = 1106
    assert_same_across_modes(src, "1280,9280,206,306,16480,24480,1006,1106");
}
