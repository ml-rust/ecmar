//! Integration tests for Plan 12 Item C (calls staying in JIT code).

#![allow(clippy::panic, clippy::unwrap_used)]
use ecmar::{EcmaResult, Realm, VmConfig, VmStats};

fn run_with_stats(
    source: &str,
    config: VmConfig,
    jit_enabled: bool,
) -> EcmaResult<(String, VmStats)> {
    let mut realm = Realm::with_config(config)?;
    if !jit_enabled {
        realm.set_jit_enabled(false);
    }
    realm.eval(source)?;
    let lines: Vec<&str> = realm
        .console_output()
        .iter()
        .map(|entry| entry.message.as_str())
        .collect();
    Ok((lines.join("\n"), realm.stats()))
}

fn modes() -> [(&'static str, VmConfig, bool); 4] {
    [
        (
            "nojit",
            VmConfig {
                hot_threshold: u32::MAX,
                baseline_threshold: u32::MAX,
                jit_loop_free_threshold: u32::MAX,
                max_jit_code_bytes: 0,
                ..VmConfig::default()
            },
            false,
        ),
        ("default_jit", VmConfig::default(), true),
        (
            "sync",
            VmConfig {
                hot_threshold: 20,
                jit_loop_free_threshold: 20,
                sync_jit: true,
                ..VmConfig::default()
            },
            true,
        ),
        (
            "nobase_sync",
            VmConfig {
                hot_threshold: 20,
                jit_loop_free_threshold: 20,
                baseline_threshold: u32::MAX,
                sync_jit: true,
                ..VmConfig::default()
            },
            true,
        ),
    ]
}

fn assert_all_modes(source: &str, expected: &str) {
    for (name, config, jit_enabled) in modes() {
        let (got, _) = run_with_stats(source, config, jit_enabled)
            .unwrap_or_else(|err| panic!("mode {name} failed: {err:?}"));
        assert_eq!(got, expected, "mode {name} mismatch");
    }
}

fn assert_all_modes_with_stats<F>(source: &str, expected: &str, check: F)
where
    F: Fn(&str, &VmStats),
{
    for (name, config, jit_enabled) in modes() {
        let (got, stats) = run_with_stats(source, config, jit_enabled)
            .unwrap_or_else(|err| panic!("mode {name} failed: {err:?}"));
        assert_eq!(got, expected, "mode {name} mismatch");
        if name == "sync" || name == "nobase_sync" {
            check(name, &stats);
        }
    }
}

#[test]
fn public_and_private_setters_and_getters() {
    let src = r#"
class P {
    #v = 1;
    w = 1;
    get p() { return this.#v; }
    set p(x) { this.#v = x + 1; return 999999; }
    get q() { return this.w; }
    set q(x) { this.w = x + 2; return 888888; }
}
var o = new P();
var lastPub = 0;
var lastPriv = 0;
var sum = 0;
function run(n) {
    for (var i = 0; i < n; i++) {
        lastPub = (o.q = i);
        lastPriv = (o.p = i);
        sum = (sum + o.q + o.p) | 0;
    }
}
for (var w = 0; w < 25; w++) run(10);
run(50000);
console.log(lastPub, lastPriv, o.q, o.p, sum);
"#;
    let mut expected = None;
    assert_all_modes_with_stats(
        src,
        expected.get_or_insert_with(|| {
            run_with_stats(src, modes().into_iter().next().unwrap().1, false)
                .unwrap()
                .0
        }),
        |mode, stats| {
            let max_slow = 1000; // < 1% of 100500 setter calls (2 public setters * 50250)
            assert!(
                stats.jit_exit_setter_public <= max_slow,
                "mode {mode}: jit_exit_setter_public={} > {max_slow}",
                stats.jit_exit_setter_public
            );
            assert!(
                stats.jit_exit_setter_private <= max_slow,
                "mode {mode}: jit_exit_setter_private={} > {max_slow}",
                stats.jit_exit_setter_private
            );
            assert!(
                stats.jit_exit_getter_public <= max_slow,
                "mode {mode}: jit_exit_getter_public={} > {max_slow}",
                stats.jit_exit_getter_public
            );
            assert!(
                stats.jit_exit_getter_private <= max_slow,
                "mode {mode}: jit_exit_getter_private={} > {max_slow}",
                stats.jit_exit_getter_private
            );
        },
    );
    // Assignment expression must evaluate to the RHS value (9999), not setter return (888888/999999).
    let got = expected.unwrap();
    assert!(got.starts_with("49999 49999 50001 50000 "), "got: {got}");
}

#[test]
fn private_methods_and_brand_check() {
    let src = r#"
class P {
    #v = 1;
    #z(a) { return (a + 1) | 0; }
    cz(a) { return this.#z(a); }
    has(o) { return #v in o; }
}
var o = new P();
var plain = {};
var s = 0;
function run(n) {
    for (var i = 0; i < n; i++) {
        s = o.cz(s);
        s = (s + (o.has(o) ? 1 : 0)) | 0;
    }
}
run(500);
run(10000);
console.log(s, o.has(o), o.has(plain));
"#;
    let expected = run_with_stats(src, modes().into_iter().next().unwrap().1, false)
        .unwrap()
        .0;
    assert_all_modes_with_stats(src, &expected, |mode, stats| {
        let max_slow = 105; // < 1% of 10500
        assert!(
            stats.jit_exit_private_method_or_in <= max_slow,
            "mode {mode}: jit_exit_private_method_or_in={} > {max_slow}",
            stats.jit_exit_private_method_or_in
        );
    });
    assert!(expected.ends_with(" true false"), "got: {expected}");
}

#[test]
fn polymorphic_three_target_call_site() {
    let src = r#"
function mk(k) { return function(x) { return (x + k) | 0; }; }
var L1 = [mk(1), mk(2), mk(3)];
var L2 = [x => (x + 1) | 0, x => (x + 2) | 0, x => (x + 3) | 0];
function callArr(L, n) {
    var s = 0;
    for (var i = 0; i < n; i++) s = L[i % 3](s);
    return s;
}
var a = callArr(L1, 10000);
var b = callArr(L2, 10000);
console.log(a, b);
"#;
    let expected = run_with_stats(src, modes().into_iter().next().unwrap().1, false)
        .unwrap()
        .0;
    assert_all_modes_with_stats(src, &expected, |mode, stats| {
        let max_slow = 200; // < 1% of 20000
        assert!(
            stats.jit_exit_call_poly_target <= max_slow,
            "mode {mode}: jit_exit_call_poly_target={} > {max_slow}",
            stats.jit_exit_call_poly_target
        );
    });
}

#[test]
fn fn_call_and_apply_with_monkey_patch() {
    let src = r#"
var obj = { w: 10 };
function add(a, b) { return this.w + a + b; }
function runCall(n) {
    var s = 0;
    for (var i = 0; i < n; i++) s = (s + add.call(obj, i, 2)) | 0;
    return s;
}
function runApplyArr(n) {
    var args = [3, 4];
    var s = 0;
    for (var i = 0; i < n; i++) s = (s + add.apply(obj, args)) | 0;
    return s;
}
function runApplyArgs(a, b) {
    return add.apply(obj, arguments);
}
var c1 = runCall(2000);
var a1 = runApplyArr(2000);
var a2 = 0;
for (var j = 0; j < 200; j++) a2 = (a2 + runApplyArgs(j, 1)) | 0;
var origCall = Function.prototype.call;
var origApply = Function.prototype.apply;
var patchedCalls = 0;
Function.prototype.call = function(t, x, y) { patchedCalls++; return Reflect.apply(origCall, this, [t, x + 1, y]); };
var pc = add.call(obj, 5, 6);
Function.prototype.call = origCall;
var patchedApplies = 0;
Function.prototype.apply = function(t, arr) { patchedApplies++; return Reflect.apply(origApply, this, [t, [arr[0] + 1, arr[1]]]); };
var pa = add.apply(obj, [5, 6]);
Function.prototype.apply = origApply;
console.log(c1, a1, a2, pc, patchedCalls, pa, patchedApplies);
"#;
    let expected = run_with_stats(src, modes().into_iter().next().unwrap().1, false)
        .unwrap()
        .0;
    assert_all_modes(src, &expected);
}

#[test]
fn spread_and_rest_with_iterator_and_subclass_guards() {
    let src = r#"
function r(a, b) { return a + b; }
function restFn(...a) { return a[0] + a.length; }
var A = [10, 20];
var s1 = 0, s2 = 0;
for (var i = 0; i < 2000; i++) {
    s1 = (s1 + r(...A)) | 0;
    s2 = (s2 + restFn(i, 1)) | 0;
}

class CustomArr extends Array {
    [Symbol.iterator]() {
        var idx = 0;
        var self = this;
        return {
            next() {
                if (idx < self.length) return { value: self[idx++] * 10, done: false };
                return { value: undefined, done: true };
            }
        };
    }
}
var ca = new CustomArr(2, 3);
var subRes = r(...ca);

var origIter = Array.prototype[Symbol.iterator];
Array.prototype[Symbol.iterator] = function() {
    return {
        i: 0,
        next() {
            if (this.i < 2) return { value: 100 + this.i++, done: false };
            return { value: undefined, done: true };
        }
    };
};
var mutRes = r(...A);
Array.prototype[Symbol.iterator] = origIter;
console.log(s1, s2, subRes, mutRes);
"#;
    let expected = run_with_stats(src, modes().into_iter().next().unwrap().1, false)
        .unwrap()
        .0;
    assert_all_modes(src, &expected);
    assert!(expected.ends_with(" 50 201"), "got: {expected}");
}

#[test]
fn inline_closure_creation_and_gc_survival() {
    let src = r#"
function makeHolders(n) {
    var out = new Array(20);
    for (var i = 0; i < n; i++) {
        var g = () => i;
        out[i % 20] = g;
    }
    var sum = 0;
    for (var j = 0; j < out.length; j++) sum = (sum + out[j]()) | 0;
    return sum;
}
function makeCapturing(x) {
    var g = null;
    for (var i = 0; i < 5000; i++) {
        g = () => x + 1;
    }
    return g();
}
console.log(makeHolders(10000), makeCapturing(41));
"#;
    let expected = run_with_stats(src, modes().into_iter().next().unwrap().1, false)
        .unwrap()
        .0;
    assert_all_modes_with_stats(src, &expected, |mode, stats| {
        assert!(
            stats.jit_exit_closure_create < 200,
            "mode {mode}: jit_exit_closure_create={} too high",
            stats.jit_exit_closure_create
        );
    });
}

#[test]
fn invariants_stack_overflow_new_target_arguments_deopt_and_stack() {
    let src = r#"
// 1. Stack overflow throws RangeError
function boom(n) { return boom(n + 1) + 1; }
var overflowOk = false;
try {
    boom(0);
} catch (e) {
    overflowOk = e instanceof RangeError;
}

// 2. new.target preserved across constructor/normal call
function NT() { return { ok: new.target === NT }; }
var ntOk = true;
for (var i = 0; i < 100; i++) {
    if (NT().ok !== false) ntOk = false;
    if ((new NT()).ok !== true) ntOk = false;
}

// 3. Sloppy arguments aliasing
function alias(a) {
    arguments[0] = 77;
    return a;
}
var aliasSum = 0;
for (var j = 0; j < 200; j++) aliasSum += alias(j);

// 4. Deopt inside inlined callee
function inner(x) {
    return typeof x === "object" ? x.v : x + 1;
}
function outer(n) {
    var s = 0;
    for (var k = 0; k < n; k++) {
        s = (s + inner(k === n - 1 ? { v: 42 } : k)) | 0;
    }
    return s;
}
var deoptRes = outer(300);

// 5. Error.stack contains frame names
function leafStack() { return new Error("boom").stack; }
function midStack() { return leafStack(); }
var st = midStack();
var stackOk = st.indexOf("leafStack") >= 0 && st.indexOf("midStack") >= 0;

console.log(overflowOk, ntOk, aliasSum, deoptRes, stackOk);
"#;
    let expected = run_with_stats(src, modes().into_iter().next().unwrap().1, false)
        .unwrap()
        .0;
    assert_all_modes(src, &expected);
    assert!(expected.starts_with("true true "), "got: {expected}");
    assert!(expected.ends_with(" true"), "got: {expected}");
}
