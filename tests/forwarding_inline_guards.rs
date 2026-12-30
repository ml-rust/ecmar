//! Guard regression tests for forwarding-wrapper inlining (`ops/09.js` and `ops/10.js`)
//! across all 5 execution modes:
//! - Basic `ap(i, 1, 2)` and `sp(i, 1, 2)` forwarding (`this`, extra/fewer/0 args)
//! - (1) User code that throws (target throws, `ad.apply` getter throws, `Array.prototype[Symbol.iterator]` throws)
//! - (2) Changed prototype (`Function.prototype.apply`, `ad.apply`, `Array.prototype[Symbol.iterator]`, `Object.setPrototypeOf(ad, ...)`)
//! - (3) `Proxy` (`ad = new Proxy(...)`, wrapper called via `Proxy`)
//! - (4) 16,000 keys (forwarding with an object / `this` carrying 16,000 keys)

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
    for mode in Mode::ALL {
        let actual = run_and_capture(mode, source);
        assert_eq!(
            actual, expected,
            "{name} failed in mode {mode:?}\nexpected: {expected:?}\nactual:   {actual:?}"
        );
    }
}

#[test]
fn forwarding_basic_and_arity() {
    let src = r#"
function ad(a, b, c) {
    return (a === undefined ? -100 : a) + (b === undefined ? -10 : b) + (c === undefined ? -1 : c);
}
function ap() { return ad.apply(this, arguments); }
function sp(...r) { return ad(...r); }
function adThis(a, b) {
    return (this && typeof this.x === 'number' ? this.x : -1000) + a + b;
}
function apThis() { return adThis.apply(this, arguments); }
function spThis(...r) { return adThis(...r); }

function run() {
    var sumAp = 0, sumSp = 0;
    for (var i = 0; i < 60; i++) {
        sumAp += ap(i, 1, 2);
        sumSp += sp(i, 1, 2);
    }
    var arity = [
        ap(), sp(),
        ap(1), sp(1),
        ap(1, 2), sp(1, 2),
        ap(1, 2, 3), sp(1, 2, 3),
        ap(1, 2, 3, 4), sp(1, 2, 3, 4),
    ];
    var obj = { x: 100, apThis: apThis, spThis: spThis };
    var tAp = 0, tSp = 0;
    for (var j = 0; j < 60; j++) {
        tAp += obj.apThis(1, 2);
        tSp += obj.spThis(1, 2);
    }
    console.log(sumAp, sumSp, arity.join(','), tAp, tSp);
}
run();
"#;
    let interp = run_and_capture(Mode::Interpreter, src);
    assert_eq!(
        interp,
        "1950 1950 -111,-111,-10,-10,2,2,6,6,6,6 6180 -59820"
    );
    assert_all_modes("forwarding_basic_and_arity", src, &interp);
}

#[test]
fn forwarding_throws_guards() {
    let src = r#"
function run() {
    // 1. Target throws after warmup (both ap and sp).
    var log = [];
    var ad1 = function(a, b, c) {
        if (a === 45) throw new Error("boom-ad");
        return a + b + c;
    };
    function ap() { return ad1.apply(this, arguments); }
    function sp(...r) { return ad1(...r); }

    var s = 0;
    for (var i = 0; i < 60; i++) {
        try { s += ap(i, 1, 2); } catch (e) { log.push("ap:" + i + ":" + e.message); }
    }
    for (var j = 0; j < 60; j++) {
        try { s += sp(j, 1, 2); } catch (e) { log.push("sp:" + j + ":" + e.message); }
    }

    // 2. Getter on ad.apply throws after warmup.
    var ad2 = function(a, b, c) { return a + b + c; };
    function ap2() { return ad2.apply(this, arguments); }
    var s2 = 0;
    for (var k = 0; k < 60; k++) {
        if (k === 40) {
            Object.defineProperty(ad2, "apply", {
                get: function() { throw new Error("boom-apply-getter"); },
                configurable: true,
            });
        }
        try { s2 += ap2(k, 1, 2); } catch (e) {
            if (k === 40 || k === 59) log.push("getter:" + k + ":" + e.message);
        }
    }

    // 3. Array.prototype[Symbol.iterator] throws after warmup for sp.
    var origIter = Array.prototype[Symbol.iterator];
    var ad3 = function(a, b, c) { return a + b + c; };
    function sp3(...r) { return ad3(...r); }
    var s3 = 0;
    for (var m = 0; m < 60; m++) {
        if (m === 40) {
            Array.prototype[Symbol.iterator] = function() { throw new Error("boom-iter"); };
        }
        try { s3 += sp3(m, 1, 2); } catch (e) {
            if (m === 40 || m === 59) log.push("iter:" + m + ":" + e.message);
        }
    }
    Array.prototype[Symbol.iterator] = origIter;

    console.log(s, s2, s3, log.join("|"));
}
run();
"#;
    let interp = run_and_capture(Mode::Interpreter, src);
    assert_all_modes("forwarding_throws_guards", src, &interp);
}

#[test]
fn forwarding_changed_prototype_guards() {
    let src = r#"
function run() {
    var out = [];

    // 1. Overwrite Function.prototype.apply mid-loop.
    var origApply = Function.prototype.apply;
    var ad1 = function(a, b, c) { return a + b + c; };
    function ap1() { return ad1.apply(this, arguments); }
    var s1 = 0;
    for (var i = 0; i < 60; i++) {
        if (i === 40) {
            Function.prototype.apply = function(thisArg, args) { return 9000 + args.length; };
        }
        s1 += ap1(i, 1, 2);
    }
    Function.prototype.apply = origApply;
    out.push(s1);

    // 2. Define own ad.apply mid-loop.
    var ad2 = function(a, b, c) { return a + b + c; };
    function ap2() { return ad2.apply(this, arguments); }
    var s2 = 0;
    for (var j = 0; j < 60; j++) {
        if (j === 40) {
            ad2.apply = function(thisArg, args) { return 5000 + args[0]; };
        }
        s2 += ap2(j, 1, 2);
    }
    out.push(s2);

    // 3. Replace Object.setPrototypeOf(ad, ...) mid-loop.
    var ad3 = function(a, b, c) { return a + b + c; };
    function ap3() { return ad3.apply(this, arguments); }
    var customProto = Object.create(Function.prototype);
    customProto.apply = function(thisArg, args) { return 7000 + args[1]; };
    var s3 = 0;
    for (var k = 0; k < 60; k++) {
        if (k === 40) {
            Object.setPrototypeOf(ad3, customProto);
        }
        s3 += ap3(k, 1, 2);
    }
    out.push(s3);

    // 4. Override Array.prototype[Symbol.iterator] mid-loop for sp.
    var origIter = Array.prototype[Symbol.iterator];
    var ad4 = function(a, b, c) { return a + b + c; };
    function sp4(...r) { return ad4(...r); }
    var s4 = 0;
    for (var m = 0; m < 60; m++) {
        if (m === 40) {
            Array.prototype[Symbol.iterator] = function() {
                var idx = 0;
                var arr = this;
                return {
                    next: function() {
                        if (idx >= arr.length) return { done: true, value: undefined };
                        var v = arr[idx++] + 100;
                        return { done: false, value: v };
                    }
                };
            };
        }
        s4 += sp4(m, 1, 2);
    }
    Array.prototype[Symbol.iterator] = origIter;
    out.push(s4);

    console.log(out.join(","));
}
run();
"#;
    let interp = run_and_capture(Mode::Interpreter, src);
    assert_all_modes("forwarding_changed_prototype_guards", src, &interp);
}

#[test]
fn forwarding_proxy_guards() {
    let src = r#"
function run() {
    var out = [];

    // 1. Target swapped to a Proxy mid-loop for both ap and sp.
    var realAd = function(a, b, c) { return a + b + c; };
    var proxyAd = new Proxy(realAd, {
        apply: function(target, thisArg, args) {
            return target.apply(thisArg, args) * 10;
        }
    });
    var ad = realAd;
    function ap() { return ad.apply(this, arguments); }
    function sp(...r) { return ad(...r); }
    var sAp = 0, sSp = 0;
    for (var i = 0; i < 60; i++) {
        if (i === 40) ad = proxyAd;
        sAp += ap(i, 1, 2);
        sSp += sp(i, 1, 2);
    }
    out.push(sAp, sSp);

    // 2. Wrapper itself wrapped in a Proxy.
    function baseAd(a, b, c) { return a + b + c; }
    function rawAp() { return baseAd.apply(this, arguments); }
    function rawSp(...r) { return baseAd(...r); }
    var pAp = new Proxy(rawAp, {
        apply: function(t, thisArg, args) { return t.apply(thisArg, args) + 7; }
    });
    var pSp = new Proxy(rawSp, {
        apply: function(t, thisArg, args) { return t.apply(thisArg, args) + 11; }
    });
    var wAp = rawAp, wSp = rawSp;
    var pSum1 = 0, pSum2 = 0;
    for (var j = 0; j < 60; j++) {
        if (j === 40) { wAp = pAp; wSp = pSp; }
        pSum1 += wAp(j, 1, 2);
        pSum2 += wSp(j, 1, 2);
    }
    out.push(pSum1, pSum2);

    console.log(out.join(","));
}
run();
"#;
    let interp = run_and_capture(Mode::Interpreter, src);
    assert_all_modes("forwarding_proxy_guards", src, &interp);
}

#[test]
fn forwarding_16000_keys() {
    let src = r#"
function run() {
    var big = {};
    for (var k = 0; k < 16000; k++) {
        big["k" + k] = k;
    }
    big.base = 1000;

    function ad(obj, a, b) { return (obj ? obj.base : 0) + a + b; }
    function adThis(a, b) { return (this ? this.base : 0) + a + b; }
    function ap() { return ad.apply(this, arguments); }
    function sp(...r) { return ad(...r); }
    function apThis() { return adThis.apply(this, arguments); }
    function spThis(...r) { return adThis(...r); }

    big.apThis = apThis;
    big.spThis = spThis;

    var s1 = 0, s2 = 0, s3 = 0, s4 = 0;
    for (var i = 0; i < 60; i++) {
        s1 += ap(big, i, 1);
        s2 += sp(big, i, 1);
        s3 += big.apThis(i, 1);
        s4 += big.spThis(i, 1);
    }
    console.log(s1, s2, s3, s4, big.k0, big.k15999);
}
run();
"#;
    let interp = run_and_capture(Mode::Interpreter, src);
    assert_all_modes("forwarding_16000_keys", src, &interp);
}
