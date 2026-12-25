//! Plan 17 Item B — Equal realms contract tests.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::{EcmaResult, Realm, VmConfig};

/// Shared workload compiled once and evaluated in multiple realms.
/// Exercises:
/// - `Array.prototype.tag()` (method override)
/// - `for-of` (`Array.prototype[Symbol.iterator]`)
/// - hole read (`Array.prototype[0]`)
const SHARED_SCRIPT: &str = r#"
(function run() {
    var a = [1, 2, 3];
    var sum = 0;
    for (var i = 0; i < 200; i++) {
        for (var x of a) sum += x;
    }
    var h = [, 2, 3];
    var holeVal = h[0];
    var tag = typeof Array.prototype.tag === "function" ? a.tag() : "none";
    return sum + "|" + String(holeVal) + "|" + tag;
})()
"#;

#[test]
fn header_size_unchanged() {
    assert_eq!(std::mem::size_of::<ecmar::gc::Header>(), 16);
}

fn hot_vm() -> EcmaResult<Realm> {
    let cfg = VmConfig {
        baseline_threshold: 2,
        hot_threshold: 20,
        sync_jit: true,
        sync_tier2_budget_ns_per_sec: u64::MAX,
        ..VmConfig::default()
    };
    Realm::with_config(cfg)
}

#[test]
fn mutate_realm1_keeps_realm2_isolated_with_shared_compiled_script() -> EcmaResult<()> {
    let mut vm = hot_vm()?;
    let r1 = vm.create_realm()?;
    let r2 = vm.create_realm()?;

    // Warm in realm 1 before mutation (compiles & caches shared script).
    let before1 = vm.eval_in_realm(r1, SHARED_SCRIPT)?;
    assert_eq!(vm.format_value(before1), "1200|undefined|none");
    let before2 = vm.eval_in_realm(r2, SHARED_SCRIPT)?;
    assert_eq!(vm.format_value(before2), "1200|undefined|none");

    // Mutate Array.prototype method, Symbol.iterator, and index 0 in realm 1.
    vm.eval_in_realm(
        r1,
        r#"
        Array.prototype.tag = function() { return "r1"; };
        Array.prototype[0] = 99;
        var origIter = Array.prototype[Symbol.iterator];
        Array.prototype[Symbol.iterator] = function() {
            var it = origIter.call(this);
            return {
                next: function() {
                    var res = it.next();
                    return res.done ? res : { value: res.value * 10, done: false };
                }
            };
        };
        "#,
    )?;

    // Realm 1 sees all three mutations.
    let after1 = vm.eval_in_realm(r1, SHARED_SCRIPT)?;
    assert_eq!(vm.format_value(after1), "12000|99|r1");

    // Realm 2 stays completely unaffected with the same shared compiled script.
    let after2 = vm.eval_in_realm(r2, SHARED_SCRIPT)?;
    assert_eq!(vm.format_value(after2), "1200|undefined|none");
    Ok(())
}

#[test]
fn mutate_realm2_keeps_realm1_isolated_with_shared_compiled_script() -> EcmaResult<()> {
    let mut vm = hot_vm()?;
    let r1 = vm.create_realm()?;
    let r2 = vm.create_realm()?;

    // Warm in realm 2 before mutation (compiles & caches shared script).
    let before2 = vm.eval_in_realm(r2, SHARED_SCRIPT)?;
    assert_eq!(vm.format_value(before2), "1200|undefined|none");
    let before1 = vm.eval_in_realm(r1, SHARED_SCRIPT)?;
    assert_eq!(vm.format_value(before1), "1200|undefined|none");

    // Mutate Array.prototype method, Symbol.iterator, and index 0 in realm 2.
    vm.eval_in_realm(
        r2,
        r#"
        Array.prototype.tag = function() { return "r2"; };
        Array.prototype[0] = 77;
        var origIter = Array.prototype[Symbol.iterator];
        Array.prototype[Symbol.iterator] = function() {
            var it = origIter.call(this);
            return {
                next: function() {
                    var res = it.next();
                    return res.done ? res : { value: res.value * 2, done: false };
                }
            };
        };
        "#,
    )?;

    // Realm 2 sees all three mutations.
    let after2 = vm.eval_in_realm(r2, SHARED_SCRIPT)?;
    assert_eq!(vm.format_value(after2), "2400|77|r2");

    // Realm 1 stays completely unaffected with the same shared compiled script.
    let after1 = vm.eval_in_realm(r1, SHARED_SCRIPT)?;
    assert_eq!(vm.format_value(after1), "1200|undefined|none");
    Ok(())
}

#[test]
fn non_root_builtin_prototypes_and_set_prototype_of() -> EcmaResult<()> {
    let mut vm = Realm::with_config(VmConfig::default())?;
    let r1 = vm.create_realm()?;
    let out = vm.eval_in_realm(
        r1,
        r#"
        var a = [1, 2, 3];
        var m = new Map();
        var s = new Set();
        var re = /abc/;
        var p = Promise.resolve(1);
        var d = new Date(0);
        var e = new Error("x");
        var ta = new Float64Array(4);
        var ok =
            Object.getPrototypeOf(a) === Array.prototype &&
            Object.getPrototypeOf(m) === Map.prototype &&
            Object.getPrototypeOf(s) === Set.prototype &&
            Object.getPrototypeOf(re) === RegExp.prototype &&
            Object.getPrototypeOf(p) === Promise.prototype &&
            Object.getPrototypeOf(d) === Date.prototype &&
            Object.getPrototypeOf(e) === Error.prototype &&
            Object.getPrototypeOf(ta) === Float64Array.prototype;

        var custom = { magic: 42 };
        Object.setPrototypeOf(a, custom);
        var okCustom = Object.getPrototypeOf(a) === custom && a.magic === 42;

        Object.setPrototypeOf(a, Array.prototype);
        var okBack = Object.getPrototypeOf(a) === Array.prototype && a.push(4) === 4;

        Object.setPrototypeOf(a, null);
        var okNull = Object.getPrototypeOf(a) === null && a[0] === 1 && a.length === 4;

        var fnProto = function() {};
        Object.setPrototypeOf(a, fnProto);
        var okFn = Object.getPrototypeOf(a) === fnProto;

        ok && okCustom && okBack && okNull && okFn
        "#,
    )?;
    assert_eq!(vm.format_value(out), "true");
    Ok(())
}
