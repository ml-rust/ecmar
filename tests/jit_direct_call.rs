//! Native-to-native calls between compiled functions, their forwarding forms and bail-outs.

#![cfg(feature = "jit")]

use ecmar::{EcmaError, EcmaResult, Realm, VmConfig};

/// Evaluates `src` with Cranelift only and with the baseline tier first, and checks that
/// the completion value is the number `expected` in both.
fn check(src: &str, expected: f64) -> EcmaResult<()> {
    for baseline_threshold in [u32::MAX, VmConfig::default().baseline_threshold] {
        let mut realm = Realm::with_config(VmConfig {
            sync_jit: true,
            sync_tier2_budget_ns_per_sec: u64::MAX,
            baseline_threshold,
            ..VmConfig::default()
        })?;
        let got = realm.eval(src)?;
        assert_eq!(
            got.as_number(),
            Some(expected),
            "baseline_threshold {baseline_threshold}: {src}"
        );
    }
    Ok(())
}

#[test]
fn closure_creating_callee_keeps_its_captured_context() -> EcmaResult<()> {
    check(
        "function outer(base) {
             return function (i) { var k = base + i; var get = function () { return k; }; return get(); };
         }
         var f = outer(1);
         function run() { var s = 0; for (var i = 0; i < 3000; i++) s += f(i); return s; }
         run();",
        (0..3000).map(|i| f64::from(i + 1)).sum(),
    )
}

#[test]
fn block_scoped_captures_push_and_copy_contexts_in_direct_callees() -> EcmaResult<()> {
    check(
        "function build(n) {
             var fs = [];
             for (let i = 0; i < 4; i++) { let j = i + n; fs.push(function () { return i + j; }); }
             return fs[0]() + fs[3]();
         }
         function run() { var s = 0; for (var i = 0; i < 2000; i++) s += build(i); return s; }
         run();",
        (0..2000).map(|n| f64::from(2 * n + 6)).sum(),
    )
}

#[test]
fn arrows_with_and_without_lexical_this() -> EcmaResult<()> {
    check(
        "const twice = (x) => x * 2;
         const obj = { k: 5, make() { return (x) => this.k + x; } };
         const addK = obj.make();
         function run() { let s = 0; for (let i = 0; i < 3000; i++) s += twice(i) + addK.call({ k: 100 }, 0); return s; }
         run();",
        (0..3000).map(|i| f64::from(2 * i + 5)).sum(),
    )
}

#[test]
fn sloppy_primitive_receiver_is_boxed_and_new_target_is_undefined() -> EcmaResult<()> {
    check(
        "String.prototype.probe = function () { return typeof this === 'object' ? 1 : 0; };
         function nt() { return new.target === undefined ? 1 : 0; }
         function run() { var s = 0; for (var i = 0; i < 3000; i++) s += 'a'.probe() + nt(); return s; }
         run();",
        6000.0,
    )
}

#[test]
fn class_constructor_without_new_still_throws() -> EcmaResult<()> {
    check(
        "class C {}
         function call(f) { try { f(); return 0; } catch (e) { return e instanceof TypeError ? 1 : -1; } }
         function hot(f) { return f(); }
         function one() { return 1; }
         for (var i = 0; i < 3000; i++) hot(one);
         var s = 0; for (var i = 0; i < 300; i++) s += call(C);
         s;",
        300.0,
    )
}

#[test]
fn call_apply_and_bind_reach_compiled_targets() -> EcmaResult<()> {
    check(
        "function add(a, b) { return this.base + a + (b === undefined ? 0 : b); }
         var recv = { base: 1 };
         var bound = add.bind(recv, 2);
         function run() {
             var s = 0;
             for (var i = 0; i < 2000; i++) {
                 s += add.call(recv, i, 1) + add.apply(recv, [i, 1]) + bound(i);
                 s += add.apply(recv, [i, , ]) - add.call(recv, i);
             }
             return s;
         }
         run();",
        (0..2000).map(|i| f64::from(3 * i + 7)).sum(),
    )
}

#[test]
fn error_thrown_by_a_closure_callee_restores_the_caller_context() -> EcmaResult<()> {
    check(
        "function make() {
             let mine = 7;
             function boom(i) { let x = i; var keep = function () { return x; }; if (i % 100 === 99) throw keep(); return keep(); }
             return function (i) { try { boom(i); return mine; } catch (e) { return mine + 1; } };
         }
         var f = make();
         function run() { var s = 0; for (var i = 0; i < 3000; i++) s += f(i); return s; }
         run();",
        21030.0,
    )
}

#[test]
fn deopt_inside_a_block_context_resumes_in_that_context() -> EcmaResult<()> {
    check(
        "function g(v) { let out = 0; { let a = v; var h = function () { return a; }; out = h() + 1; } return out; }
         function run() {
             var s = '';
             for (var i = 0; i < 3000; i++) g(i);
             s = g('z');
             return s === 'z1' ? g(1) : -1;
         }
         run();",
        2.0,
    )
}

#[test]
fn recursion_of_direct_calls_consumes_fuel() -> EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        sync_jit: true,
        fuel: 20_000,
        ..VmConfig::default()
    })?;
    let err =
        realm.eval("function fib(n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); } fib(30);");
    assert!(matches!(err, Err(EcmaError::FuelExhausted)), "{err:?}");
    Ok(())
}

#[test]
fn arrows_reading_this_are_called_with_their_bound_receiver() -> EcmaResult<()> {
    check(
        "var obj = {
             k: 5,
             make() { return (x) => this.k + x; },
         };
         var sloppy = function () { return () => this === 'p' ? -1000 : typeof this === 'object' ? 1 : 0; }.call('p');
         var add = obj.make();
         function hot(f, g, i) { return f.call({ k: 100 }, i) + g.call(7); }
         function run() { var s = 0; for (var i = 0; i < 3000; i++) s += add(i) + sloppy() + hot(add, sloppy, i); return s; }
         run();",
        (0..3000).map(|i| f64::from(2 * (i + 5) + 2)).sum(),
    )
}

#[test]
fn arrow_capturing_a_constructor_new_target_reports_it() -> EcmaResult<()> {
    check(
        "function C() { this.nt = () => new.target === C ? 1 : 0; }
         var made = new C();
         function run() { var s = 0; for (var i = 0; i < 3000; i++) s += made.nt(); return s; }
         run();",
        3000.0,
    )
}

#[test]
fn lazily_compiled_arrows_stay_correct_before_and_after_compilation() -> EcmaResult<()> {
    check(
        "function make(k) {
             var self = { k: k, get() { return [(x) => { var a = x; var b = a + 1; return b; }, (x) => { var a = x; var b = a + this.k; return b; }]; } };
             return self.get();
         }
         var early = make(2);
         function run(pair) { var s = 0; for (var i = 0; i < 2000; i++) s += pair[0](i) + pair[1](i); return s; }
         var first = run(early);
         var late = make(2);
         first + run(late) + run(early);",
        3.0 * (0..2000).map(|i| f64::from(2 * i + 3)).sum::<f64>(),
    )
}

#[test]
fn sloppy_direct_eval_sees_the_enclosing_this_and_new_target() -> EcmaResult<()> {
    check(
        "var obj = { k: 3, f() { var a = () => eval('this.k'); return a() + eval('this.k'); } };
         function C() { var a = () => eval('new.target'); this.ok = (a() === C ? 1 : 0) + (eval('new.target') === C ? 1 : 0); }
         function plain() { return eval('new.target') === undefined ? 1 : 0; }
         var s = 0;
         for (var i = 0; i < 200; i++) s += obj.f() + new C().ok + plain();
         s;",
        1800.0,
    )
}
