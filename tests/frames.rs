//! Integration tests for the flat frame stack and the call protocol.

use std::cell::Cell;
use std::rc::Rc;

use ecmar::{EcmaError, EcmaResult, JsValue, Realm, VmConfig};

fn eval_str(realm: &mut Realm, src: &str) -> EcmaResult<String> {
    let v = realm.eval(src)?;
    Ok(realm.format_value(v))
}

fn jit_realm() -> EcmaResult<Realm> {
    Realm::with_config(VmConfig {
        sync_jit: true,
        hot_threshold: 2,
        baseline_threshold: 2,
        jit_loop_free_threshold: 4,
        ..VmConfig::default()
    })
}

#[test]
fn recursion_limit_counts_frames_and_is_catchable() -> EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        max_call_depth: 64,
        ..VmConfig::default()
    })?;
    realm.eval("function rec(n) { return n === 0 ? 0 : 1 + rec(n - 1); }")?;
    assert_eq!(eval_str(&mut realm, "rec(50)")?, "50");
    let err = realm.eval("rec(100)");
    assert!(matches!(err, Err(EcmaError::RangeError(_))));
    assert_eq!(
        eval_str(
            &mut realm,
            "let caught; try { rec(1000); } catch (e) { caught = e instanceof RangeError; } caught"
        )?,
        "true"
    );
    // The stack unwound fully: the same depth works again.
    assert_eq!(eval_str(&mut realm, "rec(50)")?, "50");
    Ok(())
}

#[test]
fn recursion_limit_holds_for_method_and_spread_calls() -> EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        max_call_depth: 40,
        ..VmConfig::default()
    })?;
    let out = eval_str(
        &mut realm,
        r#"
            const o = { m(n) { return n === 0 ? 'ok' : this.m(n - 1); } };
            function s(n) { return n === 0 ? 'ok' : s(...[n - 1]); }
            let r = [];
            r.push(o.m(10), s(10));
            try { o.m(500); } catch (e) { r.push(e instanceof RangeError); }
            try { s(500); } catch (e) { r.push(e instanceof RangeError); }
            r.join(',');
        "#,
    )?;
    assert_eq!(out, "ok,ok,true,true");
    Ok(())
}

#[test]
fn exceptions_cross_many_frames() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = eval_str(
        &mut realm,
        r#"
            function thrower(n) {
                if (n === 0) throw new Error('deep');
                return thrower(n - 1) + 1;
            }
            function middle(n) {
                try { return thrower(n); } catch (e) { throw new TypeError('wrapped ' + e.message); }
            }
            let msgs = [];
            try { thrower(40); } catch (e) { msgs.push(e.message); }
            try { middle(20); } catch (e) { msgs.push(e.name + ':' + e.message); }
            try { null.x; } catch (e) { msgs.push(e instanceof TypeError); }
            msgs.join('|');
        "#,
    )?;
    assert_eq!(out, "deep|TypeError:wrapped deep|true");
    let uncaught = realm.eval("function a() { b(); } function b() { throw 7; } a();");
    assert!(matches!(uncaught, Err(EcmaError::Thrown(_))));
    assert_eq!(eval_str(&mut realm, "thrower.length + middle.length")?, "2");
    Ok(())
}

#[test]
fn finally_blocks_run_in_order_across_frames() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = eval_str(
        &mut realm,
        r#"
            const log = [];
            function inner() { try { throw 1; } finally { log.push('inner'); } }
            function mid() { try { inner(); } finally { log.push('mid'); } }
            function outer() {
                try { mid(); } catch (e) { log.push('caught ' + e); } finally { log.push('outer'); }
            }
            outer();
            function g() { return 5; }
            function f() { try { return g(); } finally { log.push('f'); } }
            function h() { try { return 1; } finally { return f() + 1; } }
            log.push(h());
            log.join(',');
        "#,
    )?;
    assert_eq!(out, "inner,mid,caught 1,outer,f,6");
    Ok(())
}

#[test]
fn generators_run_across_plain_calls() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = eval_str(
        &mut realm,
        r#"
            const log = [];
            function add(a, b) { return a + b; }
            function* gen() {
                try {
                    let x = yield add(1, 2);
                    yield add(x, 10);
                    yield add(x, 20);
                } finally {
                    log.push('cleanup');
                }
            }
            function drive() {
                const g = gen();
                const a = g.next().value;
                const b = g.next(a).value;
                return a + ':' + b;
            }
            function first() { for (const v of gen()) { return v; } }
            [drive(), first(), log.join('/')].join(',');
        "#,
    )?;
    assert_eq!(out, "3:13,3,cleanup");
    Ok(())
}

#[test]
fn async_functions_suspend_and_resume_across_calls() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    realm.eval(
        r#"
            var out = [];
            async function leaf(x) { return x * 2; }
            function plain(x) { return leaf(x); }
            async function failing() { await null; throw new Error('late'); }
            async function top() {
                const v = await plain(4);
                out.push(v);
                try { await failing(); } catch (e) { out.push(e.message); }
                return v + 1;
            }
            top().then(v => out.push(v));
        "#,
    )?;
    realm.drain_microtasks()?;
    assert_eq!(eval_str(&mut realm, "out.join(',')")?, "8,late,9");
    Ok(())
}

#[test]
fn native_and_js_reenter_each_other() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    realm.register_host_fn(
        "callBack",
        Box::new(|vm, args| {
            let f = args.first().copied().unwrap_or_else(JsValue::undefined);
            let rest = args.get(1..).unwrap_or(&[]);
            vm.call_value(f, JsValue::undefined(), rest)
        }),
    )?;
    realm.register_host_fn(
        "callBack2",
        Box::new(|vm, args| {
            let f = args.first().copied().unwrap_or_else(JsValue::undefined);
            let rest = if args.len() > 1 { &args[1..] } else { &[] };
            vm.call_value(f, JsValue::undefined(), rest)
        }),
    )?;
    let out = eval_str(
        &mut realm,
        r#"
            function dbl(x) { return x * 2; }
            function inc(x) { return callBack2(dbl, x) + 1; }
            let r = [];
            r.push(callBack(inc, 5));
            r.push([1, 2, 3].map(x => [x, x].map(y => callBack(dbl, y)).join('+')).join('|'));
            try { callBack(function () { throw new Error('through native'); }); }
            catch (e) { r.push(e.message); }
            r.push(callBack(callBack2, dbl, 21));
            r.join(',');
        "#,
    )?;
    assert_eq!(out, "11,2+2|4+4|6+6,through native,42");
    Ok(())
}

#[test]
fn accessors_and_proxy_traps_call_back_mid_op() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = eval_str(
        &mut realm,
        r#"
            function helper(x) { return x + 1; }
            const o = {
                get v() { return helper(3); },
                set v(x) { this._v = helper(x); },
            };
            const p = new Proxy({}, { get(t, k) { return helper(10); } });
            function use() { o.v = 1; return o.v * 2 + o._v + p.anything; }
            use();
        "#,
    )?;
    assert_eq!(out, "21");
    Ok(())
}

#[test]
fn constructors_and_new_target_work_from_plain_calls() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = eval_str(
        &mut realm,
        r#"
            function helper(x) { return x + 1; }
            class A { constructor() { this.t = new.target.name; } }
            class B extends A {
                constructor() { super(); this.b = helper(1); this.arrow = (() => new.target.name)(); }
            }
            function make() { return new B(); }
            function Plain() { return new.target === Plain; }
            const o = make();
            [o.t, o.b, o.arrow, Plain(), new Plain() instanceof Plain].join(',');
        "#,
    )?;
    assert_eq!(out, "B,2,B,false,true");
    let err = realm.eval("function callClass() { return A(); } callClass();");
    assert!(matches!(err, Err(EcmaError::TypeError(_))));
    Ok(())
}

#[test]
fn arguments_rest_and_spread_fill_the_callee_window() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = eval_str(
        &mut realm,
        r#"
            function sum(a, b, c) { return a + b + c; }
            function count() { return arguments.length; }
            function rest(a, ...xs) { return a + ':' + xs.length; }
            function many(...xs) { return xs.length; }
            function missing(a, b) { return b === undefined; }
            [
                sum(...[1, 2, 3]),
                count(1, 2, 3),
                rest(1, 2, 3, 4),
                many(1, 2, 3, 4, 5, 6, 7, 8, 9, 10),
                many(...Array(12).fill(0)),
                missing(1),
                ({ s: sum }).s(1, 1, 1),
            ].join(',');
        "#,
    )?;
    assert_eq!(out, "6,3,1:3,10,12,true,3");
    Ok(())
}

#[test]
fn stack_trace_lists_frames_innermost_first() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let stack = eval_str(
        &mut realm,
        r#"
            function alpha() { return new Error('t').stack; }
            function beta() { return alpha(); }
            function gamma() { return beta(); }
            gamma();
        "#,
    )?;
    let a = stack.find("at alpha");
    let b = stack.find("at beta");
    let c = stack.find("at gamma");
    assert!(a.is_some() && b.is_some() && c.is_some(), "stack: {stack}");
    assert!(a < b && b < c, "stack: {stack}");
    Ok(())
}

#[test]
fn watchdog_aborts_deep_frames_and_leaves_a_clean_stack() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    realm.eval("function spin() { while (true) {} } function a() { return spin(); }")?;
    let ticks = Rc::new(Cell::new(0u32));
    let ticks_wd = Rc::clone(&ticks);
    realm.set_watchdog(Some(Box::new(move || {
        let next = ticks_wd.get() + 1;
        ticks_wd.set(next);
        next >= 2
    })));
    let err = realm.eval("try { a(); } catch (e) { 'caught'; }");
    assert_eq!(err, Err(EcmaError::Timeout));
    realm.set_watchdog(None);
    realm.eval("function three() { return 1 + 2; }")?;
    assert_eq!(eval_str(&mut realm, "three()")?, "3");
    Ok(())
}

#[test]
fn fuel_exhaustion_unwinds_all_frames() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    realm.eval("function loop() { for (;;) {} } function wrap() { return loop(); }")?;
    realm.set_fuel(10_000);
    let err = realm.eval("try { wrap(); } catch (e) { 'caught'; }");
    assert_eq!(err, Err(EcmaError::FuelExhausted));
    realm.set_fuel(1_000_000);
    assert_eq!(eval_str(&mut realm, "(function () { return 4; })()")?, "4");
    Ok(())
}

#[test]
fn hot_calls_agree_with_jit_direct_calls() -> EcmaResult<()> {
    let mut realm = jit_realm()?;
    let out = eval_str(
        &mut realm,
        r#"
            function fib(n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }
            function sq(x) { return x * x; }
            function loopy(n) { let s = 0; for (let i = 0; i < n; i++) s += sq(i); return s; }
            let r = 0;
            for (let i = 0; i < 50; i++) r = fib(15);
            [r, loopy(1000), fib(20)].join(',');
        "#,
    )?;
    assert_eq!(out, "610,332833500,6765");
    let stack = eval_str(
        &mut realm,
        r#"
            function leafErr(n) { if (n > 2000) return new Error('x').stack; return ''; }
            function callsLeaf(n) { return leafErr(n); }
            let st = '';
            for (let i = 0; i <= 2001; i++) st = callsLeaf(i);
            st;
        "#,
    )?;
    let leaf = stack.find("at leafErr");
    let caller = stack.find("at callsLeaf");
    assert!(leaf.is_some() && caller.is_some(), "stack: {stack}");
    assert!(leaf < caller, "stack: {stack}");
    Ok(())
}

#[test]
fn jit_recursion_still_hits_the_depth_limit() -> EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        sync_jit: true,
        hot_threshold: 2,
        baseline_threshold: 2,
        jit_loop_free_threshold: 4,
        max_call_depth: 64,
        ..VmConfig::default()
    })?;
    realm.eval("function down(n) { return n === 0 ? 0 : 1 + down(n - 1); }")?;
    for _ in 0..20 {
        assert_eq!(eval_str(&mut realm, "down(40)")?, "40");
    }
    let out = eval_str(
        &mut realm,
        "let ok; try { down(10000); } catch (e) { ok = e instanceof RangeError; } ok",
    )?;
    assert_eq!(out, "true");
    assert_eq!(eval_str(&mut realm, "down(40)")?, "40");
    Ok(())
}
