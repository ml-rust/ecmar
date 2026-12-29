//! Integration tests for Plan 17 Item A: cooperative turn-scoped stop signal.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::{EcmaError, Realm, StopHandle, VmConfig};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug)]
enum Mode {
    Interpreter,
    Baseline,
    Cranelift,
    Osr,
    SecondRealm,
}

impl Mode {
    const ALL: [Self; 5] = [
        Self::Interpreter,
        Self::Baseline,
        Self::Cranelift,
        Self::Osr,
        Self::SecondRealm,
    ];
}

fn make_realm(mode: Mode) -> Realm {
    let mut cfg = VmConfig {
        fuel: u64::MAX,
        max_heap_bytes: 256 << 20,
        max_call_depth: 1_000_000,
        ..VmConfig::default()
    };
    match mode {
        Mode::Interpreter => {
            cfg.baseline_threshold = u32::MAX;
            cfg.hot_threshold = u32::MAX;
        }
        Mode::Baseline => {
            cfg.baseline_threshold = 2;
            cfg.hot_threshold = 1_000_000;
            cfg.sync_jit = true;
        }
        Mode::Cranelift => {
            cfg.baseline_threshold = 2;
            cfg.hot_threshold = 20;
            cfg.sync_jit = true;
            cfg.sync_tier2_budget_ns_per_sec = u64::MAX;
        }
        Mode::Osr => {
            cfg.baseline_threshold = 2;
            cfg.hot_threshold = 20;
            cfg.sync_jit = true;
            cfg.sync_tier2_budget_ns_per_sec = u64::MAX;
        }
        Mode::SecondRealm => {
            cfg.baseline_threshold = 2;
            cfg.hot_threshold = 20;
            cfg.sync_jit = true;
            cfg.sync_tier2_budget_ns_per_sec = u64::MAX;
        }
    }
    let mut realm = Realm::with_config(cfg).expect("create realm");
    realm.set_jit_enabled(!matches!(mode, Mode::Interpreter));
    realm
}

fn run_with_stop(mode: Mode, name: &str, warmup: Option<&str>, hang_src: &str) {
    let mut realm = make_realm(mode);
    let other_realm = matches!(mode, Mode::SecondRealm)
        .then(|| realm.create_realm().expect("create second realm"));

    if let Some(w) = warmup {
        let res = match other_realm {
            Some(id) => realm.eval_in_realm(id, w),
            None => realm.eval(w),
        };
        assert!(res.is_ok(), "{name} ({mode:?}) warmup failed: {res:?}");
    }

    let handle = realm.stop_handle();
    let turn = realm.begin_turn();
    let stopper = thread::spawn(move || {
        thread::sleep(Duration::from_millis(15));
        handle.request_stop(turn);
    });

    let err = match other_realm {
        Some(id) => realm.eval_in_realm(id, hang_src),
        None => realm.eval(hang_src),
    };
    let _ = stopper.join();

    assert_eq!(
        err,
        Err(EcmaError::Timeout),
        "{name} ({mode:?}) expected Timeout, got {err:?}"
    );

    // VM remains usable after stop.
    let ok = match other_realm {
        Some(id) => realm.eval_in_realm(id, "1 + 1"),
        None => realm.eval("1 + 1"),
    }
    .expect("eval 1+1 after stop");
    assert_eq!(ok.as_number(), Some(2.0), "{name} ({mode:?}) 1+1 != 2");
}

#[test]
fn stop_handle_is_send_sync_and_outlives_realm() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<StopHandle>();

    let handle;
    let turn;
    {
        let mut realm = Realm::new().expect("create realm");
        handle = realm.stop_handle();
        turn = realm.begin_turn();
    }
    // Using the handle after the realm is dropped is safe and updates the shared atomic word.
    assert!(handle.request_stop(turn));
    assert!(handle.is_stop_requested(turn));
    assert!(!handle.request_stop(turn));
}

#[test]
fn stale_turn_request_does_nothing() {
    let mut realm = make_realm(Mode::Cranelift);
    let handle = realm.stop_handle();

    let t1 = realm.begin_turn();
    let v = realm.eval("1 + 1").expect("turn 1 eval");
    assert_eq!(v.as_number(), Some(2.0));

    let t2 = realm.begin_turn();
    assert_ne!(t1, t2);
    // Late request for old turn t1 must be ignored.
    assert!(!handle.request_stop(t1));
    assert!(!handle.is_stop_requested(t2));

    let v2 = realm
        .eval("var s = 0; for (var i = 0; i < 10000; i++) s += i; s")
        .expect("turn 2 eval must not be stopped by stale turn 1");
    assert_eq!(v2.as_number(), Some(49_995_000.0));
}

#[test]
fn pending_microtasks_stay_queued_after_stop() {
    let mut realm = make_realm(Mode::Interpreter);
    realm.eval("globalThis.ran = 0;").expect("init");
    let cb = realm.eval("(() => { globalThis.ran += 1; })").expect("cb");
    realm.enqueue_microtask(cb);

    let handle = realm.stop_handle();
    let turn = realm.begin_turn();
    let stopper = thread::spawn(move || {
        thread::sleep(Duration::from_millis(10));
        handle.request_stop(turn);
    });
    let err = realm.eval("while (true) {}");
    let _ = stopper.join();
    assert_eq!(err, Err(EcmaError::Timeout));

    // Pending microtask must still be queued and run when host chooses to drain.
    realm
        .drain_microtasks()
        .expect("drain remaining microtasks");
    let ran = realm.eval("globalThis.ran").expect("read ran");
    assert_eq!(ran.as_number(), Some(1.0));
}

#[test]
fn endless_loops_stop_in_all_modes() {
    let cases: &[(&str, Option<&str>, &str)] = &[
        (
            "while",
            Some("function f(n){var i=0;while(n){i=(i+1)|0;}return i} for(var k=0;k<200;k++)f(0);"),
            "f(1)",
        ),
        (
            "for_ever",
            Some(
                "function f(n){var i=0;for(;;){if(!n)break;i=(i+1)|0;}return i} for(var k=0;k<200;k++)f(0);",
            ),
            "f(1)",
        ),
        (
            "do_while",
            Some(
                "function f(n){var i=0;do{i=(i+1)|0;}while(n);return i} for(var k=0;k<200;k++)f(0);",
            ),
            "f(1)",
        ),
        (
            "nested",
            Some(
                "function f(n){var s=0;for(var i=0;i<n;i++){while(n>1){s=(s+1)|0;}}return s} for(var k=0;k<200;k++)f(1);",
            ),
            "f(2)",
        ),
        (
            "catch_loops_again",
            Some(
                "function f(n){try{if(n)throw 1;}catch(e){while(true){}}return 0} for(var k=0;k<200;k++)f(0);",
            ),
            "f(1)",
        ),
        (
            "generator",
            Some("function* g(n){var i=0;while(n){i=(i+1)|0;}yield i;}"),
            "g(1).next()",
        ),
        (
            "async_fn",
            Some("async function af(n){var i=0;while(n){i=(i+1)|0;}return i;}"),
            "af(1)",
        ),
        ("getter", Some("var o={get x(){while(true){}}};"), "o.x"),
        (
            "sort_comparator",
            Some("var arr=[3,1,2,4];"),
            "arr.sort(function(a,b){while(true){}return a-b;})",
        ),
        (
            "forEach_callback",
            Some("var arr=[1,2,3];"),
            "arr.forEach(function(){while(true){}})",
        ),
        (
            "recursion",
            Some("function f(n){return n<=1?n:f(n-1)+f(n-2);} f(15);"),
            "f(100)",
        ),
    ];

    for mode in Mode::ALL {
        for &(name, warmup, hang) in cases {
            run_with_stop(mode, name, warmup, hang);
        }
    }
}

/// Deterministic, load-independent check: once `request_stop` fires from inside a running
/// loop (after warmup / JIT compilation), every tier must exit within at most 2 iterations.
#[test]
fn stop_signal_bounds_post_request_iterations_in_all_modes() {
    let cases: &[(&str, Option<&str>, &str)] = &[
        (
            "while",
            Some(
                "function f(limit){var i=0;var armed=false;while(true){if(armed)globalThis.__after++;if(i===limit){__triggerStop();armed=true;}i=(i+1)|0;if(i>limit+1000)break;}} for(var k=0;k<200;k++)f(-1);",
            ),
            "f(500)",
        ),
        (
            "forEach_callback",
            Some("var arr=[1,2,3];"),
            "arr.forEach(function(){var i=0;var armed=false;while(true){if(armed)globalThis.__after++;if(i===500){__triggerStop();armed=true;}i=(i+1)|0;}})",
        ),
        (
            "sort_comparator",
            Some("var arr=[3,1,2,4];"),
            "arr.sort(function(a,b){var i=0;var armed=false;while(true){if(armed)globalThis.__after++;if(i===500){__triggerStop();armed=true;}i=(i+1)|0;}})",
        ),
        (
            "recursion",
            Some(
                "function f(n){if(globalThis.__armed)globalThis.__after++;if(n===0){__triggerStop();globalThis.__armed=true;}return f(n-1);} ",
            ),
            "f(200)",
        ),
    ];

    for mode in Mode::ALL {
        for &(name, warmup, src) in cases {
            let mut realm = make_realm(mode);
            let handle = realm.stop_handle();
            let turn = realm.begin_turn();
            let trigger_handle = handle.clone();
            realm
                .register_host_fn(
                    "__triggerStop",
                    Box::new(move |_vm, _args| {
                        trigger_handle.request_stop(turn);
                        Ok(ecmar::JsValue::undefined())
                    }),
                )
                .expect("register __triggerStop");
            realm
                .eval("globalThis.__after = 0; globalThis.__armed = false;")
                .expect("init globals");
            if let Some(w) = warmup {
                let res = realm.eval(w);
                assert!(res.is_ok(), "{name} ({mode:?}) warmup failed: {res:?}");
            }
            let err = realm.eval(src);
            assert_eq!(
                err,
                Err(EcmaError::Timeout),
                "{name} ({mode:?}) expected Timeout, got {err:?}"
            );
            let after = realm
                .eval("globalThis.__after")
                .expect("read __after")
                .as_number()
                .expect("__after is number");
            assert!(
                after <= 2.0,
                "{name} ({mode:?}) ran {after} iterations after request_stop (limit 2)"
            );
        }
    }
}

#[test]
fn try_finally_does_not_run_on_stop() {
    for mode in Mode::ALL {
        let mut realm = make_realm(mode);
        let other_realm = matches!(mode, Mode::SecondRealm)
            .then(|| realm.create_realm().expect("create second realm"));
        let init = "globalThis.finallyRan = false;";
        let _ = match other_realm {
            Some(id) => realm.eval_in_realm(id, init),
            None => realm.eval(init),
        }
        .expect("init");

        let handle = realm.stop_handle();
        let turn = realm.begin_turn();
        let stopper = thread::spawn(move || {
            thread::sleep(Duration::from_millis(15));
            handle.request_stop(turn);
        });
        let src = "try { while (true) {} } finally { globalThis.finallyRan = true; }";
        let err = match other_realm {
            Some(id) => realm.eval_in_realm(id, src),
            None => realm.eval(src),
        };
        let _ = stopper.join();
        assert_eq!(err, Err(EcmaError::Timeout), "mode={mode:?}");

        let ran = match other_realm {
            Some(id) => realm.eval_in_realm(id, "globalThis.finallyRan"),
            None => realm.eval("globalThis.finallyRan"),
        }
        .expect("read finallyRan");
        assert_eq!(ran.as_bool(), Some(false), "finally ran in {mode:?}");
    }
}

#[test]
fn builtins_honor_pre_armed_stop_signal() {
    for src in [
        "'abc'.repeat(2000)",
        "new Array(2000).fill('a').join(',')",
        "JSON.stringify({a:1,b:2,c:3})",
        "JSON.parse('[1,2,3]')",
    ] {
        let mut realm = make_realm(Mode::Interpreter);
        let handle = realm.stop_handle();
        let turn = realm.begin_turn();
        assert!(handle.request_stop(turn));
        let err = realm.eval(src);
        assert_eq!(err, Err(EcmaError::Timeout), "src={src}");
        let ok = realm.eval("1 + 1").expect("usable after stop");
        assert_eq!(ok.as_number(), Some(2.0));
    }
}

#[test]
fn large_array_like_and_infinite_iterator_builtins_stop_promptly() {
    let cases: &[(&str, &str)] = &[
        (
            "indexOf",
            "Array.prototype.indexOf.call({length:2**53-1},1)",
        ),
        (
            "includes",
            "Array.prototype.includes.call({length:2**53-1},1)",
        ),
        (
            "lastIndexOf",
            "Array.prototype.lastIndexOf.call({length:2**53-1},1)",
        ),
        ("every", "Array.prototype.every.call({length:2**53-1},x=>1)"),
        (
            "reduce",
            "Array.prototype.reduce.call({length:2**53-1},x=>0)",
        ),
        ("fill", "Array.prototype.fill.call({length:2**53-1},1)"),
        (
            "copyWithin",
            "Array.prototype.copyWithin.call({length:2**53-1},0,5)",
        ),
        (
            "splice",
            "Array.prototype.splice.call({length:2**53-1},0,1)",
        ),
        ("shift", "Array.prototype.shift.call({length:2**53-1})"),
        ("flat", "Array.prototype.flat.call({length:2**53-1})"),
        (
            "concat",
            "var o={length:2**53-1,[Symbol.isConcatSpreadable]:true};[].concat(o)",
        ),
        (
            "new_set_inf",
            "var g={[Symbol.iterator](){return {next(){return {value:1,done:false}}}}};new Set(g)",
        ),
        (
            "from_entries_inf",
            "var g={[Symbol.iterator](){return {next(){return {value:[1,1],done:false}}}}};Object.fromEntries(g)",
        ),
        (
            "promise_all_inf",
            "var g={[Symbol.iterator](){return {next(){return {value:1,done:false}}}}};Promise.all(g)",
        ),
        (
            "spread_inf",
            "var g={[Symbol.iterator](){return {next(){return {value:1,done:false}}}}};[...g]",
        ),
        (
            "iter_helper_inf",
            "function*g(){while(1)yield 1} g().filter(()=>false).next()",
        ),
        ("microrec", "function f(){Promise.resolve().then(f)} f()"),
    ];

    for &(name, src) in cases {
        let mut realm = make_realm(Mode::Interpreter);
        let handle = realm.stop_handle();
        let turn = realm.begin_turn();
        let stopper = thread::spawn(move || {
            thread::sleep(Duration::from_millis(20));
            handle.request_stop(turn);
        });
        let start = Instant::now();
        let res = realm.eval(src).and_then(|_| {
            realm
                .drain_microtasks()
                .map(|_| ecmar::JsValue::undefined())
        });
        let elapsed = start.elapsed();
        let _ = stopper.join();
        realm.end_turn();
        assert_eq!(res, Err(EcmaError::Timeout), "case={name}");
        assert!(
            elapsed < Duration::from_secs(2),
            "case={name} took {elapsed:?}"
        );
        let ok = realm.eval("1 + 1").expect("usable after stop");
        assert_eq!(ok.as_number(), Some(2.0), "case={name}");
    }
}
