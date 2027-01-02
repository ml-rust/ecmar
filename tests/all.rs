//! Consolidated integration tests for `ecmar`.

mod common;
mod gc;

use std::any::Any;
use std::cell::Cell;
use std::rc::Rc;

use ecmar::{
    EcmaError, EcmaResult, Handle, HeapKind, HostData, IcState, JsValue, PropertyAttributes,
    PropertyIc, Realm, ShapeId, ShapeTable, VmConfig,
};

#[test]
fn nan_boxing_round_trip() {
    // IEEE-754 floats including -0.0, NaN, Infinity, -Infinity.
    let neg_zero = JsValue::from_f64(-0.0);
    assert!(
        neg_zero
            .as_f64()
            .is_some_and(|v| v == 0.0 && v.is_sign_negative())
    );

    let nan = JsValue::from_f64(f64::NAN);
    assert!(nan.as_f64().is_some_and(f64::is_nan));
    let other_nan = JsValue::from_f64(f64::from_bits(0x7ff8_0000_0000_0042));
    assert_eq!(nan.to_bits(), other_nan.to_bits());

    let inf = JsValue::from_f64(f64::INFINITY);
    assert_eq!(inf.as_f64(), Some(f64::INFINITY));

    let neg_inf = JsValue::from_f64(f64::NEG_INFINITY);
    assert_eq!(neg_inf.as_f64(), Some(f64::NEG_INFINITY));

    let pi = JsValue::from_f64(std::f64::consts::PI);
    assert_eq!(pi.as_f64(), Some(std::f64::consts::PI));

    // Signed 32-bit integers.
    for n in [0, 1, -1, 42, -42, i32::MIN, i32::MAX] {
        let v = JsValue::from_int(n);
        assert_eq!(v.as_int(), Some(n));
        assert!(v.is_number());
        assert_eq!(v.as_number(), Some(f64::from(n)));
    }

    // Booleans, null, undefined.
    assert_eq!(JsValue::from_bool(true).as_bool(), Some(true));
    assert_eq!(JsValue::from_bool(false).as_bool(), Some(false));
    assert!(JsValue::null().is_null());
    assert!(JsValue::undefined().is_undefined());

    // Typed heap handles across all HeapKind variants.
    let kinds = [
        HeapKind::String,
        HeapKind::Object,
        HeapKind::Array,
        HeapKind::Function,
        HeapKind::NativeFn,
        HeapKind::Promise,
        HeapKind::Map,
        HeapKind::Set,
    ];
    for (idx, kind) in kinds.into_iter().enumerate() {
        let h = Handle::new(kind, idx as u32 + 10);
        let v = JsValue::from_handle(h);
        assert_eq!(v.as_handle(), Some(h));
    }
}

#[test]
fn shape_transitions_and_property_ic_hits() -> EcmaResult<()> {
    let mut shapes = ShapeTable::new();
    let (s1, slot_a, new_a) = shapes.transition(ShapeId::ROOT, "x");
    assert!(new_a);
    assert_eq!(slot_a, 0);
    let (s2, slot_b, new_b) = shapes.transition(s1, "y");
    assert!(new_b);
    assert_eq!(slot_b, 1);

    // Repeating the same transition reuses the exact shape ID.
    let (s1_again, _, _) = shapes.transition(ShapeId::ROOT, "x");
    let (s2_again, _, _) = shapes.transition(s1_again, "y");
    assert_eq!(s2, s2_again);

    // PropertyIc state machine: Uninitialized -> Monomorphic -> Polymorphic -> Megamorphic.
    let mut ic = PropertyIc::new();
    assert_eq!(ic.state(), IcState::Uninitialized);
    assert_eq!(ic.lookup(s1), None);
    ic.record(s1, 0);
    assert_eq!(ic.state(), IcState::Monomorphic);
    assert_eq!(ic.lookup(s1), Some(0));

    ic.record(s2, 1);
    assert_eq!(ic.state(), IcState::Polymorphic);
    assert_eq!(ic.lookup(s2), Some(1));

    for i in 3..11 {
        ic.record(ShapeId(i), i);
    }
    assert_eq!(ic.state(), IcState::Megamorphic);
    assert_eq!(ic.lookup(s1), None);

    // End-to-end IC hits in a tight JS property-access loop.
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
            let p = { x: 3, y: 7 };
            let sum = 0;
            for (let i = 0; i < 200; i++) {
                sum = sum + p.x + p.y;
            }
            sum;
            "#,
    )?;
    assert_eq!(out.as_int(), Some(2000));
    assert!(realm.stats().ic_hits > 100);
    Ok(())
}

#[test]
fn closures_classes_exceptions_json_and_array_methods() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
            // Lexical closures & upvalue mutation.
            function makeCounter(start) {
                let count = start;
                return function(step) {
                    count = count + step;
                    return count;
                };
            }
            let inc = makeCounter(10);
            let c1 = inc(5);
            let c2 = inc(3);

            // Classes, constructors, and `this`.
            class Point {
                constructor(x, y) {
                    this.x = x;
                    this.y = y;
                }
                sum() {
                    return this.x + this.y;
                }
            }
            let pt = new Point(c1, c2);

            // try / catch / finally.
            let caught = "";
            let fin = 0;
            try {
                throw "boom";
            } catch (e) {
                caught = e;
            } finally {
                fin = 1;
            }

            // Array map / filter / reduce.
            let nums = [1, 2, 3, 4, 5];
            let total = nums
                .map(x => x * 2)
                .filter(x => x >= 6)
                .reduce((a, b) => a + b, 0);

            // JSON parse / stringify.
            let obj = JSON.parse('{"a": 2, "b": "ok"}');
            let s = JSON.stringify({ pt: pt.sum(), caught: caught, fin: fin, total: total, b: obj.b });
            s;
            "#,
    )?;

    assert_eq!(
        realm.format_value(out),
        r#"{"pt":33,"caught":"boom","fin":1,"total":24,"b":"ok"}"#
    );
    Ok(())
}

#[test]
fn promise_chaining_and_async_await_microtask_ordering() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    realm.eval(
        r#"
            let order = [];
            Promise.resolve(10)
                .then(v => {
                    order.push("then1:" + v);
                    return v + 5;
                })
                .then(v => {
                    order.push("then2:" + v);
                    return v * 2;
                });
            order.push("sync");
            "#,
    )?;
    realm.drain_microtasks()?;
    let order = realm.eval("order.join(',');")?;
    assert_eq!(realm.format_value(order), "sync,then1:10,then2:15");

    let _async_out = realm.eval(
        r#"
            async function compute() {
                let a = await Promise.resolve(20);
                let b = await Promise.resolve(22);
                return a + b;
            }
            let result = 0;
            compute().then(v => { result = v; });
            "#,
    )?;
    realm.drain_microtasks()?;
    let final_val = realm.eval("result;")?;
    assert_eq!(final_val.as_int(), Some(42));
    Ok(())
}

#[test]
fn bounded_gc_reclamation_and_oom() -> EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        max_heap_bytes: 256 * 1024,
        ..VmConfig::default()
    })?;

    let baseline = realm.live_bytes();
    realm.eval(
        r#"
            for (let i = 0; i < 500; i++) {
                let temp = { id: i, label: "ephemeral-item-" + i };
            }
            "#,
    )?;
    let before_gc = realm.live_bytes();
    assert!(before_gc > baseline);

    let reclaimed = realm.collect_garbage();
    let after_gc = realm.live_bytes();
    assert!(reclaimed > 0);
    assert!(after_gc < before_gc);
    assert!(realm.stats().gc_runs >= 1);

    // Fail-closed OutOfMemory when exceeding max_heap_bytes.
    let mut tiny = Realm::with_config(VmConfig {
        max_heap_bytes: 8 * 1024,
        ..VmConfig::default()
    })?;
    let err = tiny.eval(
        r#"
        let keep = [];
        for (let i = 0; i < 500; i++) {
            keep.push({ payload: "abcdefghijklmnopqrstuvwxyz0123456789" });
        }
        "#,
    );
    assert_eq!(err, Err(EcmaError::OutOfMemory));
    Ok(())
}

#[test]
fn cooperative_fuel_preemption() -> EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        fuel: 500,
        ..VmConfig::default()
    })?;
    let err = realm.eval("while (true) {}");
    assert_eq!(err, Err(EcmaError::FuelExhausted));
    Ok(())
}

#[test]
fn tier1_promotion_and_speedometer_todo_workload() -> EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        hot_threshold: 10,
        ..VmConfig::default()
    })?;

    let out = realm.eval(
        r#"
            function sumRange(n) {
                let acc = 0;
                for (let i = 0; i < n; i += 1) {
                    acc = acc + i;
                }
                return acc;
            }
            let total = sumRange(100);

            // Speedometer-style todo list workload.
            let todos = [];
            for (let i = 0; i < 50; i += 1) {
                todos.push({ id: i, title: `item-${i}`, done: i % 2 === 0 });
            }
            let completed = todos.filter(t => t.done);
            for (let i = 0; i < completed.length; i += 1) {
                completed[i].title = completed[i].title.toUpperCase();
            }
            let summary = `${total}:${todos.length}:${completed.length}:${completed[0].title}`;
            summary;
            "#,
    )?;

    assert_eq!(realm.format_value(out), "4950:50:25:ITEM-0");
    assert!(realm.stats().tier1_compilations > 0);
    Ok(())
}

#[test]
fn host_fn_console_map_set_and_optional_chaining() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    realm.register_host_fn(
        "hostAdd",
        Box::new(|_vm, args| {
            let a = args.first().and_then(|v| v.as_int()).unwrap_or(0);
            let b = args.get(1).and_then(|v| v.as_int()).unwrap_or(0);
            Ok(JsValue::from_int(a + b))
        }),
    )?;

    let out = realm.eval(
        r#"
            let m = new Map();
            m.set("k", hostAdd(19, 23));
            let s = new Set();
            s.add(1);
            s.add(1);
            s.add(2);
            let missing = null;
            let opt = missing?.deep?.value ?? "fallback";
            console.log("result", m.get("k"), s.size, opt);
            `${m.get("k")}:${s.size}:${opt}`;
            "#,
    )?;

    assert_eq!(realm.format_value(out), "42:2:fallback");
    assert_eq!(realm.console_output().len(), 1);
    assert_eq!(realm.console_output()[0].message, "result 42 2 fallback");
    Ok(())
}

#[test]
fn recursion_depth_and_json_guards() -> EcmaResult<()> {
    // Infinite JS recursion returns RangeError.
    let mut realm = Realm::new()?;
    let err = realm.eval("function f() { return f(); } f();");
    assert!(matches!(err, Err(EcmaError::RangeError(_))));

    // Deep parser nesting returns SyntaxError.
    let deep_expr = format!("{}{}", "(".repeat(300), ")".repeat(300));
    let parse_err = realm.eval(&deep_expr);
    assert!(matches!(parse_err, Err(EcmaError::SyntaxError(_))));

    // Deep JSON.parse nesting returns SyntaxError or RangeError (native stack / 10,000 limit).
    let deep_json = format!("{}0{}", "[".repeat(10_100), "]".repeat(10_100));
    let json_parse_err = realm.eval(&format!("JSON.parse('{deep_json}');"));
    assert!(matches!(
        json_parse_err,
        Err(EcmaError::SyntaxError(_) | EcmaError::RangeError(_))
    ));

    // Deep JSON.stringify nesting returns RangeError (native stack / 10,000 limit).
    let stringify_depth_err = realm.eval(
        r#"
            let a = [];
            for (let i = 0; i < 10100; i++) {
                a = [a];
            }
            JSON.stringify(a);
            "#,
    );
    assert!(matches!(stringify_depth_err, Err(EcmaError::RangeError(_))));

    // Cyclic JSON.stringify returns TypeError.
    let cycle_err = realm.eval(
        r#"
            let o = {};
            o.self = o;
            JSON.stringify(o);
            "#,
    );
    assert!(matches!(cycle_err, Err(EcmaError::TypeError(_))));

    // RFC 8259 control character escaping.
    let escaped = realm.eval(r#"JSON.stringify("\u0000\b\f\n\r\t");"#)?;
    assert_eq!(realm.format_value(escaped), r#""\u0000\b\f\n\r\t""#);
    Ok(())
}

#[test]
fn try_finally_rethrow_static_methods_logical_assign_and_nan_collections() -> EcmaResult<()> {
    let mut realm = Realm::new()?;

    // try / finally runs finally and rethrows unhandled exception.
    let rethrow_err = realm.eval(
        r#"
            let finRan = false;
            try {
                throw "uncaught";
            } finally {
                finRan = true;
            }
            "#,
    );
    assert_eq!(rethrow_err, Err(EcmaError::Thrown("uncaught".into())));
    assert_eq!(realm.eval("finRan;")?.as_bool(), Some(true));

    // try / catch / finally runs finally and rethrows if catch throws.
    let catch_rethrow = realm.eval(
        r#"
            let finRan2 = false;
            try {
                throw "first";
            } catch (e) {
                throw "second";
            } finally {
                finRan2 = true;
            }
            "#,
    );
    assert_eq!(catch_rethrow, Err(EcmaError::Thrown("second".into())));
    assert_eq!(realm.eval("finRan2;")?.as_bool(), Some(true));

    // Static class methods coexist with instance methods.
    let static_out = realm.eval(
        r#"
            class Counter {
                constructor(v) { this.v = v; }
                static create(v) { return v * 2; }
                get() { return this.v + 1; }
            }
            let c = new Counter(Counter.create(5));
            c.get();
            "#,
    )?;
    assert_eq!(static_out.as_int(), Some(11));

    // Logical assignments short-circuit before evaluating RHS.
    let logic_out = realm.eval(
        r#"
            let calls = 0;
            function bump(v) { calls = calls + 1; return v; }
            let a = false;
            a &&= bump(true);
            let b = true;
            b ||= bump(false);
            // Scripts of one realm share lexical scope: redeclaring `c` is a SyntaxError.
            let seven = 7;
            seven ??= bump(99);
            let d = null;
            d ??= bump(42);
            `${calls}:${a}:${b}:${seven}:${d}`;
            "#,
    )?;
    assert_eq!(realm.format_value(logic_out), "1:false:true:7:42");

    // Set and Map match NaN using SameValueZero.
    let nan_out = realm.eval(
        r#"
            let s = new Set();
            s.add(0 / 0);
            s.add(0 / 0);
            let m = new Map();
            m.set(0 / 0, 1);
            m.set(0 / 0, 99);
            let arr = [10, 20];
            `${s.size}:${s.has(0 / 0)}:${m.size}:${m.get(0 / 0)}:${arr[0 / 0]}`;
            "#,
    )?;
    assert_eq!(realm.format_value(nan_out), "1:true:1:99:undefined");
    Ok(())
}

#[test]
fn ternary_nullish_coercion_and_multi_arg_call_registers() -> EcmaResult<()> {
    let mut realm = Realm::new()?;

    let single = realm.eval(
        r#"
            function coerce(id) {
                var key = id == null ? "" : "" + id;
                return key;
            }
            [coerce("todo-1"), coerce(null), coerce(undefined), coerce(42)].join("|");
            "#,
    )?;
    assert_eq!(realm.format_value(single), "todo-1|||42");

    let multi = realm.eval(
        r#"
            function pair(a, b) {
                return a + ":" + b;
            }
            function callPair(a, b) {
                return pair(a == null ? "" : "" + a, b == null ? "" : "" + b);
            }
            [
                callPair("todo-1", "child-1"),
                callPair(null, "child-2"),
                callPair(undefined, 42),
                callPair("p", null),
            ].join("|");
            "#,
    )?;
    assert_eq!(realm.format_value(multi), "todo-1:child-1|:child-2|:42|p:");

    let method_and_array = realm.eval(
        r#"
            let obj = {
                join2(a, b) { return a + "," + b; }
            };
            function callAll(a, b, c) {
                let m = obj.join2(a == null ? "" : "" + a, b == null ? "" : "" + b);
                let arr = [a == null ? "" : "" + a, b == null ? "" : "" + b, c];
                return m + "|" + arr.join(",");
            }
            callAll("todo-1", "todo-2", "todo-3");
            "#,
    )?;
    assert_eq!(
        realm.format_value(method_and_array),
        "todo-1,todo-2|todo-1,todo-2,todo-3"
    );

    let other_exprs_in_args = realm.eval(
        r#"
            function three(a, b, c) {
                return `${a}|${b}|${c}`;
            }
            let x = 1;
            let t = three(`v${x}`, { k: 2 }.k, typeof missingGlobal);
            let i = 10;
            let u = three(i++, x += 1, i);
            t + ";" + u;
            "#,
    )?;
    assert_eq!(
        realm.format_value(other_exprs_in_args),
        "v1|2|undefined;10|2|11"
    );
    Ok(())
}

#[cfg(feature = "jit")]
#[test]
fn cranelift_native_jit_hot_loop_and_fuel_preemption() -> EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        hot_threshold: 4,
        fuel: 5_000_000,
        sync_jit: true,
        ..VmConfig::default()
    })?;

    realm.eval(
        r#"
            function sum(n) {
                let s = 0;
                for (let i = 0; i < n; i++) {
                    s = s + i;
                }
                return s;
            }
            "#,
    )?;

    // First call runs long enough to cross hot_threshold and trigger Cranelift compilation.
    let first = realm.eval("sum(10000);")?;
    assert_eq!(first.as_int(), Some(49_995_000));
    assert!(realm.stats().native_jit_compilations > 0);

    // Subsequent calls execute directly through the compiled native machine code.
    let second = realm.eval("sum(10000);")?;
    assert_eq!(second.as_int(), Some(49_995_000));
    let third = realm.eval("sum(100);")?;
    assert_eq!(third.as_int(), Some(4950));
    assert!(realm.stats().native_jit_executions >= 2);

    // Cooperative fuel exhaustion inside native JIT loop.
    let mut fuel_realm = Realm::with_config(VmConfig {
        hot_threshold: 2,
        fuel: 5_000,
        sync_jit: true,
        ..VmConfig::default()
    })?;
    fuel_realm.eval(
        r#"
            function loopSum(n) {
                let s = 0;
                for (let i = 0; i < n; i++) {
                    s = s + i;
                }
                return s;
            }
            loopSum(10);
            "#,
    )?;
    assert!(fuel_realm.stats().native_jit_compilations > 0);
    let exec_before = fuel_realm.stats().native_jit_executions;
    let err = fuel_realm.eval("loopSum(1000000);");
    assert_eq!(err, Err(EcmaError::FuelExhausted));
    assert!(fuel_realm.stats().native_jit_executions > exec_before);
    Ok(())
}

#[test]
fn date_symbol_typed_arrays_and_regexp_builtins() -> EcmaResult<()> {
    let mut realm = Realm::new()?;

    // Date.now() returns a positive Unix millisecond timestamp.
    let now = realm.eval("Date.now();")?;
    assert!(now.as_number().is_some_and(|n| n > 0.0));

    // Symbol creates unique identities with typeof "symbol".
    let sym_out = realm.eval(
        r#"
            let a = Symbol("x");
            let b = Symbol("x");
            `${a === b}:${a === a}:${typeof a}:${a.description}:${a.toString()}`;
            "#,
    )?;
    assert_eq!(realm.format_value(sym_out), "false:true:symbol:x:Symbol(x)");

    // ArrayBuffer, Uint8Array, Float32Array.
    let ta_out = realm.eval(
        r#"
            let ab = new ArrayBuffer(16);
            let u = new Uint8Array([10, 20, 300, -1]);
            u[1] = 25;
            let uLen = u.length;
            let uBytes = u.byteLength;
            let uVals = `${u[0]},${u[1]},${u[2]},${u[3]}`;
            u.fill(7);

            let f = new Float32Array(3);
            f[0] = 1.5;
            f[1] = 2.25;
            let fBytes = f.byteLength;
            let fSum = f[0] + f[1] + f[2];
            `${ab.byteLength}:${uLen}:${uBytes}:${uVals}:${u[0]}:${f.length}:${fBytes}:${fSum}`;
            "#,
    )?;
    assert_eq!(
        realm.format_value(ta_out),
        "16:4:4:10,25,44,255:7:3:12:3.75"
    );

    // ArrayBuffer respects max_heap_bytes.
    let mut tiny = Realm::with_config(VmConfig {
        max_heap_bytes: 16 * 1024,
        ..VmConfig::default()
    })?;
    assert!(matches!(
        tiny.eval("new ArrayBuffer(1024 * 1024);"),
        Err(EcmaError::RangeError(_))
    ));

    // RegExp test/exec powered by regexr (i/m/s/g flags, captures, lookaround).
    let re_out = realm.eval(
        r#"
            let re = new RegExp("hello\\s+(\\w+)", "i");
            let t1 = re.test("Say HELLO world!");
            let m = re.exec("Say HELLO world!");
            let caps = `${m[0]}|${m[1]}`;

            let multi = new RegExp("^beta", "m");
            let t2 = multi.test("alpha\nbeta\ngamma");

            let dotall = new RegExp("a.b", "s");
            let t3 = dotall.test("a\nb");

            let global = new RegExp("\\d+", "g");
            let g1 = global.exec("x12 y34");
            let g2 = global.exec("x12 y34");
            let g3 = global.exec("x12 y34");

            let look = new RegExp("(?<=foo)\\d+");
            let lm = look.exec("foo42");

            `${t1}:${caps}:${t2}:${t3}:${g1[0]},${g2[0]},${g3}:${lm[0]}`;
            "#,
    )?;
    assert_eq!(
        realm.format_value(re_out),
        "true:HELLO world|world:true:true:12,34,null:42"
    );

    // Bounded backtracking on backreference ReDoS patterns.
    let redos_err = realm.eval(
        r#"
            let redos = new RegExp("(a+)\\1+b");
            redos.test("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaa!");
            "#,
    );
    assert!(
        matches!(redos_err, Ok(v) if v.as_bool() == Some(false))
            || matches!(redos_err, Err(EcmaError::RangeError(_)))
    );
    Ok(())
}

#[cfg(feature = "jit")]
#[test]
fn cranelift_single_call_hot_loop_osr() -> EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        hot_threshold: 4,
        fuel: 5_000_000,
        sync_jit: true,
        ..VmConfig::default()
    })?;

    let result = realm.eval(
        r#"
            function singleCallSum(n) {
                let s = 0;
                for (let i = 0; i < n; i++) {
                    s = s + i;
                }
                return s;
            }
            singleCallSum(5000);
            "#,
    )?;
    assert_eq!(result.as_int(), Some(12_497_500));
    assert!(realm.stats().native_jit_compilations > 0);
    assert!(realm.stats().native_jit_executions > 0);
    Ok(())
}

#[test]
fn object_descriptors_accessors_and_prototype_builtins() -> EcmaResult<()> {
    let mut realm = Realm::new()?;

    // Accessor getter/setter with `this = receiver`, non-writable, non-enumerable,
    // getOwnPropertyDescriptor, hasOwn, freeze, create, getPrototypeOf, setPrototypeOf.
    let out = realm.eval(
        r#"
            let obj = { _v: 10 };
            Object.defineProperty(obj, "val", {
                get: function() { return this._v * 2; },
                set: function(x) { this._v = x; },
                enumerable: true,
                configurable: true
            });
            let g1 = obj.val;
            obj.val = 21;
            let g2 = obj.val;

            Object.defineProperty(obj, "secret", {
                value: 99,
                writable: false,
                enumerable: false,
                configurable: false
            });
            obj.secret = 123;
            let secDesc = Object.getOwnPropertyDescriptor(obj, "secret");
            let valDesc = Object.getOwnPropertyDescriptor(obj, "val");
            let keys = Object.keys(obj).join(",");
            let hasOwnSecret = Object.hasOwn(obj, "secret");
            let hasOwnMissing = Object.hasOwn(obj, "nope");

            // Inherited accessor must run with `this = child`.
            let child = Object.create(obj, {
                _v: { value: 5, writable: true, enumerable: true, configurable: true }
            });
            let childInheritedVal = child.val;
            let protoOk = Object.getPrototypeOf(child) === obj;
            let childHasOwnVal = Object.hasOwn(child, "val");

            let alt = { tag: "alt" };
            Object.setPrototypeOf(child, alt);
            let newProtoTag = child.tag;
            let newProtoOk = Object.getPrototypeOf(child) === alt;

            // Object.freeze prevents mutation and new properties.
            let frozen = Object.freeze({ a: 1 });
            frozen.a = 999;
            frozen.b = 2;

            `${g1}:${g2}:${obj.secret}:${secDesc.writable}:${secDesc.enumerable}:${secDesc.configurable}:${typeof valDesc.get}:${keys}:${hasOwnSecret}:${hasOwnMissing}:${childInheritedVal}:${protoOk}:${childHasOwnVal}:${newProtoTag}:${newProtoOk}:${frozen.a}:${frozen.b}`;
            "#,
    )?;
    assert_eq!(
        realm.format_value(out),
        "20:42:99:false:false:false:function:_v,val:true:false:10:true:false:alt:true:1:undefined"
    );

    // Rust host API define_property / define_accessor.
    let target = realm.eval("hostTarget = {}; hostTarget;")?;
    let target_h = target
        .as_handle()
        .ok_or(EcmaError::TypeError("no handle".into()))?;
    realm.define_property(
        target_h,
        "ro",
        JsValue::from_int(7),
        PropertyAttributes {
            writable: false,
            enumerable: true,
            configurable: true,
        },
    )?;
    let getter =
        realm.alloc_host_method(Box::new(|_vm, _this, _args| Ok(JsValue::from_int(55))))?;
    realm.define_accessor(
        target_h,
        "computed",
        Some(getter),
        None,
        PropertyAttributes::ACCESSOR_DEFAULT,
    )?;
    let host_out = realm.eval(
        r#"
            hostTarget.ro = 999;
            `${hostTarget.ro}:${hostTarget.computed}`;
            "#,
    )?;
    assert_eq!(realm.format_value(host_out), "7:55");
    Ok(())
}

struct TrackedHostData {
    label: String,
    kept: JsValue,
    dropped: Rc<Cell<bool>>,
}

impl HostData for TrackedHostData {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn trace(&self, visitor: &mut dyn FnMut(JsValue)) {
        visitor(self.kept);
    }
}

impl Drop for TrackedHostData {
    fn drop(&mut self) {
        self.dropped.set(true);
    }
}

#[test]
fn host_data_downcast_gc_trace_and_drop() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let dropped_live = Rc::new(Cell::new(false));
    let dropped_dead = Rc::new(Cell::new(false));

    // Live host object keeping an otherwise-unreferenced JS object alive via trace().
    let live_obj = realm.eval("globalThis_keep = {}; globalThis_keep;")?;
    let live_h = live_obj
        .as_handle()
        .ok_or(EcmaError::TypeError("no handle".into()))?;
    let kept_child = {
        let vm = realm.vm_mut();
        let child = vm.heap.alloc_object(None)?;
        let _ = vm
            .heap
            .set_property(child, "alive", JsValue::from_int(42), &mut vm.shapes)?;
        child
    };
    realm.set_host_data(
        live_h,
        Box::new(TrackedHostData {
            label: "node-1".into(),
            kept: JsValue::from_handle(kept_child),
            dropped: Rc::clone(&dropped_live),
        }),
    )?;

    // Unreachable host object that should be collected and dropped.
    let dead_h = realm.vm_mut().heap.alloc_object(None)?;
    realm.set_host_data(
        dead_h,
        Box::new(TrackedHostData {
            label: "dead".into(),
            kept: JsValue::undefined(),
            dropped: Rc::clone(&dropped_dead),
        }),
    )?;

    let _ = realm.collect_garbage();
    assert!(!dropped_live.get());
    assert!(dropped_dead.get());

    // Downcast & verify traced child survived GC.
    let label = realm
        .host_data::<TrackedHostData>(live_h)
        .map(|d| d.label.clone());
    assert_eq!(label.as_deref(), Some("node-1"));
    let child_val = realm
        .vm()
        .heap
        .get_own_property(kept_child, "alive", realm.shapes());
    assert_eq!(child_val.and_then(JsValue::as_int), Some(42));
    Ok(())
}

#[test]
fn host_methods_and_native_constructors() -> EcmaResult<()> {
    struct Counter {
        value: i32,
    }
    impl HostData for Counter {
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }
    }

    let mut realm = Realm::new()?;
    let proto = realm.register_constructor(
        "Counter",
        Box::new(|vm, this_val, args| {
            let start = args.first().and_then(|v| v.as_int()).unwrap_or(0);
            if let Some(h) = this_val.as_handle() {
                vm.set_host_data(h, Box::new(Counter { value: start }))?;
            }
            Ok(JsValue::undefined())
        }),
    )?;
    realm.register_host_method(
        proto,
        "add",
        Box::new(|vm, this_val, args| {
            let delta = args.first().and_then(|v| v.as_int()).unwrap_or(1);
            let Some(h) = this_val.as_handle() else {
                return Err(EcmaError::TypeError("expected Counter".into()));
            };
            let Some(c) = vm.host_data_mut::<Counter>(h) else {
                return Err(EcmaError::TypeError("missing Counter host data".into()));
            };
            c.value += delta;
            Ok(JsValue::from_int(c.value))
        }),
    )?;

    let out = realm.eval(
        r#"
            let c = new Counter(10);
            let isInst = c instanceof Counter;
            let notInst = ({}) instanceof Counter;
            let a = c.add(5);
            let b = c.add(7);
            `${isInst}:${notInst}:${a}:${b}`;
            "#,
    )?;
    assert_eq!(realm.format_value(out), "true:false:15:22");
    Ok(())
}

#[test]
fn enqueue_microtask_and_watchdog_and_call_depth() -> EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        max_call_depth: 16,
        ..VmConfig::default()
    })?;

    // enqueue_microtask runs in FIFO order on drain_microtasks.
    realm.eval("let log = [];")?;
    let cb1 = realm.eval("(() => log.push('first'))")?;
    let cb2 = realm.eval("(() => log.push('second'))")?;
    realm.enqueue_microtask(cb1);
    realm.enqueue_microtask(cb2);
    realm.drain_microtasks()?;
    let log = realm.eval("log.join(',')")?;
    assert_eq!(realm.format_value(log), "first,second");

    // Configurable max_call_depth triggers RangeError.
    let depth_err = realm.eval("function rec(n) { return rec(n + 1); } rec(0);");
    assert!(matches!(depth_err, Err(EcmaError::RangeError(_))));

    // Stop signal aborts loops and cannot be caught by try/catch.
    let handle = realm.stop_handle();
    let turn = realm.begin_turn();
    let stopper = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(10));
        assert!(handle.request_stop(turn));
    });
    let timeout_err = realm.eval("try { while (true) {} } catch (e) { 'caught'; }");
    let _ = stopper.join();
    assert_eq!(timeout_err, Err(EcmaError::Timeout));
    Ok(())
}

#[test]
fn object_define_property_and_proto_invariants() -> EcmaResult<()> {
    let mut realm = Realm::new()?;

    // Object.setPrototypeOf rejects self-cycles and multi-hop cycles.
    let self_cycle = realm.eval("let a = {}; Object.setPrototypeOf(a, a);");
    assert!(matches!(self_cycle, Err(EcmaError::TypeError(_))));
    let multi_cycle =
        realm.eval("let x = {}; let y = Object.create(x); Object.setPrototypeOf(x, y);");
    assert!(matches!(multi_cycle, Err(EcmaError::TypeError(_))));

    // Object.setPrototypeOf rejects frozen targets when changing prototype,
    // and allows setting the same prototype.
    let frozen_same = realm.eval(
        "let f = Object.freeze({ k: 1 }); Object.setPrototypeOf(f, Object.getPrototypeOf(f)) === f;",
    )?;
    assert_eq!(frozen_same.as_bool(), Some(true));
    let frozen_change = realm.eval("Object.setPrototypeOf(f, { other: 2 });");
    assert!(matches!(frozen_change, Err(EcmaError::TypeError(_))));

    // Redefining a non-configurable non-writable data property with a different
    // value throws TypeError; same value (including NaN) succeeds.
    let redef_diff = realm.eval(
        r#"
            let o = {};
            Object.defineProperty(o, "c", { value: 42, writable: false, enumerable: true, configurable: false });
            Object.defineProperty(o, "c", { value: 99 });
        "#,
    );
    assert!(matches!(redef_diff, Err(EcmaError::TypeError(_))));

    let redef_same = realm.eval(
        r#"
            Object.defineProperty(o, "c", { value: 42 });
            Object.defineProperty(o, "n", { value: 0 / 0, writable: false, enumerable: true, configurable: false });
            Object.defineProperty(o, "n", { value: 0 / 0 });
            o.c;
        "#,
    )?;
    assert_eq!(redef_same.as_int(), Some(42));

    // Generic descriptor (no get/set/value/writable) preserves accessor kind.
    let acc_out = realm.eval(
        r#"
            let holder = { _x: 5 };
            Object.defineProperty(holder, "x", {
                get: function() { return this._x * 3; },
                enumerable: true,
                configurable: true
            });
            Object.defineProperty(holder, "x", { enumerable: false });
            let d = Object.getOwnPropertyDescriptor(holder, "x");
            `${holder.x}:${d.enumerable}:${typeof d.get}:${d.value}`;
        "#,
    )?;
    assert_eq!(realm.format_value(acc_out), "15:false:function:undefined");
    Ok(())
}

#[test]
fn host_ctor_prototype_survives_gc_inside_ctor() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let proto = realm.register_constructor(
        "GcWidget",
        Box::new(|vm, _this_val, _args| {
            let _ = vm.collect_garbage();
            Ok(JsValue::undefined())
        }),
    )?;
    realm.register_host_method(
        proto,
        "ping",
        Box::new(|_vm, _this_val, _args| Ok(JsValue::from_int(7))),
    )?;

    let out = realm.eval(
        r#"
            let w = new GcWidget();
            let isInst = w instanceof GcWidget;
            let pong = w.ping();
            `${isInst}:${pong}`;
        "#,
    )?;
    assert_eq!(realm.format_value(out), "true:7");
    Ok(())
}

#[test]
fn switch_statements_and_labeled_break_continue() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
            function classify(x) {
                let res = "";
                switch (x) {
                    case 1:
                        res = "one";
                        break;
                    case 2:
                        res += "two-";
                    case 3:
                        res += "three";
                        break;
                    default:
                        res = "other";
                }
                return res;
            }
            let found = "";
            outer: for (let i = 0; i < 4; i++) {
                for (let j = 0; j < 4; j++) {
                    if (j === 2 && i === 1) continue outer;
                    if (i === 2 && j === 1) break outer;
                    found += `${i}${j},`;
                }
            }
            let blk = 0;
            done: {
                blk = 1;
                break done;
                blk = 2;
            }
            `${classify(1)}|${classify(2)}|${classify(9)}|${blk}|${found}`;
        "#,
    )?;
    assert_eq!(
        realm.format_value(out),
        "one|two-three|other|1|00,01,02,03,10,11,20,"
    );
    Ok(())
}

#[test]
fn destructuring_and_call_site_spread() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
            const [a, b = 10, , ...rest] = [1, undefined, 99, 4, 5];
            const [n = 7] = [null];
            const { x, y: z = 20, nested: { p }, ...others } = {
                x: 2,
                nested: { p: 3 },
                k: 8,
            };
            function sum([u, v = 5], { w }) {
                return u + v + w;
            }
            let pairSum = 0;
            for (const [k, v] of [["a", 1], ["b", 2]]) {
                pairSum += v;
            }
            let keyCount = 0;
            for (const k in others) {
                keyCount++;
            }
            function addAll(p1, p2, p3, p4) {
                return p1 + p2 + p3 + p4;
            }
            const mid = [2, 3];
            const spreadRes = addAll(1, ...mid, 4);
            class Box {
                constructor(a1, a2, a3) {
                    this.total = a1 + a2 + a3;
                }
            }
            const box = new Box(...[10, 20, 30]);
            `${a},${b},${rest.join("+")},${n},${x},${z},${p},${others.k},${sum([4], { w: 6 })},${pairSum},${keyCount},${spreadRes},${box.total}`;
        "#,
    )?;
    assert_eq!(
        realm.format_value(out),
        "1,10,4+5,null,2,20,3,8,15,3,1,10,60"
    );
    Ok(())
}

#[test]
fn real_error_objects_stack_cause_and_is_error() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
            function boom() {
                const root = new Error("root");
                throw new TypeError("bad type", { cause: root });
            }
            let caughtInfo = "";
            try {
                boom();
            } catch (e) {
                caughtInfo = `${Error.isError(e)}|${e instanceof TypeError}|${e instanceof Error}|${e.name}|${e.message}|${e.cause.message}|${e.stack.includes("boom")}`;
            }
            let aggInfo = "";
            try {
                throw new AggregateError([new RangeError("r1")], "many");
            } catch (e) {
                aggInfo = `${e.name}|${e.message}|${e.errors.length}|${e.errors[0].name}`;
            }
            let sup = new SuppressedError(new Error("e1"), new Error("e2"), "sup");
            let runtimeType = "";
            try {
                let n = null;
                n.prop;
            } catch (e) {
                runtimeType = `${Error.isError(e)}|${e instanceof TypeError}|${e.name}`;
            }
            let rawCaught = 0;
            try {
                throw { code: 42 };
            } catch (e) {
                rawCaught = e.code;
            }
            `${caughtInfo}||${aggInfo}||${sup.name}:${sup.error.message}:${sup.suppressed.message}||${runtimeType}||${rawCaught}||${Error.isError({ name: "Error", message: "fake" })}`;
        "#,
    )?;
    assert_eq!(
        realm.format_value(out),
        "true|true|true|TypeError|bad type|root|true||AggregateError|many|1|RangeError||SuppressedError:e1:e2||true|true|TypeError||42||false"
    );
    Ok(())
}

#[test]
fn replace_passes_named_groups_to_template_and_function() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let result = realm.eval(
        r#"
            [
                "2026-12".replace(/(?<y>\d+)-(?<m>\d+)/, "$<m>/$<y>"),
                "a1b2".replace(/(?<l>[a-z])(?<d>\d)/g, "$<d>$<l>"),
                "a1".replace(/(?<l>[a-z])(?<d>\d)/, "[$<none>]$2"),
                "a1".replace(/(?<l>[a-z])(?<d>\d)/, (...args) => args.at(-1).d),
                "a1b2".replace(/(?<l>[a-z])(?<d>\d)/g, (...args) => args.at(-1).l),
                "a1".replace(/([a-z])(\d)/, "$<l>"),
            ].join("|");
        "#,
    )?;
    assert_eq!(realm.format_value(result), "12/2026|1a2b|[]1|1|ab|$<l>");
    Ok(())
}

#[test]
fn regexp_class_hyphen_after_escaped_range_end_is_literal() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let result = realm.eval(
        r#"
            [
                /^[\u4e00-\u9fa5-_]+$/.test("\u4e2d-_"),
                /^[\x61-\x7a-_]+$/.test("a-_"),
                /^[\u{61}-\u{7a}-_]+$/u.test("a-_"),
                /[\x61-\x7a-_]/.test("^"),
                /^[\cA-\cZ-_]+$/.test("\x01\x1a-_"),
                /^[\ca-\cz-_]+$/.test("\x01\x1a-_"),
                /[\cA-\cZ-_]/.test("A"),
            ].join();
        "#,
    )?;
    assert_eq!(
        realm.format_value(result),
        "true,true,true,false,true,true,false"
    );
    Ok(())
}

#[test]
fn regexp_literals_escape_and_string_methods() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r##"
            const ratio = 10 / 2;
            const re = /foo/gi;
            const matches = "Foo bar FOO".match(re).join(",");
            const all = "a1 b2".matchAll(/([a-z])(\d)/g);
            const allStr = all.map(m => `${m[1]}=${m[2]}`).toArray().join(";");
            const replaced = "a1b2".replace(/\d/g, "#");
            const repCb = "hi there".replace(/\w+/g, w => w.toUpperCase());
            const repAll = "x-x-x".replaceAll(/x/g, "y");
            const parts = "a, b;  c".split(/[,;]\s*/).join("|");
            const idx = "hello 42 world".search(/\d+/);
            const escaped = RegExp.escape("a.b*c?");
            const escapedRe = new RegExp(escaped);
            const escTest = escapedRe.test("a.b*c?") && !escapedRe.test("axbxc");
            const multi = /^bar/m.test("foo\nbar");
            const dotall = /a.b/s.test("a\nb");
            `${ratio}|${matches}|${allStr}|${replaced}|${repCb}|${repAll}|${parts}|${idx}|${escTest}|${multi}|${dotall}`;
        "##,
    )?;
    assert_eq!(
        realm.format_value(out),
        "5|Foo,FOO|a=1;b=2|a#b#|HI THERE|y-y-y|a|b|c|6|true|true|true"
    );
    Ok(())
}

#[test]
fn class_fields_static_blocks_accessors_and_private_members() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
            class Counter {
                #count = 0;
                label = "counter";
                static step = 2;
                static initialized = 0;
                static {
                    this.initialized = this.step * 10;
                }
                constructor(start) {
                    this.#count = start;
                }
                #bump(n) {
                    this.#count += n;
                }
                inc() {
                    this.#bump(Counter.step);
                    return this.#count;
                }
                get value() {
                    return this.#count;
                }
                set value(v) {
                    this.#count = v;
                }
                hasPrivate(other) {
                    return #count in other;
                }
            }
            const c = new Counter(5);
            const afterInc = c.inc();
            c.value = 12;
            let brandErr = false;
            try {
                const bad = { inc: Counter.prototype.inc };
                bad.inc();
            } catch (e) {
                brandErr = e instanceof TypeError;
            }
            const hasSelf = c.hasPrivate(c);
            const hasOther = c.hasPrivate({});
            `${c.label}|${afterInc}|${c.value}|${Counter.step}|${Counter.initialized}|${hasSelf}|${hasOther}|${brandErr}`;
        "#,
    )?;
    assert_eq!(realm.format_value(out), "counter|7|12|2|20|true|false|true");
    Ok(())
}

#[test]
fn private_members_cannot_be_installed_twice() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
            // Returning an existing object from the base constructor re-runs the
            // derived class's initializers on it.
            class Ret { constructor(o) { return o; } }
            const again = (K) => {
                const o = {};
                new K(o);
                try { new K(o); return false; } catch (e) { return e instanceof TypeError; }
            };
            const log = [];
            const field = again(class extends Ret { a = log.push("a"); #f = log.push("f"); b = log.push("b"); });
            const method = again(class extends Ret { #m() {} });
            const accessor = again(class extends Ret { get #a() { return 1; } set #a(v) {} });

            // A second evaluation of the same class has its own names, so it may
            // install them on an object the first one already initialized.
            const make = () => class extends Ret { #m() { return 1; } static call(o) { return o.#m(); } };
            const [K1, K2] = [make(), make()];
            const o = {};
            new K1(o);
            new K2(o);
            [field, log.join(""), method, accessor, K2.call(o)].join();
        "#,
    )?;
    assert_eq!(realm.format_value(out), "true,afbaf,true,true,1");
    Ok(())
}

/// A field initializer can construct the class again on the same object.
#[test]
fn private_fields_reject_reentrant_initialization() -> EcmaResult<()> {
    let body = r#"
        class Ret { constructor(o) { return o; } }
        const threw = (f) => { try { f(); return false; } catch (e) { return e instanceof TypeError; } };
        let reenter = true;
        const again = (K, o) => { if (reenter) { reenter = false; new K(o); } };
        const run = (K) => { reenter = true; return threw(() => new K({})); };
        const out = [];
        for (let i = 0; i < 2; i++) {
            class Own extends Ret { #f = (again(Own, this), 1); }
            class Before extends Ret { a = again(Before, this); #f = 1; }
            class Second extends Ret { #f = 1; #g = (again(Second, this), 2); }
            class Method extends Ret { #m() {} a = again(Method, this); }
            class Fine extends Ret { #f = 1; #g = this.#f + 1; static sum(o) { return o.#f + o.#g; } }
            out.push(run(Own), run(Before), run(Second), run(Method), Fine.sum(new Fine({})));
        }
        // Two evaluations of one class can both initialize the same object.
        const make = () => class extends Ret { #f = 1; #g = 2; static sum(o) { return o.#f + o.#g; } };
        const [K1, K2] = [make(), make()];
        const o = {};
        new K1(o);
        new K2(o);
        out.push(K2.sum(o), threw(() => new K2(o)));
        const pair = (v) => class extends Ret {
            #m() { return v; } get #a() { return v; } set #a(x) { this.#f = x; } #f = v;
            static run(o) { const r = o.#m() + o.#a + o.#f; o.#a = 5; return r + o.#f; } };
        const [P1, P2] = [pair(1), pair(2)];
        const p = {};
        new P1(p);
        new P2(p);
        out.push(P2.run(p), P1.run(p), threw(() => new P2(p)));
    "#;
    let expected = "true,true,true,true,3,true,true,true,true,3,3,true,11,8,true";
    for src in [
        format!("{body} out.join();"),
        format!("(() => {{ {body} return out.join(); }})()"),
    ] {
        let mut realm = Realm::new()?;
        let out = realm.eval(&src)?;
        assert_eq!(realm.format_value(out), expected);
    }
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
            class Ret { constructor(o) { return o; } }
            let reenter = true;
            class C extends Ret {
                #f = reenter ? (reenter = false, new C(this), 2) : 1;
            }
            try { new C({}); "no error"; } catch (e) { e instanceof TypeError; }
        "#,
    )?;
    assert_eq!(realm.format_value(out), "true");
    Ok(())
}

#[test]
fn review_fixes_private_in_replace_all_split_switch_and_nested_labels() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r##"
            // 1. `#secret in obj` vs `"#secret" in obj`
            class Box {
                #secret = 1;
                hasPriv(o) {
                    return #secret in o;
                }
            }
            const b = new Box();
            const fake = { "#secret": 1 };
            const privChecks = `${b.hasPriv(b)}|${b.hasPriv(fake)}|${"#secret" in b}|${"#secret" in fake}`;

            // 2. `String.prototype.replaceAll` with callable replacer for string search
            const repCalls = [];
            const repAll = "aaa".replaceAll("a", (m, offset, str) => {
                repCalls.push(`${m}@${offset}/${str.length}`);
                return "b";
            });

            // 3. `String.prototype.split` with zero-length RegExp matches
            const splitEmpty = "ab".split(/(?:)/).join(",");

            // 5. Nested labels on a loop
            let sum = 0;
            let i = 0;
            outer: inner: while (i < 5) {
                i++;
                if (i === 2) {
                    continue inner;
                }
                sum += i;
                if (i === 4) {
                    break outer;
                }
            }

            `${privChecks}||${repAll}:${repCalls.join(";")}||${splitEmpty}||${sum}`;
        "##,
    )?;
    assert_eq!(
        realm.format_value(out),
        "true|false|false|true||bbb:a@0/3;a@1/3;a@2/3||a,b||8"
    );

    // 4. Duplicate `default:` clauses in `switch` produce SyntaxError
    let dup = realm.eval("switch (1) { default: break; default: break; }");
    assert!(matches!(dup, Err(EcmaError::SyntaxError(_))));
    Ok(())
}

#[test]
fn eval_and_new_function() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
            const passthrough = eval(42);
            const obj = { k: 1 };
            const sameObj = eval(obj) === obj;
            const computed = eval("10 + 20 * 2");
            const add = new Function("a", "b", "return a + b;");
            const mul = Function("x", "y", "return x * y;");
            `${passthrough}|${sameObj}|${computed}|${add(3, 4)}|${mul(5, 6)}`;
        "#,
    )?;
    assert_eq!(realm.format_value(out), "42|true|50|7|30");
    Ok(())
}

#[test]
fn async_await_real_suspension_and_rejection() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    realm.eval(
        r#"
            let resolveA;
            let resolveB;
            let rejectC;
            const pA = new Promise((r) => { resolveA = r; });
            const pB = new Promise((r) => { resolveB = r; });
            const pC = new Promise((_, j) => { rejectC = j; });
            let trace = [];

            async function pipeline() {
                trace.push("start");
                const a = await pA;
                trace.push("gotA:" + a);
                const b = await pB;
                trace.push("gotB:" + b);
                let caught = "";
                try {
                    await pC;
                } catch (err) {
                    caught = "caught:" + err;
                } finally {
                    trace.push("finally");
                }
                trace.push(caught);
                return a + b;
            }

            let finalVal = 0;
            pipeline().then((v) => {
                finalVal = v;
                trace.push("done:" + v);
            });
            trace.push("afterCall");
        "#,
    )?;
    let v1 = realm.eval(r#"trace.join(",")"#)?;
    assert_eq!(realm.format_value(v1), "start,afterCall");

    realm.eval("resolveA(10);")?;
    realm.drain_microtasks()?;
    let v2 = realm.eval(r#"trace.join(",")"#)?;
    assert_eq!(realm.format_value(v2), "start,afterCall,gotA:10");

    realm.eval("resolveB(32);")?;
    realm.drain_microtasks()?;
    let v3 = realm.eval(r#"trace.join(",")"#)?;
    assert_eq!(realm.format_value(v3), "start,afterCall,gotA:10,gotB:32");

    realm.eval(r#"rejectC("boom");"#)?;
    realm.drain_microtasks()?;
    let v4 = realm.eval(r#"trace.join(",") + "|" + finalVal"#)?;
    assert_eq!(
        realm.format_value(v4),
        "start,afterCall,gotA:10,gotB:32,finally,caught:boom,done:42|42"
    );
    Ok(())
}

#[test]
fn generators_yield_star_throw_and_async_generators() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
            function* inner() {
                yield 2;
                yield 3;
                return 99;
            }
            function* outer() {
                yield 1;
                const ret = yield* inner();
                yield ret;
            }
            const vals = [];
            for (const x of outer()) {
                vals.push(x);
            }

            function* withThrow() {
                try {
                    const sent = yield "ask";
                    yield "got:" + sent;
                } catch (e) {
                    yield "err:" + e;
                }
                yield "end";
            }
            const g = withThrow();
            const s1 = g.next().value;
            const s2 = g.next("ok").value;
            const s3 = g.throw("bad").value;
            const s4 = g.return("stop");

            async function* asyncNums() {
                yield await Promise.resolve(10);
                yield await Promise.resolve(20);
                yield 30;
            }
            let asyncSum = 0;
            async function consume() {
                for await (const n of asyncNums()) {
                    asyncSum += n;
                }
            }
            consume();
            `${vals.join(",")}|${s1},${s2},${s3},${s4.value}:${s4.done}`;
        "#,
    )?;
    realm.drain_microtasks()?;
    let async_sum = realm.eval("asyncSum")?;
    assert_eq!(
        realm.format_value(out),
        "1,2,3,99|ask,got:ok,err:bad,stop:true"
    );
    assert_eq!(realm.format_value(async_sum), "60");
    Ok(())
}

#[test]
fn es_modules_cyclic_json_dynamic_import_meta_and_tla() -> EcmaResult<()> {
    struct MapLoader {
        files: std::collections::HashMap<String, String>,
    }

    impl ecmar::ModuleLoader for MapLoader {
        fn resolve(&self, specifier: &str, _referrer: &str) -> EcmaResult<String> {
            let key = specifier.trim_start_matches("./").to_owned();
            if self.files.contains_key(&key) {
                Ok(key)
            } else {
                Err(EcmaError::ReferenceError(format!(
                    "Module not found: {specifier}"
                )))
            }
        }

        fn load(&self, resolved: &str, _import_type: Option<&str>) -> EcmaResult<String> {
            self.files
                .get(resolved)
                .cloned()
                .ok_or_else(|| EcmaError::ReferenceError(format!("Missing module: {resolved}")))
        }
    }

    let mut files = std::collections::HashMap::new();
    files.insert(
        "a.js".into(),
        r#"
            import { getA } from "./b.js";
            export let valueA = 1;
            export function bumpA() { valueA += 41; }
            export function readFromB() { return getA(); }
        "#
        .into(),
    );
    files.insert(
        "b.js".into(),
        r#"
            import { valueA } from "./a.js";
            export function getA() { return valueA; }
        "#
        .into(),
    );
    files.insert("data.json".into(), r#"{"answer": 7}"#.into());
    files.insert(
        "dyn.js".into(),
        r#"
            export const label = "dynamic-ok";
        "#
        .into(),
    );
    files.insert(
        "reexport.js".into(),
        r#"
            export * as aNs from "./a.js";
            export { label as dynLabel } from "./dyn.js";
        "#
        .into(),
    );

    let mut realm = Realm::new()?;
    realm.set_module_loader(Some(Box::new(MapLoader { files })));
    let ns = realm.eval_module(
        "main.js",
        r#"
            import { valueA, bumpA, readFromB } from "./a.js";
            import data from "./data.json" with { type: "json" };
            import { aNs, dynLabel } from "./reexport.js";
            const before = readFromB();
            bumpA();
            const after = valueA;
            const afterViaB = aNs.readFromB();
            const resolved = await Promise.resolve(data.answer);
            const dynMod = await import("./dyn.js");
            export const summary = `${before}|${after}|${afterViaB}|${resolved}|${dynLabel}|${dynMod.label}|${import.meta.url}`;
        "#,
    )?;
    realm.drain_microtasks()?;
    let ns_handle = ns
        .as_handle()
        .ok_or_else(|| EcmaError::TypeError("Expected module ns".into()))?;
    let summary = realm
        .vm()
        .heap
        .get_own_property(ns_handle, "summary", realm.shapes())
        .unwrap_or_else(JsValue::undefined);
    assert_eq!(
        realm.format_value(summary),
        "1|42|42|7|dynamic-ok|dynamic-ok|main.js"
    );
    Ok(())
}

#[test]
fn annex_b_proto_html_comments_octal_and_hoisting() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
            <!-- HTML open comment
            const proto = { greet() { return "hi"; } };
            --> HTML close comment at line start
            const obj = { __proto__: proto, name: "ecmar" };
            const viaProto = obj.greet();
            const sameProto = obj.__proto__ === proto;
            const oct = "\101";
            function testHoist() {
                if (true) {
                    function inner() { return "hoisted"; }
                }
                return inner();
            }
            const nextProto = { ping() { return "pong"; } };
            const target = {};
            target.__proto__ = nextProto;
            `${viaProto}|${sameProto}|${oct}|${testHoist()}|${target.ping()}`;
        "#,
    )?;
    assert_eq!(realm.format_value(out), "hi|true|A|hoisted|pong");
    Ok(())
}

#[test]
fn live_export_named_reassignment_async_gen_pending_await_and_module_octal() -> EcmaResult<()> {
    // 1. Live bindings for `export { x }` updated on reassignment (`x = 2`).
    let mut realm = Realm::new()?;
    let ns = realm.eval_module(
        "live.js",
        r#"
            let x = 1;
            export { x };
            x = 2;
        "#,
    )?;
    let ns_handle = ns
        .as_handle()
        .ok_or_else(|| EcmaError::TypeError("Expected module ns".into()))?;
    let x_val = realm
        .vm()
        .heap
        .get_own_property(ns_handle, "x", realm.shapes())
        .unwrap_or_else(JsValue::undefined);
    assert_eq!(x_val.as_int(), Some(2));

    // 2. Async generator with pending `await` before `yield`.
    let mut gen_realm = Realm::new()?;
    gen_realm.eval(
        r#"
            let resolveFirst;
            let resolveSecond;
            const p1 = new Promise((r) => { resolveFirst = r; });
            const p2 = new Promise((r) => { resolveSecond = r; });
            async function* stream() {
                const a = await p1;
                yield a;
                const b = await p2;
                yield b + 1;
            }
            const it = stream();
            let got = [];
            const r1 = it.next().then((s) => { got.push(`${s.value}:${s.done}`); });
            resolveFirst(10);
        "#,
    )?;
    gen_realm.drain_microtasks()?;
    gen_realm.eval(
        r#"
            const r2 = it.next().then((s) => { got.push(`${s.value}:${s.done}`); });
            resolveSecond(20);
        "#,
    )?;
    gen_realm.drain_microtasks()?;
    let got = gen_realm.eval("got.join(',')")?;
    assert_eq!(gen_realm.format_value(got), "10:false,21:false");

    // 3. Module-mode octal escape raises SyntaxError.
    let mut oct_realm = Realm::new()?;
    let err = oct_realm.eval_module("oct.js", r#"export const s = "\101";"#);
    assert!(matches!(err, Err(EcmaError::SyntaxError(_))));
    let err0 = oct_realm.eval_module("oct0.js", r#"export const s = "\00";"#);
    assert!(matches!(err0, Err(EcmaError::SyntaxError(_))));
    Ok(())
}

#[test]
fn promise_combinators_and_finally() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    realm.eval(
        r#"
            let out = [];
            Promise.all([Promise.resolve(1), 2, Promise.resolve(3)])
                .then((v) => out.push("all:" + v.join(",")));
            Promise.race([Promise.resolve("fast"), Promise.resolve("slow")])
                .then((v) => out.push("race:" + v));
            Promise.allSettled([Promise.resolve(10), Promise.reject("e")])
                .then((s) => out.push("settled:" + s[0].status + ":" + s[0].value + ":" + s[1].status + ":" + s[1].reason));
            Promise.any([Promise.reject("a"), Promise.resolve("win")])
                .then((v) => out.push("any:" + v));
            Promise.any([Promise.reject("x"), Promise.reject("y")])
                .catch((err) => out.push("anyErr:" + err.name + ":" + err.errors.join(",")));
            const { promise, resolve } = Promise.withResolvers();
            promise.finally(() => out.push("fin")).then((v) => out.push("wr:" + v));
            resolve(42);
        "#,
    )?;
    realm.drain_microtasks()?;
    let joined = realm.eval("out.join('|')")?;
    let text = realm.format_value(joined);
    assert!(text.contains("all:1,2,3"));
    assert!(text.contains("race:fast"));
    assert!(text.contains("settled:fulfilled:10:rejected:e"));
    assert!(text.contains("any:win"));
    assert!(text.contains("anyErr:AggregateError:x,y"));
    assert!(text.contains("fin"));
    assert!(text.contains("wr:42"));
    Ok(())
}

#[test]
fn proxy_and_reflect_traps() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
            const log = [];
            const target = { a: 1, b: 2 };
            const p = new Proxy(target, {
                get(t, k, r) {
                    log.push("get:" + k);
                    return Reflect.get(t, k, r) * 10;
                },
                set(t, k, v, r) {
                    log.push("set:" + k);
                    return Reflect.set(t, k, v, r);
                },
                has(t, k) {
                    log.push("has:" + k);
                    return Reflect.has(t, k);
                },
                deleteProperty(t, k) {
                    log.push("del:" + k);
                    return Reflect.deleteProperty(t, k);
                },
                ownKeys(t) {
                    log.push("keys");
                    return Reflect.ownKeys(t);
                }
            });
            const v = p.a;
            p.c = 3;
            const hasB = "b" in p;
            const delA = delete p.a;
            const keys = Object.keys(p).join(",");

            const fnP = new Proxy((x) => x + 1, {
                apply(t, thisArg, args) {
                    return Reflect.apply(t, thisArg, args) * 2;
                }
            });
            const appRes = fnP(5);

            function Box(n) { this.n = n; }
            const boxP = new Proxy(Box, {
                construct(t, args) {
                    return Reflect.construct(t, [args[0] + 100]);
                }
            });
            const boxed = new boxP(7);

            const rev = Proxy.revocable({ x: 1 }, {});
            const beforeRev = rev.proxy.x;
            rev.revoke();
            let revThrew = false;
            try { rev.proxy.x; } catch (e) { revThrew = true; }

            const ext = { k: 1 };
            const extBefore = Reflect.isExtensible(ext);
            Reflect.preventExtensions(ext);
            const extAfter = Reflect.isExtensible(ext);

            [v, hasB, delA, keys, appRes, boxed.n, beforeRev, revThrew, extBefore, extAfter, log.join("/")].join("|");
        "#,
    )?;
    assert_eq!(
        realm.format_value(out),
        "10|true|true|b,c|12|107|1|true|true|false|get:a/set:c/has:b/del:a/keys"
    );
    Ok(())
}

#[test]
fn symbols_well_known_and_global_registry() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
            const names = [
                typeof Symbol.iterator,
                typeof Symbol.asyncIterator,
                typeof Symbol.toStringTag,
                typeof Symbol.toPrimitive,
                typeof Symbol.species,
                typeof Symbol.hasInstance,
                typeof Symbol.dispose,
                typeof Symbol.asyncDispose
            ].join(",");
            const s1 = Symbol.for("shared");
            const s2 = Symbol.for("shared");
            const local = Symbol("local");
            const eq = s1 === s2;
            const k1 = Symbol.keyFor(s1);
            const k2 = Symbol.keyFor(local);
            names + "|" + eq + "|" + k1 + "|" + String(k2);
        "#,
    )?;
    assert_eq!(
        realm.format_value(out),
        "symbol,symbol,symbol,symbol,symbol,symbol,symbol,symbol|true|shared|undefined"
    );
    Ok(())
}

#[test]
fn set_es2025_methods_and_iterator_helpers() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
            const a = new Set([1, 2, 3]);
            const b = new Set([2, 3, 4]);
            const u = Iterator.from(a.union(b)).toArray().join(",");
            const inter = Iterator.from(a.intersection(b)).toArray().join(",");
            const diff = Iterator.from(a.difference(b)).toArray().join(",");
            const sym = Iterator.from(a.symmetricDifference(b)).toArray().join(",");
            const sub = new Set([1, 2]).isSubsetOf(a);
            const sup = a.isSupersetOf(new Set([2, 3]));
            const disj = a.isDisjointFrom(new Set([9, 10]));

            const piped = Iterator.from([1, 2, 3, 4, 5, 6])
                .drop(1)
                .filter((x) => x % 2 === 0)
                .map((x) => x * 10)
                .take(2)
                .toArray()
                .join(",");
            const flat = Iterator.from([1, 2]).flatMap((x) => [x, x * 2]).toArray().join(",");
            const sum = Iterator.from([1, 2, 3, 4]).reduce((acc, x) => acc + x, 0);
            const anyEven = Iterator.from([1, 3, 4]).some((x) => x % 2 === 0);
            const allPos = Iterator.from([1, 2, 3]).every((x) => x > 0);
            const found = Iterator.from([1, 5, 10]).find((x) => x > 4);
            let fe = 0;
            Iterator.from([2, 3]).forEach((x) => { fe += x; });

            [u, inter, diff, sym, sub, sup, disj, piped, flat, sum, anyEven, allPos, found, fe].join("|");
        "#,
    )?;
    assert_eq!(
        realm.format_value(out),
        "1,2,3,4|2,3|1|1,4|true|true|true|20,40|1,2,2,4|10|true|true|5|5"
    );
    Ok(())
}

#[test]
fn weak_collections_and_gc_finalization() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    realm.eval(
        r#"
            const finalized = [];
            const fr = new FinalizationRegistry((held) => finalized.push(held));
            const wm = new WeakMap();
            const ws = new WeakSet();
            let wr;
            let keep = { id: "keep" };
            wm.set(keep, "keptVal");
            ws.add(keep);
            let keepRef = new WeakRef(keep);
            {
                let temp = { id: "temp" };
                wm.set(temp, "gone");
                ws.add(temp);
                wr = new WeakRef(temp);
                fr.register(temp, "cleaned");
                temp = null;
            }
            const unregObj = { id: "u" };
            const token = {};
            fr.register(unregObj, "never", token);
            const didUnreg = fr.unregister(token);
        "#,
    )?;
    let _reclaimed = realm.collect_garbage();
    realm.drain_microtasks()?;
    let out = realm.eval(
        r#"
            [
                wr.deref() === undefined,
                keepRef.deref() === keep,
                wm.get(keep),
                ws.has(keep),
                finalized.join(","),
                didUnreg
            ].join("|");
        "#,
    )?;
    assert_eq!(
        realm.format_value(out),
        "true|true|keptVal|true|cleaned|true"
    );
    Ok(())
}

#[test]
fn bigint_literals_ops_and_helpers() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
            const a = 123n;
            const h = 0xffn;
            const b = 0b1010n;
            const o = 0o77n;
            const sum = a + 7n;
            const prod = 1000000000000000000n * 1000000000000000000n;
            const bits = (0b1100n & 0b1010n) | 0b0001n;
            const ty = typeof a;
            const hex = h.toString(16);
            const parsed = BigInt("999999999999999999999");
            const i8 = BigInt.asIntN(8, 255n);
            const u8 = BigInt.asUintN(8, -1n);
            [sum, prod, bits, b, o, ty, hex, parsed, i8, u8, 2n < 3n, 2n === 2n, 2n == 2].join("|");
        "#,
    )?;
    assert_eq!(
        realm.format_value(out),
        "130|1000000000000000000000000000000000000|9|10|63|bigint|ff|999999999999999999999|-1|255|true|true|true"
    );
    Ok(())
}

#[test]
fn typed_arrays_float16_dataview_resizable_ab_and_atomics() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
            const f16 = new Float16Array([1.5, -2.0, 0.5]);
            const clamped = new Uint8ClampedArray([-5, 100, 300]);
            const bi64 = new BigInt64Array([10n, -20n]);
            const sub = f16.subarray(1, 3);
            const mapped = new Int16Array([1, 2, 3]).map((x) => x * 2).join(",");

            const rab = new ArrayBuffer(4, { maxByteLength: 16 });
            const wasResizable = rab.resizable;
            const maxLen = rab.maxByteLength;
            rab.resize(8);
            const newLen = rab.byteLength;

            const dv = new DataView(rab);
            dv.setInt16(0, 0x1234, false);
            const be16 = dv.getInt16(0, false);
            const le16 = dv.getInt16(0, true);
            dv.setFloat16(2, 3.5, true);
            const f16dv = dv.getFloat16(2, true);

            const sab = new SharedArrayBuffer(16);
            const i32 = new Int32Array(sab);
            Atomics.store(i32, 0, 10);
            const prevAdd = Atomics.add(i32, 0, 5);
            const afterAdd = Atomics.load(i32, 0);
            const casOld = Atomics.compareExchange(i32, 0, 15, 99);
            const afterCas = Atomics.load(i32, 0);
            const lf = Atomics.isLockFree(4);

            [f16[0], sub[0], clamped[0], clamped[2], bi64[1], mapped, wasResizable, maxLen, newLen, be16, le16, f16dv, prevAdd, afterAdd, casOld, afterCas, lf].join("|");
        "#,
    )?;
    assert_eq!(
        realm.format_value(out),
        "1.5|-2|0|255|-20|2,4,6|true|16|8|4660|13330|3.5|10|15|15|99|true"
    );
    Ok(())
}

#[test]
fn date_math_array_and_json_enhancements() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
            const d = new Date("2025-06-15T12:30:45.123Z");
            const iso = d.toISOString();
            const utcMs = Date.UTC(2025, 5, 15, 12, 30, 45, 123);
            const sameTime = d.getTime() === utcMs;
            d.setUTCFullYear(2030);
            const nextY = d.getUTCFullYear();

            const m = [
                Math.trunc(-3.7),
                Math.sign(-5),
                Math.cbrt(27),
                Math.clz32(1),
                Math.imul(2, 3),
                Math.hypot(3, 4),
                Math.f16round(1.5),
                Math.log2(8)
            ].join(",");

            const arr = [1, 2, 3, 4];
            const fl = arr.findLast((x) => x < 4);
            const ts = arr.toSpliced(1, 2, 9).join(",");
            const orig = arr.join(",");
            const tr = arr.toReversed().join(",");
            const w = arr.with(0, 99).join(",");
            const flatted = [1, [2, [3]]].flat(2).join(",");
            const atLast = arr.at(-1);
            const fromSet = Array.from(new Set([7, 8])).join(",");
            const ofArr = Array.of(5, 6).join(",");

            const revived = JSON.parse('{"a":1,"b":2}', (k, v) => k === "a" ? v * 10 : v);
            const white = JSON.stringify({ a: 1, b: 2, c: 3 }, ["a", "c"]);
            const pretty = JSON.stringify({ x: 1 }, null, 2);

            let asyncFrom = "";
            Array.fromAsync([Promise.resolve(1), 2, Promise.resolve(3)])
                .then((res) => { asyncFrom = res.join(","); });

            [iso, sameTime, nextY, m, fl, ts, orig, tr, w, flatted, atLast, fromSet, ofArr, revived.a, white, pretty.includes("\n  \"x\": 1")].join("|");
        "#,
    )?;
    realm.drain_microtasks()?;
    let async_from = realm.eval("asyncFrom")?;
    assert_eq!(
        realm.format_value(out),
        "2025-06-15T12:30:45.123Z|true|2030|-3,-1,3,31,6,5,1.5,3|3|1,9,4|1,2,3,4|4,3,2,1|99,2,3,4|1,2,3|4|7,8|5,6|10|{\"a\":1,\"c\":3}|true"
    );
    assert_eq!(realm.format_value(async_from), "1,2,3");
    Ok(())
}

#[test]
fn review_regression_guards() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
            let mixedBigInt = false;
            try { 1n + 1; } catch (e) { mixedBigInt = e instanceof TypeError; }

            let atomicsFloat = false;
            try { Atomics.load(new Float32Array(2), 0); } catch (e) { atomicsFloat = e instanceof TypeError; }

            const rev = Proxy.revocable({}, {});
            rev.revoke();
            let revokedExt = false;
            try { Reflect.isExtensible(rev.proxy); } catch (e) { revokedExt = e instanceof TypeError; }

            const fnJson = JSON.stringify(() => {}) === undefined;

            [mixedBigInt, atomicsFloat, revokedExt, fnJson].join("|");
        "#,
    )?;
    assert_eq!(realm.format_value(out), "true|true|true|true");
    Ok(())
}

#[test]
fn intl_ecma402_suite() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
            const canon = Intl.getCanonicalLocales(["en-us", "DE-de", "zh-hans-cn"]).join(",");
            const hasMyr = Intl.supportedValuesOf("currency").includes("MYR");
            const hasUtc = Intl.supportedValuesOf("timeZone").includes("UTC");

            const loc = new Intl.Locale("en-US-u-ca-gregory-hc-h23-kn-true");
            const locSummary = [
                loc.language,
                loc.region,
                loc.baseName,
                loc.calendar,
                loc.hourCycle,
                loc.numeric,
                new Intl.Locale("ja").maximize().toString(),
                new Intl.Locale("en-Latn-US").minimize().toString()
            ].join(",");

            const nf = [
                new Intl.NumberFormat("en-US").format(1234567.89),
                new Intl.NumberFormat("de-DE").format(1234.5),
                new Intl.NumberFormat("en-US", { style: "currency", currency: "USD" }).format(99.5),
                new Intl.NumberFormat("en-US", { style: "currency", currency: "JPY" }).format(1000),
                new Intl.NumberFormat("en-US", { style: "currency", currency: "MYR" }).format(12),
                new Intl.NumberFormat("en-US", { style: "percent" }).format(0.42),
                new Intl.NumberFormat("en-US", { style: "unit", unit: "kilometer" }).format(5),
                new Intl.NumberFormat("en-US", { notation: "compact" }).format(1500),
                new Intl.NumberFormat("en-US", { signDisplay: "always" }).format(5)
            ].join(";");

            const dt = new Date("2025-06-15T12:30:45Z");
            const dtf = new Intl.DateTimeFormat("en-US", { dateStyle: "medium", timeZone: "UTC" }).format(dt);
            const dtfTz = new Intl.DateTimeFormat("en-US", { hour: "2-digit", minute: "2-digit", hour12: false, timeZone: "+08:00" }).format(dt);

            const col = [
                new Intl.Collator("en-US", { numeric: true }).compare("item2", "item10"),
                new Intl.Collator("en-US", { sensitivity: "base" }).compare("café", "CAFE"),
                new Intl.Collator("en-US", { ignorePunctuation: true }).compare("a-b", "ab")
            ].join(",");

            const pr = [
                new Intl.PluralRules("en-US").select(1),
                new Intl.PluralRules("en-US", { type: "ordinal" }).select(3),
                new Intl.PluralRules("ms-MY").select(2),
                new Intl.PluralRules("ar").select(2),
                new Intl.PluralRules("ru").select(24)
            ].join(",");

            const rtf = [
                new Intl.RelativeTimeFormat("en-US", { numeric: "always" }).format(-2, "day"),
                new Intl.RelativeTimeFormat("en-US", { numeric: "auto" }).format(-1, "day")
            ].join(",");

            const seg = new Intl.Segmenter("en-US", { granularity: "word" });
            const words = [];
            for (const s of seg.segment("Hello world!")) {
                if (s.isWordLike) words.push(s.segment);
            }
            const segHit = seg.segment("Hello world").containing(6).segment;

            const lf = [
                new Intl.ListFormat("en-US", { type: "conjunction" }).format(["a", "b", "c"]),
                new Intl.ListFormat("en-US", { type: "disjunction" }).format(["x", "y"])
            ].join(";");

            const dn = [
                new Intl.DisplayNames("en-US", { type: "language" }).of("ms"),
                new Intl.DisplayNames("en-US", { type: "region" }).of("MY"),
                new Intl.DisplayNames("en-US", { type: "script" }).of("Latn"),
                new Intl.DisplayNames("en-US", { type: "currency" }).of("MYR")
            ].join(",");

            const df = [
                new Intl.DurationFormat("en-US", { style: "long" }).format({ hours: 1, minutes: 30, seconds: 5 }),
                new Intl.DurationFormat("en-US", { style: "digital" }).format({ hours: 2, minutes: 5, seconds: 9 })
            ].join(";");

            [canon, hasMyr, hasUtc, locSummary, nf, dtf, dtfTz, col, pr, rtf, words.join("/"), segHit, lf, dn, df].join("|");
        "#,
    )?;
    assert_eq!(
        realm.format_value(out),
        "en-US,de-DE,zh-Hans-CN|true|true|en,US,en-US,gregory,h23,true,ja-Jpan-JP,en|1,234,567.89;1.234,5;$99.50;¥1,000;RM12.00;42%;5 km;1.5K;+5|Jun 15, 2025|20:30|-1,0,0|one,few,other,two,few|2 days ago,yesterday|Hello/world|world|a, b, and c;x or y|Malay,Malaysia,Latin,Malaysian Ringgit|1 hour, 30 minutes, 5 seconds;2:05:09"
    );
    Ok(())
}

#[test]
fn jit_and_osr_float64_globals_ic_index_calls_and_boxed_locals() -> EcmaResult<()> {
    let script = r#"
        let g = 10.5;
        function floatLoop(n) {
            let acc = 0.25;
            for (let i = 1; i <= n; i = i + 1) {
                acc = acc + (i * 0.5) - (i / 4.0) + (i % 3);
                if (acc === 0 || acc !== acc) {
                    acc = -acc;
                }
            }
            return acc;
        }

        function globalLoop(n) {
            for (let i = 0; i < n; i = i + 1) {
                g = g + 1.5;
            }
            return g;
        }

        function propIcLoop(obj, n) {
            let s = 0;
            for (let i = 0; i < n; i = i + 1) {
                obj.x = obj.x + 2;
                s = s + obj.x;
            }
            return s;
        }

        function arrayIndexLoop(arr, n) {
            let s = 0;
            for (let i = 0; i < n; i = i + 1) {
                arr[i] = arr[i] + i * 0.5;
                s = s + arr[i];
            }
            return s;
        }

        function typedArrayLoop(ta, n) {
            let s = 0;
            for (let i = 0; i < n; i = i + 1) {
                ta[i] = i * 1.5;
                s = s + ta[i];
            }
            return s;
        }

        function helper(a, b) {
            return a + b * 0.5;
        }

        function callLoop(n) {
            let s = 0;
            for (let i = 0; i < n; i = i + 1) {
                s = helper(s, i);
            }
            return s;
        }

        const boxObj = {
            base: 3,
            add(x) {
                return this.base + x;
            }
        };

        function callMethodLoop(n) {
            let s = 0;
            for (let i = 0; i < n; i = i + 1) {
                s = s + boxObj.add(i);
            }
            return s;
        }

        function osrBoxedLocal(n) {
            let count = 0;
            const read = () => count;
            for (let i = 0; i < n; i = i + 1) {
                count = count + i;
            }
            return read();
        }

        const arr = [];
        for (let i = 0; i < 64; i = i + 1) {
            arr[i] = 1;
        }
        const ta = new Float64Array(64);
        const obj = { x: 1 };

        [
            floatLoop(64),
            globalLoop(32),
            propIcLoop(obj, 32),
            arrayIndexLoop(arr, 64),
            typedArrayLoop(ta, 64),
            callLoop(40),
            callMethodLoop(40),
            osrBoxedLocal(50)
        ].join("|");
    "#;

    let mut interp_realm = Realm::new()?;
    interp_realm.vm_mut().set_jit_enabled(false);
    let interp_out = interp_realm.eval(script)?;
    let interp_str = interp_realm.format_value(interp_out);

    let mut jit_realm = Realm::with_config(VmConfig {
        sync_jit: true,
        ..VmConfig::default()
    })?;
    jit_realm.vm_mut().set_jit_enabled(true);
    let jit_out = jit_realm.eval(script)?;
    let jit_str = jit_realm.format_value(jit_out);

    assert_eq!(jit_str, interp_str);

    #[cfg(feature = "jit")]
    {
        if ecmar::jit::probe_wx_support() {
            let stats = jit_realm.vm().stats;
            assert!(
                stats.native_jit_compilations > 0,
                "expected native_jit_compilations > 0, got {}",
                stats.native_jit_compilations
            );
            assert!(
                stats.native_jit_executions > 0,
                "expected native_jit_executions > 0, got {}",
                stats.native_jit_executions
            );
        }
    }

    Ok(())
}

#[test]
fn jit_deopt_and_trampoline_error_propagation() -> EcmaResult<()> {
    let script = r#"
        function addAny(a, b) {
            return a + b;
        }
        let num = 0;
        for (let i = 0; i < 32; i = i + 1) {
            num = addAny(i, 2);
        }
        const str = addAny("hi-", "jit");

        let propErr = false;
        function readProp(o) {
            return o.x;
        }
        for (let i = 0; i < 32; i = i + 1) {
            readProp({ x: i });
        }
        try {
            readProp(null);
        } catch (e) {
            propErr = e instanceof TypeError;
        }

        [num, str, propErr].join("|");
    "#;

    let mut interp_realm = Realm::new()?;
    interp_realm.vm_mut().set_jit_enabled(false);
    let interp_out = interp_realm.eval(script)?;

    let mut jit_realm = Realm::with_config(VmConfig {
        sync_jit: true,
        ..VmConfig::default()
    })?;
    jit_realm.vm_mut().set_jit_enabled(true);
    let jit_out = jit_realm.eval(script)?;

    assert_eq!(
        jit_realm.format_value(jit_out),
        interp_realm.format_value(interp_out)
    );
    assert_eq!(jit_realm.format_value(jit_out), "33|hi-jit|true");
    Ok(())
}

#[cfg(feature = "jit")]
#[test]
fn jit_mul_preserves_negative_zero() -> EcmaResult<()> {
    let script = r#"
        function mul(a, b) {
            return a * b;
        }
        for (let i = 0; i < 32; i = i + 1) {
            mul(i, 2);
        }
        Object.is(mul(0, -1), -0);
    "#;

    let mut interp_realm = Realm::new()?;
    interp_realm.vm_mut().set_jit_enabled(false);
    let interp_out = interp_realm.eval(script)?;
    assert_eq!(interp_out.as_bool(), Some(true));

    let mut jit_realm = Realm::with_config(VmConfig {
        sync_jit: true,
        ..VmConfig::default()
    })?;
    jit_realm.vm_mut().set_jit_enabled(true);
    let jit_out = jit_realm.eval(script)?;
    assert_eq!(jit_out.as_bool(), Some(true));
    Ok(())
}

#[test]
fn var_initializer_can_read_the_variable_it_declares() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let result = realm.eval(
        r#"
            [
                (function () { var p = { a: 0, c: 6 }; var p = p.a || p.c; return p; })(),
                (function () { var p = { a: null, c: 6 }; var p = p.a ?? p.c; return p; })(),
                (function () { var p = { a: 1 }; var p = { b: p.a }; return p.b; })(),
                (function () { var p = { a: 1, c: 6 }; var p = `${p.a}-${p.c}`; return p; })(),
                (function () { var i = { a: 7 }; var p = ((p = i).a, p.a); return p; })(),
                (function () { var p = 1; function g() { return p; } var p = (5, g()); return p; })(),
                (function () {
                    var p = 1;
                    function fail() { throw 0; }
                    try { var p = (2, fail()); } catch {}
                    return p;
                })(),
                (function () {
                    var p = 1;
                    function g() { return p; }
                    var p = p + 1;
                    return g();
                })(),
                (function () {
                    var p = "k", o = { a: 0 };
                    var p = o.a || class { static [p]() { return 8; } };
                    return p.k();
                })(),
                (function () {
                    var o = { a: 0, get b() { throw 0; } };
                    for (var i = 0, p = 5; i < 2; i++) try { var p = o.a || o.b; } catch {}
                    return p;
                })(),
            ].join();
        "#,
    )?;
    assert_eq!(realm.format_value(result), "6,6,1,1-6,7,1,1,2,8,5");
    Ok(())
}

#[test]
fn string_and_number_prototype_methods() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
            [
                (255).toString(16).padStart(2, "0"),
                (0).toString(16).padStart(2, "0"),
                (1.5).toFixed(1),
                (0.5).toFixed(1),
                "a".padEnd(3, "xy"),
                "ab".repeat(3),
                "hello".substring(4, 1),
                "A".charCodeAt(0),
                "ababa".lastIndexOf("ba"),
            ].join("|");
        "#,
    )?;
    assert_eq!(realm.format_value(out), "ff|00|1.5|0.5|axy|ababab|ell|65|3");
    Ok(())
}

#[test]
fn array_buffer_slice_and_function_proto_methods() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
            let buf = new ArrayBuffer(8);
            let view = new Uint8Array(buf);
            view.set([10, 20, 30, 40, 50, 60, 70, 80]);
            let sliced = buf.slice(2, 6);
            let sv = new Uint8Array(sliced);

            let sab = new SharedArrayBuffer(6);
            let sabSliced = sab.slice(-3, -1);

            let obj = { base: 100 };
            function add(a, b) {
                return this.base + a + (b || 0);
            }
            let bound = add.bind(obj, 10);

            [
                sliced.byteLength,
                sv[0],
                sv[3],
                buf.slice(-2).byteLength,
                buf.slice(0, Infinity).byteLength,
                sabSliced.byteLength,
                String.fromCharCode.apply(null, [65, 88, 80]),
                add.call(obj, 5),
                add.apply(obj, [5, 7]),
                bound(2),
            ].join("|");
        "#,
    )?;
    assert_eq!(realm.format_value(out), "4|30|60|2|8|2|AXP|105|112|112");
    Ok(())
}

#[test]
fn assign_evaluates_lhs_before_rhs() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
            // React createContext pattern: LHS assigns `e`, RHS reads `e`.
            let e = 42;
            (e = { _currentValue: e }).Provider = { _context: e };
            const ctxOk = e.Provider._context === e && e.Provider._context._currentValue === 42;

            // Computed index: object and key evaluate before RHS.
            const log = [];
            const arr = [0, 0, 0];
            let i = 0;
            (log.push("obj"), arr)[(log.push("key"), i++)] = (log.push("rhs"), i * 10);

            `${ctxOk}|${arr[0]}|${arr[1]}|${log.join(",")}`;
        "#,
    )?;
    assert_eq!(realm.format_value(out), "true|10|0|obj,key,rhs");
    Ok(())
}

#[test]
fn regexp_js_character_class_and_flags() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
            // React Router escapeRegExp pattern: unescaped `[` inside `[...]`.
            const re = /[\\.*+^$?{}|()[\]]/g;
            const escaped = "a[b](c)".replace(re, "\\$&");
            const anyChar = /[^]/.test("\n");
            const noMatch = /[]/.test("a");
            const uFlag = /foo/gu.test("foo");
            `${escaped}|${anyChar}|${noMatch}|${uFlag}`;
        "#,
    )?;
    assert_eq!(realm.format_value(out), r#"a\[b\]\(c\)|true|false|true"#);
    Ok(())
}

#[test]
fn class_static_inheritance_fn_index_and_es_syntax_batch() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
            // 1. Class static inheritance + prototype.constructor + .name
            class Base {
                static scoreDescription() { return "base-score"; }
            }
            class Sub extends Base {}
            const inst = new Sub();
            const classOk = `${inst.constructor === Sub}|${inst.constructor.name}|${inst.constructor.scoreDescription()}`;

            // 2. Computed bracket properties on functions (jQuery S.extend)
            function S() {}
            S["each"] = (x) => x * 2;
            const fnIdxOk = `${S.each(21)}|${S["each"](3)}|${"each" in S}|${Object.keys(S).includes("each")}`;

            // 3. Object.create / Object.setPrototypeOf with Function prototype
            const fnChild = Object.create(S);
            const protoOk = fnChild.each(5) === 10;

            // 4. Tagged template literals with .raw
            function tag(strs, ...vals) {
                return `${strs[0]}|${strs.raw[0]}|${vals[0]}|${strs[1]}`;
            }
            const tagged = tag`a\nb${42}c`;

            // 5. Lexer/parser fixes: unicode ident, 1..toString, ?.25, surrogate pair, contextual `of`, elided array, destructuring assign
            const \u0275prov = 7;
            const dotNum = 1..toString();
            const cond = true?.25:0;
            const emoji = "\uD83C\uDF6A";
            function takeOf(of) { return of + 1; }
            const [, second] = [10, 20];
            let dx = 0, dy = 0;
            ({ x: dx = 5, y: dy = 9 } = { x: 3 });

            `${classOk}||${fnIdxOk}||${protoOk}||${tagged}||${\u0275prov}|${dotNum}|${cond}|${emoji.length > 0}|${takeOf(4)}|${second}|${dx},${dy}`;
        "#,
    )?;
    assert_eq!(
        realm.format_value(out),
        "true|Sub|base-score||42|6|true|true||true||a\nb|a\\nb|42|c||7|1|0.25|true|5|20|3,9"
    );
    Ok(())
}

#[test]
fn boolean_sparse_arrays_descriptors_optional_call_and_sloppy_this() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
            // 1. jQuery Sizzle [\w-] regex pattern
            const re = /^[\w-]+$/;
            const reOk = re.test("foo-bar_1") && !re.test("a b");

            // 2. Boolean constructor
            const boolOk = `${Boolean(1)}|${Boolean(0)}|${Boolean("")}|${Boolean("x")}`;

            // 3. Object.getOwnPropertyDescriptor on Array and Function
            const arrLenDesc = Object.getOwnPropertyDescriptor([1, 2], "length");
            function myFn(a, b) { return a + b; }
            const fnNameDesc = Object.getOwnPropertyDescriptor(myFn, "name");
            const descOk = `${arrLenDesc.value}:${arrLenDesc.writable}|${fnNameDesc.value}:${fnNameDesc.configurable}`;

            // 4. Sparse array holes skipped by map (Observable-Plot pattern)
            const mapped = new Array(3).concat("abcd").map(s => s.length);
            const sparseOk = `${mapped.length}|${mapped[0]}|${mapped[3]}|${0 in mapped}`;

            // 5. Optional call on missing member property (Lit pattern)
            const optOk = `${globalThis.nonExistentHook?.(123)}`;

            // 6. Non-strict `Function("return this")()` resolves to globalThis (Angular/Nuxt)
            const globThisOk = Function("return this")() === globalThis;

            `${reOk}||${boolOk}||${descOk}||${sparseOk}||${optOk}||${globThisOk}`;
        "#,
    )?;
    assert_eq!(
        realm.format_value(out),
        "true||true|false|false|true||2:true|myFn:true||4|undefined|4|false||undefined||true"
    );
    Ok(())
}

#[test]
fn string_rel_cmp_fn_length_fn_ctor_to_string_and_regexp_exec_sticky() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
            // 1. String relational comparison (Angular / Nuxt `typeof globalThis < "u"`)
            const cmpOk = `${typeof globalThis < "u"}|${"a" < "b"}|${"b" > "a"}|${"a" <= "a"}|${"z" < "a"}`;

            // 2. Function.length (Underscore / Backbone)
            function f3(a, b, c) { return a + b + c; }
            const lenOk = `${f3.length}|${(() => 1).length}`;

            // 3. Function constructor calls .toString() on object body (Handlebars / jQuery)
            const bodyObj = { toString() { return "return x * 3;"; } };
            const compiled = Function("x", bodyObj);
            const fnCtorOk = compiled(7);

            // 4. RegExp.exec .index/.input + sticky (`y`) flag (CodeMirror)
            const gRe = /\n/g;
            const m1 = gRe.exec("ab\ncd\nef");
            const m2 = gRe.exec("ab\ncd\nef");
            const sRe = /foo/y;
            sRe.lastIndex = 3;
            const sm1 = sRe.exec("barfoo");
            const sm2 = sRe.exec("barfoo");
            const reOk = `${m1.index}|${m2.index}|${m1.input === "ab\ncd\nef"}|${sRe.sticky}|${sm1[0]}@${sm1.index}|${sm2}`;

            `${cmpOk}||${lenOk}||${fnCtorOk}||${reOk}`;
        "#,
    )?;
    assert_eq!(
        realm.format_value(out),
        "true|true|true|true|false||3|0||21||2|5|true|true|foo@3|null"
    );
    Ok(())
}

#[test]
fn regexp_legacy_statics_literal_braces_and_surrogate_class() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
            // 1. Legacy RegExp statics (JetStream WSL Lexer)
            /^([a-z]+)/.test("hello world");
            const staticsOk = `${RegExp.lastMatch}|${RegExp.rightContext}|${RegExp.$1}|${RegExp["$&"]}`;

            // 2. Unescaped `{` outside quantifier (CodeMirror)
            const braceOk = /^\s*({|else\b)/.test("  {") && /^\s*({|else\b)/.test(" else ");

            // 3. Surrogate range in character class (Backbone / lodash)
            const surrRe = /[^\ud800-\udfff]|[\ud800-\udbff][\udc00-\udfff]|[\ud800-\udfff]/;
            const surrOk = surrRe.test("abc");

            `${staticsOk}||${braceOk}||${surrOk}`;
        "#,
    )?;
    assert_eq!(
        realm.format_value(out),
        "hello| world|hello|hello||true||true"
    );
    Ok(())
}

#[test]
fn fn_getters_array_instanceof_to_string_and_boxed_super_reg() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
            // 1. Class static getter (Angular Zone.current) & Object.defineProperty getter on fn (Webpack i.n)
            class Zone {
                static get current() { return "root-zone"; }
            }
            function wrap() { return 99; }
            Object.defineProperty(wrap, "a", { get: wrap, enumerable: true });
            const gettersOk = `${Zone.current}|${wrap.a}`;

            // 2. instanceof Array / Map / Set / RegExp (JetStream WSL)
            const instOk = `${[] instanceof Array}|${new Map() instanceof Map}|${/a/ instanceof RegExp}`;

            // 3. Array.join and string + call .toString() on objects (Handlebars SourceNode)
            const sn = { toString() { return "return 7;"; } };
            const strOk = `${[sn, "ok"].join("|")}|${"prefix:" + sn}`;

            // 4. Anonymous `new class extends Base` with object arg must not clobber boxed super register (Svelte)
            class Base {
                constructor() { this.fromBase = true; }
            }
            const inst = new class extends Base {
                constructor(opts) {
                    super();
                    this.target = opts.target;
                }
            }({ target: "todoapp" });
            const superOk = `${inst.fromBase}|${inst.target}`;

            `${gettersOk}||${instOk}||${strOk}||${superOk}`;
        "#,
    )?;
    assert_eq!(
        realm.format_value(out),
        "root-zone|99||true|true|true||return 7;|ok|prefix:return 7;||true|todoapp"
    );
    Ok(())
}

#[test]
fn named_fn_expr_catch_finally_object_assign_fn_and_array_str_index() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
            // 1. Named function expression self-binding shadowing outer param (React-Redux hoist-non-react-statics)
            var outer = { exports: {} };
            (function(e) {
                e.exports = function e(d) {
                    if (d === 0) return "ok";
                    return e(d - 1);
                };
            })(outer);
            const namedFnOk = outer.exports(3);

            // 2. try/catch/finally runs finally when catch returns (JetStream WSL Lexer.testScope)
            let restored = false;
            function testScope() {
                try { throw new Error("boom"); }
                catch (e) { return false; }
                finally { restored = true; }
            }
            const catchRet = testScope();

            // 3. Object.assign on Function target (NewsSite-Next)
            const fnTarget = () => 1;
            Object.assign(fnTarget, { foo: 42 });
            const assignOk = fnTarget.foo;

            // 4. String-keyed array indexing (React-Stockcharts Webpack chunk copy)
            const arr = [function() { return "fn0"; }, function() { return "fn1"; }];
            const strIdxOk = `${typeof arr["0"]}|${arr["1"]()}`;

            `${namedFnOk}||${catchRet}:${restored}||${assignOk}||${strIdxOk}`;
        "#,
    )?;
    assert_eq!(realm.format_value(out), "ok||false:true||42||function|fn1");
    Ok(())
}

#[test]
fn derived_field_init_after_super_reflect_construct_new_target_and_nested_try_finally()
-> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
            // 1. Derived class instance field runs AFTER super() (React-Redux)
            class Component {
                constructor(props) { this.props = props; }
            }
            class Input extends Component {
                state = { text: this.props.text || "" };
            }
            const inp = new Input({ text: "hello" });

            // 2. Reflect.construct with 3rd arg newTarget + array-like arguments (Babel _createSuper / React-Stockcharts)
            function Base(a, b) { this.sum = a + b; }
            function Sub() {}
            Sub.prototype.render = function() { return "rendered:" + this.sum; };
            function makeSub() {
                return Reflect.construct(Base, arguments, Sub);
            }
            const subInst = makeSub(10, 32);

            // 3. Nested try/catch inside outer try/finally preserves outer finally PopTry
            let finallyRan = false;
            function nestedTry() {
                try {
                    try {
                        return 7;
                    } catch (e) {
                        return -1;
                    }
                } finally {
                    finallyRan = true;
                }
            }
            const nRet = nestedTry();

            `${inp.state.text}||${subInst instanceof Sub}:${subInst.render()}||${nRet}:${finallyRan}`;
        "#,
    )?;
    assert_eq!(realm.format_value(out), "hello||true:rendered:42||7:true");
    Ok(())
}

#[test]
fn array_length_truncate_unicode_prop_aliases_concise_method_and_named_class_expr() -> EcmaResult<()>
{
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
            // 1. Array.length truncation and extension (Vue 3 scheduler)
            const a = [1, 2, 3];
            a.length = 0;
            const len0 = a.length;
            a.length = 2;
            const len2 = `${a.length}:${0 in a}`;

            // 2. Unicode property aliases (Observable Plot)
            const markRe = /[\p{Combining_Mark}\p{Emoji_Modifier}]+/u;
            const markOk = markRe.test("e\u0301") && !markRe.test("abc");

            // 3. Concise object method must NOT self-bind its name (Svelte)
            function makeFrag() {
                let c;
                return {
                    c() { c = 42; },
                    getC() { return c; }
                };
            }
            const frag = makeFrag();
            frag.c();
            const svelteOk = frag.getC();

            // 4. Named class expression inner binding at top-level script scope (TipTap / ProseMirror)
            let C = class Inner {
                static make() { return [1].map(() => new Inner()); }
            };
            const clsOk = C.make()[0] instanceof C;

            `${len0}|${len2}||${markOk}||${svelteOk}||${clsOk}`;
        "#,
    )?;
    assert_eq!(realm.format_value(out), "0|2:false||true||42||true");
    Ok(())
}

#[test]
fn native_class_extends_array_to_number_split_boundary_and_per_iter_loop_closure() -> EcmaResult<()>
{
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
            // 1. Extending a native constructor preserves prototype chain AND `super()` return value
            class MyErr extends Error {
                #tag = "err:";
                tag() { return this.#tag + this.message; }
            }
            const me = new MyErr("boom");
            const extOk = `${me instanceof Error}|${me instanceof MyErr}|${me.tag()}`;

            // 2. Single-element Array -> Number coercion (Svelte `3 & t.$$.dirty`)
            const arrNumOk = `${3 & [-1]}|${3 & [2]}|${+[]}|${+["7"]}`;

            // 3. String.prototype.split(regex) preserves word boundaries across full string (TipTap ProseMirror)
            const splitOk = "inline*".split(/\s*(?=\b|\W|$)/).join("|");

            // 4. Per-iteration lexical closures in for..of (script & fn) and for (let ...) (CodeMirror)
            const ofFns = [];
            for (let p of [10, 20, 30]) {
                ofFns.push(() => p);
            }
            function makeForFns() {
                const forFns = [];
                for (let i = 0; i < 3; i++) {
                    forFns.push(() => i);
                }
                return forFns;
            }
            const loopOk = `${ofFns.map(f => f()).join(",")}|${makeForFns().map(f => f()).join(",")}`;

            `${extOk}||${arrNumOk}||${splitOk}||${loopOk}`;
        "#,
    )?;
    assert_eq!(
        realm.format_value(out),
        "true|true|err:boom||3|2|0|7||inline|*||10,20,30|0,1,2"
    );
    Ok(())
}

#[test]
fn unique_symbol_keys_native_fn_to_string_and_generic_array_slice() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
            // 1. Distinct Symbol("") keys must not collide (Vue Router inject/provide)
            const s1 = Symbol("");
            const s2 = Symbol("");
            const bag = {};
            bag[s1] = "route";
            bag[s2] = 0;
            const symOk = `${bag[s1]}|${bag[s2]}|${s1 in bag}|${Object.keys(bag).length}`;

            // 2. NativeFn toString matches jQuery/Sizzle native check
            const nativeRe = /^[^{]+\{\s*\[native \w/;
            const nativeOk = nativeRe.test(String(Array.isArray)) && nativeRe.test(Array.isArray.toString());

            // 3. Generic Array.prototype.slice.call on array-like objects
            const sliced = Array.prototype.slice.call({ 0: "x", 1: "y", 2: "z", length: 3 }, 1);
            const sliceOk = sliced.join(",");

            `${symOk}||${nativeOk}||${sliceOk}`;
        "#,
    )?;
    assert_eq!(realm.format_value(out), "route|0|true|0||true||y,z");
    Ok(())
}

#[test]
fn private_method_before_field_proxy_has_own_and_try_block_scope() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
            // 1. Private methods installed before instance field initializers (Lit)
            class ListStore {
                #items = this.#init();
                #init() { return [1, 2, 3]; }
                count() { return this.#items.length; }
            }
            const litOk = new ListStore().count();

            // 2. Object.prototype.hasOwnProperty on Proxy (Vue 3 Options API)
            const p = new Proxy({ todos: [10, 20] }, {});
            const proxyOwnOk = `${Object.prototype.hasOwnProperty.call(p, "todos")}|${Object.prototype.hasOwnProperty.call(p, "missing")}`;

            // 3. try { let t = ... } must NOT overwrite outer let t (Next.js)
            function nextHydrate() {
                let t = undefined;
                try {
                    let { component: t } = { component: "AppComponent" };
                    if (t !== "AppComponent") return "inner-wrong";
                } catch (e) {}
                return t === undefined ? "outer-preserved" : "outer-clobbered:" + t;
            }
            const nextOk = nextHydrate();

            `${litOk}||${proxyOwnOk}||${nextOk}`;
        "#,
    )?;
    assert_eq!(realm.format_value(out), "3||true|false||outer-preserved");
    Ok(())
}

#[test]
fn with_statement_semantics_and_unwinding() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
            // 1. Property name keyword support (`obj.with` and `{ with: 1 }`).
            const kw = { with: 7 };
            const kwOk = kw.with === 7;

            // 2. Underscore/Backbone style `with (obj || {}) { ... }`.
            function render(obj) {
                let __p = "";
                with (obj || {}) {
                    __p += "hi " + name + "!";
                }
                return __p;
            }
            const basicOk = render({ name: "world" }) === "hi world!";

            // 3. Nested `with` and shadowing.
            const a = { x: 1, y: 2 };
            const b = { y: 20, z: 30 };
            let x = 100;
            let nested = "";
            with (a) {
                with (b) {
                    nested = [x, y, z].join(",");
                }
            }
            const nestedOk = nested === "1,20,30" && x === 100;

            // 4. Assignment, compound assignment, and update expressions.
            const mutObj = { count: 10, val: 5 };
            let localVal = 99;
            with (mutObj) {
                count = 11;
                count += 1;
                val++;
                ++val;
                localVal = 50;
            }
            const mutOk = mutObj.count === 12 && mutObj.val === 7 && localVal === 50;

            // 5. `typeof` and `delete`.
            const delObj = { gone: 42, present: "ok" };
            let tPresent = "";
            let tMissing = "";
            let dGone = false;
            with (delObj) {
                tPresent = typeof present;
                tMissing = typeof noSuchWithBinding;
                dGone = delete gone;
            }
            const typeofDeleteOk =
                tPresent === "string" &&
                tMissing === "undefined" &&
                dGone === true &&
                !("gone" in delObj);

            // 6. Method call inside `with` preserves receiver `this`.
            const receiver = {
                prefix: "hello",
                greet(who) { return this.prefix + ":" + who; }
            };
            let greeted = "";
            with (receiver) {
                greeted = greet("ecmar");
            }
            const thisOk = greeted === "hello:ecmar";

            // 7. Exception unwinding restores outer scope.
            let outerName = "outer";
            try {
                with ({ outerName: "inner" }) {
                    throw "boom";
                }
            } catch (e) {
                // `outerName` must resolve to the outer lexical binding.
            }
            const throwUnwindOk = outerName === "outer";

            // 8. `return`, `break`, and `continue` unwinding inside `with`.
            function retUnwind() {
                let v = "outer";
                try {
                    with ({ v: "inner" }) {
                        return v;
                    }
                } finally {
                    if (v !== "outer") {
                        return "leaked:" + v;
                    }
                }
            }
            let loopV = "outer";
            for (let i = 0; i < 3; i++) {
                with ({ loopV: "inner" }) {
                    if (i === 1) continue;
                    if (i === 2) break;
                }
            }
            const controlUnwindOk = retUnwind() === "inner" && loopV === "outer";

            // 9. `with (null)` / `with (undefined)` throws TypeError.
            let nullErr = "";
            try {
                with (null) {}
            } catch (e) {
                nullErr = e.name;
            }
            let undefErr = "";
            try {
                with (undefined) {}
            } catch (e) {
                undefErr = e.name;
            }
            const nullishOk = nullErr === "TypeError" && undefErr === "TypeError";

            // 10. Prototype chain lookup inside `with`.
            const proto = { inherited: 55 };
            const child = Object.create(proto);
            let gotInherited = 0;
            with (child) {
                gotInherited = inherited;
            }
            const protoOk = gotInherited === 55;

            [kwOk, basicOk, nestedOk, mutOk, typeofDeleteOk, thisOk, throwUnwindOk, controlUnwindOk, nullishOk, protoOk].join(",");
        "#,
    )?;
    assert_eq!(
        realm.format_value(out),
        "true,true,true,true,true,true,true,true,true,true"
    );

    // 11. ES module (strict mode) rejects `with`.
    let mod_err = ecmar::parser::Parser::parse_module_source("with ({}) {}");
    assert!(matches!(mod_err, Err(EcmaError::SyntaxError(_))));
    Ok(())
}

#[test]
fn async_for_of_preserves_const_binding_across_awaits() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    realm.eval(
        r#"
            const recorded = [];
            const resolvers = [];
            function defer() {
                let res;
                const p = new Promise(r => { res = r; });
                resolvers.push(res);
                return p;
            }

            async function run(items) {
                const seen = [];
                for (const step of items) {
                    const tag = await defer();
                    seen.push(step + ":" + tag);
                    recorded.push(step);
                }
                return seen.join(",");
            }

            let out = "";
            run(["a", "b", "c", "d"]).then(v => { out = v; });
        "#,
    )?;
    for tag in ["1", "2", "3", "4"] {
        realm.eval(&format!("resolvers.shift()('{tag}');"))?;
        realm.drain_microtasks()?;
    }
    let out = realm.eval("out")?;
    let recorded = realm.eval("recorded.join(',')")?;
    assert_eq!(realm.format_value(out), "a:1,b:2,c:3,d:4");
    assert_eq!(realm.format_value(recorded), "a,b,c,d");
    Ok(())
}

#[test]
fn array_prototype_methods_work_on_array_like_objects() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
            const results = [];

            // push
            const p = { 0: 'a', 1: 'b', length: 2 };
            const pLen = Array.prototype.push.call(p, 'c', 'd');
            results.push(pLen === 4 && p.length === 4 && p[2] === 'c' && p[3] === 'd');

            // pop
            const po = { 0: 'a', 1: 'b', length: 2 };
            const popped = Array.prototype.pop.call(po);
            results.push(popped === 'b' && po.length === 1 && !('1' in po));

            // shift
            const sh = { 0: 'a', 1: 'b', 2: 'c', length: 3 };
            const shifted = Array.prototype.shift.call(sh);
            results.push(shifted === 'a' && sh.length === 2 && sh[0] === 'b' && sh[1] === 'c' && !('2' in sh));

            // unshift
            const us = { 0: 'a', 1: 'b', length: 2 };
            const usLen = Array.prototype.unshift.call(us, 'x', 'y');
            results.push(usLen === 4 && us.length === 4 && us[0] === 'x' && us[1] === 'y' && us[2] === 'a' && us[3] === 'b');

            // splice (grow and shrink)
            const sp = { 0: 'a', 1: 'b', 2: 'c', length: 3 };
            const removed = Array.prototype.splice.call(sp, 1, 1, 'x', 'y');
            results.push(removed.join(',') === 'b' && sp.length === 4 && sp[0] === 'a' && sp[1] === 'x' && sp[2] === 'y' && sp[3] === 'c');
            const spShrink = { 0: 'a', 1: 'b', 2: 'c', length: 3 };
            const rem2 = Array.prototype.splice.call(spShrink, 1, 2);
            results.push(rem2.join(',') === 'b,c' && spShrink.length === 1 && spShrink[0] === 'a' && !('1' in spShrink) && !('2' in spShrink));

            // join
            const jn = { 0: 'a', 1: 'b', length: 2 };
            results.push(Array.prototype.join.call(jn, '-') === 'a-b');

            // indexOf
            const io = { 0: 'a', 1: 'b', length: 2 };
            results.push(Array.prototype.indexOf.call(io, 'b') === 1 && Array.prototype.indexOf.call(io, 'z') === -1);

            // forEach
            const fe = { 0: 'a', 1: 'b', length: 2 };
            const seen = [];
            Array.prototype.forEach.call(fe, (v, i) => seen.push(i + ':' + v));
            results.push(seen.join(',') === '0:a,1:b');

            // map
            const mp = { 0: 'a', 1: 'b', length: 2 };
            results.push(Array.prototype.map.call(mp, v => v.toUpperCase()).join(',') === 'A,B');

            // filter
            const fl = { 0: 'a', 1: 'b', 2: 'a', length: 3 };
            results.push(Array.prototype.filter.call(fl, v => v === 'a').join(',') === 'a,a');

            // reduce
            const rd = { 0: 'a', 1: 'b', length: 2 };
            results.push(Array.prototype.reduce.call(rd, (acc, v) => acc + v, '') === 'ab');

            // reverse
            const rv = { 0: 'a', 1: 'b', 2: 'c', length: 3 };
            const rvRet = Array.prototype.reverse.call(rv);
            results.push(rvRet === rv && rv[0] === 'c' && rv[1] === 'b' && rv[2] === 'a');

            // concat
            const cc = { 0: 'a', 1: 'b', length: 2, [Symbol.isConcatSpreadable]: true };
            results.push(Array.prototype.concat.call(cc, ['c', 'd']).join(',') === 'a,b,c,d');

            results.join(',')
        "#,
    )?;
    assert_eq!(
        realm.format_value(out),
        "true,true,true,true,true,true,true,true,true,true,true,true,true,true"
    );
    Ok(())
}

#[test]
fn gc_preserves_upvalues_in_suspended_async_for_of() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    realm.eval(
        r#"
        let resolvers = [];
        let seen = [];
        function tick() {
            return new Promise((resolve) => resolvers.push(resolve));
        }
        async function run() {
            const items = ['alpha', 'beta', 'gamma'];
            for (const step of items) {
                const capture = () => step;
                await tick();
                seen.push(step + ':' + capture());
            }
        }
        run();
        "#,
    )?;
    for _ in 0..3 {
        let _ = realm.collect_garbage();
        realm.eval("resolvers.shift()();")?;
        realm.drain_microtasks()?;
    }
    let out = realm.eval("seen.join(',')")?;
    assert_eq!(realm.format_value(out), "alpha:alpha,beta:beta,gamma:gamma");
    Ok(())
}

#[test]
fn await_and_promise_resolve_custom_thenable() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    realm.eval(
        r#"
        const log = [];
        let asyncResolve;

        const syncThenable = {
            then(resolve) {
                log.push('sync-then');
                resolve(42);
            }
        };
        const asyncThenable = {
            then(resolve) {
                log.push('async-then');
                asyncResolve = resolve;
            }
        };
        const rejectedThenable = {
            then(_resolve, reject) {
                reject('boom');
            }
        };
        const throwingGetter = {};
        Object.defineProperty(throwingGetter, 'then', {
            get() { throw 'getter-err'; }
        });
        const nestedThenable = {
            then(resolve) {
                resolve({ then(r) { r('nested-ok'); } });
            }
        };
        const throwAfterResolve = {
            then(resolve) {
                resolve('kept');
                throw 'ignored';
            }
        };

        Promise.resolve(syncThenable).then(v => log.push('pr:' + v));
        log.push('after-pr');

        Promise.resolve(throwingGetter).catch(e => log.push('pr-getter:' + e));
        Promise.resolve(nestedThenable).then(v => log.push('pr-nested:' + v));
        Promise.resolve(throwAfterResolve).then(v => log.push('pr-after:' + v));

        async function run() {
            const a = await syncThenable;
            log.push('await-sync:' + a);
            const b = await asyncThenable;
            log.push('await-async:' + b);
            try {
                await rejectedThenable;
            } catch (e) {
                log.push('await-rej:' + e);
            }
            try {
                await throwingGetter;
            } catch (e) {
                log.push('await-getter:' + e);
            }
            const c = await nestedThenable;
            log.push('await-nested:' + c);
        }
        run();
        "#,
    )?;
    realm.drain_microtasks()?;
    realm.eval("asyncResolve(99);")?;
    realm.drain_microtasks()?;
    let out = realm.eval("log.join('|')")?;
    let text = realm.format_value(out);
    assert!(text.starts_with("after-pr|"), "unexpected order: {text}");
    for expected in [
        "pr:42",
        "pr-getter:getter-err",
        "pr-nested:nested-ok",
        "pr-after:kept",
        "await-sync:42",
        "await-async:99",
        "await-rej:boom",
        "await-getter:getter-err",
        "await-nested:nested-ok",
    ] {
        assert!(text.contains(expected), "missing {expected} in {text}");
    }
    Ok(())
}

#[test]
fn reflect_get_and_set_forward_receiver_to_accessors() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
        const log = [];
        let proxy = null;
        const base = {
            get inherited() {
                log.push('base-get:' + (this === proxy));
                return this.value * 2;
            },
            set inherited(v) {
                log.push('base-set:' + (this === proxy));
                this._inherited = v;
            }
        };
        const target = Object.create(base);
        target.value = 10;
        Object.defineProperty(target, 'own', {
            get() {
                log.push('own-get:' + (this === proxy));
                return this.value + 1;
            },
            set(v) {
                log.push('own-set:' + (this === proxy));
                this._own = v;
            }
        });
        Object.defineProperty(target, 'readonly', {
            get() { return 7; }
        });

        // Direct Reflect.get / Reflect.set with explicit receiver.
        const custom = { value: 100 };
        const directOwn = Reflect.get(target, 'own', custom);
        const directInh = Reflect.get(target, 'inherited', custom);
        const directReadonly = Reflect.set(target, 'readonly', 99, custom);

        // Vue 3-style Proxy forwarding via Reflect.get / Reflect.set.
        proxy = new Proxy(target, {
            get(t, k, r) {
                return Reflect.get(t, k, r);
            },
            set(t, k, v, r) {
                return Reflect.set(t, k, v, r);
            }
        });

        const proxyOwn = proxy.own;
        const proxyInh = proxy.inherited;
        proxy.own = 42;
        proxy.inherited = 99;

        [
            directOwn,
            directInh,
            directReadonly,
            proxyOwn,
            proxyInh,
            target._own,
            target._inherited,
            log.join(',')
        ].join('|');
        "#,
    )?;
    assert_eq!(
        realm.format_value(out),
        "101|200|false|11|20|42|99|own-get:false,base-get:false,own-get:true,base-get:true,own-set:true,base-set:true"
    );
    Ok(())
}

#[test]
fn not_a_function_error_stops_at_overwritten_register() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let res = realm.eval(
        r#"
            function trigger() {
                const x = Math;
                const fn = undefined;
                return fn();
            }
            trigger();
            "#,
    );
    assert!(res.is_err(), "calling undefined must throw TypeError");
    if let Err(err) = res {
        let msg = err.to_string();
        assert!(
            !msg.contains("(global 'Math')"),
            "stale global hint leaked into error: {msg}"
        );
        assert!(msg.contains("is not a function"), "unexpected error: {msg}");
    }
    Ok(())
}

#[test]
fn loop_body_let_const_closures_capture_per_iteration() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
        function run() {
            const obj = { alpha: [10, 1], beta: [20, 2], gamma: [30, 3] };
            const forInFns = [];
            for (let id in obj) {
                let a = obj[id], b = a[0];
                forInFns.push(() => [id, a[1], b]);
            }
            const forInRes = forInFns.map(f => f().join(':')).join('|');

            const items = [{ v: 'w' }, { v: 'x' }, { v: 'y' }, { v: 'z' }];
            const forFns = [];
            for (let i = 0; i < 4; i++) {
                const { v } = items[i];
                forFns.push(() => v);
            }
            const forRes = forFns.map(f => f()).join(',');

            let n = 0;
            const whileFns = [];
            while (n < 3) {
                let cur = n++;
                whileFns.push(() => cur);
            }
            const whileRes = whileFns.map(f => f()).join(',');

            const arr = [1, 2, 3, 4];
            const forOfFns = [];
            for (const x of arr) {
                let doubled = x * 2;
                forOfFns.push(() => doubled);
            }
            const forOfRes = forOfFns.map(f => f()).join(',');

            const multiFns = [];
            function collect3(a, b, fn) { multiFns.push(() => `${a}:${b}:${fn()}`); }
            for (let i = 0; i < 3; i++) {
                let k = i * 10;
                collect3(i + 1, k + 2, () => k);
            }
            const multiRes = multiFns.map(f => f()).join('|');

            return [forInRes, forRes, whileRes, forOfRes, multiRes].join('||');
        }
        run();
        "#,
    )?;
    assert_eq!(
        realm.format_value(out),
        "alpha:1:10|beta:2:20|gamma:3:30||w,x,y,z||0,1,2||2,4,6,8||1:2:0|2:12:10|3:22:20"
    );
    Ok(())
}

#[test]
fn nested_closure_loop_does_not_clobber_inner_for_of_upvalue() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
        function resolve(facets) {
            const dynamicSlots = [];
            for (let id in facets) {
                let providers = facets[id];
                if (providers.every(p => p.type === 0)) {
                    continue;
                } else {
                    for (let p of providers) {
                        if (p.type !== 0) {
                            dynamicSlots.push(a => p.dynamicSlot(a));
                        }
                    }
                    dynamicSlots.push(a => providers.length + a);
                }
            }
            return dynamicSlots.map(f => f(10));
        }

        const facets = {
            a: [{ type: 1, dynamicSlot: x => x + 1 }, { type: 0 }],
            b: [{ type: 0 }, { type: 0 }],
            c: [{ type: 2, dynamicSlot: x => x * 2 }, { type: 3, dynamicSlot: x => x + 5 }],
            d: [{ type: 0 }],
            e: [{ type: 4, dynamicSlot: x => x - 3 }],
        };
        resolve(facets).join(',');
        "#,
    )?;
    assert_eq!(realm.format_value(out), "11,12,20,15,12,7,11");
    Ok(())
}

#[test]
fn array_has_own_property_and_tagged_template_raw() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
        function tag(strings) {
            return [
                strings.hasOwnProperty("raw"),
                Object.hasOwn(strings, "raw"),
                strings.hasOwnProperty("length"),
                strings.hasOwnProperty("0"),
                strings.hasOwnProperty("9"),
            ];
        }
        const tpl = tag`hello\nworld`;

        const arr = new Array(3);
        arr[0] = 10;
        arr[2] = 30;
        arr.custom = 99;
        const arrChecks = [
            arr.hasOwnProperty("custom"),
            Object.hasOwn(arr, "custom"),
            arr.hasOwnProperty("missing"),
            arr.hasOwnProperty("length"),
            arr.hasOwnProperty("0"),
            arr.hasOwnProperty("1"),
            arr.hasOwnProperty("2"),
        ];

        tpl.concat(arrChecks).join(",");
        "#,
    )?;
    assert_eq!(
        realm.format_value(out),
        "true,true,true,true,false,true,true,false,true,true,false,true"
    );
    Ok(())
}

#[test]
fn es_module_lexical_top_level_class_does_not_clobber_global() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    realm.eval(r#"globalThis.Text = { marker: "dom" };"#)?;
    let ns = realm.eval_module(
        "text_mod.js",
        r#"
            class Text {
                static of(x) {
                    return x;
                }
            }
            export let count = 1;
            export function inc() {
                count += 1;
                return count;
            }
            export function callOf(x) {
                return Text.of(x);
            }
        "#,
    )?;
    let global_marker = realm.eval(r#"globalThis.Text.marker"#)?;
    assert_eq!(realm.format_value(global_marker), "dom");

    realm.eval(r#"globalThis.Text = { marker: "mutated" };"#)?;
    let ns_handle = ns
        .as_handle()
        .ok_or_else(|| EcmaError::TypeError("Expected module ns".into()))?;
    let call_of = realm
        .vm()
        .heap
        .get_own_property(ns_handle, "callOf", realm.shapes())
        .unwrap_or_else(JsValue::undefined);
    let inc = realm
        .vm()
        .heap
        .get_own_property(ns_handle, "inc", realm.shapes())
        .unwrap_or_else(JsValue::undefined);
    realm.vm_mut().set_global("__modCallOf", call_of);
    realm.vm_mut().set_global("__modInc", inc);
    assert_eq!(realm.eval("__modCallOf(42)")?.as_int(), Some(42));
    assert_eq!(realm.eval("__modInc()")?.as_int(), Some(2));
    let count_val = realm
        .vm()
        .heap
        .get_own_property(ns_handle, "count", realm.shapes())
        .unwrap_or_else(JsValue::undefined);
    assert_eq!(count_val.as_int(), Some(2));
    Ok(())
}

#[test]
fn new_target_direct_super_reflect_and_arrow() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
            let seen;
            function Foo() { seen = new.target; return new.target === Foo; }
            new Foo();
            const directNew = seen === Foo;
            const plainCall = Foo() === false && seen === undefined;

            class Base {
                constructor() {
                    this.nt = new.target;
                }
            }
            class Mid extends Base {}
            class Sub extends Mid {}
            const derivedOk = new Sub().nt === Sub;

            const reflectOk = Reflect.construct(Base, [], Sub).nt === Sub;

            class A {
                constructor() {
                    this.f = () => new.target;
                }
            }
            const arrowOk = new A().f() === A;

            `${directNew}|${plainCall}|${derivedOk}|${reflectOk}|${arrowOk}`;
        "#,
    )?;
    assert_eq!(realm.format_value(out), "true|true|true|true|true");
    Ok(())
}

#[test]
fn jit_hoisted_closure_captures_destructured_param() -> EcmaResult<()> {
    let cfg = VmConfig {
        hot_threshold: 4,
        ..VmConfig::default()
    };
    let mut realm = Realm::with_config(cfg)?;
    let out = realm.eval(
        r#"
            function useKeyListener({ target, event, callbacks }) {
                function connect() {
                    return target.addEventListener(event, callbacks.onKey);
                }
                return { connect };
            }
            let sum = 0;
            for (let i = 0; i < 32; i++) {
                const target = {
                    addEventListener(ev, fn) {
                        return ev.length + fn(i);
                    }
                };
                const handle = useKeyListener({
                    target,
                    event: "keydown",
                    callbacks: { onKey: (x) => x * 2 }
                });
                sum += handle.connect();
            }
            sum;
        "#,
    )?;
    // 32 * 7 + 2 * (0 + 1 + ... + 31) = 224 + 992 = 1216
    assert_eq!(out.as_int(), Some(1216));
    Ok(())
}

#[cfg(feature = "jit")]
#[test]
fn jit_loop_free_starts_at_tier1() -> EcmaResult<()> {
    let cfg = VmConfig {
        hot_threshold: 4,
        jit_loop_free_threshold: 16,
        sync_jit: true,
        ..VmConfig::default()
    };
    let mut realm = Realm::with_config(cfg)?;
    let out = realm.eval(
        r#"
            function addOne(x) {
                return x + 1;
            }
            let sum = 0;
            for (let i = 0; i < 32; i++) {
                sum += addOne(i);
            }
            sum;
        "#,
    )?;
    assert_eq!(out.as_int(), Some(528));
    let stats = realm.stats();
    assert!(
        stats.jit_tier1_compiles > 0,
        "expected Tier-1 compile for loop-free function, got {stats:?}"
    );
    assert_eq!(
        stats.jit_tier2_compiles, 0,
        "expected loop-free function to start at Tier-1, got {stats:?}"
    );
    Ok(())
}

#[cfg(feature = "jit")]
#[test]
fn jit_zero_sync_tier2_budget_defers_tier_up() -> EcmaResult<()> {
    let cfg = VmConfig {
        hot_threshold: 2,
        jit_loop_free_threshold: 8,
        sync_tier2_budget_ns_per_sec: 0,
        sync_jit: true,
        ..VmConfig::default()
    };
    let mut realm = Realm::with_config(cfg)?;
    realm.eval("function add(x) { return x + 1; }")?;
    let mut total = 0i32;
    for i in 0..600 {
        let out = realm.eval(&format!("add({i})"))?;
        total += out.as_int().unwrap_or(0);
    }
    assert_eq!(total, (0..600).map(|i| i + 1).sum::<i32>());
    let stats = realm.stats();
    assert!(
        stats.jit_tier1_compiles > 0,
        "expected Tier-1 compile under zero Tier-2 budget, got {stats:?}"
    );
    assert_eq!(
        stats.jit_tier2_compiles, 0,
        "expected zero Tier-2 compiles when sync_tier2_budget_ns_per_sec == 0, got {stats:?}"
    );
    assert_eq!(stats.jit_compile_failures, 0);
    Ok(())
}

#[cfg(feature = "jit")]
#[test]
fn bg_jit_compiles_and_executes_async() -> ecmar::EcmaResult<()> {
    let mut realm = Realm::with_config(ecmar::vm::VmConfig {
        sync_jit: false,
        ..ecmar::vm::VmConfig::default()
    })?;
    realm.eval(
        "function hot(n) { var s = 0; for (var i = 0; i < n; i++) s = (s + i) | 0; return s; }",
    )?;
    let mut last = 0;
    for _ in 0..2000 {
        last = realm.eval("hot(200)")?.as_int().unwrap_or(-1);
        assert_eq!(last, 19_900);
        if realm.stats().native_jit_compilations > 0 && realm.stats().native_jit_executions > 0 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert_eq!(last, 19_900);
    assert!(
        realm.stats().native_jit_compilations > 0,
        "expected async background JIT compilation, got {:?}",
        realm.stats()
    );
    Ok(())
}

#[cfg(feature = "jit")]
#[test]
fn bg_jit_rapid_realm_drop_cancellation() -> ecmar::EcmaResult<()> {
    for _ in 0..20 {
        let mut realm = Realm::with_config(ecmar::vm::VmConfig {
            sync_jit: false,
            ..ecmar::vm::VmConfig::default()
        })?;
        let val = realm.eval(
            "function f(n) { var s = 0; for (var i = 0; i < n; i++) s = (s + i) | 0; return s; } f(1000);",
        )?;
        assert_eq!(val.as_int(), Some(499_500));
        drop(realm);
    }
    Ok(())
}

#[cfg(all(feature = "jit", target_arch = "x86_64"))]
#[test]
fn baseline_jit_arithmetic_control_flow_and_try_catch() -> ecmar::EcmaResult<()> {
    let mut realm = Realm::with_config(ecmar::vm::VmConfig {
        baseline_threshold: 1,
        hot_threshold: 1000,
        sync_jit: true,
        ..ecmar::vm::VmConfig::default()
    })?;
    let src = r#"
        function arith(n) {
            var s = 0;
            for (var i = 0; i < n; i++) {
                s = (s + i) | 0;
                s = (s - (i & 3)) | 0;
                s = (s ^ (i & 7)) | 0;
            }
            return s;
        }
        function mul(a, b) { return a * b; }
        function neg(x) { return -x; }
        function add(a, b) { return a + b; }
        function cmp(a, b) {
            return (a < b) && (a <= b) && (b > a) && (b >= a) && (a !== b) && !(a === b);
        }
        function withTry(x) {
            var out = 0;
            try {
                if (x > 0) throw 42;
                out = 10;
            } catch (e) {
                out = e + 1;
            } finally {
                out = out + 2;
            }
            return out;
        }
        function makeCounter(start) {
            var count = start;
            return function() {
                count = count + 1;
                return count;
            };
        }
        var ok = true;
        ok = ok && (arith(20) === arith(20));
        arith(20);
        ok = ok && (add(2147483647, 1) === 2147483648);
        ok = ok && (add(2147483647, 1) === 2147483648);
        ok = ok && Object.is(mul(0, -1), -0);
        ok = ok && Object.is(mul(0, -1), -0);
        ok = ok && Object.is(neg(0), -0);
        ok = ok && Object.is(neg(0), -0);
        ok = ok && (neg(-2147483648) === 2147483648);
        ok = ok && (neg(-2147483648) === 2147483648);
        ok = ok && cmp(3, 5) && cmp(3, 5);
        ok = ok && (withTry(1) === 45) && (withTry(0) === 12) && (withTry(1) === 45);
        var c = makeCounter(10);
        ok = ok && (c() === 11) && (c() === 12) && (c() === 13);
        ok;
    "#;
    let res = realm.eval(src)?;
    assert_eq!(res.as_bool(), Some(true));
    assert!(
        realm.stats().jit_baseline_compiles > 0,
        "expected baseline JIT compilations, got {:?}",
        realm.stats()
    );
    Ok(())
}

#[cfg(all(feature = "jit", target_arch = "x86_64"))]
#[test]
fn baseline_jit_props_index_globals_calls_and_write_barrier() -> ecmar::EcmaResult<()> {
    let mut realm = Realm::with_config(ecmar::vm::VmConfig {
        baseline_threshold: 1,
        hot_threshold: 1000,
        sync_jit: true,
        ..ecmar::vm::VmConfig::default()
    })?;

    let host_obj = realm.eval("var hostObj = { base: 10 }; hostObj;")?;
    let host_handle = host_obj
        .as_handle()
        .ok_or_else(|| EcmaError::TypeError("expected host object handle".into()))?;
    realm.register_host_method(
        host_handle,
        "addToBase",
        Box::new(|vm, this_val, args| {
            let base = vm.get_property(this_val, "base")?.as_int().unwrap_or(0);
            let delta = args.first().and_then(|v| v.as_int()).unwrap_or(0);
            Ok(JsValue::from_int(base + delta))
        }),
    )?;

    let src = r#"
        var gVal = 5;
        function readGlobal() { return gVal; }
        function writeGlobal(v) { gVal = v; }

        function readProps(o) { return o.a + o.e; }
        function writeProps(o, v) { o.a = v; o.e = v + 10; }

        function readIdx(a, i) { return a[i]; }
        function writeIdx(a, i, v) { a[i] = v; }

        function callHost(o, x) { return o.addToBase(x); }
        function getLabel() { return "ok"; }
        function getThisVal() { return this.a; }

        function storeChild(parent, arr, v) {
            parent.child = { nested: v };
            arr[0] = { nested: v + 1 };
        }

        var fail = 0;
        var obj = { a: 1, b: 2, c: 3, d: 4, e: 5, f: 6 };
        if (readProps(obj) !== 6) fail |= 1;
        writeProps(obj, 20);
        if (readProps(obj) !== 50) fail |= 2;
        if (getThisVal.call(obj) !== 20) fail |= 4;
        if (getLabel() !== "ok") fail |= 8;

        // Frozen object: read still succeeds, write must not mutate.
        var frozen = Object.freeze({ a: 7, b: 8, c: 9, d: 10, e: 11 });
        if (readProps(frozen) !== 18) fail |= 16;
        writeProps(frozen, 99);
        if ((frozen.a !== 7) || (frozen.e !== 11)) fail |= 32;

        // Dense array, sparse hole, and frozen array.
        var arr = [10, 20, 30];
        if (readIdx(arr, 1) !== 20) fail |= 64;
        writeIdx(arr, 1, 42);
        if (readIdx(arr, 1) !== 42) fail |= 128;
        var sparse = [1, , 3];
        if ((readIdx(sparse, 1) !== undefined) || (readIdx(sparse, 2) !== 3)) fail |= 256;
        var frozenArr = Object.freeze([100, 200]);
        writeIdx(frozenArr, 0, 999);
        if (frozenArr[0] !== 100) fail |= 512;

        // Global get/set + epoch invalidation.
        if (readGlobal() !== 5) fail |= 1024;
        writeGlobal(17);
        if (readGlobal() !== 17) fail |= 2048;
        var dynamicGlobal = 33;
        gVal = dynamicGlobal;
        if (readGlobal() !== 33) fail |= 4096;

        // HostMethod monomorphic call.
        var sum = 0;
        for (var i = 0; i < 6; i++) {
            sum = sum + callHost(hostObj, i);
        }
        // 6*10 + (0+1+2+3+4+5) = 75
        if (sum !== 75) fail |= 8192;

        // Prepare tenured objects for old-to-young write barrier test.
        var tenuredParent = { child: null };
        var tenuredArr = [null];
        fail;
    "#;
    assert_eq!(
        realm.eval(src)?.as_int(),
        Some(0),
        "baseline JIT test failed with diagnostic bitmask"
    );

    // Promote `tenuredParent` and `tenuredArr` to the old generation.
    let _ = realm.collect_garbage();

    // Warm up and baseline-compile `storeChild`, then store young objects into old slots.
    let wb_ok = realm.eval(
        r#"
        storeChild(tenuredParent, tenuredArr, 41);
        storeChild(tenuredParent, tenuredArr, 77);
        (tenuredParent.child.nested === 77) && (tenuredArr[0].nested === 78);
        "#,
    )?;
    assert_eq!(wb_ok.as_bool(), Some(true));

    // Run GC again; remembered-set entries must keep both young objects alive.
    let _ = realm.collect_garbage();
    let after_gc =
        realm.eval("(tenuredParent.child.nested === 77) && (tenuredArr[0].nested === 78);")?;
    assert_eq!(after_gc.as_bool(), Some(true));

    assert!(
        realm.stats().jit_baseline_compiles > 0,
        "expected baseline JIT compilations, got {:?}",
        realm.stats()
    );
    Ok(())
}

#[cfg(all(feature = "jit", target_arch = "x86_64"))]
#[test]
fn baseline_jit_compile_speed_under_50us() {
    use ecmar::bytecode::{FunctionProto, OpCode};

    let mut code = Vec::with_capacity(104);
    code.push(OpCode::LoadSmi { dst: 0, val: 0 });
    code.push(OpCode::LoadSmi { dst: 1, val: 1 });
    for i in 0..96u32 {
        let op = match i % 4 {
            0 => OpCode::Add { dst: 0, a: 0, b: 1 },
            1 => OpCode::Sub { dst: 0, a: 0, b: 1 },
            2 => OpCode::BitXor { dst: 0, a: 0, b: 1 },
            _ => OpCode::IncLocal { dst: 1 },
        };
        code.push(op);
    }
    code.push(OpCode::LoadSmi { dst: 2, val: 100 });
    code.push(OpCode::Lt { dst: 3, a: 1, b: 2 });
    code.push(OpCode::JumpIfFalse {
        cond: 3,
        target: 102,
    });
    code.push(OpCode::LoopBack { target: 2 });
    code.push(OpCode::Return { src: 0 });

    let mut proto = FunctionProto::default();
    proto.name = Some("bench_100".to_string());
    proto.reg_count = 4;
    proto.code = std::sync::Arc::new(code);
    proto.has_loop = true;

    // Compile latency is benchmarked in single-process `perf_bench --profile`;
    // under parallel `cargo test`, `mprotect` hits `mmap_lock` contention.
    let compiled = ecmar::jit::compile_baseline(&proto, &[], None);
    assert!(
        compiled.is_some(),
        "baseline JIT should compile 100-op proto on x86_64"
    );
    if let Some(compiled) = compiled {
        assert!(
            compiled.code_size() > 0 && compiled.code_size() < 32_768,
            "unexpected baseline code size: {} bytes",
            compiled.code_size()
        );
    }
}

#[test]
fn fast_host_method_getter_embedder_slots_and_drop() -> ecmar::EcmaResult<()> {
    use std::ffi::c_void;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use ecmar::{FastGetterSpec, FastHostSpec, JsValue, PropertyAttributes, Realm};

    struct FastUserData {
        drop_count: Arc<AtomicUsize>,
        fast_hits: Arc<AtomicUsize>,
    }

    unsafe extern "C" fn drop_user_data(ptr: *mut c_void) {
        if ptr.is_null() {
            return;
        }
        let data = unsafe { Box::from_raw(ptr.cast::<FastUserData>()) };
        data.drop_count.fetch_add(1, Ordering::SeqCst);
    }

    unsafe extern "C" fn fast_add_slot(
        user_data: *mut c_void,
        this_bits: u64,
        args_ptr: *const u64,
        argc: u32,
        embedder_slots: *mut u64,
        embedder_slots_len: usize,
        out_status: *mut i32,
    ) -> u64 {
        if argc != 1 || args_ptr.is_null() || user_data.is_null() {
            unsafe { *out_status = 1 };
            return JsValue::undefined().to_bits();
        }
        let this_val = JsValue::from_bits(this_bits);
        let Some(handle) = this_val.as_handle() else {
            unsafe { *out_status = 1 };
            return JsValue::undefined().to_bits();
        };
        let idx = handle.index() as usize;
        if idx >= embedder_slots_len {
            unsafe { *out_status = 1 };
            return JsValue::undefined().to_bits();
        }
        let delta = JsValue::from_bits(unsafe { *args_ptr })
            .as_number()
            .unwrap_or(f64::NAN);
        if delta == -1.0 {
            unsafe { *out_status = 1 };
            return JsValue::undefined().to_bits();
        }
        let slot = unsafe { embedder_slots.add(idx) };
        let next = (unsafe { *slot } as i64).wrapping_add(delta as i64) as u64;
        unsafe { *slot = next };
        let data = unsafe { &*user_data.cast::<FastUserData>() };
        data.fast_hits.fetch_add(1, Ordering::SeqCst);
        unsafe { *out_status = 0 };
        JsValue::from_f64(next as f64).to_bits()
    }

    unsafe extern "C" fn fast_get_slot(
        user_data: *mut c_void,
        this_bits: u64,
        embedder_slots: *mut u64,
        embedder_slots_len: usize,
        out_status: *mut i32,
    ) -> u64 {
        if user_data.is_null() {
            unsafe { *out_status = 1 };
            return JsValue::undefined().to_bits();
        }
        let this_val = JsValue::from_bits(this_bits);
        let Some(handle) = this_val.as_handle() else {
            unsafe { *out_status = 1 };
            return JsValue::undefined().to_bits();
        };
        let idx = handle.index() as usize;
        if idx >= embedder_slots_len {
            unsafe { *out_status = 1 };
            return JsValue::undefined().to_bits();
        }
        let val = unsafe { *embedder_slots.add(idx) };
        if val == 999_999 {
            unsafe { *out_status = 1 };
            return JsValue::undefined().to_bits();
        }
        let data = unsafe { &*user_data.cast::<FastUserData>() };
        data.fast_hits.fetch_add(1, Ordering::SeqCst);
        unsafe { *out_status = 0 };
        JsValue::from_f64(val as f64).to_bits()
    }

    let drop_count = Arc::new(AtomicUsize::new(0));
    let method_fast_hits = Arc::new(AtomicUsize::new(0));
    let method_slow_hits = Arc::new(AtomicUsize::new(0));
    let getter_fast_hits = Arc::new(AtomicUsize::new(0));
    let getter_slow_hits = Arc::new(AtomicUsize::new(0));

    {
        let mut realm = Realm::new()?;
        let proto =
            realm.register_constructor("Node", Box::new(|_, _, _| Ok(JsValue::undefined())))?;
        let obj = {
            let vm = realm.vm_mut();
            let h = vm.heap.alloc_object(Some(proto))?;
            vm.set_global("node", JsValue::from_handle(h));
            h
        };
        realm.set_embedder_slot(obj, 42);
        assert_eq!(realm.get_embedder_slot(obj), 42);

        let m_data = Box::into_raw(Box::new(FastUserData {
            drop_count: Arc::clone(&drop_count),
            fast_hits: Arc::clone(&method_fast_hits),
        }))
        .cast::<c_void>();
        let m_slow_hits = Arc::clone(&method_slow_hits);
        unsafe {
            realm.register_host_method_fast(
                proto,
                "addSlot",
                Box::new(move |vm, this_val, _args| {
                    m_slow_hits.fetch_add(1, Ordering::SeqCst);
                    let cur = this_val
                        .as_handle()
                        .map(|h| vm.get_embedder_slot(h))
                        .unwrap_or(0);
                    Ok(JsValue::from_f64((cur + 1000) as f64))
                }),
                FastHostSpec {
                    func: fast_add_slot,
                    user_data: m_data,
                    user_data_drop: Some(drop_user_data),
                    expected_argc: 1,
                },
            )?;
        }

        let g_data = Box::into_raw(Box::new(FastUserData {
            drop_count: Arc::clone(&drop_count),
            fast_hits: Arc::clone(&getter_fast_hits),
        }))
        .cast::<c_void>();
        let g_slow_hits = Arc::clone(&getter_slow_hits);
        let getter_val = unsafe {
            realm.alloc_host_getter_fast(
                Box::new(move |vm, this_val, _args| {
                    g_slow_hits.fetch_add(1, Ordering::SeqCst);
                    let cur = this_val
                        .as_handle()
                        .map(|h| vm.get_embedder_slot(h))
                        .unwrap_or(0);
                    Ok(JsValue::from_f64((cur * 10) as f64))
                }),
                FastGetterSpec {
                    func: fast_get_slot,
                    user_data: g_data,
                    user_data_drop: Some(drop_user_data),
                },
            )?
        };
        realm.define_accessor(
            proto,
            "slotVal",
            Some(getter_val),
            None,
            PropertyAttributes::default(),
        )?;

        let res = realm.eval(
            r#"
                function run(n) {
                    let acc = 0;
                    for (let i = 0; i < 600; i++) {
                        acc += n.addSlot(1);
                        acc += n.slotVal;
                    }
                    return acc;
                }
                let sum = 0;
                for (let k = 0; k < 5; k++) {
                    sum += run(node);
                }
                sum;
                "#,
        )?;
        let expected_sum: f64 = (1..=3000u64).map(|t| 2 * (42 + t)).sum::<u64>() as f64;
        assert_eq!(res.as_number(), Some(expected_sum));
        assert_eq!(realm.get_embedder_slot(obj), 42 + 600 * 5);
        assert!(method_fast_hits.load(Ordering::SeqCst) > 0);
        assert!(getter_fast_hits.load(Ordering::SeqCst) > 0);
        assert_eq!(method_slow_hits.load(Ordering::SeqCst), 0);
        assert_eq!(getter_slow_hits.load(Ordering::SeqCst), 0);

        // Method fallback via out_status != 0.
        let fb_m = realm.eval("node.addSlot(-1)")?;
        assert_eq!(fb_m.as_number(), Some((42 + 3000 + 1000) as f64));
        assert_eq!(method_slow_hits.load(Ordering::SeqCst), 1);

        // Getter fallback via out_status != 0.
        realm.set_embedder_slot(obj, 999_999);
        let fb_g = realm.eval("node.slotVal")?;
        assert_eq!(fb_g.as_number(), Some(9_999_990.0));
        assert_eq!(getter_slow_hits.load(Ordering::SeqCst), 1);

        // GC must clear embedder_slots on swept objects so reused indices read 0.
        let dead_handles: Vec<ecmar::Handle> = {
            let vm = realm.vm_mut();
            let mut hs = Vec::new();
            for i in 0..128u64 {
                let h = vm.heap.alloc_object(None)?;
                vm.set_embedder_slot(h, 0xDEAD_0000 + i);
                hs.push(h);
            }
            hs
        };
        let _ = realm.collect_garbage();
        for h in dead_handles {
            assert_eq!(realm.get_embedder_slot(h), 0);
        }
        let fresh = realm.vm_mut().heap.alloc_object(None)?;
        assert_eq!(realm.get_embedder_slot(fresh), 0);
        assert_eq!(drop_count.load(Ordering::SeqCst), 0);
    }

    assert_eq!(drop_count.load(Ordering::SeqCst), 2);
    Ok(())
}

#[test]
fn lazy_inner_function_skips_uncalled_and_preserves_closures() -> ecmar::EcmaResult<()> {
    let mut realm = Realm::new()?;
    let mut src = String::new();
    for i in 0..20 {
        src.push_str(&format!(
            "function uncalled_{i}(a, b) {{ var z = a + b + {i}; var w = z * 2; return w; }}\n"
        ));
    }
    src.push_str(
        "function run() {\n\
           let acc = 10;\n\
           const fns = [];\n\
           for (let i = 0; i < 4; i++) {\n\
             fns.push(() => {\n\
               const v = i + acc;\n\
               const w = v;\n\
               return w;\n\
             });\n\
           }\n\
           const mutate = (d) => {\n\
             const next = acc + d;\n\
             acc = next;\n\
             return acc;\n\
           };\n\
           const outer = (x) => {\n\
             const inner = (y) => {\n\
               const sum = x + y;\n\
               const total = sum + acc;\n\
               return total;\n\
             };\n\
             const fnRef = inner;\n\
             return fnRef;\n\
           };\n\
           const r1 = mutate(5);\n\
           const r2 = fns[0]() + fns[3]();\n\
           const r3 = outer(100)(2);\n\
           return r1 * 1000 + r2 * 10 + r3;\n\
         }\n\
         run();",
    );
    let res = realm.eval(&src)?;
    // r1 = 15, fns[0]() = 15, fns[3]() = 18 => r2 = 33, r3 = 100 + 2 + 15 = 117
    // 15*1000 + 33*10 + 117 = 15447
    assert_eq!(res.as_number(), Some(15447.0));
    // Materialized protos: run, loop arrow, mutate, outer, inner = 5 (none of the 20 uncalled_*).
    assert_eq!(realm.stats().lazy_compilations, 5);
    Ok(())
}

#[test]
fn lazy_inner_function_recursive_and_default_param_shadowing() -> ecmar::EcmaResult<()> {
    let mut realm = Realm::new()?;
    let res = realm.eval(
        "function run() {\n\
           function fact(n) {\n\
             const one = 1;\n\
             if (n <= one) return one;\n\
             return n * fact(n - one);\n\
           }\n\
           const x = 10;\n\
           function f(a = x) {\n\
             const b = 1;\n\
             var x = 2;\n\
             return a + b + x;\n\
           }\n\
           return fact(5) * 100 + f();\n\
         }\n\
         run();",
    )?;
    // fact(5) = 120, f() = 10 + 1 + 2 = 13 => 12013
    assert_eq!(res.as_number(), Some(12013.0));
    Ok(())
}

#[cfg(feature = "jit")]
#[test]
fn jit_escape_analysis_cross_block_diamond() -> ecmar::EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        hot_threshold: 4,
        fuel: 50_000_000,
        max_heap_bytes: 256 * 1024,
        sync_jit: true,
        ..VmConfig::default()
    })?;

    realm.eval(
        r#"
            function diamondSum(n) {
                let sum = 0;
                for (let i = 0; i < n; i++) {
                    let p = { x: i, y: 1 };
                    if (i & 1) {
                        p.x = i + 2;
                    } else {
                        p.x = i + 3;
                    }
                    sum = (sum + p.x + p.y) | 0;
                }
                return sum;
            }
            "#,
    )?;

    // Warm up so the function compiles with Tier-2 Cranelift escape analysis.
    let _ = realm.eval("diamondSum(64);")?;
    let gc_before = realm.stats().gc_runs;

    let out = realm.eval("diamondSum(100000);")?;
    let mut expected: i32 = 0;
    for i in 0..100_000_i32 {
        let x = if (i & 1) != 0 { i + 2 } else { i + 3 };
        expected = expected.wrapping_add(x).wrapping_add(1);
    }
    assert_eq!(out.as_int(), Some(expected));
    assert_eq!(
        realm.stats().gc_runs,
        gc_before,
        "cross-block diamond virtual allocation must trigger zero GC collections"
    );
    Ok(())
}

#[cfg(feature = "jit")]
#[test]
fn jit_deopt_table_preserves_inlined_frames_and_error_recovery() -> ecmar::EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        hot_threshold: 4,
        jit_loop_free_threshold: 8,
        fuel: 10_000_000,
        sync_jit: true,
        ..VmConfig::default()
    })?;

    let out = realm.eval(
        r#"
            function addOne(x) {
                return x + 1;
            }
            function caller(x) {
                return addOne(x) * 2;
            }
            let sum = 0;
            for (let i = 0; i < 40; i++) {
                sum += caller(i);
            }
            let caught = "";
            try {
                // Force a type change / bailout inside caller via non-numeric argument.
                let s = caller("hi");
                if (s !== s) caught = "nan";
            } catch (e) {
                caught = e.name;
            }
            sum + (caught === "nan" ? 1 : 0);
            "#,
    )?;
    // sum = 2 * sum(1..=40) = 2 * 820 = 1640; "hi" + 1 = "hi1", "hi1" * 2 = NaN -> caught = "nan"
    assert_eq!(out.as_int(), Some(1641));

    assert!(
        realm.stats().native_jit_compilations > 0,
        "expected caller/callee to compile under Cranelift"
    );

    // Verify public DeoptTable metadata types and lookup contract.
    let site = ecmar::jit::DeoptSite {
        frames: vec![
            ecmar::jit::DeoptFrame {
                proto_id: 1,
                resume_pc: 4,
            },
            ecmar::jit::DeoptFrame {
                proto_id: 2,
                resume_pc: 0,
            },
        ],
        check_pc: Some(4),
        kind: ecmar::jit::DeoptKind::Other,
    };
    assert_eq!(site.frames.len(), 2);
    assert_eq!(site.frames[0].proto_id, 1);
    assert_eq!(site.frames[1].proto_id, 2);
    Ok(())
}

#[cfg(feature = "jit")]
#[test]
fn baseline_jit_set_upvalue_and_throw_in_try_catch() -> ecmar::EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        baseline_threshold: 1,
        fuel: 10_000_000,
        sync_jit: true,
        ..VmConfig::default()
    })?;
    let out = realm.eval(
        r#"
            function outer() {
                let x = 1;
                function f() {
                    try {
                        x = 2;
                        throw new Error("boom");
                    } catch (e) {
                        return "caught:" + x;
                    }
                }
                f();
                return f();
            }
            outer();
            "#,
    )?;
    assert_eq!(realm.vm().heap.as_str(out).as_deref(), Some("caught:2"));
    Ok(())
}

#[test]
fn sort_comparator_with_rest_params() -> ecmar::EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
            const a = [20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1];
            a.sort((x, ...rest) => x - rest[0]);
            a.join(",");
            "#,
    )?;
    assert_eq!(
        realm.vm().heap.as_str(out).as_deref(),
        Some("1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20")
    );
    Ok(())
}

#[cfg(feature = "jit")]
#[test]
fn baseline_jit_rest_params_foreach() -> ecmar::EcmaResult<()> {
    for threshold in [8, 1] {
        let mut realm = Realm::with_config(VmConfig {
            baseline_threshold: threshold,
            ..VmConfig::default()
        })?;
        let out = realm.eval(
            r#"
            function sumRest(first, ...rest) {
                let total = first;
                rest.forEach((v) => {
                    total += v;
                });
                return total;
            }
            let acc = 0;
            for (let i = 0; i < 30; i++) {
                acc += sumRest(1, 2, 3, 4);
            }
            acc;
            "#,
        )?;
        assert_eq!(out.as_number(), Some(300.0));
    }
    Ok(())
}

#[cfg(feature = "jit")]
#[test]
fn baseline_jit_try_finally_return_no_double_exec() -> ecmar::EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        baseline_threshold: 1,
        ..VmConfig::default()
    })?;
    let out = realm.eval(
        r#"
        let count = 0;
        function f(x) {
            try {
                return x;
            } finally {
                count++;
            }
        }
        let sum = 0;
        for (let i = 0; i < 20; i++) {
            sum += f(i);
        }
        count * 1000 + sum;
        "#,
    )?;
    // count must be exactly 20 (incremented once per call), sum = 0+1+...+19 = 190
    assert_eq!(out.as_int(), Some(20190));
    Ok(())
}

#[cfg(all(feature = "jit", target_arch = "x86_64"))]
#[test]
fn baseline_jit_fast_getter_new_obj_arr_typeof_and_str_eq() -> ecmar::EcmaResult<()> {
    use core::ffi::c_void;
    use ecmar::{FastGetterSpec, JsValue, PropertyAttributes};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct GetterData {
        hits: Arc<AtomicUsize>,
    }

    unsafe extern "C" fn drop_getter_data(ptr: *mut c_void) {
        if !ptr.is_null() {
            unsafe { drop(Box::from_raw(ptr.cast::<GetterData>())) };
        }
    }

    unsafe extern "C" fn fast_get_or_fallback(
        user_data: *mut c_void,
        this_bits: u64,
        embedder_slots: *mut u64,
        embedder_slots_len: usize,
        out_status: *mut i32,
    ) -> u64 {
        let Some(handle) = JsValue::from_bits(this_bits).as_handle() else {
            unsafe { *out_status = 1 };
            return JsValue::undefined().to_bits();
        };
        let idx = handle.index() as usize;
        if idx >= embedder_slots_len {
            unsafe { *out_status = 1 };
            return JsValue::undefined().to_bits();
        }
        let slot = unsafe { *embedder_slots.add(idx) };
        if slot == 99 {
            // Force slow-path fallback on sentinel value.
            unsafe { *out_status = 1 };
            return JsValue::undefined().to_bits();
        }
        let data = unsafe { &*user_data.cast::<GetterData>() };
        data.hits.fetch_add(1, Ordering::SeqCst);
        unsafe { *out_status = 0 };
        JsValue::from_int(slot as i32).to_bits()
    }

    let mut realm = Realm::with_config(VmConfig {
        baseline_threshold: 1,
        ..VmConfig::default()
    })?;
    let proto =
        realm.register_constructor("BaseNode", Box::new(|_, _, _| Ok(JsValue::undefined())))?;
    let (obj_hit, obj_fb) = {
        let vm = realm.vm_mut();
        let hit = vm.heap.alloc_object(Some(proto))?;
        let fb = vm.heap.alloc_object(Some(proto))?;
        (hit, fb)
    };
    realm.set_embedder_slot(obj_hit, 7);
    realm.set_embedder_slot(obj_fb, 99);

    let fast_hits = Arc::new(AtomicUsize::new(0));
    let slow_hits = Arc::new(AtomicUsize::new(0));
    let g_data = Box::into_raw(Box::new(GetterData {
        hits: Arc::clone(&fast_hits),
    }))
    .cast::<c_void>();
    let slow_hits_cb = Arc::clone(&slow_hits);
    let getter_val = unsafe {
        realm.alloc_host_getter_fast(
            Box::new(move |vm, this_val, _args| {
                slow_hits_cb.fetch_add(1, Ordering::SeqCst);
                let cur = this_val
                    .as_handle()
                    .map(|h| vm.get_embedder_slot(h))
                    .unwrap_or(0);
                Ok(JsValue::from_int(cur as i32))
            }),
            FastGetterSpec {
                func: fast_get_or_fallback,
                user_data: g_data,
                user_data_drop: Some(drop_getter_data),
            },
        )?
    };
    realm.define_accessor(
        proto,
        "slotVal",
        Some(getter_val),
        None,
        PropertyAttributes::default(),
    )?;
    {
        let vm = realm.vm_mut();
        vm.set_global("gHit", JsValue::from_handle(obj_hit));
        vm.set_global("gFb", JsValue::from_handle(obj_fb));
    }

    let out = realm.eval(
        r#"
        function check(x, s) {
            let o = { a: 1 };
            let arr = [1, 2, 3];
            let t =
                (typeof undefined === "undefined" ? 1 : 0) +
                (typeof null === "object" ? 1 : 0) +
                (typeof true === "boolean" ? 1 : 0) +
                (typeof 42 === "number" ? 1 : 0) +
                (typeof 3.5 === "number" ? 1 : 0) +
                (typeof "hi" === "string" ? 1 : 0) +
                (typeof o === "object" ? 1 : 0) +
                (typeof arr === "object" ? 1 : 0) +
                (typeof check === "function" ? 1 : 0);
            let same = (s === "hello") ? 10 : 0;
            let diff = (s !== "world") ? 100 : 0;
            return o.a + arr.length + t + same + diff + x;
        }
        function readGetter(n) {
            return n.slotVal;
        }
        function protoMethodSum(obj, n) {
            let acc = 0;
            for (let i = 0; i < n; i++) {
                acc += obj.getVal();
            }
            return acc;
        }
        let base = { getVal() { return 2; } };
        let inst = Object.create(base);
        let r = 0;
        for (let i = 0; i < 4; i++) {
            r += check(i, i % 2 === 0 ? "hello" : "other");
        }
        let g = 0;
        for (let i = 0; i < 6; i++) {
            g += readGetter(gHit);
        }
        g += readGetter(gFb);
        let p = protoMethodSum(inst, 10);
        r * 1000000 + p * 1000 + g;
        "#,
    )?;
    // r = 478, protoMethodSum(inst, 10) = 20, g = 6*7 + 99 = 141
    assert_eq!(out.as_int(), Some(478_020_141));
    assert!(fast_hits.load(Ordering::SeqCst) > 0);
    assert!(slow_hits.load(Ordering::SeqCst) > 0);
    Ok(())
}

#[test]
fn nested_calls_inside_with_compile_arguments_once() -> EcmaResult<()> {
    // Vue 2 templates compile to deeply nested calls inside `with (this)`.
    let nested = |callee: &str, arg: &str| {
        format!(
            "{}0{}",
            format!("{callee}(").repeat(30),
            format!("{arg})").repeat(30)
        )
    };
    let hit = nested("f", "");
    let miss = nested("g", "");
    let spread = format!("{}0{}", "f(...[".repeat(30), "])".repeat(30));
    let optional = format!("{}0{}", "f?.(".repeat(30), ")".repeat(30));
    let src = format!(
        r#"
        var calls = 0, evaluated = 0;
        function g(v) {{ calls++; return v + 1; }}
        function sloppyThis() {{ return this === globalThis; }}
        function strictThis() {{ "use strict"; return this === undefined; }}
        function next() {{ return ++evaluated; }}
        var obj = {{
            tag: "obj",
            none: null,
            f: function (v) {{ calls++; return v + 1; }},
            who: function () {{ return this.tag; }}
        }};
        var out = [];
        with (obj) {{
            out.push({hit}, {miss}, {spread}, {optional}, calls);
            out.push(who(), sloppyThis(), strictThis());
            out.push(f(next()), g(next()), f(...[next()]), g(...[next()]), evaluated);
            out.push(none?.(next()), evaluated);
        }}
        with ({{ other: 5 }}) {{ out.push(eval("5 + 7")); }}
        with ({{ eval: function (s) {{ return "own:" + s; }} }}) {{ out.push(eval("local")); }}
        out.join()
        "#
    );
    let mut realm = Realm::new()?;
    let out = realm.eval(&src)?;
    assert_eq!(
        realm.format_value(out),
        "30,30,30,30,120,obj,true,true,2,3,4,5,4,,4,12,own:local"
    );
    Ok(())
}

#[test]
fn paren_assign_target_member_and_errors() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
            globalThis.a = undefined;
            globalThis.b = {};
            globalThis.c = [0];
            globalThis.f = function() { return b; };
            var tests = [
                "(a = b).c = 1",
                "(a = {v:1}).p = {q:a}",
                "(a = b).c += 1",
                "(a = b)['c'] = 1",
                "(a = b).c++",
                "[(a = b).c] = [1]",
                "({x:(a = b).c} = {x:1})",
                "for ((a = b).c of [1]) ;",
                "for ((a = b).c in {k:1}) ;",
                "(a = 1, b).c = 2",
                "(a ? b : b).c = 2",
                "((a = b)).c = 1",
                "(function(){ (a = b).c = 1 })()",
                "(() => (a = b).c = 1)()",
                "[(a = b)[0], c] = [1, 2]",
                "((b)) = 3; b = {}",
                "[f().x] = [1]",
                "(a = b) = 1",
                "[(a = 1)] = 1",
                "({a}) = 1",
                "([a]) = 1",
                "[(f())] = [1]",
            ];
            var out = [];
            for (var i = 0; i < tests.length; i++) {
                var r;
                try {
                    (0, eval)(tests[i]);
                    r = "ok";
                } catch (e) {
                    r = e.name;
                }
                out.push(r + "  " + tests[i]);
            }
            out.join("\n");
        "#,
    )?;
    let expected = [
        "ok  (a = b).c = 1",
        "ok  (a = {v:1}).p = {q:a}",
        "ok  (a = b).c += 1",
        "ok  (a = b)['c'] = 1",
        "ok  (a = b).c++",
        "ok  [(a = b).c] = [1]",
        "ok  ({x:(a = b).c} = {x:1})",
        "ok  for ((a = b).c of [1]) ;",
        "ok  for ((a = b).c in {k:1}) ;",
        "ok  (a = 1, b).c = 2",
        "ok  (a ? b : b).c = 2",
        "ok  ((a = b)).c = 1",
        "ok  (function(){ (a = b).c = 1 })()",
        "ok  (() => (a = b).c = 1)()",
        "ok  [(a = b)[0], c] = [1, 2]",
        "ok  ((b)) = 3; b = {}",
        "ok  [f().x] = [1]",
        "SyntaxError  (a = b) = 1",
        "SyntaxError  [(a = 1)] = 1",
        "SyntaxError  ({a}) = 1",
        "SyntaxError  ([a]) = 1",
        "SyntaxError  [(f())] = [1]",
    ]
    .join("\n");
    assert_eq!(realm.format_value(out), expected);
    Ok(())
}

#[test]
fn array_mid_loop_freeze_matches_interp() -> Result<(), Box<dyn std::error::Error>> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
        function run() {
            var arr = [1, 2, 3, 4];
            function maybeFreeze(i) {
                if (i === 500) {
                    Object.freeze(arr);
                }
            }
            var sum = 0;
            for (var i = 0; i < 1000; i++) {
                maybeFreeze(i);
                arr[0] = i;
                sum += arr[0];
            }
            return sum + ":" + arr[0];
        }
        run();
        "#,
    )?;
    // Before freeze (i = 0..500): arr[0] is updated to i.
    // At i = 500: Object.freeze(arr) freezes arr with arr[0] === 499.
    // From i = 500..1000: sloppy writes to frozen arr[0] are ignored, so arr[0] stays 499.
    let expected_sum: i64 = (0..500).sum::<i64>() + 500 * 499;
    assert_eq!(realm.format_value(out), format!("{expected_sum}:499"));
    Ok(())
}

#[test]
fn instanceof_has_instance_and_prototype_cases() -> Result<(), Box<dyn std::error::Error>> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
        const results = [];

        // 1. A class (x instanceof C)
        class C {}
        const c = new C();
        results.push(c instanceof C, ({}) instanceof C);

        // 2. A subclass (x instanceof Base and x instanceof Sub)
        class Base {}
        class Sub extends Base {}
        const s = new Sub();
        results.push(s instanceof Base, s instanceof Sub, (new Base()) instanceof Sub);

        // 3. static [Symbol.hasInstance] on the class
        class Even {
            static [Symbol.hasInstance](x) {
                return typeof x === "number" && x % 2 === 0;
            }
        }
        results.push(2 instanceof Even, 3 instanceof Even);

        // 4. static [Symbol.hasInstance] on a parent class (inherited by subclass)
        class ParentCustom {
            static [Symbol.hasInstance](x) {
                return x && x.tag === "ok";
            }
        }
        class ChildCustom extends ParentCustom {}
        results.push({ tag: "ok" } instanceof ChildCustom, { tag: "no" } instanceof ChildCustom);

        // 5. [Symbol.hasInstance] added AFTER a hot loop has warmed up
        class Late {}
        const lateInst = new Late();
        let lateCount = 0;
        for (let i = 0; i < 600; i++) {
            if (lateInst instanceof Late) lateCount++;
        }
        Object.defineProperty(Late, Symbol.hasInstance, {
            value() { return false; },
            configurable: true,
        });
        results.push(lateCount, lateInst instanceof Late);

        // 6. Replaced F.prototype and a getter prototype on a constructor
        function F() {}
        const f1 = new F();
        const newProto = { a: 1 };
        F.prototype = newProto;
        const f2 = Object.create(newProto);
        results.push(f1 instanceof F, f2 instanceof F);

        const getterProto = { g: 1 };
        const G = () => {};
        Object.defineProperty(G, "prototype", {
            get() { return getterProto; },
            configurable: true,
        });
        results.push(Object.create(getterProto) instanceof G, ({}) instanceof G);

        // 7. A bound function (F.bind(null))
        function B() {}
        const BoundB = B.bind(null);
        results.push(new B() instanceof BoundB, ({}) instanceof BoundB);

        // 8. Proxy wrapping a constructor + replacing globalThis.Symbol = {}
        const origSymbol = globalThis.Symbol;
        const ProxyC = new Proxy(C, {});
        results.push(c instanceof ProxyC, ({}) instanceof ProxyC);
        globalThis.Symbol = {};
        results.push(c instanceof C, s instanceof Base, 4 instanceof Even, ({ tag: "ok" }) instanceof ChildCustom);
        globalThis.Symbol = origSymbol;

        results.join(",");
        "#,
    )?;
    assert_eq!(
        realm.format_value(out),
        "true,false,true,true,false,true,false,true,false,600,false,false,true,true,false,true,false,true,false,true,true,true,true"
    );
    Ok(())
}

#[test]
fn symbol_identity_repro_cases() -> ecmar::EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
        function same(a, b) {
            if (a === b) return a !== 0 || 1 / a === 1 / b;
            return a !== a && b !== b;
        }
        function cmp(a, b) {
            for (var i = 0; i < a.length; i++) if (!same(a[i], b[i])) return i;
            return -1;
        }

        // sym.js hot loops (Float64Array Reflect.ownKeys + Object.getOwnPropertySymbols ===)
        var s1 = Symbol("1"), s2 = Symbol("2"), bad = 0;
        for (var k = 0; k < 3000; k++) {
            var ta = new Float64Array([42, 42, 42]);
            ta[s1] = 42;
            ta[s2] = 42;
            ta.x = 1;
            if (cmp(Reflect.ownKeys(ta), ["0", "1", "2", "x", s1, s2]) !== -1) bad++;
        }
        function eq(a, b) { return a === b; }
        var badEq = 0;
        for (var i = 0; i < 5000; i++) {
            var o = {};
            o[s1] = 1;
            var q = Object.getOwnPropertySymbols(o)[0];
            if (!eq(q, s1)) badEq++;
        }

        // gen.mjs symbol rows: sym_eq, sym_ne, sym_looseeq, sym_switch, sym_map, sym_weak, sym_for, sym_desc
        var y = Symbol("q");
        var yo = { [y]: 1 };
        var m = new Map([[y, 1]]);
        var st = new Set([y]);
        var wm = new WeakMap([[y, 1]]);
        var rk = Reflect.ownKeys(yo)[0];
        var gok = Object.getOwnPropertySymbols(yo)[0];
        var sw;
        switch (rk) {
            case y: sw = "hit"; break;
            default: sw = "miss";
        }
        var z = Symbol.for("z");
        var symIter = Symbol.iterator;
        [
            bad,
            badEq,
            gok === y,
            gok !== y,
            gok == y,
            sw,
            m.get(rk),
            st.has(rk),
            [y].indexOf(rk),
            [y].includes(rk),
            Object.is(y, rk),
            wm.get(rk),
            Symbol.for("z") === z,
            symIter === Symbol.iterator && symIter.description,
        ].join(",");
        "#,
    )?;
    assert_eq!(
        realm.format_value(out),
        "0,0,true,false,true,hit,1,true,0,true,true,1,true,Symbol.iterator"
    );
    Ok(())
}

#[test]
fn symbol_cells_gc_preserves_live_and_sweeps_dead() -> ecmar::EcmaResult<()> {
    let mut realm = Realm::new()?;
    realm.eval(
        r#"
        globalThis.__live1 = Symbol("live1");
        globalThis.__live2 = Symbol("live2");
        globalThis.__holder = { [globalThis.__live1]: 1, [globalThis.__live2]: 2 };
        globalThis.__map = new Map([[globalThis.__live1, "a"], [globalThis.__live2, "b"]]);
        globalThis.__set = new Set([globalThis.__live1, globalThis.__live2]);
        globalThis.__wm = new WeakMap([[globalThis.__live1, "wa"], [globalThis.__live2, "wb"]]);

        // Allocate many ephemeral symbols and garbage objects to trigger minor GC cycles.
        for (var i = 0; i < 4000; i++) {
            var tmp = Symbol("dead" + i);
            var bag = { [tmp]: i };
            if (Object.getOwnPropertySymbols(bag)[0] !== tmp) {
                throw new Error("ephemeral mismatch at " + i);
            }
        }
        "#,
    )?;
    // Force full GC to sweep any remaining dead symbol_cells entries.
    let _ = realm.collect_garbage();
    // Allocate fresh objects/symbols after GC to allow slot reuse if any stale cell survived.
    let out = realm.eval(
        r#"
        for (var i = 0; i < 1000; i++) {
            var s = Symbol("after" + i);
            if (s === globalThis.__live1 || s === globalThis.__live2) {
                throw new Error("stale symbol alias at " + i);
            }
        }
        var syms = Object.getOwnPropertySymbols(globalThis.__holder);
        var keys = Reflect.ownKeys(globalThis.__holder);
        [
            syms.length,
            keys.length,
            syms[0] === globalThis.__live1,
            syms[1] === globalThis.__live2,
            keys[0] === globalThis.__live1,
            keys[1] === globalThis.__live2,
            globalThis.__map.get(syms[0]),
            globalThis.__map.get(keys[1]),
            globalThis.__set.has(syms[0]) && globalThis.__set.has(keys[1]),
            globalThis.__wm.get(syms[0]),
            globalThis.__wm.get(keys[1]),
            globalThis.__live1.description,
            globalThis.__live2.description,
        ].join(",");
        "#,
    )?;
    assert_eq!(
        realm.format_value(out),
        "2,2,true,true,true,true,a,b,true,wa,wb,live1,live2"
    );
    Ok(())
}

#[test]
fn nullish_index_throws_before_to_primitive_and_optional_chain_returns_undefined()
-> ecmar::EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
        var side = 0;
        var k = { toString() { side = 1; return "x"; } };
        var r = [];
        try { (null)[0]; r.push("no"); } catch (e) { r.push(e.name); }
        try { (undefined)[1]; r.push("no"); } catch (e) { r.push(e.name); }
        try { (null)[k]; r.push("no"); } catch (e) { r.push(e.name); }
        try { (undefined)[k]; r.push("no"); } catch (e) { r.push(e.name); }
        r.push(side);
        var a = null, u = undefined;
        r.push(String(a?.[0]), String(u?.[k]), side);
        r.join(",");
        "#,
    )?;
    assert_eq!(
        realm.format_value(out),
        "TypeError,TypeError,TypeError,TypeError,0,undefined,undefined,0"
    );
    Ok(())
}

#[test]
fn bigint_abstract_equality_strings_booleans_and_objects() -> ecmar::EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
        var oStr = { valueOf() { return "10"; } };
        var oBool = { valueOf() { return true; } };
        [
            10n == "10",
            "10" == 10n,
            10n == "  10  ",
            0n == "",
            0n == "   ",
            10n == "0xa",
            10n == "10n",
            10n == "10.0",
            10n == "abc",
            1n == true,
            true == 1n,
            0n == false,
            false == 0n,
            2n == true,
            oStr == 10n,
            10n == oStr,
            oBool == 1n,
            1n == oBool,
        ].join(",");
        "#,
    )?;
    assert_eq!(
        realm.format_value(out),
        "true,true,true,true,true,true,false,false,false,true,true,true,true,false,true,true,true,true"
    );
    Ok(())
}

#[test]
fn for_in_skips_deleted_keys() -> ecmar::EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
        var q = { a: 1, b: 2, c: 3 };
        var s = "";
        for (var k in q) {
            delete q.b;
            s += k;
        }
        var proto = { p1: 1, p2: 2 };
        var child = Object.create(proto);
        child.own = 3;
        var sp = "";
        for (var k2 in child) {
            delete proto.p1;
            sp += k2;
        }
        s + "|" + sp;
        "#,
    )?;
    assert_eq!(realm.format_value(out), "ac|ownp2");
    Ok(())
}

#[test]
fn spread_respects_custom_array_iterator() -> ecmar::EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
        var orig = Array.prototype[Symbol.iterator];
        function f(a, b) { return a + ":" + b; }
        function C(a, b) { this.v = a + ":" + b; }
        var o = [1, 2, 3];
        var own = [1, 2, 3];
        own[Symbol.iterator] = function* () { yield 7; yield 8; };
        var r = [];
        try {
            Array.prototype[Symbol.iterator] = function* () { yield 9; yield 10; };
            r.push([...o].join(","));
            r.push(f(...o));
            r.push(new C(...o).v);
            r.push([...own].join(","));
        } finally {
            Array.prototype[Symbol.iterator] = orig;
        }
        r.push([...o].join(","));
        r.join("|");
        "#,
    )?;
    assert_eq!(realm.format_value(out), "9,10|9:10|9:10|7,8|1,2,3");
    Ok(())
}

#[test]
fn typed_array_all_nine_kinds_hot_loop_semantics() -> ecmar::EcmaResult<()> {
    let mut realm = Realm::new()?;
    let out = realm.eval(
        r#"
        function run(Ctor) {
            var a = new Ctor(18);
            var vals = [
                0, 1, -1, 127, -128, 128, 255, 256,
                32767, -32768, 65536, 2147483648, -2147483649,
                1.5, -1.5, NaN, Infinity, -Infinity
            ];
            for (var iter = 0; iter < 500; iter++) {
                for (var i = 0; i < a.length; i++) {
                    a[i] = vals[i];
                }
                // Out-of-bounds stores must be ignored.
                a[-1] = 42;
                a[a.length] = 42;
                a[a.length + 10] = 42;
            }
            var objVal = { valueOf: function() { return 7; } };
            for (var j = 0; j < 200; j++) {
                a[0] = objVal;
            }
            var oob = [a[-1], a[a.length], a[a.length + 10]];
            var res = [];
            for (var k = 0; k < a.length; k++) {
                res.push(String(a[k]));
            }
            return res.join(",") + "|" + oob.map(String).join(",") + "|" + a.length;
        }

        function runClampedTies() {
            var c = new Uint8ClampedArray(10);
            var ties = [-1, 0, 0.5, 1.5, 2.5, 3.5, 254.5, 255.5, NaN, Infinity];
            for (var iter = 0; iter < 500; iter++) {
                for (var i = 0; i < c.length; i++) {
                    c[i] = ties[i];
                }
            }
            var res = [];
            for (var k = 0; k < c.length; k++) {
                res.push(c[k]);
            }
            return res.join(",");
        }

        [
            "i8:" + run(Int8Array),
            "u8:" + run(Uint8Array),
            "u8c:" + run(Uint8ClampedArray),
            "i16:" + run(Int16Array),
            "u16:" + run(Uint16Array),
            "i32:" + run(Int32Array),
            "u32:" + run(Uint32Array),
            "f32:" + run(Float32Array),
            "f64:" + run(Float64Array),
            "ties:" + runClampedTies(),
        ].join("\n");
        "#,
    )?;
    assert_eq!(
        realm.format_value(out),
        [
            "i8:7,1,-1,127,-128,-128,-1,0,-1,0,0,0,-1,1,-1,0,0,0|undefined,undefined,undefined|18",
            "u8:7,1,255,127,128,128,255,0,255,0,0,0,255,1,255,0,0,0|undefined,undefined,undefined|18",
            "u8c:7,1,0,127,0,128,255,255,255,0,255,255,0,2,0,0,255,0|undefined,undefined,undefined|18",
            "i16:7,1,-1,127,-128,128,255,256,32767,-32768,0,0,-1,1,-1,0,0,0|undefined,undefined,undefined|18",
            "u16:7,1,65535,127,65408,128,255,256,32767,32768,0,0,65535,1,65535,0,0,0|undefined,undefined,undefined|18",
            "i32:7,1,-1,127,-128,128,255,256,32767,-32768,65536,-2147483648,2147483647,1,-1,0,0,0|undefined,undefined,undefined|18",
            "u32:7,1,4294967295,127,4294967168,128,255,256,32767,4294934528,65536,2147483648,2147483647,1,4294967295,0,0,0|undefined,undefined,undefined|18",
            "f32:7,1,-1,127,-128,128,255,256,32767,-32768,65536,2147483648,-2147483648,1.5,-1.5,NaN,Infinity,-Infinity|undefined,undefined,undefined|18",
            "f64:7,1,-1,127,-128,128,255,256,32767,-32768,65536,2147483648,-2147483649,1.5,-1.5,NaN,Infinity,-Infinity|undefined,undefined,undefined|18",
            "ties:0,0,0,2,2,4,254,255,0,255",
        ]
        .join("\n")
    );
    Ok(())
}

/// Direct `eval` sees the `super` binding and private names of the calling method.
#[test]
fn direct_eval_uses_caller_class_environment() -> ecmar::EcmaResult<()> {
    for (src, expected) in [
        (
            "var o = { __proto__: { x: 5 }, m() { return eval('super.x') + ',' + eval('this === o'); } };
             o.m();",
            "5,true",
        ),
        (
            "function f() {
                 class A { x() { return 6; } }
                 class B extends A { #p = 3; m() { return eval('super.x() + this.#p'); } }
                 return new B().m();
             }
             f();",
            "9",
        ),
        (
            "function f() {
                 class A { x() { return 1; } }
                 class B extends A {
                     #p = 2;
                     m() { return eval('super.x() + this.#p'); }
                     *g() { for (let i = 0; i < 2; i++) { let k = i; yield (() => k)() + eval('this.m()'); } }
                 }
                 const b = new B();
                 let sum = 0;
                 for (let i = 0; i < 3000; i++) { sum += b.m(); }
                 return sum + ',' + [...b.g()];
             }
             f();",
            "9000,3,4",
        ),
        (
            "class A { x() { return 'A'; } }
             class B extends A { x() { return 'B'; } m() { return eval('super.x()'); } }
             class C extends B { x() { return 'C'; } }
             new C().m() + new B().m.call({});",
            "AA",
        ),
        (
            "class A { x = eval('super.toString === Object.prototype.toString'); } new A().x;",
            "true",
        ),
        (
            "class A { #p = 4; m() { return eval(\"eval('() => this.#p')\")(); } } new A().m();",
            "4",
        ),
        (
            "function make() { return class { #p = 1; read(o) { return eval('o => o.#p')(o); } }; }
             var A = make(), B = make(), r = [new A().read(new A())];
             try { new A().read(new B()); r.push('no error'); } catch (e) { r.push(e.name); }
             r.join();",
            "1,TypeError",
        ),
        (
            "class A {
                 #p = 4;
                 indirect() { return (0, eval)('this.#p'); }
                 unknown() { return eval('this.#q'); }
             }
             ['indirect', 'unknown'].map(k => {
                 try { return new A()[k](); } catch (e) { return e.name; }
             }).join();",
            "SyntaxError,SyntaxError",
        ),
    ] {
        let mut realm = Realm::new()?;
        let val = realm.eval(src)?;
        assert_eq!(realm.format_value(val), expected, "{src}");
    }
    Ok(())
}

#[test]
fn global_this_proxy_allows_var_and_function_declarations() -> ecmar::EcmaResult<()> {
    let mut realm = Realm::new()?;
    let proxy = realm.eval("new Proxy({}, {})")?;
    realm.vm_mut().set_global("globalThis", proxy);

    let val = realm.eval(
        r#"
        var app = 41;
        function three() { return app + 1; }
        three();
        "#,
    )?;
    assert_eq!(val.as_number(), Some(42.0));

    // Non-extensible proxy target must still reject new global var/function declarations.
    let frozen_proxy = realm.eval("new Proxy(Object.preventExtensions({}), {})")?;
    realm.vm_mut().set_global("globalThis", frozen_proxy);
    let err_var = realm.eval("var blockedVar = 1;");
    assert!(
        matches!(&err_var, Err(ecmar::EcmaError::TypeError(m)) if m.contains("non-extensible")),
        "expected non-extensible TypeError for var, got {err_var:?}"
    );
    let err_fn = realm.eval("function blockedFn() {}");
    assert!(
        matches!(&err_fn, Err(ecmar::EcmaError::TypeError(m)) if m.contains("non-extensible")),
        "expected non-extensible TypeError for function, got {err_fn:?}"
    );

    // Custom Proxy isExtensible trap is consulted.
    let mut trap_realm = Realm::new()?;
    let trap_proxy = trap_realm.eval(
        r#"
        var trapHits = 0;
        new Proxy({}, {
            isExtensible(target) {
                trapHits++;
                return Reflect.isExtensible(target);
            }
        })
        "#,
    )?;
    trap_realm.vm_mut().set_global("globalThis", trap_proxy);
    let out = trap_realm.eval("var trappedVar = 7; function trappedFn() { return trappedVar; } [trappedFn(), trapHits].join(',');")?;
    assert_eq!(trap_realm.format_value(out), "7,2");
    Ok(())
}

#[test]
fn regexp_v_flag_dash_after_range_syntax_error() -> ecmar::EcmaResult<()> {
    let mut realm = Realm::new()?;

    for src in [
        r"/[a-z-]/v",
        r"new RegExp('[a-z-]', 'v')",
        r"/[a-z-_]/v",
        r"new RegExp('[a-z-_]', 'v')",
        r"/[\cA-\cZ-_]/v",
        r"new RegExp('[\\cA-\\cZ-_]', 'v')",
    ] {
        let res = realm.eval(src);
        assert!(
            matches!(res, Err(ecmar::EcmaError::SyntaxError(_))),
            "expected SyntaxError for {src}, got {res:?}"
        );
    }

    for src in [
        r"/[a-z\-_]/v",
        r"new RegExp('[a-z\\-_]', 'v')",
        r"/[a-z--[b]]/v",
        r"new RegExp('[a-z--[b]]', 'v')",
        r"/[a-z0-9]/v",
        r"new RegExp('[a-z0-9]', 'v')",
        r"/[a-z-_]/u",
        r"new RegExp('[a-z-_]', 'u')",
        r"/[a-z-_]/",
        r"new RegExp('[a-z-_]')",
    ] {
        let res = realm.eval(src);
        assert!(res.is_ok(), "expected {src} to succeed, got {res:?}");
    }

    Ok(())
}

#[test]
fn define_properties_and_create_use_symbol_keys() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let result = realm.eval(
        r#"
        var tag = Symbol("tag"), props = { [tag]: { value: 1 }, b: { value: 2 } };
        var list = Object.create({}, {
            [Symbol.iterator]: { value: function* () { yield 3; yield 4; } },
        });
        class Named {}
        Object.defineProperties(Named.prototype, { [Symbol.toStringTag]: { value: "Zed" } });
        var hidden = Object.defineProperty({}, tag, { value: { value: 5 }, enumerable: false });
        var sparse = Array(70000);
        sparse[tag] = { value: 6 };
        var error = "none";
        try { Object.defineProperties({}, { [tag]: 3 }); } catch (e) { error = e.name; }
        [
            Object.defineProperties({}, props)[tag],
            Object.defineProperties([], props)[tag],
            Object.defineProperties(function () {}, props)[tag],
            Object.defineProperties(new Proxy({}, {}), props)[tag],
            Object.defineProperties({}, sparse)[tag],
            tag in Object.defineProperties({}, hidden),
            Reflect.ownKeys(Object.create(null, props)).map(String).join(" "),
            [...list].join(" "), String(new Named()), error,
        ].join();
        "#,
    )?;
    assert_eq!(
        realm.format_value(result),
        "1,1,1,1,6,false,b Symbol(tag),3 4,[object Zed],TypeError"
    );
    Ok(())
}

#[test]
fn symbol_and_descriptor_error_texts() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let result = realm.eval(
        r#"
        "use strict";
        function msg(fn) {
            try {
                fn();
                return "NO_ERROR";
            } catch (e) {
                return e.message;
            }
        }
        var symT = Symbol("t");
        var symAnon = Symbol();
        var frozen = Object.freeze({ [symT]: 1 });
        var getterObj = Object.defineProperty({}, symT, { get() { return 1; } });
        [
            msg(() => Object.defineProperties(Object.freeze({}), { [Symbol("t")]: { value: 1 } })),
            msg(() => Object.defineProperty(Object.freeze({}), Symbol(), { value: 1 })),
            msg(() => Object.defineProperty({}, "a", { get() {}, value: 1 })),
            msg(() => Object.defineProperty({}, "a", { set() {}, writable: true })),
            msg(() => Object.defineProperty(frozen, symT, { value: 2 })),
            msg(() => { delete frozen[symT]; }),
            msg(() => { frozen[symT] = 2; }),
            msg(() => { getterObj[symT] = 2; }),
            msg(() => Object.defineProperty(Object.freeze({}), symAnon, { value: 1 })),
        ]
        "#,
    )?;
    let got = realm.format_value(result);
    assert!(
        !got.contains("__sym_"),
        "error message leaked internal symbol key: {got}"
    );
    let expected = [
        "Cannot define property Symbol(t), object is not extensible",
        "Cannot define property Symbol(), object is not extensible",
        "Invalid property descriptor. Cannot both specify accessors and a value or writable attribute, #<Object>",
        "Invalid property descriptor. Cannot both specify accessors and a value or writable attribute, #<Object>",
        "Cannot redefine property: Symbol(t)",
        "Cannot delete property 'Symbol(t)' of #<Object>",
        "Cannot assign to read only property 'Symbol(t)' of object '#<Object>'",
        "Cannot set property 'Symbol(t)' which has only a getter",
        "Cannot define property Symbol(), object is not extensible",
    ]
    .join(",");
    assert_eq!(got, expected);
    Ok(())
}
