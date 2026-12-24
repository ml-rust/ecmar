//! Regression tests for `Object.setPrototypeOf(f, null)` on functions across
//! default JIT, synchronous JIT, Cranelift-only (`NOBASE`), and interpreter
//! modes.

use ecmar::{EcmaResult, Realm, VmConfig};

fn modes() -> [(&'static str, VmConfig); 4] {
    [
        ("default", VmConfig::default()),
        (
            "sync_jit",
            VmConfig {
                sync_jit: true,
                ..VmConfig::default()
            },
        ),
        (
            "nobase_cranelift",
            VmConfig {
                sync_jit: true,
                baseline_threshold: u32::MAX,
                hot_threshold: 50,
                ..VmConfig::default()
            },
        ),
        (
            "interpreter",
            VmConfig {
                hot_threshold: u32::MAX,
                baseline_threshold: u32::MAX,
                jit_loop_free_threshold: u32::MAX,
                max_jit_code_bytes: 0,
                ..VmConfig::default()
            },
        ),
    ]
}

fn eval_bool(src: &str) -> EcmaResult<()> {
    for (name, cfg) in modes() {
        let mut realm = Realm::with_config(cfg)?;
        let val = realm.eval(src)?;
        assert_eq!(
            val.as_bool(),
            Some(true),
            "mode={name} returned {val:?} for:\n{src}"
        );
    }
    Ok(())
}

#[test]
fn function_null_proto_basic_and_own_props() -> EcmaResult<()> {
    eval_bool(
        r#"
        function f(a, b) { return a + b; }
        Object.setPrototypeOf(f, null);

        if (Object.getPrototypeOf(f) !== null) throw new Error("proto not null");
        if (f.call !== undefined) throw new Error("f.call defined");
        if (f.apply !== undefined) throw new Error("f.apply defined");
        if (f.bind !== undefined) throw new Error("f.bind defined");
        if (f.toString !== undefined) throw new Error("f.toString defined");
        if (f.valueOf !== undefined) throw new Error("f.valueOf defined");
        if ("call" in f) throw new Error("call in f");
        if ("toString" in f) throw new Error("toString in f");

        if (f.name !== "f") throw new Error("f.name mismatch: " + f.name);
        if (f.length !== 2) throw new Error("f.length mismatch: " + f.length);
        f.custom = 42;
        if (f.custom !== 42) throw new Error("f.custom mismatch");
        if (f(3, 4) !== 7) throw new Error("calling f failed");

        Object.setPrototypeOf(f, Function.prototype);
        if (Object.getPrototypeOf(f) !== Function.prototype) throw new Error("restore proto failed");
        if (f.call !== Function.prototype.call) throw new Error("restored f.call mismatch");
        if (f.toString !== Function.prototype.toString) throw new Error("restored f.toString mismatch");
        if (f.call(null, 5, 6) !== 11) throw new Error("restored f.call invoke failed");

        true;
        "#,
    )
}

#[test]
fn function_null_proto_hot_polymorphic_ic() -> EcmaResult<()> {
    eval_bool(
        r#"
        function g(x) { return x + 1; }
        function f(x) { return x + 2; }
        Object.setPrototypeOf(f, null);

        function readCall(fn) { return fn.call; }
        function readToString(fn) { return fn.toString; }

        // Warm up the Function.prototype inline cache on a normal function.
        for (let i = 0; i < 200; i++) {
            if (readCall(g) !== Function.prototype.call) throw new Error("warmup call i=" + i);
            if (readToString(g) !== Function.prototype.toString) throw new Error("warmup toString i=" + i);
        }

        // Now pass the null-prototype function through the hot IC sites.
        for (let i = 0; i < 200; i++) {
            if (readCall(f) !== undefined) throw new Error("null proto call i=" + i);
            if (readToString(f) !== undefined) throw new Error("null proto toString i=" + i);
            if (readCall(g) !== Function.prototype.call) throw new Error("normal call after i=" + i);
            if (readToString(g) !== Function.prototype.toString) throw new Error("normal toString after i=" + i);
        }

        // Restore prototype on f and verify IC sites see Function.prototype again.
        Object.setPrototypeOf(f, Function.prototype);
        for (let i = 0; i < 50; i++) {
            if (readCall(f) !== Function.prototype.call) throw new Error("restored call i=" + i);
            if (readToString(f) !== Function.prototype.toString) throw new Error("restored toString i=" + i);
        }

        true;
        "#,
    )
}

#[test]
fn function_null_proto_kinds() -> EcmaResult<()> {
    eval_bool(
        r#"
        const arrow = (x) => x * 2;
        async function asyncFn() { return 1; }
        function* genFn() { yield 1; }
        const bound = (function (a, b) { return a + b; }).bind(null, 10);

        for (const [label, fn] of [
            ["arrow", arrow],
            ["async", asyncFn],
            ["gen", genFn],
            ["bound", bound],
        ]) {
            Object.setPrototypeOf(fn, null);
            if (Object.getPrototypeOf(fn) !== null) throw new Error(label + " proto not null");
            if (fn.call !== undefined) throw new Error(label + " call defined");
            if (fn.apply !== undefined) throw new Error(label + " apply defined");
            if (fn.bind !== undefined) throw new Error(label + " bind defined");
            if (fn.toString !== undefined) throw new Error(label + " toString defined");
            if ("call" in fn) throw new Error(label + " call in fn");
            if ("toString" in fn) throw new Error(label + " toString in fn");
        }

        if (arrow(3) !== 6) throw new Error("arrow invoke failed");
        if (bound(5) !== 15) throw new Error("bound invoke failed");
        if (genFn().next().value !== 1) throw new Error("gen invoke failed");

        true;
        "#,
    )
}
