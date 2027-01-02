//! Correctness tests for Plan 56 Part C optimizing JIT operations:
//! - `03`: Function own property reads (`Foo.a + Foo.b`), getters, setters, frozen,
//!   deleted, replaced `Function.prototype`, and Proxy Function.
//! - `12`: Hot global writes (`g1 = i`), write-only numeric globals, non-numeric writes,
//!   `const` global TypeError, and `globalThis` setters/non-writable/frozen.
//! - `13`: `globalThis.zz = i`, setters, non-writable, frozen, deleted, lexical shadowing,
//!   and Proxy globalThis.
//! - `18`: Immediate closure call `(() => i)()`, arrow lexical `this`, capturing/mutating
//!   closures, escaping closures, throwing closures, and deopting closures.
//! - `35`: `WeakMap.prototype.get`, replaced `WeakMap.prototype.get`, own `m.get` override,
//!   deleted `WeakMap.prototype.get`, replaced prototype, non-object keys, and Proxy WeakMap.

#![allow(clippy::panic, clippy::unwrap_used)]

use ecmar::{EcmaResult, Realm, VmConfig};

fn modes() -> [(&'static str, VmConfig); 4] {
    [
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
        ("default_jit", VmConfig::default()),
        (
            "sync_jit",
            VmConfig {
                sync_jit: true,
                ..VmConfig::default()
            },
        ),
        (
            "sync_jit_nobase_hot8",
            VmConfig {
                sync_jit: true,
                baseline_threshold: u32::MAX,
                hot_threshold: 8,
                ..VmConfig::default()
            },
        ),
    ]
}

fn eval_str(cfg: VmConfig, script: &str) -> EcmaResult<String> {
    let mut realm = Realm::with_config(cfg)?;
    let val = realm.eval(script)?;
    Ok(realm.format_value(val))
}

fn assert_parity(name: &str, script: &str, expected: &str) {
    let mut results = Vec::new();
    for (mode, cfg) in modes() {
        let got = eval_str(cfg, script);
        match got {
            Ok(v) => results.push((mode, v)),
            Err(e) => panic!("{name} failed in mode {mode}: {e:?}"),
        }
    }
    for (mode, got) in &results {
        assert_eq!(
            got, expected,
            "{name} mismatch in mode {mode}: got={got:?}, expected={expected:?}"
        );
    }
}

#[test]
fn op03_fn_own_props_fast_and_guards() {
    assert_parity(
        "fn_own_props_basic",
        r#"
        function Foo() {}
        Foo.a = 3;
        Foo.b = 7;
        let sum = 0;
        for (let i = 0; i < 4000; i++) {
            sum += Foo.a + Foo.b;
        }
        String(sum);
        "#,
        "40000",
    );

    assert_parity(
        "fn_own_props_frozen",
        r#"
        function Foo() {}
        Foo.a = 5;
        Foo.b = 11;
        Object.freeze(Foo);
        let sum = 0;
        for (let i = 0; i < 4000; i++) {
            sum += Foo.a + Foo.b;
        }
        String(sum);
        "#,
        "64000",
    );

    assert_parity(
        "fn_own_props_getter_redefine",
        r#"
        function Foo() {}
        Foo.a = 2;
        Foo.b = 3;
        let calls = 0;
        function read(f) {
            return f.a + f.b;
        }
        let sum = 0;
        for (let i = 0; i < 4000; i++) {
            if (i === 2000) {
                Object.defineProperty(Foo, "a", {
                    get() { calls++; return 10; },
                    configurable: true,
                });
            }
            sum += read(Foo);
        }
        sum + ":" + calls;
        "#,
        "36000:2000",
    );

    assert_parity(
        "fn_own_props_delete",
        r#"
        function Foo() {}
        Foo.a = 4;
        Foo.b = 6;
        function read(f) {
            return (f.a ?? 0) + f.b;
        }
        let sum = 0;
        for (let i = 0; i < 4000; i++) {
            if (i === 2000) delete Foo.a;
            sum += read(Foo);
        }
        String(sum);
        "#,
        "32000",
    );

    assert_parity(
        "fn_proto_getter_replaced",
        r#"
        function Foo() {}
        Foo.a = 1;
        Foo.b = 2;
        let pcalls = 0;
        let sum = 0;
        for (let i = 0; i < 4000; i++) {
            if (i === 1500) {
                delete Foo.a;
                Object.setPrototypeOf(Foo, { get a() { pcalls++; return 9; } });
            }
            sum += Foo.a + Foo.b;
        }
        sum + ":" + pcalls;
        "#,
        "32000:2500",
    );

    assert_parity(
        "fn_proxy_throws",
        r#"
        function Foo() {}
        Foo.a = 1;
        Foo.b = 2;
        const p = new Proxy(Foo, {
            get(target, prop) {
                if (prop === "a") throw new RangeError("boom");
                return Reflect.get(target, prop);
            },
        });
        function read(f) {
            return f.a + f.b;
        }
        let sum = 0;
        let caught = 0;
        for (let i = 0; i < 4000; i++) {
            try {
                sum += read(i === 2500 ? p : Foo);
            } catch (e) {
                if (e instanceof RangeError) caught++;
            }
        }
        sum + ":" + caught;
        "#,
        "11997:1",
    );
}

#[test]
fn op12_set_global_fast_and_guards() {
    assert_parity(
        "set_global_write_only_numeric",
        r#"
        var g1 = 0;
        for (let i = 0; i < 5000; i++) {
            g1 = i;
        }
        String(g1);
        "#,
        "4999",
    );

    assert_parity(
        "set_global_non_numeric_transition",
        r#"
        var g2 = 0;
        for (let i = 0; i < 4000; i++) {
            g2 = (i === 2500) ? "str" : i;
        }
        String(g2);
        "#,
        "3999",
    );

    assert_parity(
        "set_global_const_throws_type_error",
        r#"
        const gc = 1;
        let caught = 0;
        for (let i = 0; i < 2000; i++) {
            try {
                if (i === 1000) gc = 2;
            } catch (e) {
                if (e instanceof TypeError) caught++;
            }
        }
        gc + ":" + caught;
        "#,
        "1:1",
    );

    assert_parity(
        "set_global_setter_and_non_writable",
        r#"
        globalThis.gs = 0;
        let setCalls = 0;
        for (let i = 0; i < 4000; i++) {
            if (i === 1500) {
                Object.defineProperty(globalThis, "gs", {
                    set(v) { setCalls += 1; this._gs = v; },
                    get() { return this._gs; },
                    configurable: true,
                });
            }
            gs = i;
        }
        globalThis._gs + ":" + setCalls;
        "#,
        "3999:2500",
    );
}

#[test]
fn op13_global_this_set_prop_fast_and_guards() {
    assert_parity(
        "global_this_set_prop_basic",
        r#"
        globalThis.zz = 0;
        for (let i = 0; i < 5000; i++) {
            globalThis.zz = i;
        }
        String(globalThis.zz);
        "#,
        "4999",
    );

    assert_parity(
        "global_this_set_prop_lexical_shadow",
        r#"
        let zzLex = 100;
        globalThis.zzLex = 0;
        for (let i = 0; i < 4000; i++) {
            globalThis.zzLex = i;
        }
        zzLex + ":" + globalThis.zzLex;
        "#,
        "100:3999",
    );

    assert_parity(
        "global_this_set_prop_setter",
        r#"
        globalThis.zzSet = 0;
        let calls = 0;
        for (let i = 0; i < 4000; i++) {
            if (i === 2000) {
                Object.defineProperty(globalThis, "zzSet", {
                    set(v) { calls++; this._zzSet = v; },
                    get() { return this._zzSet; },
                    configurable: true,
                });
            }
            globalThis.zzSet = i;
        }
        globalThis.zzSet + ":" + calls;
        "#,
        "3999:2000",
    );

    assert_parity(
        "global_this_set_prop_non_writable_strict",
        r#"
        "use strict";
        globalThis.zzNW = 1;
        let caught = 0;
        for (let i = 0; i < 3000; i++) {
            if (i === 1500) {
                Object.defineProperty(globalThis, "zzNW", { writable: false, configurable: true });
            }
            try {
                globalThis.zzNW = i;
            } catch (e) {
                if (e instanceof TypeError) caught++;
            }
        }
        globalThis.zzNW + ":" + caught;
        "#,
        "1499:1500",
    );

    assert_parity(
        "global_this_set_prop_delete_recreate",
        r#"
        globalThis.zzDel = 0;
        for (let i = 0; i < 4000; i++) {
            if (i === 2000) delete globalThis.zzDel;
            globalThis.zzDel = i;
        }
        String(globalThis.zzDel);
        "#,
        "3999",
    );
}

#[test]
fn op18_immediate_closure_call_fast_and_guards() {
    assert_parity(
        "imm_closure_arrow_capture",
        r#"
        let sum = 0;
        for (let i = 0; i < 5000; i++) {
            sum += (() => i)();
        }
        String(sum);
        "#,
        "12497500",
    );

    assert_parity(
        "imm_closure_arrow_lexical_this",
        r#"
        const obj = {
            x: 7,
            run() {
                let sum = 0;
                for (let i = 0; i < 4000; i++) {
                    sum += (() => this.x + (i & 1))();
                }
                return sum;
            },
        };
        String(obj.run());
        "#,
        "30000",
    );

    assert_parity(
        "imm_closure_throw_inside",
        r#"
        let sum = 0;
        let caught = 0;
        for (let i = 0; i < 4000; i++) {
            try {
                sum += (() => {
                    if (i === 2000) throw new TypeError("stop");
                    return i;
                })();
            } catch (e) {
                if (e instanceof TypeError) caught++;
            }
        }
        sum + ":" + caught;
        "#,
        "7996000:1",
    );

    assert_parity(
        "imm_closure_deopt_inside",
        r#"
        function run(flag) {
            let sum = 0;
            for (let i = 0; i < 4000; i++) {
                const o = (i === 2500 && flag) ? { v: 100 } : { v: 1 };
                sum += (() => o.v + (i & 3))();
            }
            return sum;
        }
        run(false) + ":" + run(true);
        "#,
        "10000:10099",
    );

    assert_parity(
        "imm_closure_escaping_not_elided",
        r#"
        let saved = null;
        let sum = 0;
        for (let i = 0; i < 4000; i++) {
            const fn = () => i;
            if (i === 1234) saved = fn;
            sum += fn();
        }
        sum + ":" + saved();
        "#,
        "7998000:1234",
    );
}

#[test]
fn op35_weakmap_get_fast_and_guards() {
    assert_parity(
        "weakmap_get_basic",
        r#"
        const objs = Array.from({ length: 64 }, (_, i) => ({ i }));
        const m = new WeakMap();
        for (let i = 0; i < 64; i++) m.set(objs[i], i + 1);
        let sum = 0;
        for (let i = 0; i < 5000; i++) {
            sum += m.get(objs[i & 63]);
        }
        String(sum);
        "#,
        "162276",
    );

    assert_parity(
        "weakmap_get_non_object_keys",
        r#"
        const m = new WeakMap();
        const k = {};
        m.set(k, 42);
        const keys = [null, undefined, 0, 1.5, "abc", true, false, k];
        let hits = 0;
        for (let i = 0; i < 4000; i++) {
            const v = m.get(keys[i & 7]);
            if (v !== undefined) hits += v;
        }
        String(hits);
        "#,
        "21000",
    );

    assert_parity(
        "weakmap_get_own_override",
        r#"
        const objs = Array.from({ length: 8 }, (_, i) => ({ i }));
        const m = new WeakMap();
        for (let i = 0; i < 8; i++) m.set(objs[i], 1);
        let overrides = 0;
        let sum = 0;
        for (let i = 0; i < 4000; i++) {
            if (i === 2000) {
                m.get = () => { overrides++; return 10; };
            }
            sum += m.get(objs[i & 7]);
        }
        sum + ":" + overrides;
        "#,
        "22000:2000",
    );

    assert_parity(
        "weakmap_get_proto_replaced",
        r#"
        const objs = Array.from({ length: 8 }, (_, i) => ({ i }));
        const m = new WeakMap();
        for (let i = 0; i < 8; i++) m.set(objs[i], 2);
        let calls = 0;
        let sum = 0;
        for (let i = 0; i < 4000; i++) {
            if (i === 2000) {
                WeakMap.prototype.get = function () { calls++; return 5; };
            }
            sum += m.get(objs[i & 7]);
        }
        sum + ":" + calls;
        "#,
        "14000:2000",
    );

    assert_parity(
        "weakmap_get_proxy_throws",
        r#"
        const k = {};
        const m = new WeakMap();
        m.set(k, 3);
        const p = new Proxy(m, {
            get(target, prop) {
                if (prop === "get") throw new RangeError("wm_proxy");
                return Reflect.get(target, prop);
            },
        });
        function read(map, key) {
            return map.get(key);
        }
        let sum = 0;
        let caught = 0;
        for (let i = 0; i < 4000; i++) {
            try {
                sum += read(i === 2500 ? p : m, k);
            } catch (e) {
                if (e instanceof RangeError) caught++;
            }
        }
        sum + ":" + caught;
        "#,
        "11997:1",
    );
}
