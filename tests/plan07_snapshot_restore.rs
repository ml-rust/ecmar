//! Tests for `OwnPropertySnapshot`, `Vm::own_property_snapshot`, `Vm::restore_own_properties`,
//! `OwnPropertySnapshot::trace`, and the `Realm` forwarding methods.

#[cfg(feature = "jit")]
use ecmar::VmConfig;
use ecmar::{EcmaError, EcmaResult, Handle, JsValue, Realm};

#[derive(Clone, Copy)]
enum Mode {
    NoJit,
    #[cfg(feature = "jit")]
    Jit,
    #[cfg(feature = "jit")]
    JitSync,
}

fn make_realm(mode: Mode) -> EcmaResult<Realm> {
    match mode {
        Mode::NoJit => {
            let mut r = Realm::new()?;
            r.set_jit_enabled(false);
            Ok(r)
        }
        #[cfg(feature = "jit")]
        Mode::Jit => Realm::with_config(VmConfig {
            hot_threshold: 16,
            baseline_threshold: 8,
            jit_loop_free_threshold: 32,
            sync_jit: false,
            ..VmConfig::default()
        }),
        #[cfg(feature = "jit")]
        Mode::JitSync => Realm::with_config(VmConfig {
            hot_threshold: 16,
            baseline_threshold: 8,
            jit_loop_free_threshold: 32,
            sync_jit: true,
            ..VmConfig::default()
        }),
    }
}

fn all_modes() -> Vec<Mode> {
    vec![
        Mode::NoJit,
        #[cfg(feature = "jit")]
        Mode::Jit,
        #[cfg(feature = "jit")]
        Mode::JitSync,
    ]
}

fn eval_handle(realm: &mut Realm, code: &str) -> EcmaResult<Handle> {
    realm
        .eval(code)?
        .as_handle()
        .ok_or_else(|| EcmaError::TypeError(format!("expected handle from `{code}`")))
}

fn eval_str(realm: &mut Realm, code: &str) -> EcmaResult<String> {
    let v = realm.eval(code)?;
    Ok(realm.format_value(v))
}

fn assert_weak_ref_cleared(realm: &mut Realm, expr: &str) -> EcmaResult<()> {
    realm.collect_garbage();
    realm.collect_garbage();
    assert_eq!(
        eval_str(realm, expr)?,
        "undefined",
        "expected {expr} to be collected"
    );
    Ok(())
}

#[test]
fn restore_function_proto_to_string_releases_captured_value() -> EcmaResult<()> {
    for mode in all_modes() {
        let mut realm = make_realm(mode)?;
        let fp = eval_handle(&mut realm, "Function.prototype")?;
        let snap = realm.own_property_snapshot(fp)?;

        realm.eval(
            r#"
            function sample() { return 1; }
            function callToString(f) { return f.toString(); }
            let warmBefore = "";
            for (let i = 0; i < 120; i++) warmBefore = callToString(sample);
            const sentinelRef = (() => {
                const sentinel = { leaked: true };
                const wr = new WeakRef(sentinel);
                const orig = Function.prototype.toString;
                Function.prototype.toString = function() {
                    return "PATCHED:" + (sentinel.leaked ? "1" : "0") + ":" + orig.call(this);
                };
                return wr;
            })();
            let patchedRes = "";
            for (let i = 0; i < 120; i++) patchedRes = callToString(sample);
            "#,
        )?;
        assert!(eval_str(&mut realm, "patchedRes")?.starts_with("PATCHED:1:"));

        realm.restore_own_properties(&snap)?;

        let after = eval_str(
            &mut realm,
            r#"
            let warmAfter = "";
            for (let i = 0; i < 120; i++) warmAfter = callToString(sample);
            warmAfter
            "#,
        )?;
        assert_eq!(after, eval_str(&mut realm, "warmBefore")?);
        assert!(!after.starts_with("PATCHED:"));
        assert_weak_ref_cleared(&mut realm, "sentinelRef.deref()")?;
    }
    Ok(())
}

#[test]
fn restore_function_proto_call() -> EcmaResult<()> {
    for mode in all_modes() {
        let mut realm = make_realm(mode)?;
        let fp = eval_handle(&mut realm, "Function.prototype")?;
        let snap = realm.own_property_snapshot(fp)?;

        realm.eval(
            r#"
            function add(a, b) { return this.base + a + b; }
            function hotCall(f, ctx, a, b) { return f.call(ctx, a, b); }
            const ctx = { base: 10 };
            let before = 0;
            for (let i = 0; i < 120; i++) before += hotCall(add, ctx, 2, 3);
            const sentinelRef = (() => {
                const sentinel = { delta: 1000 };
                const wr = new WeakRef(sentinel);
                const orig = Function.prototype.call;
                Function.prototype.call = function(t, a, b) {
                    return orig.apply(this, [t, a, b]) + sentinel.delta;
                };
                return wr;
            })();
            let patched = 0;
            for (let i = 0; i < 120; i++) patched += hotCall(add, ctx, 2, 3);
            "#,
        )?;
        assert_eq!(eval_str(&mut realm, "before")?, "1800");
        assert_eq!(eval_str(&mut realm, "patched")?, "121800");

        realm.restore_own_properties(&snap)?;

        let after = eval_str(
            &mut realm,
            r#"
            let out = 0;
            for (let i = 0; i < 120; i++) out += hotCall(add, ctx, 2, 3);
            out
            "#,
        )?;
        assert_eq!(after, "1800");
        assert_weak_ref_cleared(&mut realm, "sentinelRef.deref()")?;
    }
    Ok(())
}

#[test]
fn restore_function_proto_apply() -> EcmaResult<()> {
    for mode in all_modes() {
        let mut realm = make_realm(mode)?;
        let fp = eval_handle(&mut realm, "Function.prototype")?;
        let snap = realm.own_property_snapshot(fp)?;

        realm.eval(
            r#"
            function add(a, b) { return this.base + a + b; }
            function hotApply(f, ctx, args) { return f.apply(ctx, args); }
            const ctx = { base: 5 };
            const args = [4, 6];
            let before = 0;
            for (let i = 0; i < 120; i++) before += hotApply(add, ctx, args);
            const sentinelRef = (() => {
                const sentinel = { delta: 500 };
                const wr = new WeakRef(sentinel);
                const orig = Function.prototype.apply;
                Function.prototype.apply = function(t, a) {
                    return orig.call(this, t, a) + sentinel.delta;
                };
                return wr;
            })();
            let patched = 0;
            for (let i = 0; i < 120; i++) patched += hotApply(add, ctx, args);
            "#,
        )?;
        assert_eq!(eval_str(&mut realm, "before")?, "1800");
        assert_eq!(eval_str(&mut realm, "patched")?, "61800");

        realm.restore_own_properties(&snap)?;

        let after = eval_str(
            &mut realm,
            r#"
            let out = 0;
            for (let i = 0; i < 120; i++) out += hotApply(add, ctx, args);
            out
            "#,
        )?;
        assert_eq!(after, "1800");
        assert_weak_ref_cleared(&mut realm, "sentinelRef.deref()")?;
    }
    Ok(())
}

#[test]
fn restore_array_proto_push() -> EcmaResult<()> {
    for mode in all_modes() {
        let mut realm = make_realm(mode)?;
        let ap = eval_handle(&mut realm, "Array.prototype")?;
        let snap = realm.own_property_snapshot(ap)?;

        realm.eval(
            r#"
            function hotPush(arr, v) { return arr.push(v); }
            const a1 = [];
            for (let i = 0; i < 120; i++) hotPush(a1, i);
            const sentinelRef = (() => {
                const sentinel = { tag: 99 };
                const wr = new WeakRef(sentinel);
                const orig = Array.prototype.push;
                Array.prototype.push = function(x) {
                    return orig.call(this, x + sentinel.tag);
                };
                return wr;
            })();
            const a2 = [];
            for (let i = 0; i < 120; i++) hotPush(a2, i);
            "#,
        )?;
        assert_eq!(eval_str(&mut realm, "a1[0]")?, "0");
        assert_eq!(eval_str(&mut realm, "a2[0]")?, "99");

        realm.restore_own_properties(&snap)?;

        let after = eval_str(
            &mut realm,
            r#"
            const a3 = [];
            for (let i = 0; i < 120; i++) hotPush(a3, i);
            a3.length + ":" + a3[0] + ":" + a3[119]
            "#,
        )?;
        assert_eq!(after, "120:0:119");
        assert_weak_ref_cleared(&mut realm, "sentinelRef.deref()")?;
    }
    Ok(())
}

#[test]
fn restore_object_proto_added_string_key() -> EcmaResult<()> {
    for mode in all_modes() {
        let mut realm = make_realm(mode)?;
        let op = eval_handle(&mut realm, "Object.prototype")?;
        let snap = realm.own_property_snapshot(op)?;

        realm.eval(
            r#"
            function readKey(o) { return o.__addedKey; }
            const probe = { x: 1 };
            let beforeCount = 0;
            for (let i = 0; i < 120; i++) if (readKey(probe) === undefined) beforeCount++;
            const sentinelRef = (() => {
                const sentinel = { payload: 7 };
                Object.prototype.__addedKey = sentinel;
                return new WeakRef(sentinel);
            })();
            let patchedHits = 0;
            for (let i = 0; i < 120; i++) if (readKey(probe) !== undefined) patchedHits++;
            "#,
        )?;
        assert_eq!(eval_str(&mut realm, "beforeCount")?, "120");
        assert_eq!(eval_str(&mut realm, "patchedHits")?, "120");

        realm.restore_own_properties(&snap)?;

        let after = eval_str(
            &mut realm,
            r#"
            let afterUndef = 0;
            for (let i = 0; i < 120; i++) if (readKey(probe) === undefined) afterUndef++;
            afterUndef + ":" + ("__addedKey" in Object.prototype)
            "#,
        )?;
        assert_eq!(after, "120:false");
        assert_weak_ref_cleared(&mut realm, "sentinelRef.deref()")?;
    }
    Ok(())
}

#[test]
fn restore_symbol_key_added_and_modified() -> EcmaResult<()> {
    for mode in all_modes() {
        let mut realm = make_realm(mode)?;
        let obj = eval_handle(
            &mut realm,
            r#"
            const symKeep = Symbol("keep");
            const symAdd = Symbol("add");
            const targetSym = { [symKeep]: "orig" };
            targetSym
            "#,
        )?;
        let snap = realm.own_property_snapshot(obj)?;

        realm.eval(
            r#"
            function readSym(o, s) { return o[s]; }
            let before = "";
            for (let i = 0; i < 120; i++) before = readSym(targetSym, symKeep);
            const sentinelRef = (() => {
                const sentinel = { v: "mod" };
                targetSym[symKeep] = sentinel;
                targetSym[symAdd] = sentinel;
                return new WeakRef(sentinel);
            })();
            let patchedHas = false;
            for (let i = 0; i < 120; i++) patchedHas = (readSym(targetSym, symAdd) !== undefined);
            "#,
        )?;
        assert_eq!(eval_str(&mut realm, "before")?, "orig");
        assert_eq!(eval_str(&mut realm, "patchedHas")?, "true");

        realm.restore_own_properties(&snap)?;

        let after = eval_str(
            &mut realm,
            r#"
            let keepAfter = "";
            for (let i = 0; i < 120; i++) keepAfter = readSym(targetSym, symKeep);
            keepAfter + ":" + (symAdd in targetSym)
            "#,
        )?;
        assert_eq!(after, "orig:false");
        assert_weak_ref_cleared(&mut realm, "sentinelRef.deref()")?;
    }
    Ok(())
}

#[test]
fn restore_accessor_replaced_with_data_and_accessor() -> EcmaResult<()> {
    for mode in all_modes() {
        let mut realm = make_realm(mode)?;
        let obj = eval_handle(
            &mut realm,
            r#"
            const accObj = { _v: 42 };
            Object.defineProperty(accObj, "val", {
                get() { return this._v; },
                set(x) { this._v = x; },
                enumerable: true,
                configurable: true,
            });
            accObj
            "#,
        )?;
        let snap = realm.own_property_snapshot(obj)?;

        realm.eval(
            r#"
            function getVal(o) { return o.val; }
            let before = 0;
            for (let i = 0; i < 120; i++) before = getVal(accObj);
            const sentinelRef = (() => {
                const sentinel = { n: 999 };
                Object.defineProperty(accObj, "val", {
                    value: sentinel,
                    writable: true,
                    enumerable: true,
                    configurable: true,
                });
                return new WeakRef(sentinel);
            })();
            let patchedType = "";
            for (let i = 0; i < 120; i++) patchedType = typeof getVal(accObj);
            "#,
        )?;
        assert_eq!(eval_str(&mut realm, "before")?, "42");
        assert_eq!(eval_str(&mut realm, "patchedType")?, "object");

        realm.restore_own_properties(&snap)?;

        let after = eval_str(
            &mut realm,
            r#"
            let out = 0;
            for (let i = 0; i < 120; i++) out = getVal(accObj);
            const d = Object.getOwnPropertyDescriptor(accObj, "val");
            accObj.val = 77;
            out + ":" + accObj._v + ":" + (typeof d.get) + ":" + (typeof d.set)
            "#,
        )?;
        assert_eq!(after, "42:77:function:function");
        assert_weak_ref_cleared(&mut realm, "sentinelRef.deref()")?;
    }
    Ok(())
}

#[test]
fn restore_frozen_object_roundtrip() -> EcmaResult<()> {
    for mode in all_modes() {
        let mut realm = make_realm(mode)?;
        let obj = eval_handle(&mut realm, "const fObj = { x: 1 }; fObj")?;
        let snap_ext = realm.own_property_snapshot(obj)?;
        assert!(snap_ext.extensible());
        assert!(!snap_ext.frozen());

        realm.eval("fObj.x = 2; Object.freeze(fObj);")?;
        assert_eq!(eval_str(&mut realm, "Object.isFrozen(fObj)")?, "true");
        assert_eq!(eval_str(&mut realm, "Object.isExtensible(fObj)")?, "false");

        let snap_frozen = realm.own_property_snapshot(obj)?;
        assert!(!snap_frozen.extensible());
        assert!(snap_frozen.frozen());

        // No-op restore on a frozen object must keep it frozen.
        realm.restore_own_properties(&snap_frozen)?;
        assert_eq!(eval_str(&mut realm, "Object.isFrozen(fObj)")?, "true");
        assert_eq!(eval_str(&mut realm, "Object.isExtensible(fObj)")?, "false");

        // Restoring the pre-freeze snapshot must restore value, writability, and extensibility.
        realm.restore_own_properties(&snap_ext)?;
        let after = eval_str(
            &mut realm,
            r#"
            fObj.y = 9;
            fObj.x + ":" + fObj.y + ":" + Object.isFrozen(fObj) + ":" + Object.isExtensible(fObj)
            "#,
        )?;
        assert_eq!(after, "1:9:false:true");
    }
    Ok(())
}

#[test]
fn restore_js_function_own_properties() -> EcmaResult<()> {
    for mode in all_modes() {
        let mut realm = make_realm(mode)?;
        let f = eval_handle(&mut realm, "function myFn() { return 7; } myFn")?;
        let snap = realm.own_property_snapshot(f)?;

        realm.eval(
            r#"
            function readTag(fnObj) { return fnObj.tag; }
            let before = undefined;
            for (let i = 0; i < 120; i++) before = readTag(myFn);
            const sentinelRef = (() => {
                const sentinel = { mark: "fn" };
                myFn.tag = sentinel;
                return new WeakRef(sentinel);
            })();
            let patched = false;
            for (let i = 0; i < 120; i++) patched = (readTag(myFn) !== undefined);
            "#,
        )?;
        assert_eq!(eval_str(&mut realm, "before")?, "undefined");
        assert_eq!(eval_str(&mut realm, "patched")?, "true");

        realm.restore_own_properties(&snap)?;

        let after = eval_str(
            &mut realm,
            r#"
            let out = true;
            for (let i = 0; i < 120; i++) out = (readTag(myFn) === undefined);
            out + ":" + ("tag" in myFn)
            "#,
        )?;
        assert_eq!(after, "true:false");
        assert_weak_ref_cleared(&mut realm, "sentinelRef.deref()")?;
    }
    Ok(())
}

#[test]
fn noop_restore_does_not_mutate_state_or_stats() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let fp = eval_handle(&mut realm, "Function.prototype")?;
    let snap_fp = realm.own_property_snapshot(fp)?;
    let stats_before = realm.stats();
    let mem_before = realm.memory_breakdown();
    let live_before = realm.live_bytes();
    realm.restore_own_properties(&snap_fp)?;
    let stats_after = realm.stats();
    let mem_after = realm.memory_breakdown();
    assert_eq!(stats_before.gc_full_count, stats_after.gc_full_count);
    assert_eq!(stats_before.gc_minor_count, stats_after.gc_minor_count);
    assert_eq!(mem_before.shapes_count, mem_after.shapes_count);
    assert_eq!(live_before, realm.live_bytes());

    // Also test a fresh JS function with no property bag allocated yet.
    let f = eval_handle(&mut realm, "function emptyFn() {} emptyFn")?;
    let snap_f = realm.own_property_snapshot(f)?;
    assert!(snap_f.entries().is_empty());
    let stats_before_f = realm.stats();
    let mem_before_f = realm.memory_breakdown();
    let live_before_f = realm.live_bytes();
    realm.restore_own_properties(&snap_f)?;
    let stats_after_f = realm.stats();
    let mem_after_f = realm.memory_breakdown();
    assert_eq!(stats_before_f.gc_full_count, stats_after_f.gc_full_count);
    assert_eq!(stats_before_f.gc_minor_count, stats_after_f.gc_minor_count);
    assert_eq!(mem_before_f.shapes_count, mem_after_f.shapes_count);
    assert_eq!(live_before_f, realm.live_bytes());
    Ok(())
}

#[test]
fn snapshot_trace_visits_values_and_releases_on_drop() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let obj = eval_handle(
        &mut realm,
        r#"
        const tracedTarget = {};
        let traceWr = null;
        (() => {
            const dataVal = { kind: "data" };
            const getterFn = function() { return 1; };
            tracedTarget.data = dataVal;
            Object.defineProperty(tracedTarget, "acc", {
                get: getterFn,
                enumerable: true,
                configurable: true,
            });
            traceWr = new WeakRef(dataVal);
        })();
        tracedTarget
        "#,
    )?;
    let snap = realm.own_property_snapshot(obj)?;

    // Drop the live JS property references so only `snap` holds `dataVal`.
    realm.eval("delete tracedTarget.data; delete tracedTarget.acc;")?;

    let mut traced_vals: Vec<JsValue> = Vec::new();
    snap.trace(|v| traced_vals.push(v));
    assert!(traced_vals.contains(&JsValue::from_handle(obj)));
    let expected_weak = realm.eval("traceWr.deref()")?;
    assert!(traced_vals.contains(&expected_weak));
    assert_eq!(traced_vals.len(), 4); // target, proto, dataVal, getterFn

    drop(snap);
    drop(traced_vals);
    assert_weak_ref_cleared(&mut realm, "traceWr.deref()")?;
    Ok(())
}
