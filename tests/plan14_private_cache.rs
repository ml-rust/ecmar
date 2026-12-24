//! Regression tests for Plan 14 Item B: scripts with private members can be cached
//! while keeping per-evaluation private brands distinct across live loads.

#![allow(clippy::panic, clippy::unwrap_used)]

use ecmar::{EcmaResult, Realm, VmConfig};

fn new_realm(config: VmConfig, jit_enabled: bool) -> EcmaResult<Realm> {
    let mut realm = Realm::with_config(config)?;
    if !jit_enabled {
        realm.set_jit_enabled(false);
    }
    #[cfg(feature = "gc-verify-edges")]
    realm.set_verify_minor_gc_edges(true);
    Ok(realm)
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
        (
            "baseline",
            VmConfig {
                hot_threshold: u32::MAX,
                baseline_threshold: 5,
                jit_loop_free_threshold: u32::MAX,
                ..VmConfig::default()
            },
            true,
        ),
        (
            "sync_jit",
            VmConfig {
                hot_threshold: 50,
                sync_jit: true,
                ..VmConfig::default()
            },
            true,
        ),
        (
            "nobase_sync_jit",
            VmConfig {
                hot_threshold: 50,
                sync_jit: true,
                baseline_threshold: u32::MAX,
                ..VmConfig::default()
            },
            true,
        ),
    ]
}

fn assert_eval_twice_all_modes(script: &str, check: &str, expected: &str) -> EcmaResult<()> {
    // 1. Indirect eval `(0, eval)(src)` twice inside one realm (top-level ClassDeclaration),
    // verifying script cache hit on the second indirect eval.
    let indirect_driver = format!(
        r#"
        (() => {{
            const src = {src:?};
            const L1 = (0, eval)(src);
            const L2 = (0, eval)(src);
            {check}
        }})()
        "#,
        src = script,
        check = check
    );
    for (mode, config, jit_enabled) in modes() {
        let mut realm = new_realm(config, jit_enabled)?;
        let value = realm.eval(&indirect_driver)?;
        realm.drain_microtasks()?;
        let stats = realm.stats();
        assert!(
            stats.script_cache_hits >= 1,
            "mode {mode}: expected script cache hit on second indirect eval, hits={}",
            stats.script_cache_hits
        );
        assert_eq!(
            realm.format_value(value),
            expected,
            "mode {mode} indirect eval mismatch"
        );
    }

    // 2. `realm.eval(expr_script)` twice inside one realm (top-level ClassExpression via `var`),
    // checking script cache hit.
    let expr_script = script
        .replace("\nclass ", "\nvar ")
        .replace("var C {", "var C = class C {")
        .replace("var S {", "var S = class S {")
        .replace("var Outer {", "var Outer = class Outer {")
        .replace("var Base {", "var Base = class Base {")
        .replace(
            "var Sub extends Base {",
            "var Sub = class Sub extends Base {",
        )
        .replace("var Box {", "var Box = class Box {");
    for (mode, config, jit_enabled) in modes() {
        let mut realm = new_realm(config, jit_enabled)?;
        let v1 = realm.eval(&expr_script)?;
        realm.eval("globalThis.__L1 = globalThis.__last;")?;
        let s1 = realm.stats();
        let _ = v1;

        let v2 = realm.eval(&expr_script)?;
        realm.eval("globalThis.__L2 = globalThis.__last;")?;
        let s2 = realm.stats();
        let _ = v2;

        assert!(
            s2.script_cache_hits > s1.script_cache_hits,
            "mode {mode}: expected script cache hit on second eval, before={}, after={}",
            s1.script_cache_hits,
            s2.script_cache_hits
        );

        let driver = format!(
            r#"(() => {{ const L1 = globalThis.__L1; const L2 = globalThis.__L2; {check} }})()"#
        );
        let actual = realm.eval(&driver)?;
        realm.drain_microtasks()?;
        assert_eq!(
            realm.format_value(actual),
            expected,
            "mode {mode} realm.eval twice mismatch"
        );
    }
    Ok(())
}

#[test]
fn top_level_private_instance_field_method_accessors() -> EcmaResult<()> {
    let script = r#"
class C {
    #x = 1;
    constructor(v) {
        if (v !== undefined) this.#x = v;
    }
    #m() { return this.#x * 2; }
    get #g() { return this.#x + 10; }
    set #s(v) { this.#x = v + 100; }
    static readField(o) { return o.#x; }
    static writeField(o, v) { o.#x = v; }
    static callMethod(o) { return o.#m(); }
    static readGetter(o) { return o.#g; }
    static writeSetter(o, v) { o.#s = v; }
    static hasField(o) { return #x in o; }
    static hasMethod(o) { return #m in o; }
    static hasGetter(o) { return #g in o; }
    static hasSetter(o) { return #s in o; }
}
globalThis.__last = C;
C;
"#;
    let check = r#"
        function throwsTypeError(fn) {
            try { fn(); return false; } catch (e) { return e instanceof TypeError; }
        }
        const a = new L1(7);
        const b = new L2(9);
        return [
            L1.readField(a) === 7,
            L2.readField(b) === 9,
            L1.callMethod(a) === 14,
            L2.callMethod(b) === 18,
            L1.readGetter(a) === 17,
            L2.readGetter(b) === 19,
            (L1.writeSetter(a, 5), L1.readField(a) === 105),
            (L2.writeSetter(b, 6), L2.readField(b) === 106),
            throwsTypeError(() => L1.readField(b)),
            throwsTypeError(() => L2.readField(a)),
            throwsTypeError(() => L1.writeField(b, 1)),
            throwsTypeError(() => L2.writeField(a, 1)),
            throwsTypeError(() => L1.callMethod(b)),
            throwsTypeError(() => L2.callMethod(a)),
            throwsTypeError(() => L1.readGetter(b)),
            throwsTypeError(() => L2.readGetter(a)),
            throwsTypeError(() => L1.writeSetter(b, 1)),
            throwsTypeError(() => L2.writeSetter(a, 1)),
            L1.hasField(a) === true,
            L1.hasField(b) === false,
            L2.hasField(b) === true,
            L2.hasField(a) === false,
            L1.hasMethod(a) === true,
            L1.hasMethod(b) === false,
            L2.hasMethod(b) === true,
            L2.hasMethod(a) === false,
            L1.hasGetter(a) === true,
            L1.hasGetter(b) === false,
            L2.hasGetter(b) === true,
            L2.hasGetter(a) === false,
            L1.hasSetter(a) === true,
            L1.hasSetter(b) === false,
            L2.hasSetter(b) === true,
            L2.hasSetter(a) === false,
        ].every(Boolean);
    "#;
    assert_eval_twice_all_modes(script, check, "true")
}

#[test]
fn top_level_private_static_field_method_accessors() -> EcmaResult<()> {
    let script = r#"
class S {
    static #sx = 3;
    static #sm() { return this.#sx * 10; }
    static get #sg() { return this.#sx + 5; }
    static set #ss(v) { this.#sx = v; }
    static readField(c) { return c.#sx; }
    static writeField(c, v) { c.#sx = v; }
    static callMethod(c) { return c.#sm(); }
    static readGetter(c) { return c.#sg; }
    static writeSetter(c, v) { c.#ss = v; }
    static hasField(c) { return #sx in c; }
    static hasMethod(c) { return #sm in c; }
    static hasGetter(c) { return #sg in c; }
    static hasSetter(c) { return #ss in c; }
}
globalThis.__last = S;
S;
"#;
    let check = r#"
        function throwsTypeError(fn) {
            try { fn(); return false; } catch (e) { return e instanceof TypeError; }
        }
        return [
            L1.readField(L1) === 3,
            L2.readField(L2) === 3,
            L1.callMethod(L1) === 30,
            L2.callMethod(L2) === 30,
            L1.readGetter(L1) === 8,
            L2.readGetter(L2) === 8,
            (L1.writeSetter(L1, 11), L1.readField(L1) === 11),
            (L2.writeSetter(L2, 22), L2.readField(L2) === 22),
            L1.readField(L1) === 11,
            L2.readField(L2) === 22,
            throwsTypeError(() => L1.readField(L2)),
            throwsTypeError(() => L2.readField(L1)),
            throwsTypeError(() => L1.writeField(L2, 99)),
            throwsTypeError(() => L2.writeField(L1, 99)),
            throwsTypeError(() => L1.callMethod(L2)),
            throwsTypeError(() => L2.callMethod(L1)),
            throwsTypeError(() => L1.readGetter(L2)),
            throwsTypeError(() => L2.readGetter(L1)),
            throwsTypeError(() => L1.writeSetter(L2, 99)),
            throwsTypeError(() => L2.writeSetter(L1, 99)),
            L1.hasField(L1) === true,
            L1.hasField(L2) === false,
            L2.hasField(L2) === true,
            L2.hasField(L1) === false,
            L1.hasMethod(L1) === true,
            L1.hasMethod(L2) === false,
            L2.hasMethod(L2) === true,
            L2.hasMethod(L1) === false,
            L1.hasGetter(L1) === true,
            L1.hasGetter(L2) === false,
            L2.hasGetter(L2) === true,
            L2.hasGetter(L1) === false,
            L1.hasSetter(L1) === true,
            L1.hasSetter(L2) === false,
            L2.hasSetter(L2) === true,
            L2.hasSetter(L1) === false,
        ].every(Boolean);
    "#;
    assert_eval_twice_all_modes(script, check, "true")
}

#[test]
fn top_level_nested_classes_and_field_init_class() -> EcmaResult<()> {
    let script = r#"
class Outer {
    #a = 1;
    Inner = class {
        #b = 2;
        static getB(o) { return o.#b; }
        static hasB(o) { return #b in o; }
    };
    makeInner() {
        return class {
            #c = 3;
            static getC(o) { return o.#c; }
            static hasC(o) { return #c in o; }
        };
    }
    static getA(o) { return o.#a; }
    static hasA(o) { return #a in o; }
}
globalThis.__last = Outer;
Outer;
"#;
    let check = r#"
        function throwsTypeError(fn) {
            try { fn(); return false; } catch (e) { return e instanceof TypeError; }
        }
        const o1 = new L1();
        const o2 = new L2();
        const i1 = new o1.Inner();
        const i2 = new o2.Inner();
        const M1 = o1.makeInner();
        const M2 = o2.makeInner();
        const m1 = new M1();
        const m2 = new M2();
        return [
            L1.getA(o1) === 1,
            L2.getA(o2) === 1,
            throwsTypeError(() => L1.getA(o2)),
            throwsTypeError(() => L2.getA(o1)),
            L1.hasA(o1) === true,
            L1.hasA(o2) === false,
            L2.hasA(o2) === true,
            L2.hasA(o1) === false,
            o1.Inner.getB(i1) === 2,
            o2.Inner.getB(i2) === 2,
            throwsTypeError(() => o1.Inner.getB(i2)),
            throwsTypeError(() => o2.Inner.getB(i1)),
            o1.Inner.hasB(i1) === true,
            o1.Inner.hasB(i2) === false,
            M1.getC(m1) === 3,
            M2.getC(m2) === 3,
            throwsTypeError(() => M1.getC(m2)),
            throwsTypeError(() => M2.getC(m1)),
            M1.hasC(m1) === true,
            M1.hasC(m2) === false,
        ].every(Boolean);
    "#;
    assert_eval_twice_all_modes(script, check, "true")
}

#[test]
fn top_level_subclass_private_members() -> EcmaResult<()> {
    let script = r#"
class Base {
    #a = 10;
    static getA(o) { return o.#a; }
    static hasA(o) { return #a in o; }
}
class Sub extends Base {
    #b = 20;
    static getB(o) { return o.#b; }
    static hasB(o) { return #b in o; }
}
globalThis.__last = { Base, Sub };
globalThis.__last;
"#;
    let check = r#"
        function throwsTypeError(fn) {
            try { fn(); return false; } catch (e) { return e instanceof TypeError; }
        }
        const s1 = new L1.Sub();
        const s2 = new L2.Sub();
        return [
            L1.Base.getA(s1) === 10,
            L2.Base.getA(s2) === 10,
            L1.Sub.getB(s1) === 20,
            L2.Sub.getB(s2) === 20,
            throwsTypeError(() => L1.Base.getA(s2)),
            throwsTypeError(() => L2.Base.getA(s1)),
            throwsTypeError(() => L1.Sub.getB(s2)),
            throwsTypeError(() => L2.Sub.getB(s1)),
            L1.Base.hasA(s1) === true,
            L1.Base.hasA(s2) === false,
            L2.Base.hasA(s2) === true,
            L2.Base.hasA(s1) === false,
            L1.Sub.hasB(s1) === true,
            L1.Sub.hasB(s2) === false,
            L2.Sub.hasB(s2) === true,
            L2.Sub.hasB(s1) === false,
        ].every(Boolean);
    "#;
    assert_eval_twice_all_modes(script, check, "true")
}

#[test]
fn script_with_hash_comment_and_lazy_function_hits_cache() -> EcmaResult<()> {
    let script = r#"
        /* #fff */
        function lazyHelper(x) {
            let acc = 0;
            for (let i = 0; i < 10; i++) {
                acc += x + i;
            }
            return acc;
        }
        lazyHelper(5);
    "#;
    let mut realm = new_realm(VmConfig::default(), false)?;
    let r1 = realm.eval(script)?;
    let s1 = realm.stats();
    assert_eq!(realm.format_value(r1), "95");
    assert_eq!(s1.script_cache_hits, 0);
    assert_eq!(s1.script_cache_misses, 1);

    let r2 = realm.eval(script)?;
    let s2 = realm.stats();
    assert_eq!(realm.format_value(r2), "95");
    assert!(
        s2.script_cache_hits >= 1,
        "expected script_cache_hits >= 1, got {}",
        s2.script_cache_hits
    );
    assert_eq!(s2.script_cache_misses, 1);
    Ok(())
}

#[test]
fn top_level_private_brand_check_under_hot_jit() -> EcmaResult<()> {
    let script = r#"
class Box {
    #v = 0;
    constructor(v) { this.#v = v; }
    #bump() { this.#v += 1; }
    read(o) { return o.#v; }
    step() { this.#bump(); return this.#v; }
    static has(o) { return #v in o; }
}
globalThis.__last = Box;
Box;
"#;
    let check = r#"
        const a = new L1(1);
        const b = new L2(2);
        let sum1 = 0;
        let sum2 = 0;
        for (let i = 0; i < 200; i++) {
            sum1 += a.read(a) + a.step();
            sum2 += b.read(b) + b.step();
        }
        let rej1 = false;
        let rej2 = false;
        try { a.read(b); } catch (e) { rej1 = e instanceof TypeError; }
        try { b.read(a); } catch (e) { rej2 = e instanceof TypeError; }
        let hasOk = L1.has(a) && !L1.has(b) && L2.has(b) && !L2.has(a);
        return [rej1, rej2, hasOk, sum1 > 0, sum2 > 0].every(Boolean);
    "#;
    assert_eval_twice_all_modes(script, check, "true")
}
