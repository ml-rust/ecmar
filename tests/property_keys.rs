//! Observable semantics of atom property keys, shape attributes and private names.

use ecmar::{EcmaResult, Realm};

/// Evaluates `src` in a fresh realm and returns the formatted completion value.
fn eval(src: &str) -> EcmaResult<String> {
    let mut realm = Realm::new()?;
    let v = realm.eval(src)?;
    Ok(realm.format_value(v))
}

#[test]
fn define_property_attributes_round_trip() -> EcmaResult<()> {
    let out = eval(
        r#"
        const o = { a: 1, b: 2, c: 3 };
        Object.defineProperty(o, "b", { writable: false });
        o.b = 99;
        const d = Object.getOwnPropertyDescriptor(o, "b");
        const r1 = [o.b, d.writable, d.enumerable, d.configurable].join(",");
        Object.defineProperty(o, "c", { enumerable: false });
        const r2 = Object.keys(o).join(",");
        Object.defineProperty(o, "b", { writable: true });
        o.b = 5;
        const r3 = o.b;
        Object.defineProperty(o, "a", { configurable: false });
        let threw = false;
        try { Object.defineProperty(o, "a", { enumerable: false }); } catch (e) { threw = e instanceof TypeError; }
        let delOk = delete o.a;
        [r1, r2, r3, threw, delOk, o.a].join("|");
        "#,
    )?;
    assert_eq!(out, "2,false,true,true|a,b|5|true|false|1");
    Ok(())
}

#[test]
fn accessor_redefinition_and_inheritance() -> EcmaResult<()> {
    let out = eval(
        r#"
        const log = [];
        const p = {};
        Object.defineProperty(p, "x", {
            get() { log.push("g"); return this.v; },
            set(v) { log.push("s"); this.v = v; },
            configurable: true, enumerable: true,
        });
        const c = Object.create(p);
        c.x = 7;
        const a = c.x;
        const hasOwnV = Object.hasOwn(c, "v");
        Object.defineProperty(p, "x", { value: 3, writable: true });
        const b = c.x;
        const d = Object.getOwnPropertyDescriptor(p, "x");
        [log.join(""), a, hasOwnV, b, typeof d.get, d.value, d.writable].join(",");
        "#,
    )?;
    assert_eq!(out, "sg,7,true,3,undefined,3,true");
    Ok(())
}

#[test]
fn freeze_seal_and_integrity_checks() -> EcmaResult<()> {
    let out = eval(
        r#"
        "use strict";
        const f = Object.freeze({ a: 1, get g() { return 2; } });
        let e1 = false;
        try { f.a = 2; } catch (e) { e1 = e instanceof TypeError; }
        let e2 = false;
        try { f.z = 2; } catch (e) { e2 = e instanceof TypeError; }
        const s = Object.seal({ a: 1 });
        s.a = 4;
        let e3 = false;
        try { delete s.a; } catch (e) { e3 = e instanceof TypeError; }
        const n = Object.preventExtensions({ q: 1 });
        [Object.isFrozen(f), Object.isSealed(f), f.g, e1, e2, s.a, e3,
         Object.isSealed(s), Object.isFrozen(s), Object.isFrozen(n), Object.isExtensible(n)].join(",");
        "#,
    )?;
    assert_eq!(out, "true,true,2,true,true,4,true,true,false,false,false");
    Ok(())
}

#[test]
fn enumeration_order_integers_strings_symbols() -> EcmaResult<()> {
    let out = eval(
        r#"
        const s1 = Symbol("s1");
        const o = {};
        o.b = 1; o[2] = 1; o[s1] = 1; o.a = 1; o[0] = 1; o["01"] = 1; o[4294967295] = 1; o[1] = 1;
        const keys = Reflect.ownKeys(o).map(k => typeof k === "symbol" ? k.toString() : k);
        const forIn = [];
        for (const k in o) forIn.push(k);
        [keys.join(","), Object.keys(o).join(","), forIn.join(","),
         Object.getOwnPropertySymbols(o).length, JSON.stringify(o)].join("|");
        "#,
    )?;
    assert_eq!(
        out,
        "0,1,2,b,a,01,4294967295,Symbol(s1)|0,1,2,b,a,01,4294967295|0,1,2,b,a,01,4294967295|1|{\"0\":1,\"1\":1,\"2\":1,\"b\":1,\"a\":1,\"01\":1,\"4294967295\":1}"
    );
    Ok(())
}

#[test]
fn symbol_keys_are_distinct_from_strings() -> EcmaResult<()> {
    let out = eval(
        r#"
        const a = Symbol("k"), b = Symbol("k");
        const o = { k: "str" };
        o[a] = "A"; o[b] = "B";
        delete o[a];
        [o.k, o[a], o[b], Object.getOwnPropertySymbols(o).length, Object.keys(o).length].join(",");
        "#,
    )?;
    assert_eq!(out, "str,,B,1,1");
    Ok(())
}

#[test]
fn privates_are_hidden_from_reflection_and_copies() -> EcmaResult<()> {
    let out = eval(
        r#"
        class A {
            #x = 1;
            #m() { return this.#x; }
            get #acc() { return this.#x * 10; }
            set #acc(v) { this.#x = v; }
            pub = 2;
            static has(o) { return #x in o; }
            static read(o) { return o.#m() + o.#acc; }
            static write(o, v) { o.#acc = v; }
        }
        const a = new A();
        const spread = { ...a };
        const assigned = Object.assign({}, a);
        const r = [
            Object.keys(a).join(","),
            Reflect.ownKeys(a).join(","),
            Object.getOwnPropertyNames(a).join(","),
            JSON.stringify(a),
            Object.keys(spread).join(","),
            A.has(spread), A.has(assigned), A.has(a),
            A.read(a),
        ];
        A.write(a, 4);
        r.push(A.read(a));
        let threw = false;
        try { A.read(spread); } catch (e) { threw = e instanceof TypeError; }
        r.push(threw);
        r.join("|");
        "#,
    )?;
    assert_eq!(
        out,
        "pub|pub|pub|{\"pub\":2}|pub|false|false|true|11|44|true"
    );
    Ok(())
}

#[test]
fn private_fields_stay_writable_on_frozen_objects() -> EcmaResult<()> {
    let out = eval(
        r#"
        class C {
            #v = 0;
            bump() { this.#v++; return this.#v; }
        }
        const c = Object.freeze(new C());
        c.bump();
        [c.bump(), Object.isFrozen(c), Object.isSealed(c)].join(",");
        "#,
    )?;
    assert_eq!(out, "2,true,true");
    Ok(())
}

#[test]
fn private_methods_are_read_only_and_brand_checked() -> EcmaResult<()> {
    let out = eval(
        r#"
        class P {
            #m() { return 1; }
            static assign(o) { o.#m = 2; }
            static call(o) { return o.#m(); }
        }
        let e1 = "", e2 = "";
        try { P.assign(new P()); } catch (e) { e1 = e.constructor.name; }
        try { P.call({}); } catch (e) { e2 = e.constructor.name; }
        [P.call(new P()), e1, e2].join(",");
        "#,
    )?;
    assert_eq!(out, "1,TypeError,TypeError");
    Ok(())
}

#[test]
fn static_privates_and_nested_class_scopes() -> EcmaResult<()> {
    let out = eval(
        r#"
        class S {
            static #count = 0;
            static #inc() { return ++S.#count; }
            static run() { S.#inc(); return S.#inc(); }
            static has(o) { return #count in o; }
        }
        function make() {
            return class { #id = 1; static peek(o) { return o.#id; } };
        }
        const K1 = make(), K2 = make();
        let cross = "";
        try { K1.peek(new K2()); } catch (e) { cross = e.constructor.name; }
        [S.run(), S.has(S), S.has({}), K1.peek(new K1()), cross].join(",");
        "#,
    )?;
    assert_eq!(out, "2,true,false,1,TypeError");
    Ok(())
}

#[test]
fn private_fields_on_many_property_objects() -> EcmaResult<()> {
    let out = eval(
        r#"
        class Big {
            #secret = "s";
            constructor() { for (let i = 0; i < 200; i++) this["p" + i] = i; }
            get secret() { return this.#secret; }
            set secret(v) { this.#secret = v; }
        }
        const b = new Big();
        b.secret = "t";
        delete b.p5;
        const keys = Object.keys(b);
        [b.secret, keys.length, keys.includes("p5"), b.p199, JSON.stringify(b).includes("secret")].join(",");
        "#,
    )?;
    assert_eq!(out, "t,199,false,199,false");
    Ok(())
}

#[test]
fn private_field_ic_across_shapes() -> EcmaResult<()> {
    let out = eval(
        r#"
        class V {
            #n;
            constructor(n, extra) { this.#n = n; if (extra) this.extra = extra; }
            get n() { return this.#n; }
            add(k) { this.#n += k; return this; }
        }
        let sum = 0;
        for (let i = 0; i < 500; i++) {
            const v = new V(i, i % 3 === 0 ? "x" : undefined);
            sum += v.add(1).n;
        }
        sum;
        "#,
    )?;
    assert_eq!(out, "125250");
    Ok(())
}

#[test]
fn proxy_invariants_respect_shape_attributes() -> EcmaResult<()> {
    let out = eval(
        r#"
        const t = {};
        Object.defineProperty(t, "fixed", { value: 1, writable: false, configurable: false });
        const p = new Proxy(t, { get() { return 2; }, getOwnPropertyDescriptor() { return undefined; } });
        let e1 = false, e2 = false;
        try { p.fixed; } catch (e) { e1 = e instanceof TypeError; }
        try { Object.getOwnPropertyDescriptor(p, "fixed"); } catch (e) { e2 = e instanceof TypeError; }
        [e1, e2].join(",");
        "#,
    )?;
    assert_eq!(out, "true,true");
    Ok(())
}

#[test]
fn object_assign_and_spread_keep_attributes_semantics() -> EcmaResult<()> {
    let out = eval(
        r#"
        const src = { a: 1 };
        Object.defineProperty(src, "hidden", { value: 2, enumerable: false });
        Object.defineProperty(src, "g", { get() { return 3; }, enumerable: true });
        const s = { ...src };
        const t = Object.assign({}, src);
        const ds = Object.getOwnPropertyDescriptor(s, "g");
        [Object.keys(s).join(","), Object.keys(t).join(","), s.g, typeof ds.get, ds.writable].join("|");
        "#,
    )?;
    assert_eq!(out, "a,g|a,g|3|undefined|true");
    Ok(())
}
