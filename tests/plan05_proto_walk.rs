//! Plan 05 Item E (C5): unified prototype walk across every reachable `HeapKind`.
//! All expected values verified against Node.

use ecmar::{EcmaResult, Realm};

fn eval(src: &str) -> EcmaResult<String> {
    let mut realm = Realm::new()?;
    let v = realm.eval(src)?;
    Ok(realm.format_value(v))
}

#[test]
fn proto_walk_all_heap_kinds_get_has_reflect_and_set() -> EcmaResult<()> {
    let out = eval(
        r#"
        const E = (f) => { try { return String(f()); } catch (e) { return e.name; } };
        const cases = [
            ["Object", () => ({ a: 1 }), "a", "toString", null],
            ["Array", () => [10, 20], "0", "push", null],
            ["Function", () => { const f = function q(a) {}; f.k = 1; return f; }, "k", "call", null],
            ["NativeFn", () => Math.abs, "length", "call", null],
            ["RegExp", () => /a/, "lastIndex", "test", "source"],
            ["Promise", () => Promise.resolve(1), "then", "catch", null],
            ["Map", () => { const m = new Map(); m.k = 1; return m; }, "k", "get", "size"],
            ["Set", () => { const s = new Set(); s.k = 1; return s; }, "k", "add", "size"],
            ["ArrayBuffer", () => new ArrayBuffer(8), "byteLength", "slice", "byteLength"],
            ["SharedArrayBuffer", () => new SharedArrayBuffer(8), "byteLength", "slice", "byteLength"],
            ["DataView", () => new DataView(new ArrayBuffer(8)), "byteLength", "getUint8", "byteLength"],
            ["TypedArray", () => new Uint8Array([10, 20]), "1", "subarray", "length"],
            ["WeakMap", () => new WeakMap(), "get", "set", null],
            ["WeakSet", () => new WeakSet(), "add", "has", null],
            ["WeakRef", () => new WeakRef({}), "deref", "deref", null],
            ["FinalizationRegistry", () => new FinalizationRegistry(() => {}), "register", "unregister", null],
            ["Proxy", () => new Proxy({ k: 7 }, { get(t, k) { return k === "p" ? "P" : t[k]; } }), "k", "p", null],
            ["Generator", () => { function* g() { yield 1; } return g(); }, "next", "return", null],
            ["Iterator", () => [1, 2].values(), "next", "next", null],
        ];
        const out = [];
        for (const [name, make, k1, k2, getterKey] of cases) {
            const p = make();
            const o = Object.create(p);
            let setHit = null;
            Object.defineProperty(p, "__s", {
                set(v) { setHit = [this === o, v]; },
                configurable: true,
            });
            o.__s = 42;
            const gRes = getterKey ? E(() => o[getterKey]) : "na";
            out.push(
                name + ":" +
                (k1 in o) + "," +
                (k2 in o) + "," +
                Reflect.has(o, k1) + "," +
                gRes + "," +
                (setHit && setHit[0]) + "," +
                (setHit && setHit[1])
            );
        }
        out.join("\n");
        "#,
    )?;
    assert_eq!(
        out,
        [
            "Object:true,true,true,na,true,42",
            "Array:true,true,true,na,true,42",
            "Function:true,true,true,na,true,42",
            "NativeFn:true,true,true,na,true,42",
            "RegExp:true,true,true,TypeError,true,42",
            "Promise:true,true,true,na,true,42",
            "Map:true,true,true,TypeError,true,42",
            "Set:true,true,true,TypeError,true,42",
            "ArrayBuffer:true,true,true,TypeError,true,42",
            "SharedArrayBuffer:true,true,true,TypeError,true,42",
            "DataView:true,true,true,TypeError,true,42",
            "TypedArray:true,true,true,TypeError,true,42",
            "WeakMap:true,true,true,na,true,42",
            "WeakSet:true,true,true,na,true,42",
            "WeakRef:true,true,true,na,true,42",
            "FinalizationRegistry:true,true,true,na,true,42",
            "Proxy:true,false,true,na,true,42",
            "Generator:true,true,true,na,true,42",
            "Iterator:true,true,true,na,true,42",
        ]
        .join("\n")
    );
    Ok(())
}

#[test]
fn proto_walk_sem_cases_and_for_in() -> EcmaResult<()> {
    let out = eval(
        r#"
        const E = (f) => { try { return String(f()); } catch (e) { return e.name; } };
        const arrChild = Object.create([1, 2]);
        const rArr = [
            E(() => arrChild.length),
            E(() => arrChild[0]),
            E(() => typeof arrChild.push),
            E(() => arrChild.join()),
            0 in arrChild,
            "length" in arrChild,
            "push" in arrChild,
            Reflect.get(arrChild, "length"),
            Reflect.has(arrChild, "length"),
        ].join(",");

        const map = new Map();
        map.k = 1;
        const mapChild = Object.create(map);
        const rMap = [
            E(() => mapChild.k),
            E(() => typeof mapChild.get),
            E(() => mapChild.size),
            "k" in mapChild,
            "get" in mapChild,
            Reflect.has(mapChild, "get"),
        ].join(",");

        const fn = function q(a) {};
        fn.k = 1;
        const fnChild = Object.create(fn);
        const rFn = [
            E(() => fnChild.k),
            E(() => typeof fnChild.call),
            E(() => fnChild.name),
            E(() => fnChild.length),
            "k" in fnChild,
        ].join(",");

        const taChild = Object.create(new Uint8Array([10, 20]));
        const rTa = [
            E(() => taChild[0]),
            E(() => taChild[1]),
            E(() => taChild[5]),
            E(() => taChild.length),
            "0" in taChild,
            "5" in taChild,
            "length" in taChild,
        ].join(",");

        const reChild = Object.create(/a/);
        const rRe = [
            E(() => reChild.source),
            E(() => typeof reChild.test),
            E(() => reChild.lastIndex),
            "lastIndex" in reChild,
            "source" in reChild,
        ].join(",");

        const pxChild = Object.create(new Proxy({}, { get: (t, k) => "P" + String(k) }));
        const rPx = E(() => pxChild.zz);

        const fiArr = [];
        for (const k in Object.create([5, 6])) fiArr.push(k);
        const fiTa = [];
        for (const k in Object.create(new Uint8Array([5, 6]))) fiTa.push(k);

        const fiBuiltin = [];
        const m2 = new Map();
        m2.extra = 9;
        for (const k in Object.create(m2)) fiBuiltin.push(k);

        [rArr, rMap, rFn, rTa, rRe, rPx, fiArr.join(","), fiTa.join(","), fiBuiltin.join(",")].join("|");
        "#,
    )?;
    assert_eq!(
        out,
        "2,1,function,1,2,true,true,true,2,true|1,function,TypeError,true,true,true|1,function,q,1,true|10,20,undefined,TypeError,true,false,true|TypeError,function,0,true,true|Pzz|0,1|0,1|extra"
    );
    Ok(())
}

#[test]
fn array_set_prototype_of_uses_real_proto() -> EcmaResult<()> {
    let out = eval(
        r#"
        const a = [1];
        const custom = { z: 1, f() { return 2; } };
        Object.setPrototypeOf(a, custom);
        const child = Object.create(a);
        [
            a.z,
            a.f(),
            typeof a.push,
            a instanceof Array,
            child.z,
            child.f(),
            typeof child.push,
            "z" in child,
            "push" in child,
            Reflect.get(child, "z"),
            Reflect.has(child, "z"),
            Reflect.has(child, "push"),
        ].join(",");
        "#,
    )?;
    assert_eq!(
        out,
        "1,2,undefined,false,1,2,undefined,true,false,1,true,false"
    );
    Ok(())
}

#[test]
fn inherited_readonly_and_setter_on_builtin_proto() -> EcmaResult<()> {
    let out = eval(
        r#"
        "use strict";
        const m = new Map();
        Object.defineProperty(m, "ro", { value: 7, writable: false });
        const child = Object.create(m);
        let roThrew = false;
        try { child.ro = 9; } catch (e) { roThrew = e instanceof TypeError; }
        let seen = 0;
        const base = {};
        Object.defineProperty(base, "s", { set(v) { seen = v; } });
        Object.setPrototypeOf(m, base);
        child.s = 123;
        [roThrew, child.ro, seen].join(",");
        "#,
    )?;
    assert_eq!(out, "true,7,123");
    Ok(())
}
