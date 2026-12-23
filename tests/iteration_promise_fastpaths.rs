//! Fast paths for built-in iteration, promises, proxies and collections, and their bail-outs.

use ecmar::{EcmaResult, Realm};

/// Runs `source`, drains microtasks and checks that `expr` is `true`.
fn check(source: &str, expr: &str) -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    realm.eval(source)?;
    realm.drain_microtasks()?;
    let got = realm.eval(expr)?;
    assert_eq!(got.as_bool(), Some(true), "{expr}");
    Ok(())
}

#[test]
fn builtin_iteration_and_override_bailouts() -> EcmaResult<()> {
    check(
        r#"
        var out = [];
        for (const v of [1, 2]) out.push(v);
        for (const c of "a\u{1F600}b") out.push(c);
        for (const v of new Uint8Array([7])) out.push(v);
        const [x, , z = 9] = [4, 5];
        out.push(x, z);
        "#,
        r#"out.join() === "1,2,a,\u{1F600},b,7,4,9""#,
    )?;
    check(
        r#"
        const proto = Object.getPrototypeOf([][Symbol.iterator]());
        let n = 0;
        proto.next = function () { return { done: n > 0, value: ++n }; };
        var out = [];
        for (const v of [10, 20]) out.push(v);
        "#,
        r#"out.join() === "1""#,
    )?;
    check(
        r#"
        const a = [1];
        a[Symbol.iterator] = function* () { yield 2; };
        var out = [...a];
        for (const v of a) out.push(v);
        "#,
        r#"out.join() === "2,2""#,
    )
}

#[test]
fn promise_reactions_keep_spec_order() -> EcmaResult<()> {
    check(
        r#"
        var log = [];
        const inner = Promise.resolve("adopted");
        new Promise(r => r(inner)).then(v => log.push(v));
        Promise.resolve(1)
            .then(() => log.push("a"))
            .then(() => log.push("b"))
            .then(() => log.push("c"));
        "#,
        r#"log.join() === "a,b,adopted,c""#,
    )?;
    check(
        r#"
        var log = [];
        Promise.all([Promise.resolve(1), 2, Promise.resolve(3)]).then(v => log.push(v.join("")));
        Promise.all([Promise.reject("no"), Promise.resolve(1)]).catch(e => log.push(e));
        "#,
        r#"log.slice().sort().join() === "123,no""#,
    )
}

#[test]
fn promise_subclass_then_uses_species() -> EcmaResult<()> {
    check(
        r#"
        class P extends Promise {}
        var out = P.resolve(1).then(x => x) instanceof P;
        "#,
        "out === true",
    )
}

#[test]
fn builtin_instances_have_own_properties_and_subclass_prototypes() -> EcmaResult<()> {
    check(
        r#"
        const s = Symbol("s");
        function* gen() {}
        const targets = [
            new Map(), new Set(), new WeakMap(), new WeakSet(), Promise.resolve(), /a/,
            new ArrayBuffer(1), new Uint8Array(1), new DataView(new ArrayBuffer(1)),
            gen(), [1][Symbol.iterator](),
        ];
        var ok = targets.every((t) => {
            t[s] = 1;
            t.named = 2;
            Object.defineProperty(t, "hidden", { value: 3, configurable: true });
            let fine = t[s] === 1 && t.named === 2 && t.hidden === 3 && s in t
                && Object.getOwnPropertySymbols(t).length === 1
                && Object.keys(t).includes("named") && !Object.keys(t).includes("hidden");
            delete t.named;
            return fine && !Object.prototype.hasOwnProperty.call(t, "named");
        });
        class P extends Promise {}
        class W extends WeakMap {}
        ok = ok && new P(() => {}) instanceof P && P.resolve(1) instanceof P
            && P.prototype.isPrototypeOf(new W()) === false
            && new W() instanceof W && Object.getPrototypeOf(new W()) === W.prototype;
        "#,
        "ok",
    )
}

#[test]
fn proxy_traps_and_invariants() -> EcmaResult<()> {
    check(
        r#"
        const sym = Symbol("s");
        const target = { x: 1, [sym]: 2 };
        const p = new Proxy(target, { get: (t, k, r) => Reflect.get(t, k, r) });
        var ok = p.x === 1 && p[sym] === 2;
        const frozen = Object.freeze({ y: 1 });
        const bad = new Proxy(frozen, { get: () => 2 });
        try { bad.y; ok = false; } catch (e) { ok = ok && e instanceof TypeError; }
        "#,
        "ok",
    )
}

#[test]
fn collection_iteration_with_deleted_entries() -> EcmaResult<()> {
    check(
        r#"
        const m = new Map();
        for (let i = 0; i < 300; i++) m.set(i, i);
        for (let i = 0; i < 300; i += 3) m.delete(i);
        var sum = 0, n = 0;
        m.forEach((v, k) => { sum += v; n++; if (k === 1) m.delete(2); });
        "#,
        "n === 199 && sum === 29998 && m.has(1) && !m.has(3)",
    )
}
