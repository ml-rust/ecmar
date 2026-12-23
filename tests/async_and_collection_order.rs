//! `await` job ordering, async generators, generators inside `try`, and collection
//! iteration under mutation.

use ecmar::{EcmaResult, Realm};

/// Runs `source`, drains microtasks and compares the string value of `expr`.
fn check(source: &str, expr: &str, expected: &str) -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    realm.eval(source)?;
    realm.drain_microtasks()?;
    let got = realm.eval(expr)?;
    assert_eq!(realm.format_value(got), expected);
    Ok(())
}

#[test]
fn await_of_a_settled_value_takes_a_job() -> EcmaResult<()> {
    check(
        r#"
        var log = [];
        async function f() { log.push("a"); await 1; log.push("c"); await Promise.resolve(); log.push("e"); }
        Promise.resolve().then(() => log.push("1"));
        f();
        log.push("b");
        Promise.resolve().then(() => log.push("2")).then(() => log.push("3"));
        "#,
        "log.join()",
        "a,b,1,c,2,e,3",
    )?;
    check(
        r#"
        var log = [];
        async function f() { try { await Promise.reject("r"); } catch (e) { log.push(e); } }
        f();
        log.push("sync");
        "#,
        "log.join()",
        "sync,r",
    )
}

#[test]
fn async_generator_steps_unwrap_after_await() -> EcmaResult<()> {
    check(
        r#"
        var log = [];
        async function* g() {
            await 0;
            yield Promise.resolve(1);
            yield* [2, 3];
            await 0;
            return Promise.resolve(4);
        }
        async function run() {
            const it = g();
            for (let i = 0; i < 4; i++) {
                const s = await it.next();
                log.push(s.value + ":" + s.done);
            }
            for await (const v of g()) log.push(v);
        }
        run();
        "#,
        "log.join()",
        "1:false,2:false,3:false,4:true,1,2,3",
    )
}

#[test]
fn async_generator_return_through_awaiting_finally() -> EcmaResult<()> {
    check(
        r#"
        var out = "";
        async function* g() { try { yield 1; } finally { await 0; } }
        async function run() {
            const it = g();
            await it.next();
            const s = await it.return(9);
            out = s.value + ":" + s.done;
        }
        run();
        "#,
        "out",
        "9:true",
    )
}

#[test]
fn generator_keeps_try_handlers_across_yields() -> EcmaResult<()> {
    check(
        r#"
        function* g() {
            let log = [];
            for (let i = 0; i < 3; i++) {
                try {
                    try { yield i; throw "t" + i; }
                    finally { log.push("f" + i); }
                } catch (e) { log.push(e); yield e; }
            }
            return log.join();
        }
        const it = g();
        var out = [];
        for (let s = it.next(); ; s = it.next()) { out.push(s.value); if (s.done) break; }
        "#,
        "out.join('|')",
        "0|t0|1|t1|2|t2|f0,t0,f1,t1,f2,t2",
    )
}

#[test]
fn collection_iteration_under_mutation() -> EcmaResult<()> {
    // Deleting visited entries forces compaction while three iterations are live.
    check(
        r#"
        const s = new Set();
        for (let i = 0; i < 200; i++) s.add(i);
        const it = s.values();
        var seen = 0, each = 0, explicit = 0;
        for (const v of s) { s.delete(v); seen++; if (v === 0) s.add(200); }
        for (let i = 0; i < 200; i++) s.add(i);
        s.forEach(v => { s.delete(v); each++; });
        for (let i = 0; i < 100; i++) s.add(i);
        for (let r = it.next(); !r.done; r = it.next()) { s.delete(r.value); explicit++; }
        "#,
        "[seen, each, explicit, s.size].join()",
        "201,200,100,0",
    )?;
    check(
        r#"
        const m = new Map([[1, 1], [2, 2]]);
        var keys = [];
        for (const [k] of m) {
            keys.push(k);
            if (keys.length === 1) { m.delete(1); m.set(1, 1); }
        }
        const it = m.keys();
        it.next();
        m.clear();
        m.set(9, 9);
        keys.push(it.next().value, it.next().done);
        "#,
        "keys.join()",
        "1,2,1,9,true",
    )
}
