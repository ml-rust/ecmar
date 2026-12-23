//! Job order of async generators, `for await` and async-from-sync iterators, and `Map` or
//! `Set` iteration with replaced iterator methods.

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

/// A promise chain that records one entry per job.
const TICKS: &str = r#"
    Promise.resolve().then(() => log.push("p1")).then(() => log.push("p2"))
        .then(() => log.push("p3"));
"#;

#[test]
fn async_generator_yield_and_return_await_their_value() -> EcmaResult<()> {
    for body in ["yield 1;", "return 1;"] {
        let source = format!(
            r#"var log = [];
            async function* g() {{ log.push("start"); {body} }}
            g().next().then(() => log.push("next"));
            {TICKS}"#
        );
        check(&source, "log.join()", "start,p1,next,p2,p3")?;
    }
    // A bare `return` takes no `await`.
    let source = format!(
        r#"var log = [];
        async function* g() {{ return; }}
        g().next().then(() => log.push("next"));
        {TICKS}"#
    );
    check(&source, "log.join()", "next,p1,p2,p3")
}

#[test]
fn queued_async_generator_requests_settle_in_order() -> EcmaResult<()> {
    check(
        r#"
        var log = [];
        async function* g() { yield 1; yield Promise.resolve(2); }
        const it = g();
        for (let i = 0; i < 4; i++) it.next().then(s => log.push(s.value + ":" + s.done));
        "#,
        "log.join()",
        "1:false,2:false,undefined:true,undefined:true",
    )
}

#[test]
fn async_generator_return_awaits_and_runs_finally() -> EcmaResult<()> {
    check(
        r#"
        var log = [];
        async function* g() { try { yield 1; } finally { log.push("finally"); } }
        async function run() {
            const it = g();
            await it.next();
            const s = await it.return(Promise.resolve(7));
            log.push(s.value + ":" + s.done);
            const fresh = await g().return(Promise.resolve(8));
            log.push(fresh.value + ":" + fresh.done);
        }
        run();
        "#,
        "log.join()",
        "finally,7:true,8:true",
    )
}

#[test]
fn for_await_over_a_sync_iterable_takes_two_jobs_per_value() -> EcmaResult<()> {
    check(
        r#"
        var log = [];
        async function f() { for await (const v of [1, 2]) log.push(v); log.push("end"); }
        f();
        Promise.resolve().then(() => log.push("a")).then(() => log.push("b"))
            .then(() => log.push("c")).then(() => log.push("d")).then(() => log.push("e"));
        "#,
        "log.join()",
        "a,1,b,c,2,d,e,end",
    )
}

#[test]
fn async_from_sync_awaits_values_and_closes_the_iterator() -> EcmaResult<()> {
    check(
        r#"
        var out = [];
        function source(value) {
            return { [Symbol.iterator]() {
                return {
                    next() { return { value, done: false }; },
                    return() { out.push("closed"); return { done: true }; },
                };
            } };
        }
        async function* delegate() { yield* [Promise.resolve(1), 2]; }
        async function run() {
            for await (const v of [Promise.resolve("x"), "y"]) out.push(v);
            for await (const v of delegate()) out.push(v);
            try { for await (const v of source(Promise.reject("bad"))) {} }
            catch (e) { out.push(e); }
            for await (const v of source(3)) { out.push(v); break; }
        }
        run();
        "#,
        "out.join()",
        "x,y,1,2,closed,bad,3,closed",
    )
}

#[test]
fn map_and_set_honour_replaced_iteration_methods() -> EcmaResult<()> {
    check(
        r#"
        const m = new Map([[1, 2]]);
        const proto = Object.getPrototypeOf(m[Symbol.iterator]());
        const original = proto.next;
        let calls = 0;
        proto.next = function () { calls++; return original.call(this); };
        for (const e of m) {}
        proto.next = original;

        const own = new Map([[1, 2]]);
        own[Symbol.iterator] = function* () { yield "own"; };
        const out = [...own];
        for (const v of own) out.push(v);

        Set.prototype[Symbol.iterator] = function* () { yield "proto"; };
        out.push(...new Set([1]));
        out.push(calls);
        "#,
        "out.join()",
        "own,own,proto,2",
    )
}
