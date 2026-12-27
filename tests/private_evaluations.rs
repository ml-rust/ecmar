//! Several evaluations of one class can add private members to the same object.

#![allow(clippy::panic, clippy::unwrap_used)]

use ecmar::{Realm, VmConfig};

const PRELUDE: &str = r#"
class Ret { constructor(o) { return o; } }
const err = (f) => { try { return String(f()); } catch (e) { return e.name; } };
"#;

fn check(src: &str, expected: &str) {
    let configs = [
        VmConfig::default(),
        VmConfig {
            hot_threshold: 20,
            sync_jit: true,
            ..VmConfig::default()
        },
    ];
    for (i, config) in configs.into_iter().enumerate() {
        let mut realm = Realm::with_config(config).unwrap();
        #[cfg(feature = "gc-verify-edges")]
        realm.set_verify_minor_gc_edges(true);
        let v = realm.eval(&format!("{PRELUDE}{src}")).unwrap();
        assert_eq!(realm.format_value(v), expected, "config {i}: {src}");
    }
}

#[test]
fn members_of_every_evaluation_are_kept() {
    check(
        r#"
        const make = (v) => class extends Ret {
            #f = v; #m() { return 'm' + v; }
            #s = 0; get #a() { return 'a' + v + this.#s; } set #a(x) { this.#s = x; }
            static read(o) { return [o.#f, o.#m(), o.#a, #f in o].join(); }
            static write(o, x) { o.#f = x; o.#a = x; }
        };
        const [A, B, C, D] = [1, 2, 3, 4].map(make);
        const o = {};
        new A(o); new B(o); new C(o);
        A.write(o, 7); C.write(o, 9);
        [A, B, C, A].map((K) => K.read(o)).join(' ') + ' ' + err(() => D.read(o));
        "#,
        "7,m1,a17,true 2,m2,a20,true 9,m3,a39,true 7,m1,a17,true TypeError",
    );
}

#[test]
fn has_checks_look_at_every_evaluation() {
    check(
        r#"
        const make = () => class extends Ret { #f; static has(o) { return #f in o; } };
        const [A, B, C] = [make(), make(), make()];
        const o = {};
        new A(o); new B(o);
        [A.has(o), B.has(o), C.has(o), A.has(o), A.has({})].join();
        "#,
        "true,true,false,true,false",
    );
}

#[test]
fn members_cannot_be_added_twice_by_one_evaluation() {
    check(
        r#"
        const kinds = [
            () => class extends Ret { #f = 1; },
            () => class extends Ret { #m() {} },
            () => class extends Ret { get #a() { return 1; } },
            () => class extends Ret { set #a(v) {} },
        ];
        kinds.map((make) => {
            const [A, B] = [make(), make()];
            const o = {};
            new A(o); new B(o);
            return err(() => new A(o)) + ' ' + err(() => new B(o));
        }).join();
        "#,
        ["TypeError TypeError"; 4].join(",").as_str(),
    );
}

#[test]
fn initializers_can_run_another_evaluation() {
    check(
        r#"
        const make = (v, hook) => class extends Ret {
            #a = v; #b = hook(); #c = v + 2; p = 1; #d = v + 3;
            static read(o) { return [o.#a, o.#b, o.#c, o.#d].join(); }
        };
        const o = {};
        const B = make(10, () => 'b');
        const A = make(20, () => { new B(o); return B.read(o); });
        new A(o);
        const p = new Proxy({}, { defineProperty(t, k, d) {
            if (!t.done) { t.done = true; new B(p); }
            return Reflect.defineProperty(t, k, d);
        } });
        const C = make(30, () => 'c');
        new C(p);
        // The initializer adds the same evaluation, so the outer one must fail.
        const q = {};
        let depth = 0;
        const D = make(40, () => { if (depth++ === 0) new D(q); return 'd'; });
        [A.read(o), B.read(o), C.read(p), B.read(p), err(() => new D(q))].join(' ');
        "#,
        "20,10,b,12,13,22,23 10,b,12,13 30,c,32,33 10,b,12,13 TypeError",
    );
}

#[test]
fn works_for_functions_proxies_and_other_objects() {
    check(
        r#"
        const make = (v) => class extends Ret {
            #x = v; static #s = 's' + v;
            static read(o) { return o.#x; }
            static own(o) { return o.#s; }
        };
        const [A, B] = [make(1), make(2)];
        const dict = {};
        for (let i = 0; i < 2000; i++) dict['k' + i] = i;
        const list = [function () {}, new Proxy({}, {}), [1], new Map(), new Date(0), dict];
        const reads = list.map((o) => {
            new A(o); new B(o);
            return [A.read(o), B.read(o), A.read(o)].join('');
        });
        // The constructor holds the static members of the same class.
        new A(A); new B(A);
        reads.push(A.read(A), B.read(A), A.own(A), err(() => B.own(A)));
        [...reads, dict.k1999, Object.keys(dict).length, list[2].length].join();
        "#,
        "121,121,121,121,121,121,1,2,s1,TypeError,1999,2000,1",
    );
}

#[test]
fn frozen_objects_keep_their_members() {
    check(
        r#"
        const make = (v) => class extends Ret {
            #x = v; static read(o) { return o.#x; } static set(o, x) { o.#x = x; }
        };
        const [A, B, C] = [make(1), make(2), make(3)];
        const o = { k: 1 };
        new A(o); new B(o);
        Object.freeze(o);
        A.set(o, 5);
        [A.read(o), B.read(o), err(() => new C(o)), A.read(o), Object.isFrozen(o)].join();
        "#,
        "5,2,TypeError,5,true",
    );
}

#[test]
fn hot_code_and_direct_eval_see_the_right_members() {
    check(
        r#"
        const make = (v) => class extends Ret {
            #x = v;
            static add(o, n) { for (let i = 0; i < n; i++) o.#x = o.#x + 1; return o.#x; }
            static evalRead(o) { return eval('o.#x + "," + (#x in o)'); }
        };
        const [A, B] = [make(0), make(1000000)];
        const o = {}, single = {};
        new A(o); new B(o); new A(single);
        for (let i = 0; i < 300; i++) { A.add(o, 3); B.add(o, 2); A.add(single, 50); }
        const kept = [];
        for (let i = 0; i < 3000; i++) kept.push({ i, o: [i] });
        [A.evalRead(o), B.evalRead(o), A.add(single, 0), err(() => B.add(single, 1))].join();
        "#,
        "900,true,1000600,true,15000,TypeError",
    );
}
