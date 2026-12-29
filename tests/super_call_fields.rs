//! `super()` initializes the instance members wherever the constructor calls it from.

#![allow(clippy::panic, clippy::unwrap_used)]

use ecmar::{Realm, VmConfig};

/// Runs each `(body, expected)` as a function body, where `B` is a base class.
fn check_bodies(cases: &[(&str, &str)]) {
    for (body, expected) in cases {
        let src = format!(
            "class B {{ constructor(...a) {{ this.n = a.length; }} }}
             (function () {{ {body} }})()"
        );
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
            let v = realm
                .eval(&src)
                .unwrap_or_else(|e| panic!("config {i}: {body}: {e}"));
            assert_eq!(realm.format_value(v), *expected, "config {i}: {body}");
        }
    }
}

#[test]
fn every_place_of_the_call_initializes_members() {
    for call in [
        "constructor() { super(); }",
        "constructor() { (() => super())(); }",
        "constructor() { (() => { super(); })(); }",
        "constructor() { (() => super(...[]))(); }",
        "constructor() { (() => () => super())()(); }",
        "constructor(p = super()) {}",
        "constructor(p = (() => super())()) {}",
        "constructor() { eval('super()'); }",
        "constructor() { eval('(() => super())()'); }",
        "constructor() { (() => eval('super()'))(); }",
        "constructor() { eval('eval(\"super()\")'); }",
        "constructor(p = eval('super()')) {}",
    ] {
        check_bodies(&[(
            &format!(
                "let k = 0;
                 class C extends B {{
                   x = 1; y = this.x + 1; #p = 3; [(k++, 'z')] = 4; f = () => this.x;
                   #m() {{ return this.#p; }}
                   {call}
                   all() {{ return [this.x, this.y, this.#p, this.#m(), this.z, this.f(), this.n, k].join(); }}
                 }}
                 return new C().all();"
            ),
            "1,2,3,3,4,1,0,1",
        )]);
    }
}

#[test]
fn members_are_ready_right_after_the_call() {
    check_bodies(&[
        (
            "let l = [];
             class C extends B {
               x = l.push('x'); y = l.push('y');
               constructor() { let f = () => { l.push('a'); super(); l.push('b'); }; f(); }
             }
             new C(); return l.join();",
            "a,x,y,b",
        ),
        (
            "class C extends B { x = 1; constructor() { let r = (() => { super(); return this.x; })(); this.r = r; } }
             return new C().r;",
            "1",
        ),
        (
            "class C extends B { x = 1; constructor() { let r = eval('super(); this.x + 1'); this.r = r; } }
             return new C().r;",
            "2",
        ),
        (
            "class C extends B { x = 4; constructor() { let f = () => this.x; eval('super()'); let r = f(); this.r = r; } }
             return new C().r;",
            "4",
        ),
        (
            "class C extends B { x = 4; constructor() { (() => super())(); let r = eval('this.x'); this.r = r; } }
             return new C().r;",
            "4",
        ),
        (
            "class C extends B { x = 1; constructor() { try { (() => super())(); } finally { this.z = this.x; } } }
             return new C().z;",
            "1",
        ),
    ]);
}

#[test]
fn a_second_call_does_not_initialize_again() {
    for (first, second) in [
        ("f()", "f()"),
        ("eval('super()')", "eval('super()')"),
        ("super()", "eval('super()')"),
        ("eval('super()')", "f()"),
    ] {
        check_bodies(&[(
            &format!(
                "let k = 0;
                 class C extends B {{
                   x = k++;
                   constructor() {{
                     let f = () => super();
                     {first};
                     try {{ {second}; }} catch (e) {{ this.e = e.name; }}
                   }}
                 }}
                 let c = new C(); return [c.x, c.e, k].join();"
            ),
            "0,ReferenceError,1",
        )]);
    }
}

#[test]
fn private_members_belong_to_the_running_class_evaluation() {
    check_bodies(&[
        (
            "let mk = () => class C extends B {
               #p = 3; constructor() { (() => super())(); } static r(o) { return o.#p; }
             };
             let A = mk(), D = mk(), e;
             try { A.r(new D()); } catch (x) { e = x.name; }
             return A.r(new A()) + e;",
            "3TypeError",
        ),
        (
            "let o = {}, e;
             class R { constructor() { return o; } }
             class C extends R { #p = 3; constructor() { (() => super())(); } static r(o) { return o.#p; } }
             new C();
             try { new C(); } catch (x) { e = x.name; }
             return C.r(o) + e;",
            "3TypeError",
        ),
    ]);
}

#[test]
fn code_without_a_result_before_super_does_not_throw() {
    check_bodies(&[
        (
            "let l = [];
             class C extends B { x = 1; constructor() { (() => { l.push(1); })(); eval('1; undefined'); super(); } }
             return new C().x + l.length;",
            "2",
        ),
        (
            "class C extends B { constructor() { (() => {})(); } }
             try { new C(); } catch (e) { return e.name; }",
            "ReferenceError",
        ),
    ]);
}

#[test]
fn hot_constructors() {
    check_bodies(&[(
        "class C extends B { x = 1; #p = 2; constructor() { (() => { super(); })(); } g() { return this.#p; } }
         let s = 0;
         for (let i = 0; i < 3000; i++) { let c = new C(); s += c.x + c.g(); }
         return s;",
        "9000",
    )]);
}
