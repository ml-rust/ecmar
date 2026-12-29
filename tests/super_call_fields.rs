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

#[derive(Clone, Copy, Debug)]
enum Mode {
    Interpreter,
    #[cfg(feature = "jit")]
    DefaultJit,
    #[cfg(feature = "jit")]
    SyncBaseline,
    #[cfg(feature = "jit")]
    SyncTier2,
    #[cfg(feature = "jit")]
    NoBaselineTier2,
}

impl Mode {
    #[cfg(feature = "jit")]
    const ALL: [Self; 5] = [
        Self::Interpreter,
        Self::DefaultJit,
        Self::SyncBaseline,
        Self::SyncTier2,
        Self::NoBaselineTier2,
    ];

    #[cfg(not(feature = "jit"))]
    const ALL: [Self; 1] = [Self::Interpreter];
}

fn run_and_capture(mode: Mode, source: &str) -> String {
    let config = match mode {
        Mode::Interpreter => VmConfig::default(),
        #[cfg(feature = "jit")]
        Mode::DefaultJit => VmConfig {
            baseline_threshold: 8,
            hot_threshold: 50,
            sync_jit: false,
            ..VmConfig::default()
        },
        #[cfg(feature = "jit")]
        Mode::SyncBaseline => VmConfig {
            baseline_threshold: 8,
            hot_threshold: u32::MAX,
            sync_jit: true,
            ..VmConfig::default()
        },
        #[cfg(feature = "jit")]
        Mode::SyncTier2 => VmConfig {
            baseline_threshold: 8,
            hot_threshold: 8,
            sync_jit: true,
            sync_tier2_budget_ns_per_sec: u64::MAX,
            ..VmConfig::default()
        },
        #[cfg(feature = "jit")]
        Mode::NoBaselineTier2 => VmConfig {
            baseline_threshold: u32::MAX,
            hot_threshold: 8,
            sync_jit: true,
            sync_tier2_budget_ns_per_sec: u64::MAX,
            ..VmConfig::default()
        },
    };
    let mut realm = Realm::with_config(config).unwrap();
    if matches!(mode, Mode::Interpreter) {
        realm.set_jit_enabled(false);
    }
    realm.eval(source).unwrap();
    realm
        .console_output()
        .iter()
        .map(|entry| entry.message.as_str())
        .collect::<Vec<_>>()
        .join("\n")
}

const SUP_JS: &str = r#"var log=(typeof print==='function')?print:console.log;
function T(n,f){var a;try{for(var i=0;i<120;i++)a=f(i);a=JSON.stringify(a)}catch(e){a=e.name}log(n+' '+a)}
class B{constructor(...a){this.n=a.length;this.nt=new.target.name}hi(){return 'hi'+this.n}}
T('arrow',()=>{class C extends B{x=1;y=this.x+this.hi();constructor(){(()=>super(1))()}}return new C});
T('eval',()=>{class C extends B{x=1;#p=5;constructor(){eval('super(1,2)')}g(){return this.#p}}var c=new C;return [c,c.g()]});
T('eval2',()=>{class C extends B{x=1;constructor(){eval('var z=()=>super(1);z();z=0')}}return new C});
T('evalthis',()=>{class C extends B{x=1;constructor(){try{eval('this')}catch(e){var n=e.name}super();this.q=n}}return new C});
T('evalarrthis',()=>{class C extends B{x=1;constructor(){var f=eval('()=>this');super();this.q=f()===this}}return new C});
T('nosuper',()=>{class C extends B{x=1;constructor(){(()=>{})()}}return new C});
T('retobj',()=>{class C extends B{x=1;constructor(){(()=>{})();return {r:1}}}return new C});
T('retprim',()=>{class C extends B{x=1;constructor(){super();return 1}}return new C});
T('retundefarrow',()=>{class C extends B{constructor(){var a=(()=>undefined)();super();this.a=typeof a}}return new C});
T('innerfn',()=>{class C extends B{x=1;constructor(){function k(){}k();(function(){return})();super()}}return new C});
T('deep',()=>{class C extends B{x=1;constructor(){(()=>{(()=>{(()=>super(1,2,3))()})()})()}}class D extends C{x=this.x+1;z=3;constructor(){(()=>super())()}}class E extends D{w=this.z}return new E});
T('nested',()=>{class C extends B{x=1;constructor(){class I extends B{y=2;constructor(){(()=>super(9,9))()}}var i=new I;(()=>super())();this.i=i}}return new C});
T('fieldarrow',()=>{class C extends B{f=()=>this.n;constructor(){(()=>super(1,2))()}}return new C().f()});
T('fieldsuper',()=>{class C extends B{h=super.hi();constructor(){(()=>super(1,2))()}}return new C().h});
T('fieldnt',()=>{class C extends B{h=typeof new.target;constructor(){(()=>super())()}}return new C().h});
T('fieldevl',()=>{class C extends B{h=eval('this.n+1');constructor(){(()=>super(1))()}}return new C().h});
T('fieldargs',()=>{try{return eval('class C extends B{h=arguments}')}catch(e){return e.name}});
T('names',()=>{class C extends B{f=function(){};g=()=>1;['h'+1]=function(){};#m(){}n2(){return this.#m.name}constructor(){(()=>super())()}}var c=new C;return [c.f.name,c.g.name,c.h1.name,c.n2()]});
T('throwfield',()=>{class C extends B{x=(()=>{throw new RangeError('f')})();constructor(){try{(()=>super())()}catch(e){this.e=e.name}}}return new C});
T('accpriv',()=>{class C extends B{get #a(){return 4}set #a(v){this.v=v}static has(o){return #a in o}constructor(){(()=>super())();this.#a=3;this.z=this.#a}}var c=new C;return [c,C.has(c),C.has({})]});
T('dbl',()=>{class C extends B{x=1;constructor(){var f=()=>super();f();try{f()}catch(e){this.e=e.name}}}return new C});
T('param',()=>{class C extends B{x=1;constructor(a=super(),b=this.x){this.b=b}}return new C});
T('async',()=>{class C extends B{x=1;constructor(){(async()=>{super()})()}}return new C});
T('gen',()=>{class C extends B{x=1;constructor(){for(var a of [1])(()=>super(a))()}}return new C});
T('null',()=>{class C extends null{x=1;constructor(){(()=>super())()}}return new C});
T('nat',()=>{class C extends Array{x=1;constructor(){(()=>super(3))()}}var c=new C;return [c.length,c.x]});
T('fnexpr',()=>{var C=class extends B{x=C?1:0;constructor(){(()=>super())()}};return new C});
T('selfname',()=>{class C extends B{x=C.q;static q=8;constructor(){(()=>super())()}}return new C});
T('closure',()=>{var r=[];for(let i=0;i<3;i++){class C extends B{x=i;constructor(){(()=>super())()}}r.push(C)}return r.map(c=>new c().x)});
T('refl',()=>{class C extends B{x=1;constructor(){(()=>super())()}}class Z{}return Reflect.construct(C,[],Z)});
T('stack',()=>{class C extends B{x=new Error('q').message;constructor(){(()=>super())()}}return new C});
T('stat',()=>{class C extends B{static #c=0;id=++C.#c;constructor(){(()=>super())()}}return [new C,new C]});
T('objm',()=>{class C extends B{x=1;constructor(){var o={f:()=>super()};o.f()}}return new C});"#;

const SUP_EXPECTED: &str = r##"arrow {"n":1,"nt":"C","x":1,"y":"1hi1"}
eval [{"n":2,"nt":"C","x":1},5]
eval2 {"n":1,"nt":"C","x":1}
evalthis {"n":0,"nt":"C","x":1,"q":"ReferenceError"}
evalarrthis {"n":0,"nt":"C","x":1,"q":true}
nosuper ReferenceError
retobj {"r":1}
retprim TypeError
retundefarrow {"n":0,"nt":"C","a":"undefined"}
innerfn {"n":0,"nt":"C","x":1}
deep {"n":3,"nt":"E","x":2,"z":3,"w":3}
nested {"n":0,"nt":"C","x":1,"i":{"n":2,"nt":"I","y":2}}
fieldarrow 2
fieldsuper "hi2"
fieldnt "undefined"
fieldevl 2
fieldargs "SyntaxError"
names ["f","g","h1","#m"]
throwfield {"n":0,"nt":"C","e":"RangeError"}
accpriv [{"n":0,"nt":"C","v":3,"z":4},true,false]
dbl {"n":0,"nt":"C","x":1,"e":"ReferenceError"}
param {"n":0,"nt":"C","x":1,"b":1}
async {"n":0,"nt":"C","x":1}
gen {"n":1,"nt":"C","x":1}
null TypeError
nat [3,1]
fnexpr {"n":0,"nt":"C","x":1}
selfname {"n":0,"nt":"C","x":8}
closure [0,1,2]
refl {"n":0,"nt":"Z","x":1}
stack {"n":0,"nt":"C","x":"q"}
stat [{"n":0,"nt":"C","id":1},{"n":0,"nt":"C","id":2}]
objm {"n":0,"nt":"C","x":1}"##;

#[test]
fn sup_repro_matches_node() {
    for mode in Mode::ALL {
        let actual = run_and_capture(mode, SUP_JS);
        assert_eq!(actual, SUP_EXPECTED, "mode {mode:?}");
    }
}
