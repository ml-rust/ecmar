//! Integration tests for Plan 12 Item A (class fields and strict writes).

#![allow(clippy::panic, clippy::unwrap_used)]

use ecmar::{EcmaResult, Realm, VmConfig};

const FIELDS_JS: &str = r#"function T(n,f){var r;try{r=f();}catch(e){r='!'+e.name;}console.log(n+' = '+r);}
T('strict set getter-only own',()=>{'use strict';var o={get a(){return 1;}};o.a=2;return 'no throw';});
T('strict set getter-only inherited cold',()=>{'use strict';var o=Object.create({get a(){return 1;}});o.a=2;return 'no throw '+Object.keys(o);});
T('strict class getter only',()=>{class A{get x(){return 1;}s(){this.x=2;}}new A().s();return 'no throw';});
T('field over setter',()=>{class A{set v(x){this.k=x;}}class B extends A{v=1;}return Object.keys(new B).join();});
T('field over getter',()=>{class A{get v(){return 5;}}class B extends A{v=1;}var b=new B;return b.v+Object.keys(b).join();});
T('field own accessor',()=>{class A{v=1;get v(){return 9;}}return new A().v;});
T('field frozen proto',()=>{class A{}Object.freeze(Object.assign(A.prototype,{v:0}));class B extends A{v=1;}return new B().v;});
T('computed field',()=>{var k='q';class A{set q(x){this.z=1;}}class B extends A{[k]=2;}return Object.keys(new B).join();});
T('static field',()=>{class A{static set v(x){this.k=1;}}class B extends A{static v=1;}return Object.getOwnPropertyNames(B).includes('v');});
T('field no init',()=>{class A{set v(x){this.k=1;}}class B extends A{v;}return Object.getOwnPropertyNames(new B).join();});
T('sloppy getter-only',()=>{var o=Object.create({get a(){return 1;}});o.a=2;return o.a+Object.keys(o).join();});
"#;

const RO_WRITE_JS: &str = r#"function w(o,v){'use strict';try{o.a=v;}catch(e){return e.name;}return Object.prototype.hasOwnProperty.call(o,'a');}
function T(n,mkp,change){var p=mkp(),r=[];for(var i=0;i<30;i++)w(Object.create(p),i);change(p);for(i=0;i<3;i++)r.push(w(Object.create(p),i));console.log(n,r.join());}
var plain=()=>({a:1}),none=()=>({}),two=()=>Object.create({a:1}),R={value:1,writable:false,configurable:true};
console.log('cold',w(Object.create(Object.freeze({a:1})),1));
T('readonly after hot',plain,p=>Object.defineProperty(p,'a',R));
T('new readonly after hot',none,p=>Object.defineProperty(p,'a',R));
T('freeze after hot',plain,p=>Object.freeze(p));
T('freeze grandparent',two,p=>Object.freeze(Object.getPrototypeOf(p)));
T('readonly grandparent',two,p=>Object.defineProperty(Object.getPrototypeOf(p),'a',R));
T('setter after hot',none,p=>Object.defineProperty(p,'a',{set(v){},configurable:true}));
T('getter only after hot',none,p=>Object.defineProperty(p,'a',{get(){return 1;},configurable:true}));
T('setter grandparent',()=>Object.create({}),p=>Object.defineProperty(Object.getPrototypeOf(p),'a',{set(v){},configurable:true}));
T('setproto to readonly',none,p=>Object.setPrototypeOf(p,Object.freeze({a:1})));
T('setproto to setter',none,p=>Object.setPrototypeOf(p,{set a(v){}}));
T('proxy proto',none,p=>Object.setPrototypeOf(p,new Proxy({},{set(){return false;}})));
T('shared proto swap',none,p=>{});
(function(){var p1={},p2=Object.freeze({a:1});for(var i=0;i<30;i++)w(Object.create(p1),i);console.log('other proto readonly',w(Object.create(p2),1),w(Object.create(p1),1));})();
(function(){class A{constructor(){this.v=1;}}for(var i=0;i<30;i++)new A;Object.defineProperty(A.prototype,'v',{set(x){this.k=x;},configurable:true});var o=new A;console.log('ctor field',Object.keys(o).join());})();
(function(){class A{v=1;}for(var i=0;i<30;i++)new A;Object.defineProperty(A.prototype,'v',{set(x){this.k=x;},configurable:true});var o=new A;console.log('class field',Object.keys(o).join());})();
(function(){function g(){return {v:1};}for(var i=0;i<30;i++)g();Object.defineProperty(Object.prototype,'v',{set(x){this.k=x;},configurable:true});console.log('literal',Object.keys(g()).join());delete Object.prototype.v;})();
(function(){function g(a){a[a.length]=1;return a.length;}for(var i=0;i<30;i++)g([]);Object.defineProperty(Array.prototype,0,{set(x){},configurable:true});console.log('array index setter',g([]));delete Array.prototype[0];})();
"#;

const FIELDS_JS_EXPECTED: &str = "\
strict set getter-only own = !TypeError
strict set getter-only inherited cold = !TypeError
strict class getter only = !TypeError
field over setter = v
field over getter = 1v
field own accessor = 1
field frozen proto = 1
computed field = q
static field = true
field no init = v
sloppy getter-only = 1";

const RO_WRITE_JS_EXPECTED: &str = "\
cold TypeError
readonly after hot TypeError,TypeError,TypeError
new readonly after hot TypeError,TypeError,TypeError
freeze after hot TypeError,TypeError,TypeError
freeze grandparent TypeError,TypeError,TypeError
readonly grandparent TypeError,TypeError,TypeError
setter after hot false,false,false
getter only after hot TypeError,TypeError,TypeError
setter grandparent false,false,false
setproto to readonly TypeError,TypeError,TypeError
setproto to setter false,false,false
proxy proto TypeError,TypeError,TypeError
shared proto swap true,true,true
other proto readonly TypeError true
ctor field k
class field v
literal v
array index setter 0";

fn run_console(source: &str, config: VmConfig, jit_enabled: bool) -> EcmaResult<String> {
    let mut realm = Realm::with_config(config)?;
    if !jit_enabled {
        realm.set_jit_enabled(false);
    }
    realm.eval(source)?;
    let lines: Vec<&str> = realm
        .console_output()
        .iter()
        .map(|entry| entry.message.as_str())
        .collect();
    Ok(lines.join("\n"))
}

fn run_value(source: &str, config: VmConfig, jit_enabled: bool) -> EcmaResult<String> {
    let mut realm = Realm::with_config(config)?;
    if !jit_enabled {
        realm.set_jit_enabled(false);
    }
    let value = realm.eval(source)?;
    Ok(realm.format_value(value))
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
        ("default_jit", VmConfig::default(), true),
        (
            "sync",
            VmConfig {
                hot_threshold: 20,
                sync_jit: true,
                ..VmConfig::default()
            },
            true,
        ),
        (
            "nobase_sync",
            VmConfig {
                hot_threshold: 20,
                baseline_threshold: u32::MAX,
                sync_jit: true,
                ..VmConfig::default()
            },
            true,
        ),
    ]
}

fn assert_all_modes_value(name: &str, source: &str, expected: &str) {
    for (mode, cfg, jit_enabled) in modes() {
        let got = run_value(source, cfg, jit_enabled)
            .unwrap_or_else(|e| panic!("{name} [{mode}] errored: {e:?}"));
        assert_eq!(got, expected, "{name} [{mode}]");
    }
}

#[test]
fn repro_fields_js_all_modes() {
    for (mode, cfg, jit_enabled) in modes() {
        let got = run_console(FIELDS_JS, cfg, jit_enabled)
            .unwrap_or_else(|e| panic!("fields.js [{mode}] errored: {e:?}"));
        assert_eq!(got, FIELDS_JS_EXPECTED, "fields.js [{mode}]");
    }
}

#[test]
fn repro_ro_write_js_all_modes() {
    for (mode, cfg, jit_enabled) in modes() {
        let got = run_console(RO_WRITE_JS, cfg, jit_enabled)
            .unwrap_or_else(|e| panic!("ro-write.js [{mode}] errored: {e:?}"));
        assert_eq!(got, RO_WRITE_JS_EXPECTED, "ro-write.js [{mode}]");
    }
}

#[test]
fn class_field_on_proxy_from_super() {
    let src = r#"
        (function () {
            var log = [];
            class Base {
                constructor(retFalse) {
                    return new Proxy({}, {
                        defineProperty(target, key, desc) {
                            log.push(
                                String(key) + ":" + desc.value + ":" +
                                desc.writable + ":" + desc.enumerable + ":" + desc.configurable
                            );
                            if (retFalse) return false;
                            return Object.defineProperty(target, key, desc);
                        }
                    });
                }
            }
            var comp = 'c';
            class Sub extends Base {
                a = 42;
                [comp] = 7;
                u;
            }
            var ok = new Sub(false);
            var err = 'none';
            try {
                new Sub(true);
            } catch (e) {
                err = e.name;
            }
            return log.slice(0, 3).join('|') + '|' + ok.a + ok.c + (ok.u === undefined) + '|' + err;
        })();
    "#;
    assert_all_modes_value(
        "class_field_on_proxy_from_super",
        src,
        "a:42:true:true:true|c:7:true:true:true|u:undefined:true:true:true|427true|TypeError",
    );
}

#[test]
fn class_field_over_own_non_configurable_and_configurable_accessor() {
    let src = r#"
        (function () {
            class BaseNonCfg {
                constructor() {
                    Object.defineProperty(this, 'x', {
                        value: 1,
                        writable: false,
                        enumerable: true,
                        configurable: false
                    });
                }
            }
            class SubNonCfg extends BaseNonCfg {
                x = 2;
            }
            var errNonCfg = 'none';
            try {
                new SubNonCfg();
            } catch (e) {
                errNonCfg = e.name;
            }

            class BaseAcc {
                constructor() {
                    Object.defineProperty(this, 'x', {
                        get() { return 99; },
                        set() { throw new Error('setter called'); },
                        enumerable: false,
                        configurable: true
                    });
                }
            }
            class SubAcc extends BaseAcc {
                x = 5;
            }
            var o = new SubAcc();
            var d = Object.getOwnPropertyDescriptor(o, 'x');

            class BaseFrozen {
                constructor() {
                    Object.preventExtensions(this);
                }
            }
            class SubFrozen extends BaseFrozen {
                y = 1;
            }
            var errExt = 'none';
            try {
                new SubFrozen();
            } catch (e) {
                errExt = e.name;
            }

            return [
                errNonCfg,
                d.value,
                d.writable,
                d.enumerable,
                d.configurable,
                errExt
            ].join(',');
        })();
    "#;
    assert_all_modes_value(
        "class_field_over_own_non_configurable_and_configurable_accessor",
        src,
        "TypeError,5,true,true,true,TypeError",
    );
}

#[test]
fn object_assign_reflect_set_and_array_methods_getter_only() {
    let src = r#"
        (function () {
            function catchName(fn) {
                try {
                    fn();
                    return 'ok';
                } catch (e) {
                    return e.name;
                }
            }

            var grand = {};
            Object.defineProperty(grand, 'a', { get() { return 1; }, configurable: true });
            var parent = Object.create(grand);
            var target = Object.create(parent);

            var assignErr = catchName(() => Object.assign(target, { a: 2 }));
            var assignOwn = Object.prototype.hasOwnProperty.call(target, 'a');
            var reflectOk = Reflect.set(target, 'a', 2);
            var reflectOwn = Object.prototype.hasOwnProperty.call(target, 'a');

            Object.defineProperty(Array.prototype, 0, { get() { return 10; }, configurable: true });
            var pushErr = catchName(() => [].push(1));
            var fillErr = catchName(() => [1].fill(2));
            var holeFillErr = catchName(() => Array(1).fill(2));
            var revErr = catchName(() => [ , 2].reverse());
            var copyErr = catchName(() => [1, 2].copyWithin(0, 1));
            delete Array.prototype[0];

            return [
                assignErr,
                assignOwn,
                reflectOk,
                reflectOwn,
                pushErr,
                fillErr,
                holeFillErr,
                revErr,
                copyErr
            ].join(',');
        })();
    "#;
    assert_all_modes_value(
        "object_assign_reflect_set_and_array_methods_getter_only",
        src,
        "TypeError,false,false,false,TypeError,ok,TypeError,TypeError,ok",
    );
}

#[test]
fn hot_class_fields_transition_ic_ignores_later_proto_setter() {
    let src = r#"
        (function () {
            class Box {
                a = 1;
                b = 2;
                c = 3;
            }
            var sum = 0;
            for (var i = 0; i < 60; i++) {
                var o = new Box();
                sum += o.a + o.b + o.c;
            }
            var setterCalls = 0;
            Object.defineProperty(Box.prototype, 'b', {
                set(v) { setterCalls += v; this.bad = v; },
                configurable: true
            });
            Object.defineProperty(Box.prototype, 'c', {
                get() { return 99; },
                configurable: true
            });
            var last;
            for (var j = 0; j < 20; j++) {
                last = new Box();
            }
            return [
                sum,
                setterCalls,
                last.a,
                last.b,
                last.c,
                Object.keys(last).join('')
            ].join(',');
        })();
    "#;
    assert_all_modes_value(
        "hot_class_fields_transition_ic_ignores_later_proto_setter",
        src,
        "360,0,1,2,3,abc",
    );
}
