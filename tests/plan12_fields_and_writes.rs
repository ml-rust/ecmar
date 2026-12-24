//! Integration tests for Plan 12 Item A (class fields and strict writes).

use ecmar::{EcmaResult, Realm, VmConfig};

const FIELDS_JS: &str = include_str!("../.agents/prep/12-repro/fields.js");
const RO_WRITE_JS: &str = include_str!("../.agents/prep/12-repro/ro-write.js");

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
