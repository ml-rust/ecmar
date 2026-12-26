//! Plan 22 Item A2 & A3 — Sloppy-mode mapped `arguments` parameter linking
//! and `arguments[i]` out-of-bounds lookup on `Object.prototype`.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::{EcmaResult, Realm, VmConfig};

fn eval_with_config(src: &str, config: VmConfig) -> EcmaResult<String> {
    let mut realm = Realm::with_config(config)?;
    let val = realm.eval(src)?;
    Ok(realm.format_value(val))
}

fn configs() -> [(&'static str, VmConfig); 3] {
    [
        (
            "interp",
            VmConfig {
                hot_threshold: u32::MAX,
                baseline_threshold: u32::MAX,
                ..VmConfig::default()
            },
        ),
        (
            "baseline",
            VmConfig {
                hot_threshold: u32::MAX,
                baseline_threshold: 1,
                sync_jit: true,
                ..VmConfig::default()
            },
        ),
        (
            "cranelift",
            VmConfig {
                hot_threshold: 1,
                baseline_threshold: u32::MAX,
                jit_loop_free_threshold: 1,
                sync_jit: true,
                ..VmConfig::default()
            },
        ),
    ]
}

#[test]
fn sloppy_mapped_arguments_linking() -> EcmaResult<()> {
    let src = r#"
        (function() {
            function tgt() {
                return arguments.length + ":" + [].slice.call(arguments).join();
            }
            function sloppy(a, b) {
                a = 9;
                return arguments[0] + "," + arguments.length + "," + arguments[1];
            }
            function strict(a, b) {
                "use strict";
                a = 9;
                return arguments[0] + "," + arguments.length + "," + arguments[1];
            }
            function wr(a) {
                arguments[0] = 7;
                return a;
            }
            function wrs(a) {
                "use strict";
                arguments[0] = 7;
                return a + "," + arguments[0];
            }
            function inc(a) {
                arguments[0]++;
                return a + arguments[0];
            }
            function del(a) {
                delete arguments[0];
                a = 3;
                return String(arguments[0]) + arguments.length;
            }
            function apa(a, b) {
                a = "x";
                return tgt.apply(this, arguments);
            }
            function apd(a = 3, b) {
                a = 4;
                return tgt.apply(this, arguments);
            }
            function arrow(a) {
                var f = () => arguments[0];
                a = 8;
                return f();
            }
            function ev(a) {
                eval("a=5");
                return arguments[0];
            }
            function tr(a) {
                try {
                    throw a;
                } catch (e) {
                    a = e + 1;
                    return arguments[0];
                }
            }
            function dup(a, a) {
                a = 42;
                return arguments[0] + "," + arguments[1];
            }
            return [
                sloppy(),
                sloppy(1),
                sloppy(1, 2),
                strict(1, 2),
                wr(),
                wr(1),
                wrs(1),
                inc(1),
                del(1, 2),
                apa(1, 2),
                apd(1, 2),
                arrow(),
                arrow(1),
                ev(),
                ev(1),
                tr(),
                tr(1),
                dup(10, 20),
            ].join("|");
        })()
    "#;
    let expected = [
        "undefined,0,undefined",
        "9,1,undefined",
        "9,2,2",
        "1,2,2",
        "",
        "7",
        "1,7",
        "4",
        "undefined2",
        "2:x,2",
        "2:1,2",
        "",
        "8",
        "",
        "5",
        "",
        "2",
        "10,42",
    ]
    .join("|");
    for (name, cfg) in configs() {
        let out = eval_with_config(src, cfg)?;
        assert_eq!(out, expected, "mode={name}");
    }
    Ok(())
}

#[test]
fn arguments_past_end_reads_object_prototype() -> EcmaResult<()> {
    let src = r#"
        (function() {
            function rep(f) {
                var r;
                for (var i = 0; i < 400; i++) r = f();
                return r;
            }
            function past(a) {
                return arguments[2];
            }
            var before = rep(function() { return past(1); });
            Object.prototype[2] = "PROTO";
            var during = rep(function() { return past(1); });
            delete Object.prototype[2];
            var after = rep(function() { return past(1); });
            return [String(before), String(during), String(after)].join(",");
        })()
    "#;
    for (name, cfg) in configs() {
        let out = eval_with_config(src, cfg)?;
        assert_eq!(out, "undefined,PROTO,undefined", "mode={name}");
    }
    Ok(())
}

fn all_jit_modes() -> [(&'static str, VmConfig); 5] {
    [
        ("default", VmConfig::default()),
        (
            "nojit",
            VmConfig {
                hot_threshold: u32::MAX,
                baseline_threshold: u32::MAX,
                jit_loop_free_threshold: u32::MAX,
                max_jit_code_bytes: 0,
                ..VmConfig::default()
            },
        ),
        (
            "base",
            VmConfig {
                hot_threshold: u32::MAX,
                baseline_threshold: 1,
                sync_jit: true,
                ..VmConfig::default()
            },
        ),
        (
            "sync",
            VmConfig {
                sync_jit: true,
                ..VmConfig::default()
            },
        ),
        (
            "nobase",
            VmConfig {
                hot_threshold: 1,
                baseline_threshold: u32::MAX,
                jit_loop_free_threshold: 1,
                sync_jit: true,
                ..VmConfig::default()
            },
        ),
    ]
}

#[test]
fn reflect_set_on_mapped_arguments() -> EcmaResult<()> {
    let src = r#"
        (function() {
            function rep(f) {
                var r;
                for (var i = 0; i < 200; i++) r = f(1, 2, 3);
                return r;
            }
            function basic(a) {
                var ok1 = Reflect.set(arguments, '0', 5);
                var after1 = a;
                var other = {};
                var ok2 = Reflect.set(arguments, '0', 6, other);
                return [ok1, after1, ok2, a, arguments[0], other[0]].join(',');
            }
            function strictMode(a) {
                'use strict';
                var ok = Reflect.set(arguments, '0', 7);
                return [ok, a, arguments[0]].join(',');
            }
            function deletedArg(a) {
                delete arguments[0];
                var ok = Reflect.set(arguments, '0', 5);
                return [ok, a, arguments[0]].join(',');
            }
            function readonlyArg(a) {
                Object.defineProperty(arguments, '0', { writable: false });
                var ok = Reflect.set(arguments, '0', 5);
                return [ok, a, arguments[0]].join(',');
            }
            function frozenArgs(a) {
                Object.freeze(arguments);
                var ok = Reflect.set(arguments, '0', 5);
                return [ok, a, arguments[0]].join(',');
            }
            function accessorArg(a) {
                Object.defineProperty(arguments, '0', { get() { return 99; } });
                var ok = Reflect.set(arguments, '0', 5);
                return [ok, a, arguments[0]].join(',');
            }
            function proxyReceiver(a) {
                var ok = Reflect.set(arguments, '0', 8, new Proxy(arguments, {}));
                return [ok, a, arguments[0]].join(',');
            }
            return [
                rep(basic),
                rep(strictMode),
                rep(deletedArg),
                rep(readonlyArg),
                rep(frozenArgs),
                rep(accessorArg),
                rep(proxyReceiver),
            ].join('|');
        })()
    "#;
    let expected = [
        "true,5,true,5,5,6",
        "true,1,7",
        "true,1,5",
        "false,1,1",
        "false,1,1",
        "false,1,99",
        "true,8,8",
    ]
    .join("|");
    for (name, cfg) in all_jit_modes() {
        let out = eval_with_config(src, cfg)?;
        assert_eq!(out, expected, "mode={name}");
    }
    Ok(())
}
