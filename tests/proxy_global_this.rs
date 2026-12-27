//! Bare identifiers must resolve through a `Proxy` that an embedder installs as `globalThis`.

#![allow(clippy::panic, clippy::unwrap_used)]

use ecmar::{EcmaResult, Realm, VmConfig};

const INSTALL: &str = r"
    var target = { log: [] };
    var proxied = new Proxy(target, {
        has: function (t, k) { return Reflect.has(t, k); },
        get: function (t, k, r) { return Reflect.get(t, k, r); },
        set: function (t, k, v) { return Reflect.set(t, k, v); }
    });
";

fn configs() -> [VmConfig; 3] {
    [
        VmConfig::default(),
        VmConfig {
            hot_threshold: u32::MAX,
            baseline_threshold: u32::MAX,
            jit_loop_free_threshold: u32::MAX,
            max_jit_code_bytes: 0,
            ..VmConfig::default()
        },
        VmConfig {
            hot_threshold: 20,
            sync_jit: true,
            ..VmConfig::default()
        },
    ]
}

fn run(source: &str) -> EcmaResult<()> {
    for config in configs() {
        let mut realm = Realm::with_config(config)?;
        realm.eval(INSTALL)?;
        let vm = realm.vm_mut();
        let proxy = vm.get_global("proxied").unwrap();
        vm.set_global("globalThis", proxy);
        realm.eval(source)?;
        let lines: Vec<&str> = realm
            .console_output()
            .iter()
            .map(|entry| entry.message.as_str())
            .collect();
        assert_eq!(lines, vec!["ok"], "{source}");
    }
    Ok(())
}

#[test]
fn accessor_on_the_proxy_target_reads_as_a_bare_global() -> EcmaResult<()> {
    run(r#"
        var n = 0;
        Object.defineProperty(target, "acc", { get: function () { return ++n; }, configurable: true });
        function read() { return acc; }
        var last = 0;
        for (var i = 0; i < 500; i++) { last = read(); }
        console.log(last === 500 && typeof acc === "number" ? "ok" : "bad " + last);
    "#)
}

#[test]
fn bare_write_runs_the_setter_on_the_proxy_target() -> EcmaResult<()> {
    run(r#"
        var seen = 0;
        Object.defineProperty(target, "acc", {
            get: function () { return seen * 2; },
            set: function (v) { seen = v; },
            configurable: true
        });
        function write(v) { "use strict"; acc = v; }
        for (var i = 0; i < 500; i++) { write(i); }
        console.log(seen === 499 && acc === 998 ? "ok" : "bad " + seen);
    "#)
}

#[test]
fn read_only_property_on_the_proxy_target_rejects_a_strict_write() -> EcmaResult<()> {
    run(r#"
        Object.defineProperty(target, "fixed", { value: 1 });
        fixed = 2;
        var err = "none";
        try { (function () { "use strict"; fixed = 3; })(); } catch (e) { err = e.name; }
        console.log(fixed === 1 && err === "TypeError" ? "ok" : "bad " + fixed + err);
    "#)
}

#[test]
fn missing_names_still_throw_and_a_removed_property_is_gone() -> EcmaResult<()> {
    run(r#"
        target.temp = 1;
        var before = typeof temp;
        delete target.temp;
        var err = "none";
        try { temp; } catch (e) { err = e.name; }
        console.log(before === "number" && typeof temp === "undefined" && err === "ReferenceError"
            ? "ok" : "bad " + before + err);
    "#)
}

#[test]
fn trap_errors_reach_the_reader() -> EcmaResult<()> {
    run(r#"
        Object.defineProperty(target, "boom", { get: function () { throw new RangeError("x"); } });
        var err = "none";
        try { boom; } catch (e) { err = e.name; }
        console.log(err === "RangeError" ? "ok" : "bad " + err);
    "#)
}
