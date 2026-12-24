//! Regression tests for closure-aliasing guards in property and private accessor ICs.

#![allow(clippy::panic, clippy::unwrap_used)]

use ecmar::{EcmaResult, Realm, VmConfig, VmStats};

fn run_with_stats(
    source: &str,
    config: VmConfig,
    jit_enabled: bool,
) -> EcmaResult<(String, VmStats)> {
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
    Ok((lines.join("\n"), realm.stats()))
}

fn modes() -> [(&'static str, VmConfig, bool); 4] {
    [
        (
            "interp",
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
                hot_threshold: 50,
                jit_loop_free_threshold: 50,
                sync_jit: true,
                ..VmConfig::default()
            },
            true,
        ),
        (
            "nobase_sync",
            VmConfig {
                hot_threshold: 50,
                jit_loop_free_threshold: 50,
                baseline_threshold: u32::MAX,
                sync_jit: true,
                ..VmConfig::default()
            },
            true,
        ),
    ]
}

fn assert_all_modes(source: &str, expected: &str) {
    for (name, config, jit_enabled) in modes() {
        let (got, _) = run_with_stats(source, config, jit_enabled)
            .unwrap_or_else(|err| panic!("mode {name} failed: {err:?}"));
        assert_eq!(got, expected, "mode {name} mismatch");
    }
}

#[test]
fn accessor_factory_copies_do_not_alias_closures() {
    let src = r#"
function makeCopy(tag) {
    class C {
        #x = tag;
        get pubGet() { return tag + ":" + this.#x; }
        set pubSet(v) { this.#x = tag + ":" + v; }
        get pubBoth() { return this.#x; }
        set pubBoth(v) { this.#x = tag + "+" + v; }
        get #privGet() { return tag + ":g:" + this.#x; }
        set #privSet(v) { this.#x = tag + ":s:" + v; }
        get #privBoth() { return tag + ":b:" + this.#x; }
        set #privBoth(v) { this.#x = tag + ":B:" + v; }
        pubMethod() { return tag + ":m:" + this.#x; }
        #privMethod() { return tag + ":pm:" + this.#x; }
        readPrivGet() { return this.#privGet; }
        writePrivSet(v) { this.#privSet = v; }
        readPrivBoth() { return this.#privBoth; }
        writePrivBoth(v) { this.#privBoth = v; }
        callPrivMethod() { return this.#privMethod(); }
        raw() { return this.#x; }
    }
    const own = {
        val: tag,
        get g() { return tag + ":og:" + this.val; },
        set s(v) { this.val = tag + ":os:" + v; },
    };
    return { inst: new C(), own };
}

for (const n of [2, 3, 5, 8]) {
    const copies = [];
    for (let i = 0; i < n; i++) copies.push(makeCopy(i + 1));

    for (let iter = 0; iter < 80; iter++) {
        for (let i = 0; i < n; i++) {
            const tag = i + 1;
            const { inst, own } = copies[i];
            if (inst.pubGet !== tag + ":" + inst.raw()) throw new Error("pubGet " + n + "/" + i);
            inst.pubSet = iter;
            if (inst.raw() !== tag + ":" + iter) throw new Error("pubSet " + n + "/" + i);
            inst.pubBoth = iter + 1;
            if (inst.pubBoth !== tag + "+" + (iter + 1)) throw new Error("pubBoth " + n + "/" + i);
            if (inst.readPrivGet() !== tag + ":g:" + inst.raw()) throw new Error("privGet " + n + "/" + i);
            inst.writePrivSet(iter + 2);
            if (inst.raw() !== tag + ":s:" + (iter + 2)) throw new Error("privSet " + n + "/" + i);
            inst.writePrivBoth(iter + 3);
            if (inst.readPrivBoth() !== tag + ":b:" + tag + ":B:" + (iter + 3)) {
                throw new Error("privBoth " + n + "/" + i + " got " + inst.readPrivBoth());
            }
            if (inst.pubMethod() !== tag + ":m:" + inst.raw()) throw new Error("pubMethod " + n + "/" + i);
            if (inst.callPrivMethod() !== tag + ":pm:" + inst.raw()) throw new Error("privMethod " + n + "/" + i);
            own.s = iter;
            if (own.val !== tag + ":os:" + iter) throw new Error("objset " + n + "/" + i);
            if (own.g !== tag + ":og:" + tag + ":os:" + iter) throw new Error("objget " + n + "/" + i);
        }
    }
}
console.log("ok");
"#;
    assert_all_modes(src, "ok");
}

#[test]
fn accessor_eval_copies_do_not_alias_closures() {
    let src = r#"
const tpl = `
(() => {
    const tag = TAG;
    class C {
        #x = tag;
        get #pg() { return tag + ":g:" + this.#x; }
        set #ps(v) { this.#x = tag + ":s:" + v; }
        get #pb() { return tag + ":b:" + this.#x; }
        set #pb(v) { this.#x = tag + ":B:" + v; }
        get g() { return this.#pg; }
        set s(v) { this.#ps = v; }
        get b() { return this.#pb; }
        set b(v) { this.#pb = v; }
        raw() { return this.#x; }
    }
    const own = {
        v: tag,
        get og() { return tag + ":" + this.v; },
        set os(x) { this.v = tag + "=" + x; },
    };
    return { inst: new C(), own };
})()
`;

for (const n of [2, 3, 5, 8]) {
    const copies = [];
    for (let i = 0; i < n; i++) {
        copies.push((0, eval)(tpl.replace("TAG", String(i + 10))));
    }
    for (let iter = 0; iter < 80; iter++) {
        for (let i = 0; i < n; i++) {
            const tag = i + 10;
            const { inst, own } = copies[i];
            if (inst.g !== tag + ":g:" + inst.raw()) throw new Error("eval pg " + n + "/" + i);
            inst.s = iter;
            if (inst.raw() !== tag + ":s:" + iter) throw new Error("eval ps " + n + "/" + i);
            inst.b = iter + 5;
            if (inst.b !== tag + ":b:" + tag + ":B:" + (iter + 5)) {
                throw new Error("eval pb " + n + "/" + i);
            }
            own.os = iter;
            if (own.v !== tag + "=" + iter) throw new Error("eval objset " + n + "/" + i);
            if (own.og !== tag + ":" + tag + "=" + iter) throw new Error("eval objget " + n + "/" + i);
        }
    }
}
console.log("ok");
"#;
    assert_all_modes(src, "ok");
}

#[test]
fn priv_class_copies_and_cross_copy_brand_rejection() {
    let src = r#"
const src = `
(() => {
    class A_ {
        #f = 1;
        static #s = 100;
        #m() { return this.#f + 10; }
        get #g() { return this.#f * 2; }
        set #g(v) { this.#f = v; }
        static #sm() { return A_.#s; }
        nested() {
            class Inner {
                #n = 7;
                get() { return this.#n; }
            }
            return new Inner().get();
        }
        step(v) {
            this.#g = v;
            return this.#g + this.#m() + A_.#sm() + this.nested();
        }
        readFrom(other) {
            return other.#g;
        }
    }
    class B_ extends A_ {
        run(v) { return this.step(v) + 1; }
    }
    return { A_, B_, a: new A_(), b: new B_() };
})()
`;

const copies = [];
for (let i = 0; i < 4; i++) copies.push((0, eval)(src));

for (let iter = 0; iter < 300; iter++) {
    for (let i = 0; i < copies.length; i++) {
        const { a, b } = copies[i];
        const v = iter + i;
        const expectedA = v * 2 + (v + 10) + 100 + 7;
        if (a.step(v) !== expectedA) throw new Error("A_.step " + i + " " + iter);
        if (b.run(v) !== expectedA + 1) throw new Error("B_.run " + i + " " + iter);
    }
}

let rejected = 0;
for (let i = 0; i < copies.length; i++) {
    const other = copies[(i + 1) % copies.length].a;
    try {
        copies[i].a.readFrom(other);
        throw new Error("should have rejected cross-copy private getter");
    } catch (e) {
        if (!(e instanceof TypeError)) throw e;
        rejected++;
    }
}
console.log("ok:" + rejected);
"#;
    assert_all_modes(src, "ok:4");
}

#[test]
fn private_accessor_fast_path_zero_exits() {
    let setup = r#"
function makeBox(tag) {
    return new (class {
        #v = 0;
        get #gOnly() { return this.#v + tag; }
        set #sOnly(x) { this.#v = x + tag; }
        get #both() { return this.#v * 2 + tag; }
        set #both(x) { this.#v = x - tag; }
        run(n) {
            let acc = 0;
            for (let i = 0; i < n; i++) {
                this.#sOnly = i;
                acc += this.#gOnly;
                this.#both = i + 1;
                acc += this.#both;
            }
            return acc;
        }
    })();
}
const b1 = makeBox(1);
const b2 = makeBox(2);
b1.run(500);
b2.run(500);
"#;
    // Expected for tag, n=500: sum_{i=0..499} (3*i + 2 + tag) = 3*(499*500/2) + 500*(2 + tag)
    let base: i64 = 3 * (499 * 500 / 2) + 500 * 2;
    let steady = format!(
        "b1.run(500) === {} && b2.run(500) === {}",
        base + 500,
        base + 1000
    );
    for (name, config, jit_enabled) in modes() {
        let Ok(mut realm) = Realm::with_config(config) else {
            panic!("mode {name} realm init failed");
        };
        realm.set_jit_enabled(jit_enabled);
        assert!(realm.eval(setup).is_ok(), "mode {name} setup failed");
        let before = realm.stats();
        let val = realm.eval(&steady);
        assert_eq!(
            val.ok().and_then(|v| v.as_bool()),
            Some(true),
            "mode {name} mismatch"
        );
        let after = realm.stats();
        if name == "sync" || name == "nobase_sync" {
            let get_exits = after.jit_exit_getter_private - before.jit_exit_getter_private;
            let set_exits = after.jit_exit_setter_private - before.jit_exit_setter_private;
            assert_eq!(
                get_exits, 0,
                "mode {name}: expected 0 steady jit_exit_getter_private, got {get_exits}"
            );
            assert_eq!(
                set_exits, 0,
                "mode {name}: expected 0 steady jit_exit_setter_private, got {set_exits}"
            );
        }
    }
}
