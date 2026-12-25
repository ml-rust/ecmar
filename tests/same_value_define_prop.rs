//! Regression tests for ECMAScript `SameValue` in `Object.defineProperty` and `Proxy` invariants.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::*;

fn eval_bool(src: &str) -> bool {
    let mut r = Realm::new().unwrap();
    r.eval(src).unwrap().as_bool().unwrap_or(false)
}

#[test]
fn define_property_same_value_string_and_bigint() {
    assert!(eval_bool(
        r#"
        const o = {};
        Object.defineProperty(o, "a", { value: "Module" });
        Object.defineProperty(o, "a", { value: ["Mod", "ule"].join("") });
        Object.defineProperty(o, "b", { value: 10n });
        Object.defineProperty(o, "b", { value: BigInt("10") });
        true;
        "#
    ));
}

#[test]
fn define_property_same_value_utf16_string() {
    assert!(eval_bool(
        r#"
        const o = {};
        const s1 = "caf\u00e9\u{1f600}";
        const s2 = ["caf\u00e9", "\u{1f600}"].join("");
        Object.defineProperty(o, "u", { value: s1 });
        Object.defineProperty(o, "u", { value: s2 });
        true;
        "#
    ));
}

#[test]
fn define_property_same_value_nan_and_signed_zero() {
    assert!(eval_bool(
        r#"
        const o = {};
        Object.defineProperty(o, "n", { value: NaN });
        Object.defineProperty(o, "n", { value: NaN });
        Object.defineProperty(o, "z", { value: +0 });
        Object.defineProperty(o, "z", { value: 0 });
        let threw = false;
        try {
            Object.defineProperty(o, "z", { value: -0 });
        } catch (e) {
            threw = e.name === "TypeError";
        }
        threw;
        "#
    ));
}

#[test]
fn proxy_invariants_use_same_value_for_strings_and_bigints() {
    assert!(eval_bool(
        r#"
        const target = Object.freeze({ x: "Module", b: 10n });
        const p = new Proxy(target, {
            get(_t, k) {
                if (k === "x") return ["Mod", "ule"].join("");
                if (k === "b") return BigInt("10");
            },
            set() {
                return true;
            },
        });
        const getOk = p.x === "Module" && p.b === 10n;
        const setOk =
            Reflect.set(p, "x", ["Mod", "ule"].join("")) === true &&
            Reflect.set(p, "b", BigInt("10")) === true;
        const gopdOk = (() => {
            const p2 = new Proxy(target, {
                getOwnPropertyDescriptor(_t, k) {
                    if (k === "b") {
                        return { value: BigInt("10"), writable: false, enumerable: true, configurable: false };
                    }
                    return { value: ["Mod", "ule"].join(""), writable: false, enumerable: true, configurable: false };
                },
            });
            return Object.getOwnPropertyDescriptor(p2, "x").value === "Module" &&
                Object.getOwnPropertyDescriptor(p2, "b").value === 10n;
        })();
        getOk && setOk && gopdOk;
        "#
    ));
}
