//! Plan 24 — CollatorData caching and zero-allocation ASCII fast path for
//! `String.prototype.localeCompare` and `Intl.Collator.prototype.compare`.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::{Realm, VmConfig};

fn eval(src: &str) -> String {
    let mut realm = Realm::with_config(VmConfig::default()).expect("realm");
    let val = realm.eval(src).expect("eval");
    realm.format_value(val)
}

#[test]
fn ascii_default_parity_with_collator() {
    let out = eval(
        r#"
        const c = new Intl.Collator();
        const cases = [
            ["", ""],
            ["", "a"],
            ["a", ""],
            ["a", "a"],
            ["a", "A"],
            ["A", "a"],
            ["a", "b"],
            ["A", "b"],
            ["a", "B"],
            ["aB", "Ab"],
            ["aB", "Aa"],
            ["ab", "a"],
            ["abc", "abd"],
            ["p2", "p10"],
            ["p01", "p1"],
            ["a-b", "ab"],
            ["a b", "ab"],
            ["foo", "FOO"],
            ["Hello", "hello"],
        ];
        const mismatches = [];
        for (const [a, b] of cases) {
            const lc = a.localeCompare(b);
            const cc = c.compare(a, b);
            if (lc !== cc) {
                mismatches.push(a + "," + b + ":" + lc + "!=" + cc);
            }
        }
        if ("a".localeCompare("A") !== -1) mismatches.push("a<A");
        if ("A".localeCompare("b") !== -1) mismatches.push("A<b");
        if ("p10".localeCompare("p2") !== -1) mismatches.push("p10<p2");
        mismatches.join("|");
        "#,
    );
    assert_eq!(out, "");
}

#[test]
fn non_ascii_accents_and_normalization() {
    let out = eval(
        r#"
        const nfc = "\u00e9";        // é
        const nfd = "e\u0301";       // e + combining acute
        const checks = [
            nfc.localeCompare(nfd) === 0,
            nfd.localeCompare(nfc) === 0,
            nfc.localeCompare(nfd, "en", { sensitivity: "variant" }) === 0,
            "e".localeCompare(nfc, "en", { sensitivity: "base" }) === 0,
            "e".localeCompare(nfc, "en", { sensitivity: "accent" }) !== 0,
            new Intl.Collator("en", { sensitivity: "base" }).compare("a", "\u00e1") === 0,
            new Intl.Collator("en", { sensitivity: "accent" }).compare("a", "\u00e1") !== 0,
            "a".localeCompare("\u00e1", "en", { sensitivity: "base" }) === 0,
            "a".localeCompare("\u00e1", "en", { sensitivity: "accent" }) !== 0,
            Math.sign("\u00df".localeCompare("ss", "de", { usage: "search" })) ===
                Math.sign(new Intl.Collator("de", { usage: "search" }).compare("\u00df", "ss")),
        ];
        checks.every(Boolean);
        "#,
    );
    assert_eq!(out, "true");
}

#[test]
fn explicit_locales_cache_and_errors() {
    let out = eval(
        r#"
        const locales = ["en", "en-US", "de", "sv", "th"];
        const pairs = [["a", "b"], ["a", "A"], ["a-b", "ab"], ["p1", "p2"]];
        let ok = true;
        for (const loc of locales) {
            const col = new Intl.Collator(loc);
            // Call twice to exercise both cache miss and cache hit paths.
            for (let pass = 0; pass < 2; pass++) {
                for (const [a, b] of pairs) {
                    if (a.localeCompare(b, loc) !== col.compare(a, b)) {
                        ok = false;
                    }
                }
            }
        }
        // Thai defaults ignorePunctuation to true.
        if ("a-b".localeCompare("ab", "th") !== 0) ok = false;
        // Invalid locale must still throw RangeError on repeated calls.
        let errs = 0;
        for (let i = 0; i < 2; i++) {
            try {
                "a".localeCompare("b", "not_a_valid_locale!");
            } catch (e) {
                if (e instanceof RangeError) errs++;
            }
        }
        ok && errs === 2;
        "#,
    );
    assert_eq!(out, "true");
}

#[test]
fn collator_options_parity() {
    let out = eval(
        r#"
        const optionSets = [
            { sensitivity: "base" },
            { sensitivity: "accent" },
            { sensitivity: "case" },
            { sensitivity: "variant" },
            { caseFirst: "upper" },
            { caseFirst: "lower" },
            { caseFirst: "false" },
            { numeric: true },
            { numeric: false },
            { numeric: true, sensitivity: "base" },
            { numeric: true, sensitivity: "accent" },
            { numeric: true, sensitivity: "case" },
            { numeric: true, sensitivity: "variant" },
            { ignorePunctuation: true },
            { ignorePunctuation: false },
            { numeric: true, ignorePunctuation: true },
            { caseFirst: "upper", sensitivity: "case" },
            { caseFirst: "upper", sensitivity: "variant" },
        ];
        const pairs = [
            ["a", "A"],
            ["A", "a"],
            ["aB", "Ab"],
            ["p2", "p10"],
            ["a01", "a1"],
            ["a1", "a01"],
            ["000", "0"],
            ["1-2", "12"],
            ["a-b", "ab"],
            ["a b", "ab"],
            ["a", "a "],
            ["foo", "FOO"],
            ["item_2", "item_10"],
        ];
        const mismatches = [];
        for (const opts of optionSets) {
            const col = new Intl.Collator("en", opts);
            for (const [a, b] of pairs) {
                const lc = a.localeCompare(b, "en", opts);
                const cc = col.compare(a, b);
                if (lc !== cc) {
                    mismatches.push(JSON.stringify(opts) + ":" + a + "," + b + ":" + lc + "!=" + cc);
                }
            }
        }
        mismatches.join("|");
        "#,
    );
    assert_eq!(out, "");
}

#[test]
fn options_getter_order_preserved() {
    let out = eval(
        r#"
        const log = [];
        const opts = {
            get localeMatcher() { log.push("localeMatcher"); return "best fit"; },
            get usage() { log.push("usage"); return "sort"; },
            get collation() { log.push("collation"); return undefined; },
            get sensitivity() { log.push("sensitivity"); return "variant"; },
            get numeric() { log.push("numeric"); return false; },
            get ignorePunctuation() { log.push("ignorePunctuation"); return false; },
            get caseFirst() { log.push("caseFirst"); return "false"; },
        };
        "a".localeCompare("b", "en", opts);
        log.join(",");
        "#,
    );
    assert_eq!(
        out,
        "localeMatcher,usage,collation,sensitivity,numeric,ignorePunctuation,caseFirst"
    );
}

#[test]
fn b47_sort_pattern_matches_collator() {
    let out = eval(
        r#"
        const col = new Intl.Collator();
        const a = [];
        const b = [];
        let seed = 7;
        for (let i = 0; i < 200; i++) {
            seed = (Math.imul(seed, 1664525) + 1013904223) | 0;
            const r = (seed >>> 8) % 100000;
            const obj = { id: i, age: 18 + (r % 60), name: "p" + (r % 50) };
            a.push(obj);
            b.push(obj);
        }
        a.sort((x, y) => x.age - y.age || x.name.localeCompare(y.name) || x.id - y.id);
        b.sort((x, y) => x.age - y.age || col.compare(x.name, y.name) || x.id - y.id);
        let ok = a.length === b.length;
        for (let i = 0; i < a.length && ok; i++) {
            if (a[i].id !== b[i].id) ok = false;
        }
        ok;
        "#,
    );
    assert_eq!(out, "true");
}
