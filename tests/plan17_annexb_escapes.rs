//! Integration tests for Plan 17 Item C (Annex B RegExp escapes).
#![allow(clippy::panic, clippy::unwrap_used)]

use ecmar::Realm;

fn eval_str(src: &str) -> String {
    let mut realm = Realm::new().unwrap();
    let val = realm.eval(src).unwrap();
    realm.format_value(val)
}

const NODE_REPRO_OUTPUT: &str = "true,false,false,2 | true,false,false,4 | false,true,false,2 | false,false,true,2 | false,false,true,2 | false,false,true,2 | false,false,true,2 | SyntaxError | false,false,true,2 | false,false,false,2 | false,false,true,3 | false,false,false,5 | false,false,false,3 | false,false,false,8";

#[test]
fn repro_matches_node_output() {
    let out = eval_str(
        r#"
        const o = [];
        for (const [p, f] of [
            ["\\’", ""],
            ["[\\’]", ""],
            ["\\é", ""],
            ["\\-", ""],
            ["\\a", ""],
            ["\\_", ""],
            ["\\ ", ""],
            ["\\’", "u"],
            ["\\k", ""],
            ["\\c", ""],
            ["\\x1", ""],
            ["\\u{1}", ""],
            ["\\😀", ""],
            ["a\\\u2028b", ""],
        ]) {
            let r;
            try {
                const re = new RegExp(p, f);
                r = [re.test("’"), re.test("é"), re.test("a-_ kcx1"), re.source.length].join();
            } catch (e) {
                r = e.name;
            }
            o.push(r);
        }
        o.join(" | ");
        "#,
    );
    assert_eq!(out, NODE_REPRO_OUTPUT);
}

#[test]
fn literal_and_constructor_matching_behavior() {
    let out = eval_str(
        r#"
        JSON.stringify([
            /\’/.test("’"),
            /\’/.source.length,
            /[\’]/.test("’"),
            /[\’]/.source.length,
            /\é/.test("é"),
            /\-/.test("-"),
            /\a/.test("a"),
            /\_/.test("_"),
            /\ /.test(" "),
            /\k/.test("k"),
            /\c/.test("\\c"),
            /\c/.test("c"),
            /\x1/.test("x1"),
            /\u{1}/.test("u"),
            /^\u{1}$/.test("u{1}"),
            /\😀/.test("😀"),
            /\😀/.source.length,
            new RegExp("a\\\u2028b").test("a\u2028b"),
            new RegExp("a\\\u2028b").source.length,
            new RegExp("\\c").test("\\c"),
            new RegExp("\\c1").test("\\c1"),
            new RegExp("[\\c]").test("\\"),
            new RegExp("[\\c]").test("c"),
            new RegExp("[\\c0]").test("\x10"),
            new RegExp("[\\c_]").test("\x1f"),
            new RegExp("(?<a>x)\\k<a>").test("xx"),
            new RegExp("\\cA").test("\x01"),
            new RegExp("\\x41").test("A"),
            new RegExp("\\u0041").test("A"),
        ]);
        "#,
    );
    assert_eq!(
        out,
        "[true,2,true,4,true,true,true,true,true,true,true,false,true,true,false,true,3,true,8,true,true,true,true,true,true,true,true,true,true]"
    );
}

#[test]
fn unicode_and_unicode_sets_reject_invalid_escapes() {
    let out = eval_str(
        r#"
        const cases = [
            ["\\’", "u"],
            ["[\\’]", "u"],
            ["\\é", "u"],
            ["\\k", "u"],
            ["\\c", "u"],
            ["\\x1", "u"],
            ["\\😀", "u"],
            ["\\a", "u"],
            ["\\’", "v"],
            ["[\\’]", "v"],
            ["\\é", "v"],
            ["\\k", "v"],
            ["\\c", "v"],
            ["\\x1", "v"],
            ["\\😀", "v"],
            ["\\a", "v"],
        ];
        JSON.stringify(cases.map(([p, f]) => {
            try {
                new RegExp(p, f);
                return "ok";
            } catch (e) {
                return e.name;
            }
        }));
        "#,
    );
    let expected = format!("[{}]", vec!["\"SyntaxError\""; 16].join(","));
    assert_eq!(out, expected);
}

#[test]
fn named_group_with_bare_k_is_syntax_error() {
    let out = eval_str(
        r#"
        JSON.stringify([
            (() => { try { new RegExp("(?<a>x)\\k"); return "ok"; } catch (e) { return e.name; } })(),
            (() => { try { new RegExp("\\k(?<a>x)"); return "ok"; } catch (e) { return e.name; } })(),
            (() => { try { eval("/(?<a>x)\\k/"); return "ok"; } catch (e) { return e.name; } })(),
        ]);
        "#,
    );
    assert_eq!(out, "[\"SyntaxError\",\"SyntaxError\",\"SyntaxError\"]");
}
