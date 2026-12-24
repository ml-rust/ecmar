//! Integration tests for Plan 13 Item E (RegExp fast paths).
#![allow(clippy::panic, clippy::unwrap_used)]

use ecmar::Realm;

fn eval_str(src: &str) -> String {
    let mut realm = Realm::new().unwrap();
    let val = realm.eval(src).unwrap();
    realm.format_value(val)
}

#[test]
fn trim_regex_basic_and_unicode_whitespace() {
    let out = eval_str(
        r#"
        var cases = [
            "hello world",
            "   \t\nhello",
            "hello  \r\n",
            " \t hello world \n ",
            "   \t\n  ",
            "",
            "\u00a0\u2003hello\u2028\ufeff",
        ];
        JSON.stringify(cases.map(function (s) {
            var rg = /^\s+|\s+$/g;
            var rn = /^\s+|\s+$/;
            var m = rn.exec(s);
            return [
                rg.test(s),
                m ? m[0] : null,
                s.match(/^\s+|\s+$/g),
                s.replace(/^\s+|\s+$/g, ""),
            ];
        }));
        "#,
    );
    let expected = concat!(
        "[",
        "[false,null,null,\"hello world\"],",
        "[true,\"   \\t\\n\",[\"   \\t\\n\"],\"hello\"],",
        "[true,\"  \\r\\n\",[\"  \\r\\n\"],\"hello\"],",
        "[true,\" \\t \",[\" \\t \",\" \\n \"],\"hello world\"],",
        "[true,\"   \\t\\n  \",[\"   \\t\\n  \"],\"\"],",
        "[false,null,null,\"\"],",
        "[true,\"\u{00a0}\u{2003}\",[\"\u{00a0}\u{2003}\",\"\u{2028}\u{feff}\"],\"hello\"]",
        "]",
    );
    assert_eq!(out, expected);
}

#[test]
fn trim_regex_all_ecma_unicode_whitespace_chars() {
    let out = eval_str(
        r#"
        var ws = [
            "\t", "\x0b", "\x0c", " ", "\r", "\n",
            "\u00a0", "\u1680",
            "\u2000", "\u2001", "\u2002", "\u2003", "\u2004", "\u2005",
            "\u2006", "\u2007", "\u2008", "\u2009", "\u200a",
            "\u2028", "\u2029", "\u202f", "\u205f", "\u3000", "\ufeff",
        ];
        var bad = [];
        for (var i = 0; i < ws.length; i++) {
            var s = ws[i] + "x" + ws[i];
            if (s.replace(/^\s+|\s+$/g, "") !== "x") {
                bad.push(i);
            }
        }
        // U+0085 NEL is NOT ECMA-262 WhiteSpace.
        if (("\u0085x\u0085").replace(/^\s+|\s+$/g, "") !== "\u0085x\u0085") {
            bad.push("nel");
        }
        JSON.stringify(bad);
        "#,
    );
    assert_eq!(out, "[]");
}

#[test]
fn trim_regex_last_index_and_global_loop() {
    let out = eval_str(
        r#"
        function probe(s, starts) {
            return starts.map(function (start) {
                var r = /^\s+|\s+$/g;
                r.lastIndex = start;
                var m = r.exec(s);
                return m ? [m[0], m.index, r.lastIndex] : [null, r.lastIndex];
            });
        }
        var loopMatches = [];
        var rl = /^\s+|\s+$/g;
        var m;
        while ((m = rl.exec(" \t hello world \n ")) !== null) {
            loopMatches.push([m[0], m.index, rl.lastIndex]);
        }
        JSON.stringify({
            both: probe("  hello  ", [0, 1, 2, 5, 7, 8, 9, 20]),
            lead: probe("  hello", [0, 1, 2]),
            trail: probe("hello  ", [0, 5, 6, 7]),
            loop: loopMatches,
        });
        "#,
    );
    let expected = concat!(
        "{",
        "\"both\":[",
        "[\"  \",0,2],[\"  \",7,9],[\"  \",7,9],[\"  \",7,9],",
        "[\"  \",7,9],[\" \",8,9],[null,0],[null,0]",
        "],",
        "\"lead\":[[\"  \",0,2],[null,0],[null,0]],",
        "\"trail\":[[\"  \",5,7],[\"  \",5,7],[\" \",6,7],[null,0]],",
        "\"loop\":[[\" \\t \",0,3],[\" \\n \",14,17]]",
        "}",
    );
    assert_eq!(out, expected);
}

#[test]
fn trim_regex_multiline_and_sticky_parity() {
    let out = eval_str(
        r#"
        var inputs = [
            "hello world",
            "   \t\nhello",
            "hello  \r\n",
            " \t hello world \n ",
            "   \t\n  ",
            "",
            "\u00a0\u2003hello\u2028\ufeff",
        ];
        var gm = inputs.map(function (s) { return s.match(/^\s+|\s+$/gm); });
        var sticky = inputs.map(function (s) {
            var r = /^\s+|\s+$/y;
            var m = r.exec(s);
            return [m ? [m[0]] : null, r.lastIndex];
        });
        var ml = "  a  \n  b  \n  c  ";
        JSON.stringify({
            gm: gm,
            sticky: sticky,
            mlMatch: ml.match(/^ +| +$/gm),
            mlReplace: ml.replace(/^ +| +$/gm, ""),
        });
        "#,
    );
    let expected = concat!(
        "{",
        "\"gm\":[null,[\"   \\t\\n\"],[\"  \\r\\n\"],[\" \\t \",\" \\n \"],[\"   \\t\\n  \"],null,[\"\u{00a0}\u{2003}\",\"\u{2028}\u{feff}\"]],",
        "\"sticky\":[[null,0],[[\"   \\t\\n\"],5],[null,0],[[\" \\t \"],3],[[\"   \\t\\n  \"],7],[null,0],[[\"\u{00a0}\u{2003}\"],2]],",
        "\"mlMatch\":[\"  \",\"  \",\"  \",\"  \",\"  \",\"  \"],",
        "\"mlReplace\":\"a\\nb\\nc\"",
        "}",
    );
    assert_eq!(out, expected);
}

#[test]
fn general_anchored_char_class_patterns() {
    let out = eval_str(
        r#"
        JSON.stringify({
            endDigits: "abc123".match(/\d+$/),
            altDigits: "12abc34".match(/^\d+|\d+$/g),
            altStar: "  a  ".match(/^\s*|\s*$/g),
            altAlpha: "abc123xyz".match(/^[a-z]+|[a-z]+$/g),
            altAlphaI: "AbC123xYz".match(/^[a-z]+|[a-z]+$/gi),
            altMixed: "  foo,,".match(/^\s+|,+$/g),
            altSpace: "  hi  ".match(/^ +| +$/g),
            endDigitsNoMatch: "abc123!".match(/\d+$/),
        });
        "#,
    );
    let expected = concat!(
        "{",
        "\"endDigits\":[\"123\"],",
        "\"altDigits\":[\"12\",\"34\"],",
        "\"altStar\":[\"  \",\"  \",\"\"],",
        "\"altAlpha\":[\"abc\",\"xyz\"],",
        "\"altAlphaI\":[\"AbC\",\"xYz\"],",
        "\"altMixed\":[\"  \",\",,\"],",
        "\"altSpace\":[\"  \",\"  \"],",
        "\"endDigitsNoMatch\":null",
        "}",
    );
    assert_eq!(out, expected);
}

#[test]
fn all_repro_regex_js_patterns_match_node() {
    let out = eval_str(
        r#"
        var L = "lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor ".repeat(4);
        var cases = [
            ["literal", /tempor x/, L],
            ["class+", /[a-z]+ing/, L],
            ["anchored", /^\s*lorem/, L],
            ["trim", /^\s+|\s+$/g, L],
            ["captures", /(\w+)@(\w+)\.com/, L + "joe@site.com"],
            ["alt words", /\b(?:foo|bar|elit)\b/, L],
            ["ci", /ELIT/i, L],
            ["backref", /(\w)\1/, L],
            ["lookahead", /a(?=dip)/, L],
            ["lookbehind", /(?<=sit )amet/, L],
            ["named", /(?<y>\d{4})-(?<m>\d\d)/, L + "2024-10"],
            ["tag", /<([a-z][^\/\0>\x20\t\r\n\f]*)/i, L + "<div class=a>"],
            ["unicode", /\p{Lu}/u, L],
            ["sticky", /\w+/y, L],
            ["hyphen", /([A-Z])/g, "backgroundColor"],
            ["class test", /(^|\s)active(\s|$)/, "todo item active main"],
            ["split ws", /\s+/, L],
            ["lazy", /<.*?>/, L + "<b>"],
        ];
        JSON.stringify(cases.map(function (c) {
            var name = c[0], re = c[1], s = c[2];
            re.lastIndex = 0;
            var m = re.exec(s);
            return [name, m ? { match: Array.prototype.slice.call(m), index: m.index, lastIndex: re.lastIndex } : null];
        }));
        "#,
    );
    let expected = concat!(
        "[",
        "[\"literal\",null],",
        "[\"class+\",{\"match\":[\"adipiscing\"],\"index\":39,\"lastIndex\":0}],",
        "[\"anchored\",{\"match\":[\"lorem\"],\"index\":0,\"lastIndex\":0}],",
        "[\"trim\",{\"match\":[\" \"],\"index\":307,\"lastIndex\":308}],",
        "[\"captures\",{\"match\":[\"joe@site.com\",\"joe\",\"site\"],\"index\":308,\"lastIndex\":0}],",
        "[\"alt words\",{\"match\":[\"elit\"],\"index\":50,\"lastIndex\":0}],",
        "[\"ci\",{\"match\":[\"elit\"],\"index\":50,\"lastIndex\":0}],",
        "[\"backref\",null],",
        "[\"lookahead\",{\"match\":[\"a\"],\"index\":39,\"lastIndex\":0}],",
        "[\"lookbehind\",{\"match\":[\"amet\"],\"index\":22,\"lastIndex\":0}],",
        "[\"named\",{\"match\":[\"2024-10\",\"2024\",\"10\"],\"index\":308,\"lastIndex\":0}],",
        "[\"tag\",{\"match\":[\"<div\",\"div\"],\"index\":308,\"lastIndex\":0}],",
        "[\"unicode\",null],",
        "[\"sticky\",{\"match\":[\"lorem\"],\"index\":0,\"lastIndex\":5}],",
        "[\"hyphen\",{\"match\":[\"C\",\"C\"],\"index\":10,\"lastIndex\":11}],",
        "[\"class test\",{\"match\":[\" active \",\" \",\" \"],\"index\":9,\"lastIndex\":0}],",
        "[\"split ws\",{\"match\":[\" \"],\"index\":5,\"lastIndex\":0}],",
        "[\"lazy\",{\"match\":[\"<b>\"],\"index\":308,\"lastIndex\":0}]",
        "]",
    );
    assert_eq!(out, expected);
}
