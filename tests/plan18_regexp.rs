//! Regression tests for Plan 18 Item D1: syntax-only RegExp validation at
//! parse/construction time, lazy compilation on first use, and cross-realm
//! sharing of compiled `regexr` state.

use ecmar::{EcmaError, EcmaResult, EvalPhase, Realm, VmConfig};

fn modes() -> [(&'static str, VmConfig); 2] {
    [
        ("default", VmConfig::default()),
        (
            "interpreter",
            VmConfig {
                hot_threshold: u32::MAX,
                baseline_threshold: u32::MAX,
                jit_loop_free_threshold: u32::MAX,
                max_jit_code_bytes: 0,
                ..VmConfig::default()
            },
        ),
    ]
}

fn assert_eval_str(src: &str, expected: &str) -> EcmaResult<()> {
    for (name, cfg) in modes() {
        let mut realm = Realm::with_config(cfg)?;
        let val = realm.eval(src)?;
        let got = realm.format_value(val);
        assert_eq!(got, expected, "mode={name} for:\n{src}");
    }
    Ok(())
}

#[test]
fn invalid_regexp_literal_and_flags_fail_at_parse_time() -> EcmaResult<()> {
    let cases = [
        "/[unclosed/",
        "/(unclosed/",
        "/abc/gg",
        "/abc/z",
        "/(?<dup>a)(?<dup>b)/",
        "/a**/u",
    ];
    for src in cases {
        let mut realm = Realm::new()?;
        match realm.eval_with_phase(src) {
            Err((EvalPhase::Parse, EcmaError::SyntaxError(_))) => {}
            other => {
                return Err(EcmaError::TypeError(format!(
                    "expected Parse SyntaxError for {src:?}, got {other:?}"
                )));
            }
        }
    }
    Ok(())
}

#[test]
fn invalid_regexp_constructor_throws_syntax_error() -> EcmaResult<()> {
    let src = r#"
        function check(p, f) {
            try {
                new RegExp(p, f);
                return false;
            } catch (e) {
                return e instanceof SyntaxError;
            }
        }
        [
            check("[unclosed", ""),
            check("(unclosed", ""),
            check("abc", "gg"),
            check("abc", "q"),
            check("(?<a>x)(?<a>y)", ""),
        ].join(",");
    "#;
    assert_eval_str(src, "true,true,true,true,true")
}

#[test]
fn lazy_regexp_methods_work_end_to_end() -> EcmaResult<()> {
    let src = r#"
        const r = /(\w+)=(\d+)/g;
        const t1 = r.test("a=1 b=2");
        r.lastIndex = 0;
        const e1 = r.exec("a=1 b=2");
        const m1 = "a=1 b=2".match(/\w+=\d+/g);
        const rep = "a=1 b=2".replace(/(\w+)=(\d+)/g, "$1:$2");
        const sp = "a, b,  c".split(/,\s*/);
        const sr = "hello world".search(/world/);
        [
            t1,
            e1[0],
            e1[1],
            e1[2],
            m1.join("|"),
            rep,
            sp.join("|"),
            sr,
        ].join(";");
    "#;
    assert_eval_str(src, "true;a=1;a;1;a=1|b=2;a:1 b:2;a|b|c;6")
}

#[test]
fn regexp_compile_replaces_pattern_and_flags() -> EcmaResult<()> {
    let src = r#"
        const r = /foo/;
        const before = r.test("foo");
        r.compile("bar", "i");
        const after1 = r.test("foo");
        const after2 = r.test("BAR");
        [before, after1, after2, r.source, r.flags].join(",");
    "#;
    assert_eval_str(src, "true,false,true,bar,i")
}

#[test]
fn named_groups_and_sticky_and_fast_matchers_work_across_realms() -> EcmaResult<()> {
    let src = r#"
        const named = /(?<key>[a-z]+)=(?<val>\d+)/;
        const m = named.exec("x=42");
        const sticky = /[a-z]+/y;
        sticky.lastIndex = 2;
        const sm = sticky.exec("12abc34");
        const trimmed = "  hi  ".replace(/^\s+|\s+$/g, "");
        [m.groups.key, m.groups.val, sm[0], sticky.lastIndex, trimmed].join(",");
    "#;
    let mut r1 = Realm::new()?;
    let mut r2 = Realm::new()?;
    let v1 = r1.eval(src)?;
    let v2 = r2.eval(src)?;
    assert_eq!(r1.format_value(v1), "x,42,abc,5,hi");
    assert_eq!(r2.format_value(v2), "x,42,abc,5,hi");
    Ok(())
}

#[test]
fn jit_cached_lazy_regexp_test_and_exec() -> EcmaResult<()> {
    let src = r#"
        const r = /hello (\w+)/;
        let ok = 0;
        let last = "";
        for (let i = 0; i < 64; i++) {
            if (r.test("hello world")) ok++;
            const m = r.exec("hello world");
            if (m) last = m[1];
        }
        ok + ":" + last;
    "#;
    assert_eval_str(src, "64:world")
}

#[test]
fn fast_trim_and_whitespace_alt_patterns() -> EcmaResult<()> {
    let src = r#"
        const trim = /^[\s\uFEFF\xA0]+|[\s\uFEFF\xA0]+$/g;
        const inputs = [
            "",
            "   ",
            "\uFEFF\xA0\t\n\r\f\v ",
            "abc",
            "  abc",
            "abc  ",
            "  abc  ",
            "\uFEFFhello\xA0",
            "\xA0\u2003hi\u3000\uFEFF",
            "a".repeat(200) + "é",
            " " + "a".repeat(200) + "’ ",
            "a b c",
        ];
        const out = inputs.map((s) => {
            trim.lastIndex = 0;
            const t = trim.test(s);
            trim.lastIndex = 0;
            const e = trim.exec(s);
            const r = s.replace(trim, "");
            return [t, e ? e.index + ":" + e[0].length : "null", r.length, r].join(",");
        });
        out.join("|");
    "#;
    let long_a = "a".repeat(200);
    let expected = [
        "false,null,0,".to_owned(),
        "true,0:3,0,".to_owned(),
        "true,0:8,0,".to_owned(),
        "false,null,3,abc".to_owned(),
        "true,0:2,3,abc".to_owned(),
        "true,3:2,3,abc".to_owned(),
        "true,0:2,3,abc".to_owned(),
        "true,0:1,5,hello".to_owned(),
        "true,0:2,2,hi".to_owned(),
        format!("false,null,201,{long_a}é"),
        format!("true,0:1,201,{long_a}’"),
        "false,null,5,a b c".to_owned(),
    ]
    .join("|");
    assert_eval_str(src, &expected)
}

#[test]
fn fast_jquery_trim_handles_leading_trailing_and_escapes() -> EcmaResult<()> {
    let src = r#"
        const trimjq = /^[\x20\t\r\n\f]+|((?:^|[^\\])(?:\\.)*)[\x20\t\r\n\f]+$/g;
        const cases = [
            "",
            "abc",
            "   ",
            "  abc",
            "abc  ",
            "  abc  ",
            "a\\ ",
            "a\\\\ ",
            "a\nb  ",
            "  " + "x".repeat(120) + "é",
            "x".repeat(120) + "’",
        ];
        const out = cases.map((s) => {
            trimjq.lastIndex = 0;
            const e1 = trimjq.exec(s);
            const li1 = trimjq.lastIndex;
            const e2 = e1 ? trimjq.exec(s) : null;
            const r = s.replace(trimjq, "$1");
            const fmt = (m) => m ? m.index + ":" + JSON.stringify(m[0]) + ":" + (m[1] === undefined ? "U" : JSON.stringify(m[1])) : "null";
            return [fmt(e1), li1, fmt(e2), JSON.stringify(r)].join(",");
        });
        out.join("|");
    "#;
    let long_x = "x".repeat(120);
    let expected = [
        r#"null,0,null,"""#.to_owned(),
        r#"null,0,null,"abc""#.to_owned(),
        r#"0:"   ":U,3,null,"""#.to_owned(),
        r#"0:"  ":U,2,null,"abc""#.to_owned(),
        r#"2:"c  ":"c",5,null,"abc""#.to_owned(),
        r#"0:"  ":U,2,4:"c  ":"c","abc""#.to_owned(),
        r#"null,0,null,"a\\ ""#.to_owned(),
        r#"0:"a\\\\ ":"a\\\\",4,null,"a\\\\""#.to_owned(),
        r#"2:"b  ":"b",5,null,"a\nb""#.to_owned(),
        format!(r#"0:"  ":U,2,null,"{long_x}é""#),
        format!(r#"null,0,null,"{long_x}’""#),
    ]
    .join("|");
    assert_eval_str(src, &expected)
}

#[test]
fn fast_literal_alt_and_anchored_and_ordered_priority() -> EcmaResult<()> {
    let src = r#"
        const alti = /<script|<style|<link/i;
        const alt = /<script|<style|<link/;
        const ms = /^-ms-/;
        const ordered = /ab|abc/;
        const single = /<script/i;
        const stickyAlt = /foo|bar/y;
        stickyAlt.lastIndex = 3;
        const sm = stickyAlt.exec("xxxbar");
        const smLi = stickyAlt.lastIndex;
        const stickyMiss = /foo|bar/y;
        stickyMiss.lastIndex = 1;
        const sm2 = stickyMiss.exec("xxxbar");
        const sm2Li = stickyMiss.lastIndex;
        const html = "<div><span>hello</span></div>";
        const htmlUpper = "<div><STYLE>body{}</STYLE><SCRIPT></SCRIPT></div>";
        const msRe = ms.exec("-ms-flex");
        const msMiss = ms.exec("a-ms-flex");
        const msGlobal = /^-ms-/g;
        const msG1 = msGlobal.exec("-ms-a");
        const msG2 = msGlobal.exec("-ms-a");
        const mHtml = alti.exec(html);
        const mUpper = alti.exec(htmlUpper);
        const mCase = alt.exec(htmlUpper);
        const mSingle = single.exec(htmlUpper);
        const mOrd = ordered.exec("abc");
        const unicodeI = /script/iu;
        const longS = "\u017Fcript";
        const mUnicodeI = unicodeI.test(longS);
        [
            alti.test(html),
            mHtml ? mHtml[0] : "null",
            mUpper ? mUpper.index + ":" + mUpper[0] : "null",
            mCase ? mCase[0] : "null",
            mSingle ? mSingle.index + ":" + mSingle[0] : "null",
            msRe ? msRe.index + ":" + msRe[0] : "null",
            msMiss ? msMiss[0] : "null",
            msG1 ? msG1[0] : "null",
            msG2 ? msG2[0] : "null",
            mOrd ? mOrd[0] : "null",
            sm ? sm.index + ":" + sm[0] + ":" + smLi : "null",
            sm2 ? sm2[0] : "null:" + sm2Li,
            mUnicodeI,
            "x<STYLE>y".replace(alti, "!"),
        ].join("|");
    "#;
    assert_eval_str(
        src,
        "false|null|5:<STYLE|null|26:<SCRIPT|0:-ms-|null|-ms-|null|ab|3:bar:6|null:0|true|x!>y",
    )
}

#[test]
fn fast_ascii_char_class_and_byte_capture() -> EcmaResult<()> {
    let src = r#"
        const cls = /[&<>"'=]/;
        const clsG = /[&<>"'`=]/g;
        const dash = /-([a-z])/g;
        const dashI = /-([a-z])/gi;
        const stickyCls = /[a-z]/y;
        stickyCls.lastIndex = 2;
        const sc = stickyCls.exec("12x4");
        const scLi = stickyCls.lastIndex;
        const stickyDash = /-([a-z])/y;
        stickyDash.lastIndex = 3;
        const sd = stickyDash.exec("foo-bar");
        const sdLi = stickyDash.lastIndex;
        const res = [
            cls.test("plain text é ’"),
            cls.test("a=b"),
            cls.exec("a<b>c").index + ":" + cls.exec("a<b>c")[0],
            "a&b<c`d'e".match(clsG).join(""),
            "border-top-left-radius".replace(dash, (_, c) => c.toUpperCase()),
            "a-b-C".replace(dash, "$1"),
            "a-b-C".replace(dashI, "$1"),
            dash.test("no-Match-Here"),
            (dash.lastIndex = 0, dash.exec("foo-z")[0] + ":" + dash.exec("foo-z")),
            (dash.lastIndex = 0, (() => { const m = dash.exec("foo-z"); return m[0] + "," + m[1] + "," + m.index + "," + dash.lastIndex + "," + RegExp.$1; })()),
            sc ? sc[0] + ":" + scLi : "null",
            sd ? sd[0] + ":" + sd[1] + ":" + sdLi : "null",
            "trailing-".replace(dash, "!"),
        ].join("|");
        res;
    "#;
    assert_eval_str(
        src,
        "false|true|1:<|&<`'|borderTopLeftRadius|ab-C|abC|false|-z:null|-z,z,3,5,z|x:3|-b:b:5|trailing-",
    )
}

#[test]
fn fast_bracket_class_non_ascii_whitespace_and_mixed_s() -> EcmaResult<()> {
    let src = r#"
        const e1 = /[\xA0a]+$/.exec("b\u00a0");
        const e2 = /[\u3000]/.exec("a\u3000b");
        [
            /[\u00A0a]/.test("\u00a0"),
            /^[\u00A0 ]+$/.test("\u00a0 "),
            e1 ? e1.index + ":" + e1[0].charCodeAt(0).toString(16) : "null",
            "x\u00a0".replace(/[\u00a0]/g, "&nbsp;"),
            "\u00a0a\u00a0".replace(/[\u00a0\u3000]/g, "_"),
            "\u2028x\u2029".replace(/[\u2028\u2029]/g, "!"),
            /[\u2028\u2029]/.test("\u2028"),
            /[\ufeff]/.test("\ufeff"),
            e2 ? e2.index : -1,
            /[\sa]/.test("\u00a0"),
            /[\sa]/.test("a"),
            /[\sa]/.test("b"),
            "a\u00a0b".replace(/[\sa]/g, "_"),
            /[\s_]/.test("_"),
            /[\s_]/.test("\u3000"),
            /[\s\uFEFF\xA0]/.test("\u2028"),
            /[\u00a0\s]/.test("\u2028"),
            /[\u00a0\s]/.test("\u00a0"),
            /[\u00a0\s]/.test("a"),
        ].join("|");
    "#;
    assert_eval_str(
        src,
        "true|true|1:a0|x&nbsp;|_a_|!x!|true|true|1|true|true|false|__b|true|true|true|true|true|false",
    )
}

#[test]
fn fast_matchers_unicode_and_ignore_case_equivalence() -> EcmaResult<()> {
    let src = r#"
        const stickyAlt = /foo|bar/y;
        stickyAlt.lastIndex = 1;
        const sa = stickyAlt.test("xbar");
        const saLi = stickyAlt.lastIndex;

        const stickyEnd = /^s+|s+$/y;
        stickyEnd.lastIndex = 1;
        const se = stickyEnd.test("xs");

        const stickyCap = /-([a-z])/y;
        stickyCap.lastIndex = 1;
        const sc = stickyCap.exec("x-z");

        [
            // StartAltEnd
            "ssx".replace(/^s+|s+$/g, "_"),
            "\u017fx".replace(/^s+|s+$/gi, "_"),
            "\u017fx".replace(/^s+|s+$/giu, "_"),
            "\u017fx".replace(/^s+|s+$/giv, "_"),
            "x\u017f".replace(/^s+|s+$/giu, "_"),
            "s\ns".replace(/^s+|s+$/gm, "_"),
            /^s+|s+$/y.test("s"),
            se,
            // EndAnchored
            /k+$/i.test("x\u212a"),
            /k+$/iu.test("x\u212a"),
            /k+$/iv.test("x\u212a"),
            /k+$/iu.exec("x\u212a").index,
            /k+$/i.test("xK"),
            /k+$/m.test("k\na"),
            /k+$/.test("k\na"),
            /k+$/.test("\ud83d\ude00k"),
            /k+$/.test("\ud83d\ude00"),
            // StartAltEscapedEnd
            "\u017fx".replace(/^s+|((?:^|[^\\])(?:\\.)*)s+$/gi, "$1"),
            "\u017fx".replace(/^s+|((?:^|[^\\])(?:\\.)*)s+$/giu, "$1"),
            "x\u017f".replace(/^s+|((?:^|[^\\])(?:\\.)*)s+$/giv, "$1"),
            "a\ns".replace(/^s+|((?:^|[^\\])(?:\\.)*)s+$/gs, "$1"),
            "a\\s".replace(/^s+|((?:^|[^\\])(?:\\.)*)s+$/g, "$1"),
            // LiteralAlt
            /script/i.test("\u017fcript"),
            /script/iu.test("\u017fcript"),
            /script/iv.test("\u017fcript"),
            /foo|bar/i.test("xBAR"),
            sa,
            saLi,
            /^foo|^bar/m.test("x\nbar"),
            /foo|bar/.exec("\ud83d\ude00\u00a0bar").index,
            // AsciiCharClass
            /[a-z]/i.test("\u017f"),
            /[a-z]/i.test("\u212a"),
            /[a-z]/iu.test("\u017f"),
            /[a-z]/iu.test("\u212a"),
            /[a-z]/iv.test("\u017f"),
            /[a-z]/iv.test("\u212a"),
            /[a-z]/.test("\u2028\u2029\ufeff\u3000\u00a0\ud83d\ude00"),
            "a\u00a0B\ud83d\ude00".replace(/[a-z]/gi, "_"),
            // AsciiBytePlusClassCapture
            "-\u017f".replace(/-([a-z])/gi, "$1"),
            "-\u017f".replace(/-([a-z])/giu, "$1"),
            "-\u212a".replace(/-([a-z])/giv, "$1"),
            "-B".replace(/-([a-z])/gi, "$1"),
            sc ? sc[1] : "null",
        ].join("|");
    "#;
    assert_eval_str(
        src,
        "_x|\u{017f}x|_x|_x|x_|_\n_|true|true|false|true|true|1|true|true|false|true|false|\u{017f}x|x|x|a\n|a\\s|false|true|true|true|true|4|true|3|false|false|true|true|true|true|false|_\u{00a0}_😀|-\u{017f}|\u{017f}|\u{212a}|B|z",
    )
}

#[test]
fn plan18b_item3_small_repro_all_24_cases() -> EcmaResult<()> {
    let src = r#"
        function j(v){return JSON.stringify(v,function(k,x){return x===undefined?'U':x})}
        var out = [];
        out.push('01 ' + j("ab12".replace(/^\w|\d$/g,"_")));
        out.push('02 ' + j("/a/b/".replace(/^\/|\/$/g,"")));
        out.push('03 ' + j('"abc"'.replace(/^"|"$/g,"")));
        out.push('04 ' + j("'abc'".replace(/^['"]+|['"]+$/g,"")));
        out.push('05 ' + j("--a-b--".replace(/^-+|-+$/g,"")));
        out.push('06 ' + j("  a b \u00a0".replace(/^\s+|\s+$/g,"")));
        out.push('07 ' + j(" \ufeff a b \u00a0".replace(/^[\s\uFEFF\xA0]+|[\s\uFEFF\xA0]+$/g,"")));
        var r08 = /^a|b/g; r08.lastIndex = 1;
        out.push('08 ' + j(r08.exec("cb")));
        out.push('09 ' + j("foo bar baz".replace(/^foo|baz/g,"X")));
        out.push('10 ' + j("a1b".match(/^\w|\w$/g)));
        out.push('11 ' + j(/^.+/.exec("1- \ud83d\ude00K-A")));
        out.push('12 ' + j(/^.+|(x).+$/i.exec("1- \ud83d\ude00K-A")));
        out.push('13 ' + j([/[\u00A0a]/.test("\u00a0"),/^[\u00A0 ]+$/.test("\u00a0 "),/[\xA0a]+$/.exec("b\u00a0"),"x\u00a0".replace(/[\u00a0]/g,"&nbsp;"),"\u00a0a\u00a0".replace(/[\u00a0\u3000]/g,"_")]));
        out.push('14 ' + j([/[A-Z]/i.test("\u017f"),/k/i.test("\u212a"),/s/i.test("\u017f"),/[a-z]/iu.test("\u017f"),/\w/iu.test("\u212a")]));
        out.push('15 ' + j(["a\ud83db".replace(/a/,"x").length,"a\ud83db".replace(/a/,"x").charCodeAt(1)]));
        out.push('16 ' + j(["\ud83d\ude00".replace(/./g,"x"),/^.$/.test("\ud83d\ude00"),"\ud83d\ude00".match(/[^a]/g).length]));
        out.push('17 ' + j("abc".replace(/^.*|\d*$/g,"X")));
        out.push('18 ' + j("<".replace(/^\w+?|.*$/g,"X")));
        out.push('19 ' + j("a\nb".replace(/^a|^b/gm,"X")+"xx".replace(/^x|(x)$/g,"[$1]")));
        out.push('20 ' + j(["/a/b/".split(/^\/|\/$/),"a-b".split(/^a|-/)]));
        /(q)/.exec("q");"zab".replace(/(a)b/,"");
        out.push('21 ' + j([RegExp.$1,RegExp.lastMatch,RegExp.leftContext]));
        out.push('22 ' + j(["FooBar".match(/[a-z]+/i),"\u00c9".match(/\u00e9/i),/^(?:foo|bar)$/i.test("BAR"),/foo|bar/iy.test("xfoo")]));
        out.push('23 ' + j(["<SCRIPT>".match(/<(script|style|link)/i),"a-Bc-d".replace(/-([a-z])/gi,function(a,b){return b.toUpperCase()}),"-\u017f".replace(/-([a-z])/gi,"!")]));
        var r24 = /^[\x20\t\r\n\f]+|((?:^|[^\\])(?:\\.)*)[\x20\t\r\n\f]+$/g;
        out.push('24 ' + j(["  a\\  ".replace(r24,"$1")," a \\\\ ".replace(r24,"$1"),"\\ ".replace(r24,"$1")," \n".replace(r24,"$1")]));
        out.join('\n');
    "#;
    let expected = [
        "01 \"_b1_\"",
        "02 \"a/b\"",
        "03 \"abc\"",
        "04 \"abc\"",
        "05 \"a-b\"",
        "06 \"a b\"",
        "07 \"a b\"",
        "08 [\"b\"]",
        "09 \"X bar X\"",
        "10 [\"a\",\"b\"]",
        "11 [\"1- \u{1F600}K-A\"]",
        "12 [\"1- \u{1F600}K-A\",\"U\"]",
        "13 [true,true,[\"\u{00A0}\"],\"x&nbsp;\",\"_a_\"]",
        "14 [false,false,false,true,true]",
        "15 [3,55357]",
        "16 [\"xx\",false,2]",
        "17 \"XX\"",
        "18 \"XX\"",
        "19 \"X\\nX[][x]\"",
        "20 [[\"\",\"a/b\",\"\"],[\"\",\"\",\"b\"]]",
        "21 [\"a\",\"ab\",\"z\"]",
        "22 [[\"FooBar\"],[\"\u{00C9}\"],true,false]",
        "23 [[\"<SCRIPT\",\"SCRIPT\"],\"aBcD\",\"-\u{017F}\"]",
        "24 [\"a\\\\ \",\"a \\\\\\\\\",\"\\\\ \",\"\"]",
    ]
    .join("\n");
    assert_eval_str(src, &expected)
}
