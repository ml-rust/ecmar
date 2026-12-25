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
