//! Regression tests for parser error parity (items 2a, 2c, 2d, 2e, and min.js cases).

use ecmar::{EcmaError, Realm};

fn eval_str(src: &str) -> Result<String, EcmaError> {
    let mut rt = Realm::new()?;
    let v = rt.eval(src)?;
    Ok(rt.vm().format_value(v))
}

fn parse_script(src: &str) -> bool {
    let lex = ecmar::lexer::Lexer::new(src);
    ecmar::parser::Parser::from_lexer(lex)
        .parse_program(false)
        .is_ok()
}

fn is_syntax_error(src: &str) -> bool {
    matches!(eval_str(src), Err(EcmaError::SyntaxError(_)))
}

#[test]
fn dynamic_function_parses_params_and_body_separately() {
    for src in [
        r#"new Function("/*", "*/){")"#,
        r#"Function("/*", "*/){")"#,
        r#"new Function("a) { return 1; } (function(b", "")"#,
        r#"new Function("})(1);((a)=>{")"#,
        r#"new Function("a, b", "return 1; } {")"#,
        r#"new Function("a = (1", ")")"#,
        r#"new (function*(){}).constructor("/*", "*/){")"#,
        r#"new (async function(){}).constructor("/*", "*/){")"#,
        r#"new (async function*(){}).constructor("/*", "*/){")"#,
        r#"new (function*(){}).constructor("})(1);((a)=>{")"#,
        r#"new (async function(){}).constructor("})(1);((a)=>{")"#,
        r#"new (async function*(){}).constructor("})(1);((a)=>{")"#,
    ] {
        assert!(is_syntax_error(src), "expected SyntaxError for: {src}");
    }
    assert_eq!(
        eval_str("new Function('a','b','return a + b')(2, 3)"),
        Ok("5".into())
    );
    assert_eq!(eval_str("Function('return 1')()"), Ok("1".into()));
    assert_eq!(
        eval_str("Function('a', 'b', 'return a + b').toString()"),
        Ok("function anonymous(a,b\n) {\nreturn a + b\n}".into())
    );
    assert_eq!(
        eval_str("Function('return 1').toString()"),
        Ok("function anonymous(\n) {\nreturn 1\n}".into())
    );
    assert_eq!(
        eval_str("(function*(){}).constructor('a', 'yield a').toString()"),
        Ok("function* anonymous(a\n) {\nyield a\n}".into())
    );
    assert_eq!(
        eval_str("(async function(){}).constructor('a', 'return a').toString()"),
        Ok("async function anonymous(a\n) {\nreturn a\n}".into())
    );
    assert_eq!(
        eval_str("(async function*(){}).constructor('a', 'yield a').toString()"),
        Ok("async function* anonymous(a\n) {\nyield a\n}".into())
    );
}

#[test]
fn for_await_requires_async_context() {
    for src in [
        "for await (const x of []) {}",
        "function f() { for await (const x of []) {} }",
        "async function f() { function g() { for await (const x of []) {} } }",
        "async function f() { const g = () => { for await (const x of []) {} }; }",
    ] {
        assert!(is_syntax_error(src), "expected SyntaxError for: {src}");
    }
    assert!(eval_str("async function f() { for await (const x of []) {} } 'ok'").is_ok());
}

#[test]
fn internal_newlines_do_not_trigger_asi_before_next_token() {
    for src in [
        "f`a\nb`c",
        "`a\nb`c",
        "'a\\\nb'c",
        "'x'\u{00e9}",
    ] {
        assert!(is_syntax_error(src), "expected SyntaxError for: {src}");
    }
    // Real line terminator after the template literal DOES allow ASI.
    assert!(parse_script("f`a\nb`\nc"));
}

#[test]
fn tagged_template_allows_invalid_escapes_with_undefined_cooked() {
    for src in [
        r#"a`\u{zz}`"#,
        r#"({})`\u{zz}`"#,
        r#"`q``\u{zz}`"#,
        "`q`\n`\\u{zz}`",
        r#"a()`\u{zz}`"#,
        r#"a.b`\xg`"#,
    ] {
        assert!(
            parse_script(src),
            "expected valid parse for tagged template: {src}"
        );
    }

    // Untagged template literals with invalid escapes MUST still throw SyntaxError.
    for src in [
        r#"`\u{zz}`"#,
        r#"`\xg`"#,
        r#"`\1`"#,
        r#"`\8`"#,
        r#"`\9`"#,
        r#"`\u12`"#,
        r#"`\x1`"#,
        r#"`ok ${1} \u{zz}`"#,
    ] {
        assert!(is_syntax_error(src), "expected SyntaxError for: {src}");
    }

    // Runtime check: cooked element is `undefined`, raw element is preserved.
    assert_eq!(
        eval_str(r#"function tag(s) { return String(s[0]) + '|' + s.raw[0]; } tag`\u{zz}`"#),
        Ok(r#"undefined|\u{zz}"#.into())
    );
    assert_eq!(
        eval_str(
            r#"function tag(s, v) { return String(s[0]) + '|' + s[1] + '|' + s.raw[0] + '|' + s.raw[1] + '|' + v; } tag`\xg${42}ok`"#,
        ),
        Ok(r#"undefined|ok|\xg|ok|42"#.into())
    );
}

#[test]
fn invalid_assignment_lhs_and_min_js_cases() {
    for src in [
        "a/x=1",
        "a+b=1",
        "a*b=1;",
        "a`b`=1",
        "-a=1",
        "a/x=/r/g;a\n++b",
        "a <!-- b\n--x--\n> d",
        "--x--",
        r#"le:"q"},y={tit"#,
        "}",
        "a}",
        "x:1}",
        "{a:1},{",
        "\"a\": \"b\" },\n {c: \"s\", d",
        "y={t",
        "/a/=g",
        "x=/a/=g",
    ] {
        assert!(!parse_script(src), "expected SyntaxError for: {src}");
    }

    for src in ["a--\n> d", "a\n--> c"] {
        assert!(parse_script(src), "expected valid parse for: {src}");
    }
}
