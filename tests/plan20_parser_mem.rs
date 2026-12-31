//! Regression tests for Plan 20 Item A: on-demand byte-slice lexer and sliding-window parser.

use std::borrow::Cow;

use ecmar::error::EcmaResult;
use ecmar::lexer::{Lexer, TokenKind};
use ecmar::parser::Parser;

#[test]
fn lexer_borrows_unescaped_tokens_and_owns_escaped() -> EcmaResult<()> {
    assert!(std::mem::size_of::<TokenKind<'_>>() <= 24);
    let src = r#"ident "plain" "esc\n" `tpl` `a\nb`; /foo[\/]bar/gi #priv"#;
    let mut lex = Lexer::new(src);

    let t = lex.next_token()?;
    assert!(matches!(t.kind, TokenKind::Ident("ident")));
    assert!(!t.has_escape());

    let t = lex.next_token()?;
    assert!(matches!(t.kind, TokenKind::String("plain")));
    assert!(!t.has_escape());

    let t = lex.next_token()?;
    assert!(matches!(t.kind, TokenKind::StringEsc(idx) if lex.get_str(idx) == "esc\n"));
    assert!(t.has_escape());

    let t = lex.next_token()?;
    assert!(matches!(
        t.kind,
        TokenKind::TemplateNoSub(idx) if matches!(
            lex.get_template(idx),
            Some(c) if matches!(
                (&c.cooked, &c.raw),
                (Some(Cow::Borrowed("tpl")), Cow::Borrowed("tpl"))
            )
        )
    ));

    let t = lex.next_token()?;
    assert!(matches!(
        t.kind,
        TokenKind::TemplateNoSub(idx) if matches!(
            lex.get_template(idx),
            Some(c) if matches!(
                (&c.cooked, &c.raw),
                (Some(Cow::Owned(cooked)), Cow::Owned(raw)) if cooked == "a\nb" && raw == r"a\nb"
            )
        )
    ));

    let t = lex.next_token()?;
    assert!(matches!(t.kind, TokenKind::Semi));

    let t = lex.next_token()?;
    assert!(matches!(t.kind, TokenKind::Slash));
    let t = lex.rescan_regex(t.byte_pos, t.span, t.flags)?;
    assert!(matches!(
        t.kind,
        TokenKind::RegExp {
            start,
            pat_len,
            flags_len,
        } if lex.regexp_parts(start, pat_len, flags_len) == (r"foo[\/]bar", "gi")
    ));

    let t = lex.next_token()?;
    assert!(matches!(t.kind, TokenKind::PrivateIdent("#priv")));
    Ok(())
}

#[test]
fn nested_parens_and_async_calls_scale_linearly() {
    let make = |open: &str, close: &str, depth: usize| {
        let mut s = String::from("(function(){return ");
        for _ in 0..depth {
            s.push_str(open);
        }
        s.push('1');
        for _ in 0..depth {
            s.push_str(close);
        }
        s.push_str(";})");
        s
    };

    for (open, close) in [("(", ")"), ("async(", ")"), ("(a=", ")")] {
        let Ok((tok10, step10)) = Parser::parse_source_step_count_for_test(&make(open, close, 10))
        else {
            assert_eq!(open, "", "depth 10 failed for {open}...{close}");
            return;
        };
        let Ok((tok50, step50)) = Parser::parse_source_step_count_for_test(&make(open, close, 50))
        else {
            assert_eq!(open, "", "depth 50 failed for {open}...{close}");
            return;
        };
        let tok_ratio = tok50 as f64 / tok10.max(1) as f64;
        let step_ratio = step50 as f64 / step10.max(1) as f64;
        assert!(
            step_ratio <= tok_ratio * 2.5,
            "non-linear step ratio for {open}...{close}: tok_ratio={tok_ratio:.2}, step_ratio={step_ratio:.2}"
        );
        // Depth 200 must either parse linearly or hit the existing nesting limit without stalling.
        let _ = Parser::parse_source_step_count_for_test(&make(open, close, 200));
    }
}

#[test]
fn arrow_vs_paren_and_async_forms() -> EcmaResult<()> {
    for valid in [
        "(a) => a",
        "((a) => (b) => a + b)",
        "async (a, b = 1) => a + b",
        "async x => x",
        "async(a, b)",
        "async(a = (b = 1))",
        "() => ({ a: 1 })",
        "((((1))))",
    ] {
        let _ = Parser::parse_source(valid)?;
    }

    for invalid in [
        "(a)\n=> a",
        "async (a)\n=> a",
        "([a]) = 1",
        "(a = 1) = 2",
        "[...a,] = x",
        "{...a,} = x",
    ] {
        assert!(
            Parser::parse_source(invalid).is_err(),
            "expected syntax error for `{invalid}`"
        );
    }
    Ok(())
}

#[test]
fn destructuring_defaults_and_cover_init() -> EcmaResult<()> {
    let _ = Parser::parse_source("({ a = 1 } = x);")?;
    let _ = Parser::parse_source("({ a = { b = 2 } } = x);")?;
    let _ = Parser::parse_source("for ({ a = 1 } of xs) {}")?;
    let _ = Parser::parse_source("for ({ a = 1 } in xs) {}")?;
    assert!(Parser::parse_source("({ a = 1 });").is_err());
    assert!(Parser::parse_source("({ a = 1, b = 2 });").is_err());
    Ok(())
}

#[test]
fn strict_mode_legacy_octal_checks() -> EcmaResult<()> {
    let _ = Parser::parse_source("077;")?;
    let _ = Parser::parse_source("077; function f() { 'use strict'; return 1; }")?;
    assert!(Parser::parse_source("'use strict'; 077;").is_err());
    assert!(Parser::parse_source("function f() { 'use strict'; return 077; }").is_err());
    assert!(Parser::parse_source("function f() { 'use strict'; return '\\07'; }").is_err());
    assert!(Parser::parse_module_source("077;").is_err());
    Ok(())
}

#[test]
fn regex_vs_division_and_templates_parse() -> EcmaResult<()> {
    for src in [
        "const x = a / b / c;",
        "function f() { return /abc/gi; }",
        "if (x) /foo/.test(s);",
        "const t = `head ${`inner ${1 + 2}`} tail`;",
        "const crlf = `a\r\nb`;",
        "tag`raw\\n${x}end`;",
    ] {
        let _ = Parser::parse_source(src)?;
    }
    Ok(())
}

#[test]
fn ast_expr_and_stmt_sizes_bounded() {
    let expr_size = std::mem::size_of::<ecmar::ast::Expr>();
    let stmt_size = std::mem::size_of::<ecmar::ast::Stmt>();
    assert!(
        expr_size <= 48,
        "Expr grew too large: {expr_size} bytes (expected <= 48)"
    );
    assert!(
        stmt_size <= 64,
        "Stmt grew too large: {stmt_size} bytes (expected <= 64)"
    );
}
