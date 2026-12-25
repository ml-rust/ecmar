//! Regression tests for linear-time nested-parentheses and delimiter parsing.

use ecmar::EcmaError;
use ecmar::parser::Parser;

fn repeat_wrap(open: &str, depth: usize, close: &str) -> String {
    let mut s = String::with_capacity(14 + (open.len() + close.len()) * depth);
    s.push_str("(function(){");
    for _ in 0..depth {
        s.push_str(open);
    }
    s.push('1');
    for _ in 0..depth {
        s.push_str(close);
    }
    s.push_str("})");
    s
}

const SHAPES: &[(&str, &str, &str)] = &[
    ("parenAssign", "(a=", ")"),
    ("iifeInDefault", "(a=function(){return ", "})"),
    ("strict", "(function(){'use strict';return ", "})"),
    ("asyncCall", "async(a=", ")"),
    ("objPat", "[a=", "]"),
    ("paren", "(", ")"),
    ("arrow", "(a=>", ")"),
    ("arrowDef", "(a=1,b)=>(", ")"),
    ("objDef", "({a:b=", "})"),
    ("comma", "(a,b=", ")"),
    ("tmpl", "(a=`${", "}`)"),
];

fn is_depth_error(err: &EcmaError) -> bool {
    matches!(err, EcmaError::SyntaxError(msg) if msg == "Maximum parser nesting depth exceeded")
}

#[test]
fn nested_shapes_depths_20_and_200_are_linear_or_depth_limited() {
    for &(name, open, close) in SHAPES {
        for &depth in &[20usize, 200usize] {
            let src = repeat_wrap(open, depth, close);
            match Parser::parse_source_step_count_for_test(&src) {
                Ok((tokens, steps)) => {
                    assert!(
                        steps <= 3 * tokens,
                        "shape {name} depth {depth}: steps {steps} exceeded 3 * tokens ({tokens})"
                    );
                }
                Err(err) => {
                    assert!(
                        is_depth_error(&err),
                        "shape {name} depth {depth}: unexpected error {err:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn nested_shapes_step_ratio_stays_bounded() {
    for &(name, open, close) in SHAPES {
        let mut prev_ratio = None;
        for &depth in &[8usize, 16, 24, 40, 80] {
            let src = repeat_wrap(open, depth, close);
            match Parser::parse_source_step_count_for_test(&src) {
                Ok((tokens, steps)) => {
                    let ratio = steps as f64 / tokens.max(1) as f64;
                    assert!(
                        steps <= 3 * tokens,
                        "shape {name} depth {depth}: steps {steps} > 3 * tokens ({tokens}), ratio={ratio:.2}"
                    );
                    if let Some(first) = prev_ratio {
                        assert!(
                            ratio <= first + 0.5,
                            "shape {name} depth {depth}: step ratio grew from {first:.2} to {ratio:.2}"
                        );
                    } else {
                        prev_ratio = Some(ratio);
                    }
                }
                Err(err) => {
                    assert!(
                        is_depth_error(&err),
                        "shape {name} depth {depth}: unexpected error {err:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn arrow_param_syntax_and_early_errors_preserved() {
    let cases = [
        "(1) => 1",
        "(a + b) => 1",
        "async (1) => 1",
        "(a, a) => 1",
        "(a)\n=> 1",
        "async\n(a) => 1",
    ];
    for src in cases {
        let err =
            Parser::parse_source(src).expect_err(&format!("expected SyntaxError for {src:?}"));
        match err {
            EcmaError::SyntaxError(msg) => {
                assert!(!msg.is_empty(), "empty SyntaxError message for {src:?}");
                assert_ne!(
                    msg, "Maximum parser nesting depth exceeded",
                    "unexpected depth error for {src:?}"
                );
            }
            other => panic!("expected SyntaxError for {src:?}, got {other:?}"),
        }
    }
}

#[test]
fn legacy_octal_strict_check_with_prefix_table() {
    let err = Parser::parse_source("(function(){'use strict'; return 010;})").unwrap_err();
    assert!(
        matches!(&err, EcmaError::SyntaxError(msg) if msg.contains("Octal literals")),
        "expected octal SyntaxError, got {err:?}"
    );
    assert!(Parser::parse_source("(function(){ return 010;})").is_ok());
}
