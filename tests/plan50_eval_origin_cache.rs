//! Regression tests for Plan 50 Part B: shared lazy line-starts table,
//! lazy eval caller origin formatting, and script cache support for
//! `new Function`, indirect `eval`, and URL scripts.

#![allow(clippy::panic, clippy::unwrap_used)]

use ecmar::{Realm, ScriptOrigin, VmConfig};

fn new_realm() -> Realm {
    Realm::with_config(VmConfig::default()).unwrap()
}

fn eval_string_with_origin(realm: &mut Realm, src: &str, origin: ScriptOrigin) -> String {
    let val = realm.eval_with_origin(src, origin).unwrap();
    realm.format_value(val)
}

#[test]
fn new_function_hits_script_cache() {
    let mut realm = new_realm();
    let before = realm.stats().script_cache_hits;
    let res = realm
        .eval(
            r#"
            let s = 0;
            for (let i = 0; i < 10; i++) {
                const fn = new Function('a', 'return a + 1');
                s += fn(i);
            }
            s;
            "#,
        )
        .unwrap();
    assert_eq!(res.as_number(), Some(55.0));
    assert!(
        realm.stats().script_cache_hits > before,
        "expected new Function to hit the script cache"
    );
}

#[test]
fn new_function_cached_bytecode_preserves_distinct_creation_lines() {
    let mut realm = new_realm();
    let before = realm.stats().script_cache_hits;
    let out = eval_string_with_origin(
        &mut realm,
        "const f1 = new Function('return new Error().stack');\n\
         const f2 = new Function('return new Error().stack');\n\
         f1() + '\\n---\\n' + f2();",
        ScriptOrigin::new("caller.js"),
    );
    assert!(
        realm.stats().script_cache_hits > before,
        "expected second new Function with same body to hit the script cache"
    );
    let mut parts = out.split("\n---\n");
    let s1 = parts.next().unwrap();
    let s2 = parts.next().unwrap();
    assert!(
        s1.contains("eval at <anonymous> (caller.js:1:"),
        "expected f1 stack to report creation line 1, got:\n{s1}"
    );
    assert!(
        s2.contains("eval at <anonymous> (caller.js:2:"),
        "expected f2 stack to report creation line 2, got:\n{s2}"
    );
}

#[test]
fn eval_with_origin_caches_by_url_and_start_position() {
    let mut realm = new_realm();
    let src = "new Error('boom').stack;";
    let origin_a = ScriptOrigin::new("a.js").with_start(10, 5);

    let s1 = eval_string_with_origin(&mut realm, src, origin_a.clone());
    assert!(
        s1.contains("a.js:10:5"),
        "expected first eval stack to contain a.js:10:5, got:\n{s1}"
    );
    let hits_after_first = realm.stats().script_cache_hits;
    let misses_after_first = realm.stats().script_cache_misses;

    let s2 = eval_string_with_origin(&mut realm, src, origin_a);
    assert_eq!(s1, s2);
    assert_eq!(realm.stats().script_cache_hits, hits_after_first + 1);
    assert_eq!(realm.stats().script_cache_misses, misses_after_first);

    let s_diff_url =
        eval_string_with_origin(&mut realm, src, ScriptOrigin::new("b.js").with_start(10, 5));
    assert!(
        s_diff_url.contains("b.js:10:5"),
        "expected different URL stack to contain b.js:10:5, got:\n{s_diff_url}"
    );
    assert_eq!(realm.stats().script_cache_misses, misses_after_first + 1);

    let s_diff_pos =
        eval_string_with_origin(&mut realm, src, ScriptOrigin::new("a.js").with_start(20, 3));
    assert!(
        s_diff_pos.contains("a.js:20:3"),
        "expected different start pos stack to contain a.js:20:3, got:\n{s_diff_pos}"
    );
    assert_eq!(realm.stats().script_cache_misses, misses_after_first + 2);
}

#[test]
fn resolve_line_col_handles_all_line_terminators_and_utf16_columns() {
    let mut realm = new_realm();
    // Line 1: // a (LF)
    // Line 2: // b (CRLF)
    // Line 3: // c (CR)
    // Line 4: // d (U+2028)
    // Line 5: // e (U+2029)
    // Line 6: "😀"; new Error('x').stack;
    // On line 6: '"' (1) + '😀' (2 UTF-16 units) + '"; ' (3) => `new Error` starts at col 7.
    let src = "// a\n// b\r\n// c\r// d\u{2028}// e\u{2029}\"😀\"; new Error('x').stack;";
    let stack = eval_string_with_origin(&mut realm, src, ScriptOrigin::new("terms.js"));
    assert!(
        stack.contains("terms.js:6:7"),
        "expected terms.js:6:7 for mixed terminators + emoji surrogate pair, got:\n{stack}"
    );

    // Same script with non-default start line/column on line 1 (emoji on line 1):
    // start (3, 4) + '"' (1) + '😀' (2) + '"; ' (3) => (3, 10).
    let line1_src = "\"😀\"; new Error('y').stack;";
    let line1_stack = eval_string_with_origin(
        &mut realm,
        line1_src,
        ScriptOrigin::new("emoji.js").with_start(3, 4),
    );
    assert!(
        line1_stack.contains("emoji.js:3:10"),
        "expected emoji.js:3:10 with start_col=4 + emoji surrogate pair, got:\n{line1_stack}"
    );
}
