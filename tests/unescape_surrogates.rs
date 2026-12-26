//! Regression tests for Annex B `unescape` preserving UTF-16 lone surrogates.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::*;

fn eval_str(src: &str) -> String {
    let mut r = Realm::new().unwrap();
    let v = r.eval(src).unwrap();
    r.format_value(v)
}

#[test]
fn unescape_lone_surrogates() {
    let src = r#"
function units(s) {
    const out = [];
    for (let i = 0; i < s.length; i++) out.push(s.charCodeAt(i));
    return out.join(',');
}
[
    units(unescape('%uD83D')),
    units(unescape('%ud83d')),
    units(unescape('%uDC00')),
    units(unescape('%uD83D%uD83D')),
    units(unescape('%uD83Dx')),
    units(unescape('\uD83D')),
    units(unescape('\uDC00')),
].join('|');
"#;
    assert_eq!(
        eval_str(src),
        "55357|55357|56320|55357,55357|55357,120|55357|56320"
    );
}

#[test]
fn unescape_valid_surrogate_pairs_and_mixed_inputs() {
    let src = r#"
function units(s) {
    const out = [];
    for (let i = 0; i < s.length; i++) out.push(s.charCodeAt(i));
    return out.join(',');
}
const pair = unescape('%uD83D%uDE00');
const fromMixed = unescape('\uD83D%uDC00');
[
    pair === '😀',
    units(pair),
    fromMixed.length,
    units(fromMixed),
    units(unescape('%41%uD83D%20\uDC00%u00E9')),
    units(unescape(escape('\uD83D'))),
    unescape('%2f'),
].join('|');
"#;
    assert_eq!(
        eval_str(src),
        "true|55357,56832|2|55357,56320|65,55357,32,56320,233|55357|/"
    );
}

#[test]
fn unescape_invalid_percent_u_sequences() {
    let src = r#"
[
    unescape('%u'),
    unescape('%u123'),
    unescape('%uZZZZ'),
    unescape('%uD83G'),
    unescape('%uD8%41'),
    unescape('%'),
    unescape('%Z'),
].join('|');
"#;
    assert_eq!(eval_str(src), "%u|%u123|%uZZZZ|%uD83G|%uD8A|%|%Z");
}
