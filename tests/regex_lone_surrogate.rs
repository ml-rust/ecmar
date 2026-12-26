//! Regression tests for Unicode (`u`/`v`) regex matching on lone surrogates.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::*;

fn eval_str(src: &str) -> String {
    let mut r = Realm::new().unwrap();
    let v = r.eval(src).unwrap();
    r.format_value(v)
}

#[test]
fn lone_surrogate_matrix_test_exec_search_replace() {
    let src = r#"
const cases = [
    ['^[^]+$', true, true, true, true],
    ['^[\\s\\S]+$', true, true, true, true],
    ['^[\\0-\\u{10FFFF}]+$', true, true, true, true],
    ['^[\\u{D000}-\\u{E000}]+$', true, false, true, false],
    ['^\\p{Any}+$', true, true, true, true],
    ['^\\p{Cs}+$', true, false, true, false],
    ['^\\p{C}+$', true, false, true, false],
    ['^\\P{L}+$', true, false, true, true],
    ['^[^a]+$', true, true, true, true],
    ['^\\p{Surrogate}+$', true, false, true, false],
    ['^[\\ud83d]+$', true, false, false, false],
    ['^[^\\ud83d]+$', false, false, false, true],
    ['^[\\w\\W]+$', true, true, true, true],
    ['^[\\d\\D]+$', true, true, true, true],
];
const inputs = ['\ud83d', 'x\ud83d', '\ude00\ud83d', '\ud83d\ude00'];
const flags = ['u', 'v'];
const failures = [];
for (const [pattern, ...expected] of cases) {
    for (let i = 0; i < inputs.length; i++) {
        const s = inputs[i];
        const exp = expected[i];
        for (const f of flags) {
            const reTest = new RegExp(pattern, f);
            const reExec = new RegExp(pattern, f);
            const reSearch = new RegExp(pattern, f);
            const reReplace = new RegExp(pattern, f);
            const gotTest = reTest.test(s);
            const execRes = reExec.exec(s);
            const gotExec = execRes !== null && execRes[0] === s;
            const gotSearch = s.search(reSearch);
            const expSearch = exp ? 0 : -1;
            const gotReplace = s.replace(reReplace, 'R');
            const expReplace = exp ? 'R' : s;
            if (gotTest !== exp || gotExec !== exp || gotSearch !== expSearch || gotReplace !== expReplace) {
                failures.push(`/${pattern}/${f} input[${i}]: test=${gotTest} exec=${gotExec} search=${gotSearch} replace_ok=${gotReplace === expReplace} expected=${exp}`);
            }
        }
    }
}
failures.join('\n');
"#;
    assert_eq!(eval_str(src), "");
}

#[test]
fn lone_surrogate_global_and_match_consistency() {
    let src = r#"
const checks = [
    new RegExp('^[^]+$', 'ug').test('\ud83d') === true,
    new RegExp('^[^]+$', 'vg').test('\ud83d') === true,
    new RegExp('^[\\u{D000}-\\u{E000}]+$', 'ug').exec('\ud83d')?.[0] === '\ud83d',
    new RegExp('^[\\u{D000}-\\u{E000}]+$', 'vg').exec('\ud83d')?.[0] === '\ud83d',
    new RegExp('^[\\u{D000}-\\u{E000}]+$', 'u').exec('\ud83d\ude00') === null,
    new RegExp('^\\p{Cs}+$', 'u').exec('\ude00\ud83d')?.[0] === '\ude00\ud83d',
    new RegExp('^\\p{Cs}+$', 'v').exec('\ude00\ud83d')?.[0] === '\ude00\ud83d',
    new RegExp('^\\p{Surrogate}+$', 'u').test('\ud83d') === true,
    new RegExp('^\\p{Surrogate}+$', 'v').test('\ud83d') === true,
    new RegExp('^[\\ud83d]+$', 'u').test('\ud83d') === true,
    new RegExp('^[\\ud83d]+$', 'v').test('\ud83d') === true,
    new RegExp('^[\\ud83d]+$', 'u').test('\ud83d\ude00') === false,
    new RegExp('^[\\ud83d]+$', 'v').test('\ud83d\ude00') === false,
    new RegExp('^[^\\ud83d]+$', 'u').test('\ud83d\ude00') === true,
    new RegExp('^[^\\ud83d]+$', 'v').test('\ud83d\ude00') === true,
    new RegExp('^[^\\ud83d]+$', 'u').test('\ud83d') === false,
    new RegExp('^[^\\ud83d]+$', 'v').test('\ud83d') === false,
    '\ud83d'.match(new RegExp('^[^a]+$', 'v'))?.[0] === '\ud83d',
    '\ud83d'.match(new RegExp('^[\\0-\\u{10FFFF}]+$', 'v'))?.[0] === '\ud83d',
];
checks.every(Boolean).toString();
"#;
    assert_eq!(eval_str(src), "true");
}
