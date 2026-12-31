//! Plan 50 Part F items 1 & 2 tests:
//! 1. Class static blocks hoist and pre-initialize top-level function declarations.
//! 2. Sloppy direct and indirect `eval` allow top-level functions to capture `let`/`const`
//!    bindings from the same `eval` while still hoisting and binding in the enclosing var scope.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::{Realm, ScriptOrigin};

fn eval_lines(source: &str) -> Vec<String> {
    let mut realm = Realm::new().expect("failed to create realm");
    realm
        .eval_with_origin(source, ScriptOrigin::new("<anonymous>"))
        .expect("eval_with_origin failed");
    realm
        .console_output()
        .iter()
        .map(|entry| entry.message.clone())
        .collect()
}

#[test]
fn static_block_hoists_functions() {
    let src = r#"
function t(n, f) {
  let r;
  try {
    r = f();
  } catch (e) {
    r = '!' + (e && e.name) + ' ' + String(e && e.message);
  }
  console.log(n + ' ' + r);
}

t('static-late', () => {
  let r;
  (class { static { r = a(); function a() { return b(); } function b() { return 2; } } });
  return r;
});

t('static-late-strictless', () => {
  let r;
  (class { static { function a() { return 1; } r = a(); } });
  return r;
});

t('14static', () => {
  let r = [];
  (class { static { function top() { return bot(); } function bot() { return 'bot'; } r.push(top()); } });
  return r.join(',');
});

t('15static', () => {
  let r = [];
  (class { static { const cc = () => dd(); r.push(cc()); function dd() { return typeof cc; } } });
  return r.join(',');
});
"#;
    assert_eq!(
        eval_lines(src),
        vec![
            "static-late 2",
            "static-late-strictless 1",
            "14static bot",
            "15static function",
        ]
    );
}

#[test]
fn sloppy_eval_functions_capture_eval_lexicals() {
    let src = r#"
function t(n, f) {
  let r;
  try {
    r = f();
  } catch (e) {
    r = '!' + (e && e.name) + ' ' + String(e && e.message);
  }
  console.log(n + ' ' + r);
}

t('eval-const', () => {
  let r;
  eval('const cc=()=>dd();r=cc();function dd(){return typeof cc}');
  return r + ',' + typeof dd;
});

t('eval-let', () => {
  let r;
  eval('let q=3;r=dd();function dd(){return q}');
  return r + ',' + dd();
});

t('ieval-let', () => {
  (0, eval)('let q1=3;globalThis.r1=dd1();function dd1(){return q1}');
  return r1 + ',' + globalThis.dd1();
});

t('15ev', () => {
  let r = [];
  (function (r) {
    eval('const cc=()=>dd();r.push(cc());function dd(){return typeof cc}');
  })(r);
  return r.join(',');
});
"#;
    assert_eq!(
        eval_lines(src),
        vec![
            "eval-const function,function",
            "eval-let 3,3",
            "ieval-let 3,3",
            "15ev function",
        ]
    );
}
