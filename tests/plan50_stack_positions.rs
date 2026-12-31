//! Plan 50 Part D2 tests: V8-compatible stack positions, native builtin frames on direct
//! throws, receiver formatting, arrow `this` stability, async await frame deduplication,
//! and GC/Function stack location preservation.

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
fn native_builtin_frames_on_direct_throw() {
    let src = r#"
function S(e) {
  return String(e && e.stack)
    .split('\n')
    .filter(l => /anonymous/.test(l) && /^ +at /.test(l))
    .map(l => l.trim().replace(/evalmachine\.<anonymous>/g, '<anonymous>'))
    .slice(0, 6)
    .join(' | ');
}
function t(n, f) {
  let q;
  try { q = f(); } catch (e) { q = e; }
  const s = S(q).replace(/\| at t \(.*$/, '').replace(/ at t \(.*$/, '').trim();
  console.log(n + ': ' + s);
}
t('json', () => JSON.parse('{'));
t('range2', () => 'a'.repeat(-1));
t('range3', () => (1).toFixed(200));
t('nonfn', () => [1].map(3));
t('regex', () => new RegExp('('));
t('ieval', () => (0, eval)('throw new Error("m")'));
"#;
    let lines = eval_lines(src);
    assert!(
        lines[0].starts_with("json: at JSON.parse (<anonymous>) | at <anonymous>:"),
        "{}",
        lines[0]
    );
    assert!(
        lines[1].starts_with("range2: at String.repeat (<anonymous>) | at <anonymous>:"),
        "{}",
        lines[1]
    );
    assert!(
        lines[2].starts_with("range3: at Number.toFixed (<anonymous>) | at <anonymous>:"),
        "{}",
        lines[2]
    );
    assert!(
        lines[3].starts_with("nonfn: at Array.map (<anonymous>) | at <anonymous>:"),
        "{}",
        lines[3]
    );
    assert!(
        lines[4].starts_with("regex: at new RegExp (<anonymous>) | at <anonymous>:"),
        "{}",
        lines[4]
    );
    assert!(lines[5].contains("at eval (<anonymous>)"), "{}", lines[5]);
}

#[test]
fn call_member_and_formatting_positions() {
    let src = r#"
function S(e) {
  return String(e && e.stack)
    .split('\n')
    .filter(l => /anonymous/.test(l) && /^ +at /.test(l))
    .map(l => l.trim())
    .slice(0, 4)
    .join(' | ');
}
function t(n, f) {
  let r;
  for (let i = 0; i < 60; i++) {
    let q;
    try { q = f(); } catch (e) { q = e; }
    const s = S(q).replace(/\| at t \(.*$/, '').replace(/ at t \(.*$/, '').trim();
    if (i && s !== r) {
      console.log(n + ' CHANGED at ' + i + ' ' + r + ' => ' + s);
      return;
    }
    r = s;
  }
  console.log(n + ': ' + r);
}
const u = undefined, o = { a: {}, f() { throw new Error('q'); }, set s(v) { throw new Error('s'); } };
t('call-undef-prop', () => { o.zz(); });
t('set-undef', () => { u.a = 1; });
t('set-undef2', () => { o.b.c = 1; });
t('setter', () => { o.s = 1; });
t('method', () => o.f());
t('tag', () => { return u`a`; });
t('chaincall', () => { return o.a.b(); });
t('chaincall2', () => { return o.a.toString().foo(); });
t('iife', () => { (function() { throw new Error('m'); })(); });
t('arrowi', () => { (() => { throw new Error('m'); })(); });
t('objm2', () => { const q = { k: { j: () => { throw new Error('m'); } } }; q.k.j(); });
t('class-p', () => { class A { #m() { throw new Error('m'); } k() { this.#m(); } } return new A().k(); });
t('getown', () => { const q = Object.create({ m() { throw new Error('m'); } }); q.m(); });
t('ctor3', () => { class A { constructor() { throw new Error('A'); } } class B extends A { constructor() { super(); } } return new B(); });
"#;
    let lines = eval_lines(src);
    assert!(
        !lines.iter().any(|l| l.contains("CHANGED")),
        "unstable stack: {lines:?}"
    );
    let find = |prefix: &str| {
        lines
            .iter()
            .find(|l| l.starts_with(prefix))
            .expect("missing expected prefix")
    };
    assert!(
        find("class-p:").starts_with("class-p: at #m ("),
        "{}",
        find("class-p:")
    );
    assert!(
        find("getown:").starts_with("getown: at Object.m ("),
        "{}",
        find("getown:")
    );
    assert!(
        find("objm2:").starts_with("objm2: at Object.j ("),
        "{}",
        find("objm2:")
    );
    assert!(
        !find("set-undef:").contains(":1:1"),
        "{}",
        find("set-undef:")
    );
    assert!(!find("setter:").contains(":1:1"), "{}", find("setter:"));
    assert!(!find("ctor3:").contains(":1:1"), "{}", find("ctor3:"));
}

#[test]
fn stack_new_function_immediate_positions() {
    let src = r#"
try { new Function('a', 'return a.b.c')({}); } catch (e) { console.log(e.stack.split('\n').slice(0, 2).join('|')); }
try { new Function('a', 'throw new Error("m")')({}); } catch (e) { console.log(e.stack.split('\n').slice(0, 2).join('|')); }
"#;
    let lines = eval_lines(src);
    assert_eq!(lines.len(), 2);
    assert!(lines[0].contains("<anonymous>:3:12"), "{}", lines[0]);
    assert!(lines[1].contains("<anonymous>:3:7"), "{}", lines[1]);
}

#[test]
fn stack_after_gc_preserves_locations() {
    let src = r#"
const errs = [];
for (let i = 0; i < 400; i++) {
  let f = new Function('a', '\n'.repeat(i % 7) + 'throw new Error("e' + i + '")');
  try { f(); } catch (e) { errs.push([i, e]); }
  f = null;
}
let junk = [];
for (let i = 0; i < 3000; i++) {
  new Function('return function zz' + i + '(){return ' + i + '}')();
  junk[i % 50] = new Array(200).fill(i);
}
if (typeof gc == 'function') gc();
let bad = 0, first = '';
for (const [i, e] of errs) {
  const m = /<anonymous>:(\d+):(\d+)\)/.exec(e.stack);
  const want = (3 + i % 7) + ':7';
  if (!m || m[1] + ':' + m[2] !== want) {
    bad++;
    first = first || (want + ' got ' + e.stack.slice(0, 200));
  }
}
console.log('bad', bad, first);
"#;
    let mut realm = Realm::new().expect("failed to create realm");
    realm
        .eval_with_origin(src, ScriptOrigin::new("gc_stack.js"))
        .expect("eval_with_origin failed");
    let lines: Vec<String> = realm
        .console_output()
        .iter()
        .map(|entry| entry.message.clone())
        .collect();
    assert_eq!(lines, vec!["bad 0 "]);
}

#[test]
fn stack_async_deduplicates_sync_promise_ctor_frame() {
    let src = r#"
(async () => {
  const S = e => String(e.stack).split('\n').slice(1).filter(l => /anonymous/.test(l)).map(l => l.trim()).join(' | ');
  try {
    await new Promise((r, j) => { throw new Error('m'); });
  } catch (e) {
    console.log('ctor ' + S(e));
  }
})();
"#;
    let mut realm = Realm::new().expect("failed to create realm");
    realm
        .eval_with_origin(src, ScriptOrigin::new("<anonymous>"))
        .expect("eval_with_origin failed");
    realm.drain_microtasks().expect("drain_microtasks failed");
    let lines: Vec<String> = realm
        .console_output()
        .iter()
        .map(|entry| entry.message.clone())
        .collect();
    assert_eq!(lines.len(), 1);
    assert!(
        !lines[0].contains("at async "),
        "duplicate async awaited frame: {}",
        lines[0]
    );
}
