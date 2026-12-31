//! Plan 50 Part A tests: `Error.captureStackTrace` must never overwrite target `host_data`,
//! must follow V8 `Error.stackTraceLimit` semantics, and must invoke `name`/`message` getters.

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
fn capture_stack_trace_preserves_all_object_types() {
    let src = r#"
function t(n, f) {
  let r;
  try {
    r = f();
  } catch (e) {
    r = '!' + (e && e.name) + ': ' + String(e && e.message);
  }
  console.log(n + ' ' + r);
}
const C = Error.captureStackTrace;

t('map', () => { let m = new Map([[1, 2]]); C(m); return m.get(1) + ',' + m.size + ',' + typeof m.stack; });
t('set', () => { let m = new Set([1]); C(m); return m.has(1) + ',' + m.size + ',' + typeof m.stack; });
t('weakmap', () => { let k = {}, m = new WeakMap([[k, 3]]); C(m); return m.get(k) + ',' + typeof m.stack; });
t('date', () => { let d = new Date(5); C(d); return d.getTime() + ',' + typeof d.stack; });
t('promise', () => { let p = Promise.resolve(1); C(p); return (p instanceof Promise) + ',' + Object.prototype.toString.call(p.then(() => 1)) + ',' + typeof p.stack; });
t('regexp', () => { let r = /a/g; C(r); return r.test('a') + ',' + r.source + ',' + typeof r.stack; });
t('u8', () => { let r = new Uint8Array(3); C(r); r[1] = 4; return r[1] + ',' + r.length + ',' + typeof r.stack; });
t('ab', () => { let r = new ArrayBuffer(3); C(r); return r.byteLength + ',' + typeof r.stack; });
t('dv', () => { let r = new DataView(new ArrayBuffer(3)); C(r); return r.getInt8(0) + ',' + typeof r.stack; });
t('arr', () => { let r = [1, 2]; C(r); return r.join(',') + ',' + typeof r.stack; });
t('func', () => { let r = function() { return 7; }; C(r); return r() + ',' + typeof r.stack; });
t('arrow', () => { let r = () => 7; C(r); return r() + ',' + typeof r.stack; });
t('cls', () => { class A {} C(A); return (new A() instanceof A) + ',' + typeof A.stack; });
t('native', () => { let r = Math.max.bind(null); C(r); return r(3, 5) + ',' + typeof r.stack; });
t('gen', () => { let g = (function*() { yield 1; yield 2; })(); g.next(); C(g); return g.next().value + ',' + typeof g.stack; });
t('boxed', () => { let g = Object(5); C(g); return (g + 1) + ',' + typeof g.stack; });
t('sym', () => { let g = Object(Symbol('q')); C(g); return g.description + ',' + typeof g.stack; });
t('args', () => (function(a) { C(arguments); a = 5; return arguments[0] + ',' + arguments.length + ',' + typeof arguments.stack; })(1));
t('iter', () => { let g = [1, 2][Symbol.iterator](); g.next(); C(g); return g.next().value + ',' + typeof g.stack; });
t('mapiter', () => { let g = new Map([[1, 2], [3, 4]]).keys(); g.next(); C(g); return g.next().value + ',' + typeof g.stack; });
t('weakref', () => { let k = { a: 1 }; let g = new WeakRef(k); C(g); return g.deref().a + ',' + typeof g.stack; });
t('intl', () => { let g = new Intl.NumberFormat('en'); C(g); return g.format(1234) + ',' + typeof g.stack; });
t('plain', () => { let o = {}; C(o); return (typeof o.stack) + ',' + o.stack.split('\n')[0]; });
t('error', () => { let e = new Error('orig'); C(e); return Error.isError(e) + ',' + e.stack.split('\n')[0]; });
t('suberr', () => { class X extends Error {} let e = new X('sub'); C(e); return Error.isError(e) + ',' + e.stack.split('\n')[0]; });
"#;

    let lines = eval_lines(src);
    assert_eq!(
        lines,
        vec![
            "map 2,1,string",
            "set true,1,string",
            "weakmap 3,string",
            "date 5,string",
            "promise true,[object Promise],string",
            "regexp true,a,string",
            "u8 4,3,string",
            "ab 3,string",
            "dv 0,string",
            "arr 1,2,string",
            "func 7,string",
            "arrow 7,string",
            "cls true,string",
            "native 5,string",
            "gen 2,string",
            "boxed 6,string",
            "sym q,string",
            "args 5,1,string",
            "iter 2,string",
            "mapiter 3,string",
            "weakref 1,string",
            "intl 1,234,string",
            "plain string,Error",
            "error true,Error: orig",
            "suberr true,Error: sub",
        ]
    );
}

#[test]
fn capture_stack_trace_rejects_invalid_and_nonextensible_targets() {
    let src = r#"
function t(n, f) {
  let r;
  try {
    r = f();
  } catch (e) {
    r = '!' + e.name + ': ' + e.message;
  }
  console.log(n + ' ' + r);
}
const C = Error.captureStackTrace;

t('proxy', () => {
  let l = [];
  let r = new Proxy({}, { defineProperty(a, b, c) { l.push(b); return Reflect.defineProperty(a, b, c); } });
  C(r);
  return 'ok:' + l;
});
t('frozen', () => {
  let o = Object.freeze({});
  try {
    C(o);
    return 'unexpected';
  } catch (e) {
    return e.name + ':' + o.hasOwnProperty('stack');
  }
});
t('nonext', () => {
  let o = Object.preventExtensions({});
  try {
    C(o);
    return 'unexpected';
  } catch (e) {
    return e.name + ':' + o.hasOwnProperty('stack');
  }
});
t('prim', () => C(1));
t('undef', () => C());
t('desc', () => {
  let o = {};
  C(o);
  let d = Object.getOwnPropertyDescriptor(o, 'stack');
  return Object.keys(d).join(',') + '|' + d.enumerable + '|' + d.configurable;
});
t('set', () => {
  let o = {};
  C(o);
  o.stack = 'z';
  return o.stack;
});
"#;

    let lines = eval_lines(src);
    assert_eq!(
        lines,
        vec![
            "proxy !TypeError: invalid_argument",
            "frozen TypeError:false",
            "nonext TypeError:false",
            "prim !TypeError: invalid_argument",
            "undef !TypeError: invalid_argument",
            "desc get,set,enumerable,configurable|false|true",
            "set z",
        ]
    );
}

#[test]
fn capture_stack_trace_headers_and_limits() {
    let src = r#"
const C = Error.captureStackTrace;
const h = s => s.split('\n')[0];

console.log('hdr-late-msg', (() => { let e = new Error('a'); e.message = 'b'; return h(e.stack); })());
console.log('hdr-late-name', (() => { let e = new Error('a'); e.name = 'Foo'; return h(e.stack); })());
console.log('hdr-sub', (() => { class X extends Error { constructor(m) { super(m); this.name = 'X'; } } return h(new X('m').stack); })());
console.log('hdr-subproto', (() => { class X extends Error {} X.prototype.name = 'Y'; return h(new X('m').stack); })());
console.log('hdr-sub2', (() => { class X extends TypeError {} return h(new X('m').stack); })());
console.log('hdr-cap', (() => { let o = { name: 'N', message: 'M' }; C(o); return h(o.stack); })());
console.log('hdr-cap-late', (() => { let o = { name: 'N', message: 'M' }; C(o); o.message = 'Z'; return h(o.stack); })());
console.log('hdr-cap-plain', (() => { let o = {}; C(o); return h(o.stack); })());
console.log('hdr-getter', (() => {
  let n = 0;
  let o = { get message() { n++; return 'g'; } };
  C(o);
  let s1 = h(o.stack);
  let s2 = h(o.stack);
  return s1 + '|' + s2 + '|' + n;
})());
console.log('hdr-empty', h(new Error().stack));
console.log('hdr-aggregate', h(new AggregateError([], 'z').stack));
console.log('hdr-objmsg', h(new Error({ toString() { return 'O'; } }).stack));

const orig = Error.stackTraceLimit;
Error.stackTraceLimit = 0;
console.log('limit0', new Error('x').stack);
Error.stackTraceLimit = 1;
console.log('limit1', new Error('x').stack.split('\n').length);
Error.stackTraceLimit = '3';
console.log('limitstr', typeof new Error('x').stack);
console.log('limitstr-cap', (() => { let o = {}; C(o); return typeof o.stack; })());
Error.stackTraceLimit = undefined;
console.log('limitundef', typeof new Error('x').stack);
delete Error.stackTraceLimit;
console.log('limitdel', typeof new Error('x').stack);
console.log('limitdel-cap', (() => { let o = {}; C(o); return typeof o.stack; })());
Error.stackTraceLimit = orig;
"#;

    let lines = eval_lines(src);
    assert_eq!(
        lines,
        vec![
            "hdr-late-msg Error: b",
            "hdr-late-name Foo: a",
            "hdr-sub X: m",
            "hdr-subproto Y: m",
            "hdr-sub2 TypeError: m",
            "hdr-cap N: M",
            "hdr-cap-late N: Z",
            "hdr-cap-plain Error",
            "hdr-getter Error: g|Error: g|1",
            "hdr-empty Error",
            "hdr-aggregate AggregateError: z",
            "hdr-objmsg Error: O",
            "limit0 Error: x",
            "limit1 2",
            "limitstr undefined",
            "limitstr-cap undefined",
            "limitundef undefined",
            "limitdel undefined",
            "limitdel-cap undefined",
        ]
    );
}

#[test]
fn capture_stack_trace_survives_gc() {
    let mut realm = Realm::new().expect("failed to create realm");
    realm
        .eval_with_origin(
            r#"
function Foo() {}
const target = new Foo();
const d = new Date(42);
function capture() {
  Error.captureStackTrace(target);
  Error.captureStackTrace(d);
}
capture.call(target);
"#,
            ScriptOrigin::new("gc_cap.js"),
        )
        .expect("setup failed");

    realm.vm_mut().collect_garbage();

    realm
        .eval_with_origin(
            r#"
console.log(d.getTime());
console.log(target.stack.split('\n')[0]);
console.log(target.stack.includes('gc_cap.js'));
console.log(d.stack.includes('gc_cap.js'));
"#,
            ScriptOrigin::new("gc_cap_read.js"),
        )
        .expect("read failed");

    let lines: Vec<&str> = realm
        .console_output()
        .iter()
        .map(|entry| entry.message.as_str())
        .collect();
    assert_eq!(lines, vec!["42", "Error", "true", "true"]);
}
