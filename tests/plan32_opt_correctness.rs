//! Regression tests for optimizing JIT (`src/jit/opt/lower.rs`) correctness:
//! - Array hole writes (`StoreSeqElement`) must deopt on `TAG_EMPTY` so
//!   `Array.prototype` setters and read-only indexed properties run.
//! - Frozen/non-writable array writes must deopt.
//! - Loop and call/callback/closure/deopt parity across interpreter, default JIT,
//!   sync JIT, and Cranelift-only (`NOBASE`, `hot_threshold = 8`) modes.

use ecmar::{EcmaResult, Realm, VmConfig};

fn modes() -> [(&'static str, VmConfig); 4] {
    [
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
        ("default_jit", VmConfig::default()),
        (
            "sync_jit",
            VmConfig {
                sync_jit: true,
                ..VmConfig::default()
            },
        ),
        (
            "sync_jit_nobase_hot8",
            VmConfig {
                sync_jit: true,
                baseline_threshold: u32::MAX,
                hot_threshold: 8,
                ..VmConfig::default()
            },
        ),
    ]
}

fn eval_captured(cfg: VmConfig, script: &str) -> EcmaResult<String> {
    let wrapped = format!(
        "var __plan32_out = [];\n\
         var console = {{ log: function () {{\n\
             var parts = [];\n\
             for (var i = 0; i < arguments.length; i++) parts.push(String(arguments[i]));\n\
             __plan32_out.push(parts.join(' '));\n\
         }} }};\n\
         {script}\n\
         __plan32_out.join('\\n');"
    );
    let mut realm = Realm::with_config(cfg)?;
    let val = realm.eval(&wrapped)?;
    Ok(realm.format_value(val))
}

fn assert_parity(name: &str, script: &str) -> EcmaResult<String> {
    let mut iter = modes().into_iter();
    let Some((_, interp_cfg)) = iter.next() else {
        return Ok(String::new());
    };
    let interp_out = eval_captured(interp_cfg, script)?;
    for (mode, cfg) in iter {
        let out = eval_captured(cfg, script)?;
        assert_eq!(
            out, interp_out,
            "case={name} mode={mode} diverged from interpreter"
        );
    }
    Ok(interp_out)
}

#[test]
fn hole_setter_parity() -> EcmaResult<()> {
    let script = r##"
function fill(a, v, n) { for (var i = 0; i < n; i++) a[i] = v; return a; }
var W = typeof WARM === 'undefined' ? 200 : WARM;
for (var i = 0; i < W; i++) fill(new Array(8).fill(0), 1, 8);
var l = [];
Object.defineProperty(Array.prototype, 1, { set: function (v) { l.push(v); }, configurable: true });
var a = fill([1, , 3], 5, 3); var own = a.hasOwnProperty(1); delete Array.prototype[1];
var b = []; Object.defineProperty(Array.prototype, 2, { set: function (v) { l.push('s' + v); }, configurable: true }); var c = fill([1, 1], 6, 4); delete Array.prototype[2];
console.log(l.join() + ' ' + own + ' ' + c.hasOwnProperty(2));
"##;
    let out = assert_parity("hole_setter", script)?;
    assert_eq!(out, "5,s6 false false");
    Ok(())
}

#[test]
fn hole_readonly_proto_parity() -> EcmaResult<()> {
    let script = r##"
function fillSloppy(a, v, n) { for (var i = 0; i < n; i++) a[i] = v; return a; }
function fillStrict(a, v, n) { 'use strict'; for (var i = 0; i < n; i++) a[i] = v; return a; }
for (var i = 0; i < 200; i++) {
    fillSloppy(new Array(8).fill(0), 1, 8);
    fillStrict(new Array(8).fill(0), 1, 8);
}
Object.defineProperty(Array.prototype, 1, { value: 99, writable: false, configurable: true });
try {
    var a = [1, , 3];
    fillSloppy(a, 5, 3);
    var sloppyRes = a[0] + ',' + a[1] + ',' + a[2] + ',' + a.hasOwnProperty(1);

    var b = [1, , 3];
    var strictErr = 'none';
    try {
        fillStrict(b, 5, 3);
    } catch (e) {
        strictErr = e.name;
    }
    var strictRes = strictErr + ',' + b[0] + ',' + b[1] + ',' + b[2] + ',' + b.hasOwnProperty(1);
    console.log(sloppyRes + ' ' + strictRes);
} finally {
    delete Array.prototype[1];
}
"##;
    let out = assert_parity("hole_readonly_proto", script)?;
    assert_eq!(out, "5,99,5,false TypeError,5,99,3,false");
    Ok(())
}

#[test]
fn opt_loops_parity() -> EcmaResult<()> {
    let script = r##"
// The optimiser may keep a check only while nothing can change it. Each case changes something halfway.
var out = [];
function T(name, f) { var r; try { r = f(); } catch (e) { r = 'throws ' + e.name; } console.log(name, r); }
function sh(v) { return Object.is(v, -0) ? '-0' : Array.isArray(v) ? '[' + v.map(sh).join() + ']' : String(v); }
function warm(f, mk, n) { for (var i = 0; i < (n || 200); i++) f.apply(null, mk(i)); }
function ints(n) { var a = []; for (var i = 0; i < n; i++) a.push(i); return a; }

function sum(a) { var s = 0; for (var i = 0; i < a.length; i++) s += a[i]; return s; }
warm(sum, function () { return [ints(50)]; });
T('sum double', function () { return sum([1, 2.5, 3]); });
T('sum overflow', function () { return sum([2147483647, 2147483647, 1]); });
T('sum strings', function () { return sum([1, 2, 'x', 3]); });
T('sum hole', function () { return sum([1, , 3]); });
T('sum hole + proto', function () { Array.prototype[1] = 100; try { return sum([1, , 3]); } finally { delete Array.prototype[1]; } });
T('sum -0', function () { return sh(sum([-0, -0])); });
T('sum valueOf shrinks array', function () { var a = ints(20); a[5] = { valueOf: function () { a.length = 8; return 1; } }; return sum(a); });
T('sum valueOf grows array', function () { var a = ints(5); var k = 0; a[2] = { valueOf: function () { if (k++ < 1) a.push(50, 60); return 1; } }; return sum(a); });
T('sum valueOf makes double', function () { var a = ints(9); a[3] = { valueOf: function () { a[6] = 0.5; a[7] = 'q'; return 1; } }; return sum(a); });
T('sum array-like', function () { return sum({ length: 3, 0: 1, 1: 2, 2: 3 }); });
T('sum getter length', function () { var n = 0; var o = { get length() { n++; return 3; }, 0: 1, 1: 2, 2: 3 }; return sum(o) + '/' + n; });
T('sum string arg', function () { return sum('123'); });
T('sum typed', function () { return sum(new Uint8Array([250, 250])) + ' ' + sum(new Float32Array([0.1])); });
T('sum frozen', function () { return sum(Object.freeze([1, 2, 3])); });
T('sum proxy', function () { var l = []; var r = sum(new Proxy([1, 2], { get: function (t, k, x) { l.push(String(k)); return Reflect.get(t, k, x); } })); return r + ' ' + l.join(); });

function mul(a, k) { var r = []; for (var i = 0; i < a.length; i++) r.push(a[i] * k); return r; }
warm(mul, function () { return [ints(30), 3]; });
T('mul -0', function () { return sh(mul([0, -1, 5], -0)) + sh(mul([0, 1], -3)); });
T('mul big', function () { return mul([2147483647, 65536], 65536).join(); });
T('mul bigint', function () { return mul([1n, 2n], 3n).join(); });
T('mul mixed bigint', function () { return mul([1n, 2], 3n).join(); });

function arith(a, b) { var o = []; for (var i = 0; i < 4; i++) o.push(a % b, a / b, a - b, (a | 0) >>> b, a << b, ~a, -a, a ^ b, a >> 1, Math.imul(a, b)); return o; }
warm(arith, function (i) { return [i, 7]; });
[[-7, 7], [7, -7], [-0, 3], [5, 0], [-2147483648, -1], [2147483647, 31], [4294967295, 32], [1.5, 2], [NaN, 1], [Infinity, 2], ['12', '5'], [null, undefined], [true, 2]].forEach(function (p) { T('arith ' + p.map(sh), function () { return sh(arith(p[0], p[1]).slice(0, 10)); }); });

function cnt(n) { var c = 0; for (var i = n; i < n + 5; i++) c = i; return c; }
warm(cnt, function (i) { return [i]; });
T('cnt overflow', function () { return cnt(2147483645); });
T('cnt min', function () { return cnt(-2147483648); });
T('cnt frac', function () { return cnt(0.5); });
T('cnt 2^53', function () { return (function () { var c = 0; for (var i = 9007199254740990; i < 9007199254740992; i++) c++; return c; })(); });
function down(a) { var s = ''; for (var i = a.length - 1; i >= 0; i--) s += a[i]; return s; }
warm(down, function () { return [ints(9)]; }); T('down', function () { return down([1, , 'z']); });
function stride(a, k) { var s = 0; for (var i = 0; i < a.length; i += k) s += a[i]; return s; }
warm(stride, function () { return [ints(40), 3]; }); T('stride', function () { return [stride([1, 2, 3], 1.5), stride([1, 2, 3], 2), stride(ints(5), -0 + 4)].join(); });
function off(a) { var s = 0; for (var i = 0; i < a.length; i++) s += a[i + 1] - a[i - 1]; return s; }
warm(off, function () { return [ints(9)]; }); T('off by one', function () { return off(ints(9)) + ' ' + off([1]); });
function neg(a, j) { var s = 0; for (var i = j; i < a.length; i++) s += a[i] === undefined ? 1000 : a[i]; return s; }
warm(neg, function () { return [ints(9), 0]; }); T('negative index', function () { var a = ints(4); a[-1] = 7; return neg(a, -2); });

// writes
function fill(a, v, n) { for (var i = 0; i < n; i++) a[i] = v; return a; }
warm(fill, function () { return [new Array(8).fill(0), 1, 8]; });
T('fill append', function () { return sh(fill([1], 5, 4)); });
T('fill double', function () { return sh(fill([1, 2, 3], 0.5, 3)); });
T('fill object', function () { return JSON.stringify(fill([1, 2, 3], { a: 1 }, 2)); });
T('fill frozen', function () { return sh(fill(Object.freeze([1, 2]), 5, 2)); });
T('fill frozen strict', function () { 'use strict'; var f = function (a, v) { 'use strict'; for (var i = 0; i < 2; i++) a[i] = v; return a; }; warm(f, function () { return [[1, 2], 3]; }); return f(Object.freeze([1, 2]), 9); });
T('fill not extensible', function () { return sh(fill(Object.preventExtensions([1]), 5, 3)); });
T('fill setter on proto', function () { var l = []; Object.defineProperty(Array.prototype, 2, { set: function (v) { l.push(v); }, configurable: true }); try { var a = fill([1, 1], 5, 4); return l.join() + ' ' + a.length; } finally { delete Array.prototype[2]; } });
T('fill hole setter', function () { var l = []; Object.defineProperty(Array.prototype, 1, { set: function (v) { l.push(v); }, configurable: true }); try { var a = fill([1, , 3], 5, 3); return l.join() + ' ' + (1 in a) + a.hasOwnProperty(1); } finally { delete Array.prototype[1]; } });
T('fill u8 clamp', function () { return [fill(new Uint8Array(2), 300, 3), fill(new Uint8ClampedArray(2), 300.5, 3), fill(new Int16Array(2), -40000.9, 2), fill(new Float32Array(1), 0.1, 1), fill(new Int8Array(1), NaN, 1)].map(String).join(';'); });
T('fill bigint64 with number', function () { return fill(new BigInt64Array(2), 1, 2); });
T('fill u8 valueOf', function () { var n = 0; return fill(new Uint8Array(3), { valueOf: function () { return ++n; } }, 5) + ' ' + n; });
function copy(a, b) { for (var i = 0; i < b.length; i++) a[i] = b[i]; return a; }
warm(copy, function () { return [new Array(8).fill(0), ints(8)]; });
T('copy same', function () { var a = ints(5); return sh(copy(a, a)); });
T('copy overlap view', function () { var b = new ArrayBuffer(8); var x = new Uint8Array(b, 0, 4), y = new Uint8Array(b, 1, 4); y.set([1, 2, 3, 4]); copy(y, x); return new Uint8Array(b).join(); });
T('copy ta nan bits', function () { var f = new Float64Array(2), u = new Uint32Array(f.buffer); u[0] = 5; u[1] = 0xfff80000 | 7; u[2] = 1; u[3] = 0xffff1234; var r = copy([0, 0], f); return r.map(String).join() + typeof r[1]; });
T('nan from typed array', function () { var f = new Float64Array([0]), u = new Uint32Array(f.buffer); u[1] = 0xfffc0001; u[0] = 77; var s = 0; for (var i = 0; i < 300; i++) s = f[0]; return String(s) + typeof s; });
T('resizable shrinks', function () { var b = new ArrayBuffer(16, { maxByteLength: 32 }), t = new Uint8Array(b); fill(t, 1, 16); var s = 0; for (var i = 0; i < t.length; i++) { s += t[i]; if (i === 5) b.resize(8); } return s + ' ' + t.length; });
T('resizable in helper', function () { var b = new ArrayBuffer(16, { maxByteLength: 32 }), t = new Uint8Array(b); t.fill(1); function g(i) { if (i === 5) b.resize(8); return 0; } function r(t, g) { var s = 0; for (var i = 0; i < 16; i++) { g(i); var v = t[i]; s += v === undefined ? 100 : v; } return s; } for (var k = 0; k < 200; k++) r(new Uint8Array(16), function () { return 0; }); return r(t, g); });
T('detached', function () { var t = new Uint8Array(8).fill(2); function r(t, g) { var s = 0; for (var i = 0; i < 8; i++) { g(i); s += t[i] === undefined ? 100 : t[i]; t[i] = 1; } return s; } for (var k = 0; k < 200; k++) r(new Uint8Array(8), function () { }); return r(t, function (i) { if (i === 3) t.buffer.transfer(); }) + ' ' + t.length; });

// objects
function P(x, y) { this.x = x; this.y = y; }
function sx(a) { var s = 0; for (var i = 0; i < a.length; i++) s += a[i].x; return s; }
function ps(n) { var a = []; for (var i = 0; i < n; i++) a.push(new P(i, i)); return a; }
warm(sx, function () { return [ps(20)]; });
T('field other shape', function () { return sx([new P(1), { y: 1, x: 5 }, { x: 0.5 }]); });
T('field missing', function () { return sx([new P(1), {}]); });
T('field null', function () { return sx([new P(1), null]); });
T('field on primitive', function () { return sx([new P(1), 5, 'a']); });
T('field getter changes rest', function () { var a = ps(6); Object.defineProperty(a[2], 'x', { get: function () { a[3] = { x: 100 }; a[4].x = 'S'; return 1; } }); return sx(a); });
T('field deleted', function () { var a = ps(3); delete a[1].x; return sx(a); });
T('field proto', function () { P.prototype.x = 50; var a = ps(2); delete a[1].x; var r = sx(a); delete P.prototype.x; return r; });
function acc(o, n) { for (var i = 0; i < n; i++) o.t += i; return o.t; }
warm(acc, function () { return [{ t: 0 }, 30]; });
T('acc double', function () { return acc({ t: 0.5 }, 3); });
T('acc string', function () { return acc({ t: '' }, 3); });
T('acc overflow', function () { return acc({ t: 2147483646 }, 5); });
T('acc frozen', function () { return acc(Object.freeze({ t: 1 }), 3); });
T('acc accessor', function () { var l = []; return acc({ get t() { l.push('g'); return 1; }, set t(v) { l.push(v); } }, 3) + ' ' + l.join(''); });
function two(o, p, n) { var s = 0; for (var i = 0; i < n; i++) { o.x = i; s += p.x; o.x = i + 0.5; s += p.x; } return s; }
warm(two, function () { return [new P(1), new P(2), 10]; });
T('two names one object', function () { var o = new P(1); return two(o, o, 10); });
function sw(o, n, f) { var s = 0; for (var i = 0; i < n; i++) { s += o.x; f(o, i); } return s; }
warm(sw, function () { return [new P(1), 10, function () { }]; });
T('callback changes shape', function () { return sw(new P(1), 10, function (o, i) { if (i === 4) { delete o.x; o.z = 1; o.x = 20; } }); });
T('callback makes getter', function () { var n = 0; return sw(new P(1), 10, function (o, i) { if (i === 4) Object.defineProperty(o, 'x', { get: function () { return ++n * 100; } }); }); });
T('callback throws', function () { return sw(new P(1), 10, function (o, i) { if (i === 4) throw new RangeError('stop ' + o.x); }); });
class M { constructor(a) { this.items = a; this.min = 2; } run() { var c = 0; for (var i = 0; i < this.items.length; i++) if (this.items[i] >= this.min) c++; return c; } get size() { return this.items.length; } }
for (var i = 0; i < 200; i++) new M(ints(10)).run();
T('this.items changes', function () { var m = new M(ints(10)); m.items[3] = { valueOf: function () { m.items = [9, 9, 9, 9, 9, 1]; m.min = 9; return 5; } }; return m.run(); });
T('this on number', function () { return M.prototype.run.call({ items: [1, 2, '3', 2.5, null], min: '2' }); });
"##;
    let _ = assert_parity("opt_loops", script)?;
    Ok(())
}

#[test]
fn opt_calls_parity() -> EcmaResult<()> {
    let script = r##"
// Inlined calls, callbacks, for..of, closures and globals. Compare with node.
function T(name, f) { var r; try { r = f(); } catch (e) { r = 'throws ' + e.name; } console.log(name, r); }
function ints(n) { var a = []; for (var i = 0; i < n; i++) a.push(i); return a; }
function add(a, b) { return a + b; }
function loop(n, f) { var s = 0; for (var i = 0; i < n; i++) s = f(s, i); return s; }
for (var i = 0; i < 300; i++) loop(20, add);
T('other callee', function () { return loop(5, function (a, b) { return a - b; }); });
T('native callee', function () { return loop(5, Math.max); });
T('bound callee', function () { return loop(4, add.bind(null, 10)); });
T('not callable', function () { return loop(1, {}); });
T('string result', function () { return loop(4, function (a, b) { return a + '' + b; }); });
var g1 = 1; function useG(n) { var s = 0; for (var i = 0; i < n; i++) s += g1; return s; }
for (i = 0; i < 300; i++) useG(20);
T('global changed', function () { g1 = 2.5; var a = useG(4); g1 = 'x'; return a + useG(3); });
T('global to getter', function () { var n = 0; globalThis.g9 = 1; var f = new Function('n', 'var s=0;for(var i=0;i<n;i++)s+=g9;return s'); for (var i = 0; i < 300; i++) f(10); Object.defineProperty(globalThis, 'g9', { get: function () { return ++n; }, configurable: true }); return f(5); });
T('global deleted', function () { globalThis.g8 = 1; var f = new Function('n', 'var s=0;for(var i=0;i<n;i++)s+=g8;return s'); for (var i = 0; i < 300; i++) f(10); delete globalThis.g8; return f(5); });
T('callee replaced in loop', function () { var o = { f: function (i) { if (i === 5) o.f = function () { return 100; }; return 1; } }; function r(o, n) { var s = 0; for (var i = 0; i < n; i++) s += o.f(i); return s; } for (var k = 0; k < 300; k++) r({ f: function () { return 1; } }, 10); return r(o, 10); });
let L = 1; function useL(n) { let s = 0; for (let i = 0; i < n; i++) { s += L; if (i === 3) L = L + 0.5; } return s; }
for (i = 0; i < 300; i++) { useL(3); } T('let changes', function () { return useL(8) + ' ' + L; });
T('closure captured per turn', function () { function mk() { var fs = []; for (let i = 0; i < 5; i++) { fs.push(function () { return i++; }); if (i === 2) i++; } return fs.map(function (f) { f(); return f(); }).join(); } var r; for (var k = 0; k < 300; k++) r = mk(); return r; });
T('tdz in loop', function () { function f(n) { for (var i = 0; i < 3; i++) { if (i === n) return z; let z = 1; } return 'ok'; } for (var k = 0; k < 300; k++) f(9); return f(1); });
T('tdz const closure', function () { function f(n) { var h = function () { return c; }; if (n) return h(); const c = 5; return h(); } for (var k = 0; k < 300; k++) f(0); return f(1); });
// callbacks
var A = ints(12);
function cb(a, o) { var l = []; a.forEach(function (x, i) { if (o) o(a, i); l.push(x); }); return l.join(); }
for (i = 0; i < 300; i++) cb(A);
T('forEach shrinks', function () { return cb(ints(8), function (a, i) { if (i === 2) a.length = 4; }); });
T('forEach grows', function () { return cb(ints(4), function (a, i) { a.push(i); }); });
T('forEach deletes', function () { return cb(ints(6), function (a, i) { delete a[i + 1]; }); });
T('forEach type change', function () { return cb(ints(6), function (a, i) { if (i === 1) { a[2] = 'two'; a[3] = 0.5; a[4] = null; } }); });
T('forEach holes', function () { return cb([1, , 3, undefined, , 6]); });
T('forEach throws', function () { return cb(ints(5), function (a, i) { if (i === 3) throw new Error('at ' + i); }); });
function mp(a, f, t) { return a.map(f, t); }
for (i = 0; i < 300; i++) mp(A, function (x) { return x * 2; });
T('map species', function () { class Q extends Array { } var r = mp(Q.from([1, 2]), function (x) { return x + 1; }); return r instanceof Q && r.length; });
T('map holes', function () { var r = mp([1, , 3], function (x) { return x; }); return (1 in r) + ' ' + r.length; });
T('map this', function () { 'use strict'; return mp([1], function () { return typeof this + this; }, 5).join(); });
T('map this strict', function () { return mp([1], function () { 'use strict'; return typeof this + this; }, 5).join(); });
T('map arrow this', function () { return mp([1, 2], (x) => this === undefined ? 'u' : typeof this).join(); });
T('map arguments', function () { return mp([5, 6], function () { return arguments.length + ':' + arguments[1]; }).join(); });
T('parseInt map', function () { return mp(['10', '10', '10'], parseInt).join(); });
function rd(a, f, z) { return arguments.length > 2 ? a.reduce(f, z) : a.reduce(f); }
for (i = 0; i < 300; i++) rd(A, function (a, b) { return a + b; }, 0);
T('reduce empty', function () { return rd([], add); });
T('reduce first hole', function () { return rd([, , 3, 4], function (a, b, i) { return a + '|' + b + '@' + i; }); });
T('reduce overflow', function () { return rd([2147483647, 1, 2147483647], add); });
T('filter + this', function () { function F(a) { this.k = 3; this.r = a.filter(function (x) { return x > this.k; }, this); } var r; for (var k = 0; k < 300; k++) r = new F(ints(8)).r; return r.join(); });
T('some/every/find', function () { var r; for (var k = 0; k < 300; k++) r = [A.some(function (x) { return x > 5; }), A.every(function (x) { return x < 5; }), A.find(function (x) { return x > 7; }), A.findIndex(function (x) { return x > 90; })]; return r.join(); });
// for..of
function fo(a, h) { var l = []; for (var x of a) { if (h) h(a, x); l.push(x); } return l.join(); }
for (i = 0; i < 300; i++) fo(A);
T('for..of grows', function () { return fo([1, 2], function (a, x) { if (a.length < 6) a.push(x * 2); }); });
T('for..of shrinks', function () { return fo(ints(6), function (a, x) { a.pop(); }); });
T('for..of holes', function () { return fo([1, , 3]) + ' ' + fo([, 'a']); });
T('for..of set/map/str', function () { return fo(new Set([1, 2])) + ' ' + fo(new Map([[1, 2]])) + ' ' + fo('a\u{1F600}b') + ' ' + fo(new Uint8Array([7, 8])); });
T('for..of generator return', function () { var l = []; function* g() { try { yield 1; yield 2; } finally { l.push('fin'); } } for (var x of g()) { l.push(x); break; } return l.join(); });
T('for..of next replaced', function () { var p = Object.getPrototypeOf([][Symbol.iterator]()), o = p.next, n = 0; p.next = function () { n++; return o.call(this); }; try { return fo([1, 2, 3]) + ' ' + n; } finally { p.next = o; } });
T('for..of after restore', function () { return fo([1, 2, 3]); });
T('for..of next replaced inside', function () { var p = Object.getPrototypeOf([][Symbol.iterator]()), o = p.next, n = 0; try { return fo([1, 2, 3], function (a, x) { if (x === 1) p.next = function () { n++; return { done: true }; }; }) + ' ' + n; } finally { p.next = o; } });
// deopt inside inlined frames
function inner(x) { return x.v * 2; } function mid(x) { var t = 10; return inner(x) + t; }
function outer(a) { var s = 0, z = 'keep'; for (var i = 0; i < a.length; i++) { s += mid(a[i]); } return s + z; }
var vs = ints(10).map(function (v) { return { v: v }; }); for (i = 0; i < 300; i++) outer(vs);
T('deopt inner double', function () { return outer([{ v: 1 }, { v: 0.25 }, { v: '4' }, { q: 1, v: 3 }]); });
T('deopt inner throws', function () { return outer([{ v: 1 }, null]); });
T('deopt inner symbol', function () { return outer([{ v: 1 }, { v: Symbol('s') }]); });
T('stack names', function () { try { outer([{ v: 1 }, { get v() { throw new Error('q'); } }]); } catch (e) { return ['inner', 'mid', 'outer'].map(function (n) { return e.stack.indexOf(n) > 0; }).join(); } });
T('recursion', function () { function fib(n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); } var r; for (var k = 0; k < 5; k++) r = fib(18); return r; });
T('arguments alias', function () { function f(a) { for (var i = 0; i < 5; i++) { arguments[0] += 1; a += 1; } return a; } var r; for (var k = 0; k < 300; k++) r = f(1); return r + ' ' + f(0.5); });
T('missing args', function () { function f(a, b) { return b === undefined ? a : a + b; } function r(n) { var s = 0; for (var i = 0; i < n; i++) s += f(i); return s; } var x; for (var k = 0; k < 300; k++) x = r(9); return x; });
T('try in loop', function () { function f(a) { var n = 0; for (var i = 0; i < a.length; i++) { try { n += a[i].v; } catch (e) { n += 1000; continue; } finally { n += 1; } } return n; } for (var k = 0; k < 300; k++) f(vs); return f([{ v: 1 }, null, { v: 0.5 }]); });
// strings
function eq(a, b) { var c = 0; for (var i = 0; i < a.length; i++) if (a[i] === b) c++; return c; }
var words = ['ab', 'cd', 'ef']; for (i = 0; i < 300; i++) eq(words, 'cd');
T('string eq', function () { var c = 'c'; c += 'd'; return [eq(words, c), eq(['cd', 'é', 'c\u0000', 'é'], 'é'), eq(['', '1', 1, null], ''), eq([1, '1', 1.0, true], 1), eq([NaN, -0, 0], NaN), eq([-0, 0], 0), eq([1n, 2n, 1], 1n), eq(['x'.repeat(40), 'x'.repeat(39) + 'y'], 'x'.repeat(40)), eq([undefined, null], undefined)].join(); });
// allocation in a hot loop: values must survive the collector
T('gc', function () { function f(n) { var keep = [], d = 0.5; for (var i = 0; i < n; i++) { var o = { a: i + d, b: [i] }; if (i % 1000 === 0) keep.push(o); d = o.a - i; } return keep.map(function (o) { return o.a + ':' + o.b[0]; }).join(); } f(200); return f(20000); });
"##;
    let _ = assert_parity("opt_calls", script)?;
    Ok(())
}
