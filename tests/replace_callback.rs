//! Regression tests for `RegExp.prototype[Symbol.replace]` with a callback function
//! across interpreter, baseline, sync tier-2, and default JIT modes.
//!
//! Per ECMA-262 `RegExp.prototype[@@replace]`, all global matches must be collected
//! (updating `lastIndex` to `0` and legacy `RegExp` statics to the last match) before
//! the first callback invocation.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::{Realm, VmConfig};

#[derive(Clone, Copy, Debug)]
enum Mode {
    Interpreter,
    DefaultJit,
    SyncBaseline,
    SyncTier2,
}

impl Mode {
    const ALL: [Self; 4] = [
        Self::Interpreter,
        Self::DefaultJit,
        Self::SyncBaseline,
        Self::SyncTier2,
    ];
}

fn run_and_capture(mode: Mode, source: &str) -> String {
    let config = match mode {
        Mode::Interpreter | Mode::DefaultJit => VmConfig::default(),
        Mode::SyncBaseline => VmConfig {
            baseline_threshold: 2,
            hot_threshold: 1_000_000,
            sync_jit: true,
            ..VmConfig::default()
        },
        Mode::SyncTier2 => VmConfig {
            baseline_threshold: 2,
            hot_threshold: 8,
            sync_jit: true,
            sync_tier2_budget_ns_per_sec: u64::MAX,
            ..VmConfig::default()
        },
    };
    let mut realm = Realm::with_config(config).expect("failed to create realm");
    if matches!(mode, Mode::Interpreter) {
        realm.set_jit_enabled(false);
    }
    realm.eval(source).expect("eval failed");
    realm
        .console_output()
        .iter()
        .map(|entry| entry.message.as_str())
        .collect::<Vec<_>>()
        .join("\n")
}

const REPLACE_CALLBACK_SCRIPT: &str = r#"
var out = [];
function T(n, f) {
    var r;
    for (var i = 0; i < 200; i++) {
        try { r = f(i); } catch (e) { r = '!' + (e && e.name || e); }
    }
    out.push(n + ' ' + (typeof r == 'string' ? r : JSON.stringify(r)));
}
T('empty', i => 'abc'.replace(/(?:)/g, m => '-'));
T('emptyu', i => 'a😀b'.replace(/(?:)/gu, m => '-').length);
T('emptynu', i => 'a😀b'.replace(/(?:)/g, m => '-').length);
T('star', i => 'aabc'.replace(/a*/g, m => '[' + m + ']'));
T('look', i => 'aXbX'.replace(/(?=X)/g, (m, o) => o));
T('lookb', i => 'aXbX'.replace(/(?<=X)/g, (m, o) => o));
T('li', i => { var r = /a/g; r.lastIndex = 2; var s = 'aaa'.replace(r, () => r.lastIndex); return s + r.lastIndex; });
T('lithrow', i => { var r = /a/g; r.lastIndex = 2; try { 'aaa'.replace(r, () => { throw 1; }); } catch (e) {} return r.lastIndex; });
T('sticky', i => { var r = /a/gy; r.lastIndex = 1; return 'aaba'.replace(r, m => 'x') + r.lastIndex; });
T('order', i => { var l = []; var r = /a/g; 'aaa'.replace(r, (m, o) => { l.push(o + ':' + RegExp.lastMatch + RegExp['$`'].length + RegExp["$'"].length); return ''; }); return l.join(); });
T('statafter', i => { 'xaybz'.replace(/([ab])/g, m => 'q'); return RegExp.$1 + RegExp.leftContext + RegExp.rightContext; });
T('statnest', i => { var l = []; 'xaybz'.replace(/([ab])/g, m => { l.push(RegExp.$1); /(.)$/.test('k' + m + '9'); l.push(RegExp.$1); return ''; }); l.push(RegExp.$1); return l.join(); });
T('statthrow', i => { /(z)/.test('z'); try { 'xaybz'.replace(/([ab])/g, m => { throw 1; }); } catch (e) {} return RegExp.$1; });
T('compile', i => { var r = /a/g; return 'aab'.replace(r, m => { r.compile('b', 'g'); return 'x'; }) + r.source; });
T('execmod', i => { var r = /a/g, n = 0; r.exec = function(s) { n++; return RegExp.prototype.exec.call(this, s); }; return 'aab'.replace(r, m => 'x') + n; });
T('execmid', i => { var r = /a/g, n = 0; return 'aaab'.replace(r, m => { r.exec = () => { n++; return null; }; return 'x'; }) + n; });
T('flagsmod', i => { var r = /a/g; Object.defineProperty(r, 'flags', { value: '' }); return 'aab'.replace(r, m => 'x'); });
T('frozen', i => { var r = Object.freeze(/a/g); return 'aab'.replace(r, m => 'x'); });
T('ret', i => [1, null, undefined, true, 1.5, -0, '', {}, [1, 2], 3n].map(v => 'a-a'.replace(/a/g, () => v)).join('|'));
T('retobj', i => { var l = []; 'aba'.replace(/a/g, (m, o) => { l.push('c' + o); return { toString() { l.push('t' + o); return 'q'; } }; }); return l.join(); });
T('uni', i => 'é😀ñ😀'.replace(/😀/gu, (m, o) => o + m));
T('uni2', i => 'é😀ñ\ud83d'.replace(/[\ud83d]/g, (m, o) => o).length);
T('lone', i => 'a\ud83db'.replace(/b/g, m => '\ude00').codePointAt(1));
T('upper', i => 'abc-dé-ß-ŉ-i̇'.replace(/-(.)/g, (m, c) => c.toUpperCase()));
T('camel', i => 'foo-bar-baz'.replace(/-(\w)/g, (_, c) => c.toUpperCase()));
T('kebab', i => 'fooBarBaz'.replace(/[A-Z]/g, c => '-' + c.toLowerCase()));
T('upmod', i => 'a-b'.replace(/-(.)/g, (m, c) => c.toLocaleUpperCase() + 'İI'.toLowerCase().length));
T('groups', i => 'k=v;q=w'.replace(/(?<k>\w)=(?<v>\w)/g, (...a) => { var g = a.at(-1); return g.v + g.k + a.length; }));
T('undefg', i => 'ab'.replace(/(x)?(a|b)/g, (m, x, y) => typeof x + y));
T('many', i => 'abcdefghijklmno'.replace(/(.)(.)(.)(.)(.)(.)(.)(.)(.)(.)/g, (...a) => a.length));
T('args', i => 'aba'.replace(/a/g, function() { return arguments.length + arguments[2]; }));
T('longs', i => 'ab'.repeat(500).replace(/a/g, (m, o) => o % 7).length);
T('cyc', i => { var s = 'aa'; function f(m, o) { return o && s.length < 9 ? (s += 'a', s.replace(/a/g, (x, p) => p)) : 'z'; } return s.replace(/a/g, f); });
T('proto', i => { var o = RegExp.prototype.exec, n = 0; RegExp.prototype.exec = function(s) { n++; return o.call(this, s); }; try { return 'aab'.replace(/a/g, m => 'x') + n; } finally { RegExp.prototype.exec = o; } });
T('protomid', i => { var o = RegExp.prototype.exec, n = 0; try { return 'aaab'.replace(/a/g, m => { RegExp.prototype.exec = function(s) { n++; return o.call(this, s); }; return 'x'; }) + n; } finally { RegExp.prototype.exec = o; } });
T('symrep', i => { var o = RegExp.prototype[Symbol.replace]; RegExp.prototype[Symbol.replace] = () => 'S'; try { return 'a'.replace(/a/g, m => 'x'); } finally { RegExp.prototype[Symbol.replace] = o; } });
T('sub', i => { class Q extends RegExp { exec(s) { return super.exec(s); } } return 'aab'.replace(new Q('a', 'g'), m => 'y'); });
T('gcs', i => 'a1b2c3'.replace(/\d/g, m => { var t = ''; for (var k = 0; k < 60; k++) t += k + m; return t.slice(-3); }));
T('big', i => 'x'.repeat(300).replace(/x/g, (m, o) => 'ab'.repeat(o % 5)).length);
T('icase', i => 'AbaB'.replace(/a/gi, m => m + '!'));
T('ml', i => 'a\nb\nc'.replace(/^/gm, m => '> '));
T('match', i => [...'a1b22'.matchAll(/\d+/g)].map(m => m.index + m[0]).join());
T('strfn', i => 'aXbX'.replaceAll('X', (m, o, s) => o + s));
T('dollar', i => 'abab'.replace(/(a)(b)/g, "$2$1$$$&$`$'$3"));
T('async', i => 'a-b'.replace(/-/g, (m, o, s, ...r) => r.length + s));
console.log(out.join('\n'));
"#;

// Matches Node.js output except `flagsmod`, where ecmar follows ECMA-262
// (`Get(rx, "flags")` returns `""`, so only the first match is replaced).
const EXPECTED: &str = "\
empty -a-b-c-
emptyu 8
emptynu 9
star [aa][]b[]c[]
look a1Xb3X
lookb aX2bX4
li 0000
lithrow 0
sticky xxba0
order 0:a20,1:a20,2:a20
statafter bxayz
statnest b,9,9,9,9
statthrow b
compile xxbb
execmod xxb3
execmid xxxb0
flagsmod xab
frozen !TypeError
ret 1-1|null-null|undefined-undefined|true-true|1.5-1.5|0-0|-|[object Object]-[object Object]|1,2-1,2|3-3
retobj c0,t0,c2,t2
uni é1😀ñ4😀
uni2 5
lone 128512
upper abcDéSSʼNI\u{0307}
camel fooBarBaz
kebab foo-bar-baz
upmod aB3
groups vk6;wq6
undefg undefinedaundefinedb
many 13klmno
args 3abab3aba
longs 1000
cyc z012
proto xxb3
protomid xxxb0
symrep S
sub yyb
gcs a591b592c593
big 1200
icase A!ba!B
ml > a
> b
> c
match 11,322
strfn a1aXbXb3aXbX
dollar ba$abab$3ba$abab$3
async a0a-bb";

#[test]
fn replace_callback_matches_spec_across_modes() {
    for mode in Mode::ALL {
        let actual = run_and_capture(mode, REPLACE_CALLBACK_SCRIPT);
        assert_eq!(actual, EXPECTED, "mismatch in mode {mode:?}");
    }
}

#[test]
fn replace_callback_legacy_statics_see_last_match() {
    for mode in Mode::ALL {
        let actual = run_and_capture(
            mode,
            r#"
var seen = [];
var r = 'xaybz'.replace(/([ab])/g, () => { seen.push(RegExp.$1); return 'q'; });
var after;
/(z)/.test('z');
try { 'xaybz'.replace(/([ab])/g, () => { throw new Error('stop'); }); } catch (e) {}
after = RegExp.$1;
console.log(r, seen.join(), after);
"#,
        );
        assert_eq!(actual, "xqyqz b,b b", "mismatch in mode {mode:?}");
    }
}
