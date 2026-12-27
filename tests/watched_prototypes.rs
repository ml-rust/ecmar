//! Regression tests for watched prototypes vs `HostCollection` flags,
//! `String.prototype[Symbol.iterator]` replacement, and `Object.prototype.return`
//! across interpreter and JIT modes.

use ecmar::{EcmaResult, Realm, VmConfig};

const WATCHED_PROTOTYPES_JS: &str = r#"
var __lines = [];
var console = { log: function () {
  var parts = [];
  for (var i = 0; i < arguments.length; i++) parts.push(String(arguments[i]));
  __lines.push(parts.join(' '));
} };
function own(l, o, k) {
  var d = Object.getOwnPropertyDescriptor(o, k);
  console.log(l, Object.hasOwn(o, k), o.hasOwnProperty(k), !!d, Object.getOwnPropertyNames(o).length > 0,
    Object.keys(Object.getOwnPropertyDescriptors(o)).length > 0, Object.prototype.propertyIsEnumerable.call(o, k), k in o);
}
function all(l) {
  own(l + ' Object', Object.prototype, 'constructor');
  own(l + ' String', String.prototype, 'constructor');
  own(l + ' Array', Array.prototype, 'constructor');
  own(l + ' Map', Map.prototype, 'constructor');
  own(l + ' Set', Set.prototype, 'constructor');
  own(l + ' Number', Number.prototype, 'constructor');
  own(l + ' Boolean', Boolean.prototype, 'constructor');
  own(l + ' IterP', Object.getPrototypeOf(Object.getPrototypeOf([][Symbol.iterator]())), 'constructor');
}
all('start');
for (var x of [1]); for (var y of 'ab'); for (var z of new Map([[1, 2]])); for (var w of new Set([1]));
all('iterated');
Object.defineProperty(String.prototype, 'extraS', { value: 1, configurable: true, writable: true });
all('string changed');
Object.defineProperty(Object.prototype, 'extraO', { value: 1, configurable: true, writable: true });
all('object changed');
delete String.prototype.extraS; delete Object.prototype.extraO;
if (Error.captureStackTrace) { Error.captureStackTrace(Object.prototype); delete Object.prototype.stack; }
all('captureStackTrace');
if (Error.captureStackTrace) { Error.captureStackTrace(Map.prototype); delete Map.prototype.stack; Error.captureStackTrace(Array.prototype); delete Array.prototype.stack; }
all('captureStackTrace 2');
String.prototype.probe = 5; console.log(String.prototype.probe, 'a'.probe, delete String.prototype.probe, 'a'.probe);
function spreadS(s) { return [...s].join('|'); }
function forS(s) { var r = ''; for (var c of s) r += c + ';'; return r; }
function spreadA(a) { return [...a].join('|'); }
for (var i = 0; i < 300; i++) { spreadS('abc'); forS('abc'); spreadA([1, 2]); }
console.log(spreadS('abc'), forS('abc'), spreadA([1, 2]));
var old = String.prototype[Symbol.iterator];
String.prototype[Symbol.iterator] = function* () { yield 'X'; yield 'Y'; };
console.log(spreadS('abc'), forS('abc'), Array.from('abc').join(), new Set('abc').size);
String.prototype[Symbol.iterator] = old;
console.log(spreadS('abc'), forS('abc'));
var oldA = Array.prototype[Symbol.iterator];
Array.prototype[Symbol.iterator] = function* () { yield 'P'; };
console.log(spreadA([1, 2]));
Array.prototype[Symbol.iterator] = oldA;
console.log(spreadA([1, 2]));
Object.prototype.return = function () { console.log('return called'); return {}; };
for (var q of [1, 2]) break;
for (var q2 of 'ab') break;
for (var q3 of new Map([[1, 1]])) break;
delete Object.prototype.return;
__lines.join('\n');
"#;

const EXPECTED_OUTPUT: &str = "\
start Object true true true true true false true
start String true true true true true false true
start Array true true true true true false true
start Map true true true true true false true
start Set true true true true true false true
start Number true true true true true false true
start Boolean true true true true true false true
start IterP true true true true true false true
iterated Object true true true true true false true
iterated String true true true true true false true
iterated Array true true true true true false true
iterated Map true true true true true false true
iterated Set true true true true true false true
iterated Number true true true true true false true
iterated Boolean true true true true true false true
iterated IterP true true true true true false true
string changed Object true true true true true false true
string changed String true true true true true false true
string changed Array true true true true true false true
string changed Map true true true true true false true
string changed Set true true true true true false true
string changed Number true true true true true false true
string changed Boolean true true true true true false true
string changed IterP true true true true true false true
object changed Object true true true true true false true
object changed String true true true true true false true
object changed Array true true true true true false true
object changed Map true true true true true false true
object changed Set true true true true true false true
object changed Number true true true true true false true
object changed Boolean true true true true true false true
object changed IterP true true true true true false true
captureStackTrace Object true true true true true false true
captureStackTrace String true true true true true false true
captureStackTrace Array true true true true true false true
captureStackTrace Map true true true true true false true
captureStackTrace Set true true true true true false true
captureStackTrace Number true true true true true false true
captureStackTrace Boolean true true true true true false true
captureStackTrace IterP true true true true true false true
captureStackTrace 2 Object true true true true true false true
captureStackTrace 2 String true true true true true false true
captureStackTrace 2 Array true true true true true false true
captureStackTrace 2 Map true true true true true false true
captureStackTrace 2 Set true true true true true false true
captureStackTrace 2 Number true true true true true false true
captureStackTrace 2 Boolean true true true true true false true
captureStackTrace 2 IterP true true true true true false true
5 5 true undefined
a|b|c a;b;c; 1|2
X|Y X;Y; X,Y 2
a|b|c a;b;c;
P
1|2
return called
return called
return called";

fn modes() -> [(&'static str, VmConfig); 5] {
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
            "sync_jit_nobase",
            VmConfig {
                sync_jit: true,
                baseline_threshold: u32::MAX,
                ..VmConfig::default()
            },
        ),
        (
            "low_hotness",
            VmConfig {
                sync_jit: true,
                hot_threshold: 50,
                ..VmConfig::default()
            },
        ),
    ]
}

#[test]
fn watched_prototypes_matches_node() -> EcmaResult<()> {
    for (name, cfg) in modes() {
        let mut realm = Realm::with_config(cfg)?;
        let out = realm.eval(WATCHED_PROTOTYPES_JS)?;
        let got = out
            .as_handle()
            .and_then(|h| realm.vm().heap.get_string(h))
            .unwrap_or_default()
            .to_string();
        assert_eq!(got, EXPECTED_OUTPUT, "mode={name}");
    }
    Ok(())
}
