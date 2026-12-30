//! Guard regression tests for `for..in` (`Op::ObjectKeys`) and keyed property
//! reads (`Op::GetIndexKeyed` via `mega_prop_cache`) across interpreter and JIT
//! tiers:
//! 1. Hot plain shape-mode `for..in` + `o[q]` loop (`ops/14.js` shape)
//! 2. Deleting a key during `for..in` (deleted key must not appear)
//! 3. Adding a key during `for..in` (no crash/duplication; initial keys visited)
//! 4. User code that throws (own getter, prototype getter, Proxy trap)
//! 5. Changed prototype (`Object.prototype.extra`, `Object.setPrototypeOf`,
//!    shadowed enumerable/non-enumerable keys, non-enumerable own key)
//! 6. `Proxy` (`ownKeys`, `getOwnPropertyDescriptor`, `get` traps)
//! 7. 16,000 keys (dict-mode object with 16,000 keys)
//! 8. Indexed keys (integer indices first in ascending numeric order)

#![cfg(feature = "jit")]
#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::{Realm, VmConfig};

#[derive(Clone, Copy, Debug)]
enum Mode {
    Interpreter,
    DefaultJit,
    SyncBaseline,
    SyncTier2,
    NoBaselineTier2,
}

impl Mode {
    const ALL: [Self; 5] = [
        Self::Interpreter,
        Self::DefaultJit,
        Self::SyncBaseline,
        Self::SyncTier2,
        Self::NoBaselineTier2,
    ];
}

fn run_and_capture(mode: Mode, source: &str) -> String {
    let config = match mode {
        Mode::Interpreter => VmConfig::default(),
        Mode::DefaultJit => VmConfig {
            baseline_threshold: 8,
            hot_threshold: 50,
            sync_jit: false,
            ..VmConfig::default()
        },
        Mode::SyncBaseline => VmConfig {
            baseline_threshold: 8,
            hot_threshold: u32::MAX,
            sync_jit: true,
            ..VmConfig::default()
        },
        Mode::SyncTier2 => VmConfig {
            baseline_threshold: 8,
            hot_threshold: 8,
            sync_jit: true,
            sync_tier2_budget_ns_per_sec: u64::MAX,
            ..VmConfig::default()
        },
        Mode::NoBaselineTier2 => VmConfig {
            baseline_threshold: u32::MAX,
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

fn assert_all_modes(name: &str, source: &str, expected: &str) {
    for mode in Mode::ALL {
        let actual = run_and_capture(mode, source);
        assert_eq!(
            actual, expected,
            "[{mode:?}] {name}: expected {expected:?}, got {actual:?}"
        );
    }
}

const HOT_FOR_IN_JS: &str = r#"
function sumForIn(o, n) {
    var s = 0;
    for (var i = 0; i < n; i++) {
        for (var q in o) {
            s += o[q];
        }
    }
    return s;
}
var plain = { a: 1, b: 2, c: 3, d: 4, e: 5 };
console.log(sumForIn(plain, 200));
"#;

const DELETE_AND_ADD_JS: &str = r#"
function collectDelete(o) {
    var seen = [];
    for (var k in o) {
        seen.push(k + ':' + o[k]);
        if (k === 'a') {
            delete o.c;
        }
    }
    return seen.join(',');
}
for (var i = 0; i < 60; i++) {
    var warm = { a: 1, b: 2, c: 3, d: 4 };
    collectDelete(warm);
}
console.log('del', collectDelete({ a: 1, b: 2, c: 3, d: 4 }));

function collectAdd(o) {
    var seen = [];
    for (var k in o) {
        if (seen.indexOf(k) !== -1) return 'DUP:' + k;
        seen.push(k);
        if (k === 'a') {
            o.added = 99;
        }
    }
    var hasAllBase = seen.indexOf('a') !== -1 && seen.indexOf('b') !== -1 && seen.indexOf('c') !== -1;
    var okLen = seen.length === 3 || seen.length === 4;
    return hasAllBase && okLen && o.added === 99 ? 'ok' : 'BAD:' + seen.join(',');
}
for (var j = 0; j < 60; j++) {
    collectAdd({ a: 1, b: 2, c: 3 });
}
console.log('add', collectAdd({ a: 1, b: 2, c: 3 }));
"#;

const THROW_GUARDS_JS: &str = r#"
function runLoop(o) {
    var s = 0;
    for (var q in o) {
        s += o[q];
    }
    return s;
}
for (var i = 0; i < 60; i++) {
    runLoop({ a: 1, b: 2, c: 3, d: 4, e: 5 });
}

var ownThrow = {
    a: 1,
    get b() { throw new Error('own-boom'); },
    c: 3
};
try {
    runLoop(ownThrow);
    console.log('own_throw', 'NO_THROW');
} catch (e) {
    console.log('own_throw', e.message);
}

var protoWithThrow = {};
Object.defineProperty(protoWithThrow, 'p', {
    enumerable: true,
    get: function() { throw new Error('proto-boom'); }
});
var child = Object.create(protoWithThrow);
child.a = 1;
try {
    runLoop(child);
    console.log('proto_throw', 'NO_THROW');
} catch (e) {
    console.log('proto_throw', e.message);
}

var pThrow = new Proxy({ a: 1 }, {
    ownKeys: function() { throw new Error('proxy-ownKeys-boom'); }
});
try {
    runLoop(pThrow);
    console.log('proxy_throw', 'NO_THROW');
} catch (e) {
    console.log('proxy_throw', e.message);
}
"#;

const PROTO_GUARDS_JS: &str = r#"
function keysAndValues(o) {
    var out = [];
    for (var q in o) {
        out.push(q + '=' + o[q]);
    }
    return out.join(',');
}
for (var i = 0; i < 60; i++) {
    keysAndValues({ a: 1, b: 2, c: 3 });
}

// 1. Object.prototype mutated mid-run
var plain = { a: 1, b: 2 };
console.log('before_op', keysAndValues(plain));
Object.prototype.extra = 77;
try {
    console.log('after_op', keysAndValues(plain));
} finally {
    delete Object.prototype.extra;
}
console.log('restored_op', keysAndValues(plain));

// 2. Object.setPrototypeOf
var switched = { a: 1, b: 2 };
Object.setPrototypeOf(switched, { p: 9 });
console.log('set_proto', keysAndValues(switched));

// 3. Shadowed prototype key (enumerable and non-enumerable)
var baseProto = { s1: 10, s2: 20, s3: 30 };
var sub = Object.create(baseProto);
sub.s1 = 100;
Object.defineProperty(sub, 's2', { value: 200, enumerable: false });
console.log('shadow', keysAndValues(sub));

// 4. Non-enumerable own key on plain object
var withHidden = { a: 1, b: 2 };
Object.defineProperty(withHidden, 'hidden', { value: 42, enumerable: false });
console.log('non_enum', keysAndValues(withHidden));
"#;

const PROXY_GUARDS_JS: &str = r#"
function runForIn(o) {
    var out = [];
    for (var q in o) {
        out.push(q + ':' + o[q]);
    }
    return out.join(',');
}
for (var i = 0; i < 60; i++) {
    runForIn({ a: 1, b: 2, c: 3, d: 4, e: 5 });
}

var target = { x: 1, y: 2, hidden: 3 };
Object.defineProperty(target, 'hidden', { value: 3, enumerable: false });
var log = [];
var proxy = new Proxy(target, {
    ownKeys: function(t) {
        log.push('ownKeys');
        return ['y', 'hidden', 'z', 'x'];
    },
    getOwnPropertyDescriptor: function(t, k) {
        log.push('desc:' + k);
        if (k === 'z') {
            return { value: 9, enumerable: true, configurable: true, writable: true };
        }
        return Object.getOwnPropertyDescriptor(t, k);
    },
    get: function(t, k, recv) {
        log.push('get:' + k);
        if (k === 'z') return 9;
        return t[k] * 10;
    }
});
console.log('proxy_res', runForIn(proxy));
console.log('proxy_log', log.join('|'));
"#;

const MANY_KEYS_16K_JS: &str = r#"
function sumKeys(o) {
    var count = 0;
    var sum = 0;
    for (var q in o) {
        count++;
        sum += o[q];
    }
    return count + ':' + sum;
}
var warm = { a: 1, b: 2, c: 3, d: 4, e: 5 };
for (var i = 0; i < 60; i++) {
    sumKeys(warm);
}
var big = {};
var N = 16000;
for (var j = 0; j < N; j++) {
    big['k' + j] = j;
}
console.log('many_keys', sumKeys(big));
"#;

const INDEXED_KEYS_JS: &str = r#"
function collectIndexed(o) {
    var out = [];
    for (var q in o) {
        out.push(q + '=' + o[q]);
    }
    return out.join(',');
}
for (var i = 0; i < 60; i++) {
    collectIndexed({ a: 1, b: 2, c: 3, d: 4, e: 5 });
}
var mixed = { b: 1, 2: 'two', 0: 'zero', a: 2, 10: 'ten' };
console.log('indexed', collectIndexed(mixed));
"#;

#[test]
fn for_in_hot_plain_shape() {
    assert_all_modes("for_in_hot_plain_shape", HOT_FOR_IN_JS, "3000");
}

#[test]
fn for_in_delete_and_add() {
    assert_all_modes(
        "for_in_delete_and_add",
        DELETE_AND_ADD_JS,
        "del a:1,b:2,d:4\nadd ok",
    );
}

#[test]
fn for_in_throw_guards() {
    assert_all_modes(
        "for_in_throw_guards",
        THROW_GUARDS_JS,
        "own_throw own-boom\nproto_throw proto-boom\nproxy_throw proxy-ownKeys-boom",
    );
}

#[test]
fn for_in_proto_guards() {
    assert_all_modes(
        "for_in_proto_guards",
        PROTO_GUARDS_JS,
        "\
before_op a=1,b=2
after_op a=1,b=2,extra=77
restored_op a=1,b=2
set_proto a=1,b=2,p=9
shadow s1=100,s3=30
non_enum a=1,b=2",
    );
}

#[test]
fn for_in_proxy_guards() {
    assert_all_modes(
        "for_in_proxy_guards",
        PROXY_GUARDS_JS,
        "\
proxy_res y:20,z:9,x:10
proxy_log ownKeys|desc:y|desc:hidden|desc:z|desc:x|get:y|get:z|get:x",
    );
}

#[test]
fn for_in_16000_keys() {
    // sum(0..16000) = 15999 * 16000 / 2 = 127992000
    assert_all_modes(
        "for_in_16000_keys",
        MANY_KEYS_16K_JS,
        "many_keys 16000:127992000",
    );
}

#[test]
fn for_in_indexed_keys() {
    assert_all_modes(
        "for_in_indexed_keys",
        INDEXED_KEYS_JS,
        "indexed 0=zero,2=two,10=ten,b=1,a=2",
    );
}

const MID_LOOP_SHAPE_AND_ATTR_GUARDS_JS: &str = r#"
function runMidLoopDelete() {
  var o = { a: 1, b: 2, c: 3, d: 4 };
  var out = [];
  for (var k in o) {
    out.push(k + "=" + o[k]);
    if (k === "a") delete o.c;
  }
  return out.join(",");
}
function runMidLoopAdd() {
  var o = { a: 1, b: 2, c: 3 };
  var sum = 0;
  var count = 0;
  for (var k in o) {
    sum += o[k];
    count++;
    if (k === "a") o.newProp = 99;
  }
  return count + ":" + sum + ":" + o.newProp;
}
function runMidLoopAccessor() {
  var o = { a: 1, b: 2, c: 3, d: 4 };
  var out = [];
  for (var k in o) {
    out.push(k + "=" + o[k]);
    if (k === "a") {
      Object.defineProperty(o, "c", { get: function () { return 42; }, enumerable: true, configurable: true });
    }
  }
  return out.join(",");
}
function runNonEnumMiddle() {
  var o = { a: 1, b: 2, c: 3, d: 4 };
  Object.defineProperty(o, "b", { enumerable: false });
  var out = [];
  for (var k in o) out.push(k + "=" + o[k]);
  return out.join(",");
}
function runSymbolMiddle() {
  var sym = Symbol("mid");
  var o = { a: 1 };
  o[sym] = 999;
  o.c = 3;
  var out = [];
  for (var k in o) out.push(k + "=" + o[k]);
  return out.join(",");
}
function runArrayIndexMiddle() {
  var o = { a: 1, 0: 2, b: 3 };
  var out = [];
  for (var k in o) out.push(k + "=" + o[k]);
  return out.join(",");
}
function runEnumProto() {
  var proto = { p: 10 };
  var o = Object.create(proto);
  o.a = 1;
  o.b = 2;
  var out = [];
  for (var k in o) out.push(k + "=" + o[k]);
  return out.join(",");
}
function runProxyTarget() {
  var target = { a: 1, b: 2, c: 3 };
  var p = new Proxy(target, {
    get: function (t, k) { return t[k] * 10; }
  });
  var out = [];
  for (var k in p) out.push(k + "=" + p[k]);
  return out.join(",");
}

var r1 = "", r2 = "", r3 = "", r4 = "", r5 = "", r6 = "", r7 = "", r8 = "";
for (var i = 0; i < 600; i++) {
  r1 = runMidLoopDelete();
  r2 = runMidLoopAdd();
  r3 = runMidLoopAccessor();
  r4 = runNonEnumMiddle();
  r5 = runSymbolMiddle();
  r6 = runArrayIndexMiddle();
  r7 = runEnumProto();
  r8 = runProxyTarget();
}
console.log([
  "del " + r1,
  "add " + r2,
  "acc " + r3,
  "nonenum " + r4,
  "sym " + r5,
  "arridx " + r6,
  "proto " + r7,
  "proxy " + r8
].join("\n"));
"#;

#[test]
fn for_in_inline_slot_guards() {
    assert_all_modes(
        "for_in_inline_slot_guards",
        MID_LOOP_SHAPE_AND_ATTR_GUARDS_JS,
        "\
del a=1,b=2,d=4
add 3:6:99
acc a=1,b=2,c=42,d=4
nonenum a=1,c=3,d=4
sym a=1,c=3
arridx 0=2,a=1,b=3
proto a=1,b=2,p=10
proxy a=10,b=20,c=30",
    );
}
