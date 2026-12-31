//! Parity tests comparing `ecmar` against Node.js across interpreter and JIT tiers
//! for Annex B `{ __proto__: x }` object literals and own-property `__proto__` forms
//! (`{ __proto__ }`, `{ ['__proto__']: 1 }`, `{ __proto__() {} }`).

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

fn assert_matches_node(mode: Mode, name: &str, actual: &str, expected: &str) {
    let actual_lines: Vec<&str> = actual.split('\n').collect();
    let expected_lines: Vec<&str> = expected.split('\n').collect();
    assert_eq!(
        actual_lines, expected_lines,
        "{name} mismatch in {mode:?}:\n--- actual ---\n{actual}\n--- expected ---\n{expected}"
    );
}

const PROTO_LITERAL_SRC: &str = r#"
function t(n,f){var r;try{r=f()}catch(e){r=e.name}console.log(n,String(r))}
t('arr',()=>{var a=[1,2],o={__proto__:a,z:1};return o.length+o[1]+(Object.getPrototypeOf(o)===a)});
t('fn',()=>{function f(){}f.q=3;var o={__proto__:f};return o.q+typeof o+(Object.getPrototypeOf(o)===f)});
t('cls',()=>{class A{static q=3}return {__proto__:A}.q});
t('date',()=>Object.getPrototypeOf({__proto__:new Date(0)}) instanceof Date);
t('map',()=>Object.getPrototypeOf({__proto__:new Map}) instanceof Map);
t('re',()=>({__proto__:/a/g}).lastIndex);t('str',()=>({__proto__:new String('ab')}).length);t('ta',()=>Object.getPrototypeOf({__proto__:new Uint8Array(2)}).length);
t('prom',()=>Object.getPrototypeOf({__proto__:Promise.resolve()}) instanceof Promise);t('gen',()=>typeof({__proto__:(function*(){})()}).next);
t('args',()=>(function(){return {__proto__:arguments}[0]})(5));t('null',()=>Object.getPrototypeOf({__proto__:null}));t('num',()=>Object.getPrototypeOf({__proto__:1})===Object.prototype);
t('sym',()=>Object.getPrototypeOf({__proto__:Symbol()})===Object.prototype);t('fnproxy',()=>({__proto__:new Proxy(function(){},{get(){return 4}})}).x);
t('short',()=>{var __proto__=[1];return Object.keys({__proto__})});t('comp',()=>Object.keys({['__proto__']:1}));t('meth',()=>Object.keys({__proto__(){}}));t('quoted',()=>({'__proto__':[7]})[0]);
t('global',()=>Object.getPrototypeOf({__proto__:globalThis})===globalThis);t('weak',()=>Object.getPrototypeOf({__proto__:new WeakMap}) instanceof WeakMap);t('bound',()=>typeof Object.getPrototypeOf({__proto__:(()=>{}).bind()}));t('native',()=>({__proto__:Math.max}).length);t('err',()=>({__proto__:new Error('m')}).message);
"#;

const PROTO_LITERAL_EXPECTED: &str = "\
arr 5
fn 3objecttrue
cls 3
date true
map true
re 0
str 2
ta 2
prom true
gen function
args 5
null null
num true
sym true
fnproxy 4
short __proto__
comp __proto__
meth __proto__
quoted 7
global true
weak true
bound function
native 2
err m";

#[test]
fn proto_literal_matches_node_across_modes() {
    for mode in Mode::ALL {
        let actual = run_and_capture(mode, PROTO_LITERAL_SRC);
        assert_matches_node(mode, "proto_literal", &actual, PROTO_LITERAL_EXPECTED);
    }
}

#[test]
fn proto_literal_hot_loop_matches_node_across_modes() {
    let source = r#"
function runOnce() {
    var a = [1, 2];
    var o1 = { __proto__: a, z: 1 };
    var o2 = { __proto__() {} };
    var o3 = { __proto__: null, k: 2 };
    var o4 = { __proto__: 1, k: 3 };
    return (
        (Object.getPrototypeOf(o1) === a) &&
        (o1.length === 2) &&
        (Object.keys(o2).join(',') === '__proto__') &&
        (Object.getPrototypeOf(o3) === null) &&
        (Object.getPrototypeOf(o4) === Object.prototype)
    );
}
var ok = true;
for (var i = 0; i < 40; i++) {
    if (!runOnce()) ok = false;
}
console.log(String(ok));
"#;
    for mode in Mode::ALL {
        let actual = run_and_capture(mode, source);
        assert_matches_node(mode, "proto_literal_hot_loop", &actual, "true");
    }
}
