//! Regression tests for Proxy invariant checks and `proxy-and-replace.js`
//! across interpreter, baseline, sync tier-2, and default JIT modes.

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

const PROXY_AND_REPLACE_SCRIPT: &str = r#"
function t(n,f){var r;try{r=f()}catch(e){r=e.name}console.log(n,String(r))}
var P=()=>new Proxy({},{get(t,k,r){return 'T'+String(k)}});
t('proto literal, own prop',()=>({__proto__:P(),z:1}).qq);
t('proto literal, empty',()=>({__proto__:P()}).qq);
t('proto literal, var',()=>{var o={__proto__:P(),z:1};return o.qq});
t('proto create',()=>Object.create(P()).qq);
t('proto create, own prop',()=>{var o=Object.create(P());o.z=1;return o.qq});
t('proto setPrototypeOf',()=>{var o={z:1};Object.setPrototypeOf(o,P());return o.qq});
t('proto set __proto__',()=>{var o={z:1};o.__proto__=P();return o.qq});
t('proto two levels',()=>{var o=Object.create(Object.create(P()));return o.qq});
t('proto class',()=>{function F(){}F.prototype=P();return new F().qq});
t('proto class extends',()=>{class A extends function(){}{};Object.setPrototypeOf(A.prototype,P());return new A().qq});
t('proto keys of receiver',()=>{var o={__proto__:new Proxy({},{get(t,k,r){return k+Object.keys(r)}}),z:1};return o.qq});
t('proto keys only',()=>{var o={__proto__:new Proxy({},{get(t,k,r){return typeof r}}),z:1};return o.qq});
t('proto index',()=>{var o={__proto__:P()};return o[3]});
t('proto method',()=>{var o={__proto__:new Proxy({},{get(){return function(){return 'm'+this.z}}}),z:4};return o.foo()});
t('proto has',()=>{var o={__proto__:new Proxy({},{has(){return true}})};return 'x' in o});
t('proto set',()=>{var l=[];var o={__proto__:new Proxy({},{set(t,k,v,r){l.push(k);return true}})};o.x=1;return l+Object.keys(o)});
t('array proto',()=>{var a=[1];Object.setPrototypeOf(a,P());return a[5]+a.foo});
t('class prototype trap',()=>new Proxy(class{},{get(){return 7}}).prototype);
t('class static field trap',()=>new Proxy(class{static a=1},{get(){return 7}}).a);
t('frozen class trap',()=>new Proxy(Object.freeze(class{static a=1}),{get(){return 7}}).a);
t('frozen fn trap',()=>{var f=function(){};f.a=1;Object.freeze(f);return new Proxy(f,{get(){return 7}}).a});
t('frozen inner proxy',()=>new Proxy(new Proxy(Object.freeze({a:1}),{}),{get(){return 2}}).a);
t('gopd through proxy',()=>JSON.stringify(Object.getOwnPropertyDescriptor(new Proxy(Object.freeze({a:1}),{}),'a')));
t('set trap frozen',()=>{var p=new Proxy(Object.freeze({a:1}),{set(){return true}});p.a=2;return 'no error'});
t('has trap frozen',()=>'a' in new Proxy(Object.freeze({a:1}),{has(){return false}}));
t('replace $1',()=>{var l=[];'xaybz'.replace(/([ab])/g,()=>{l.push(RegExp.$1)});return l});
t('replace lastMatch',()=>{var l=[];'abc'.replace(/./g,()=>{l.push(RegExp.lastMatch)});return l});
t('replaceAll $1',()=>{var l=[];'xaybz'.replaceAll(/([ab])/g,()=>{l.push(RegExp.$1)});return l});
t('replace throw $1',()=>{try{'xaybz'.replace(/([ab])/g,()=>{throw 1})}catch(e){}return RegExp.$1});
t('replace inner test',()=>{'xaybz'.replace(/([ab])/g,()=>{/(z)/.test('z')});return RegExp.$1});
"#;

const EXPECTED: &str = "\
proto literal, own prop Tqq
proto literal, empty Tqq
proto literal, var Tqq
proto create Tqq
proto create, own prop Tqq
proto setPrototypeOf Tqq
proto set __proto__ Tqq
proto two levels Tqq
proto class Tqq
proto class extends Tqq
proto keys of receiver qqz
proto keys only object
proto index T3
proto method m4
proto has true
proto set x
array proto T5Tfoo
class prototype trap TypeError
class static field trap 7
frozen class trap TypeError
frozen fn trap TypeError
frozen inner proxy TypeError
gopd through proxy {\"value\":1,\"writable\":false,\"enumerable\":true,\"configurable\":false}
set trap frozen TypeError
has trap frozen TypeError
replace $1 b,b
replace lastMatch c,c,c
replaceAll $1 b,b
replace throw $1 b
replace inner test z";

#[test]
fn proxy_and_replace_matches_spec_across_modes() {
    for mode in Mode::ALL {
        let actual = run_and_capture(mode, PROXY_AND_REPLACE_SCRIPT);
        assert_eq!(actual, EXPECTED, "mismatch in mode {mode:?}");
    }
}
