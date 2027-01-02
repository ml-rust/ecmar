//! Plan 57 Part A: property copying with a getter that mutates later keys across
//! all object kinds and all copying constructs, plus `for..in` over `Proxy`.

#![allow(clippy::expect_used, clippy::panic, clippy::unwrap_used)]

use ecmar::{Realm, VmConfig};

/// Exact script from `.agents/prep/57-repro/copy-with-getter.js`.
const SCRIPT: &str = r#"// A getter removes or hides a later key while the keys are copied. Each kind of source object, each way to copy.
const kinds={object:()=>({}),array:()=>[],fn:()=>function(){},arrow:()=>()=>1,klass:()=>class{},args:()=>(function(){return arguments})(),map:()=>new Map,set:()=>new Set,weakmap:()=>new WeakMap,
 regexp:()=>/x/,date:()=>new Date(0),error:()=>new Error('e'),typed:()=>new Uint8Array(0),buffer:()=>new ArrayBuffer(1),string:()=>new String(''),number:()=>new Number(1),bound:()=>(function(){}).bind(null),promise:()=>Promise.resolve(),
 gen:()=>(function*(){})(),nullproto:()=>Object.create(null),inst:()=>new (class Q{}),dict:()=>{const o={};for(let i=0;i<80;i++)o['q'+i]=i;for(let i=0;i<80;i++)delete o['q'+i];return o},proxy:()=>new Proxy({},{}),proxyfn:()=>new Proxy(function(){},{})};
const acts={del:s=>delete s.b,hide:s=>Object.defineProperty(s,'b',{enumerable:false}),change:s=>{s.b=5},add:s=>{s.zz=1},none:()=>{},delsym:s=>delete s[Y],getter:s=>Object.defineProperty(s,'b',{get(){return 'g'},enumerable:true,configurable:true})};
const Y=Symbol('y');
const ways={assign:s=>Object.assign({},s),assign2:s=>Object.assign({p:1},{q:1},s),spread:s=>({...s}),spread2:s=>({p:1,...s,r:2}),rest:s=>{const {...r}=s;return r},rest2:s=>{const {c,...r}=s;return r},entries:s=>Object.entries(s),values:s=>Object.values(s),
 keys:s=>Object.keys(s),defs:s=>{const t={};for(const k in s)t[k]=s[k];return t},from:s=>Object.fromEntries(Object.entries(s))};
const show=r=>Array.isArray(r)?JSON.stringify(r):Reflect.ownKeys(r).map(k=>String(k)+'='+String(r[k])).join();
for(const kn in kinds){const out=[];for(const an in acts)for(const wn in ways){let r;try{for(let n=0;n<12;n++){const s=kinds[kn]();Object.defineProperty(s,'a',{get(){acts[an](s);return 7},enumerable:true,configurable:true});s.b=1;s.c=2;s[Y]=3;r=show(ways[wn](s))}}catch(e){r=e.name+': '+e.message}out.push(kn+' '+an+' '+wn+' '+r)}console.log(out.join('\n'))}"#;

const KINDS: &[&str] = &[
    "object",
    "array",
    "fn",
    "arrow",
    "klass",
    "args",
    "map",
    "set",
    "weakmap",
    "regexp",
    "date",
    "error",
    "typed",
    "buffer",
    "string",
    "number",
    "bound",
    "promise",
    "gen",
    "nullproto",
    "inst",
    "dict",
    "proxy",
    "proxyfn",
];

/// Exact per-kind output lines from Node.js (`/tmp/p57_cwg_n.txt`,
/// SHA-256 `5d521fb2ea51b4aa91b233ad657fd254e5288c7548e448d26786ca7684764cc7`).
/// `proxy` and `proxyfn` differ only in `hide defs`, which skips `b`.
const BASE_LINES: &[&str] = &[
    "del assign a=7,c=2,Symbol(y)=3",
    "del assign2 p=1,q=1,a=7,c=2,Symbol(y)=3",
    "del spread a=7,c=2,Symbol(y)=3",
    "del spread2 p=1,a=7,c=2,r=2,Symbol(y)=3",
    "del rest a=7,c=2,Symbol(y)=3",
    "del rest2 a=7,Symbol(y)=3",
    "del entries [[\"a\",7],[\"c\",2]]",
    "del values [7,2]",
    "del keys [\"a\",\"b\",\"c\"]",
    "del defs a=7,c=2",
    "del from a=7,c=2",
    "hide assign a=7,c=2,Symbol(y)=3",
    "hide assign2 p=1,q=1,a=7,c=2,Symbol(y)=3",
    "hide spread a=7,c=2,Symbol(y)=3",
    "hide spread2 p=1,a=7,c=2,r=2,Symbol(y)=3",
    "hide rest a=7,c=2,Symbol(y)=3",
    "hide rest2 a=7,Symbol(y)=3",
    "hide entries [[\"a\",7],[\"c\",2]]",
    "hide values [7,2]",
    "hide keys [\"a\",\"b\",\"c\"]",
    "hide defs a=7,b=1,c=2",
    "hide from a=7,c=2",
    "change assign a=7,b=5,c=2,Symbol(y)=3",
    "change assign2 p=1,q=1,a=7,b=5,c=2,Symbol(y)=3",
    "change spread a=7,b=5,c=2,Symbol(y)=3",
    "change spread2 p=1,a=7,b=5,c=2,r=2,Symbol(y)=3",
    "change rest a=7,b=5,c=2,Symbol(y)=3",
    "change rest2 a=7,b=5,Symbol(y)=3",
    "change entries [[\"a\",7],[\"b\",5],[\"c\",2]]",
    "change values [7,5,2]",
    "change keys [\"a\",\"b\",\"c\"]",
    "change defs a=7,b=5,c=2",
    "change from a=7,b=5,c=2",
    "add assign a=7,b=1,c=2,Symbol(y)=3",
    "add assign2 p=1,q=1,a=7,b=1,c=2,Symbol(y)=3",
    "add spread a=7,b=1,c=2,Symbol(y)=3",
    "add spread2 p=1,a=7,b=1,c=2,r=2,Symbol(y)=3",
    "add rest a=7,b=1,c=2,Symbol(y)=3",
    "add rest2 a=7,b=1,Symbol(y)=3",
    "add entries [[\"a\",7],[\"b\",1],[\"c\",2]]",
    "add values [7,1,2]",
    "add keys [\"a\",\"b\",\"c\"]",
    "add defs a=7,b=1,c=2",
    "add from a=7,b=1,c=2",
    "none assign a=7,b=1,c=2,Symbol(y)=3",
    "none assign2 p=1,q=1,a=7,b=1,c=2,Symbol(y)=3",
    "none spread a=7,b=1,c=2,Symbol(y)=3",
    "none spread2 p=1,a=7,b=1,c=2,r=2,Symbol(y)=3",
    "none rest a=7,b=1,c=2,Symbol(y)=3",
    "none rest2 a=7,b=1,Symbol(y)=3",
    "none entries [[\"a\",7],[\"b\",1],[\"c\",2]]",
    "none values [7,1,2]",
    "none keys [\"a\",\"b\",\"c\"]",
    "none defs a=7,b=1,c=2",
    "none from a=7,b=1,c=2",
    "delsym assign a=7,b=1,c=2",
    "delsym assign2 p=1,q=1,a=7,b=1,c=2",
    "delsym spread a=7,b=1,c=2",
    "delsym spread2 p=1,a=7,b=1,c=2,r=2",
    "delsym rest a=7,b=1,c=2",
    "delsym rest2 a=7,b=1",
    "delsym entries [[\"a\",7],[\"b\",1],[\"c\",2]]",
    "delsym values [7,1,2]",
    "delsym keys [\"a\",\"b\",\"c\"]",
    "delsym defs a=7,b=1,c=2",
    "delsym from a=7,b=1,c=2",
    "getter assign a=7,b=g,c=2,Symbol(y)=3",
    "getter assign2 p=1,q=1,a=7,b=g,c=2,Symbol(y)=3",
    "getter spread a=7,b=g,c=2,Symbol(y)=3",
    "getter spread2 p=1,a=7,b=g,c=2,r=2,Symbol(y)=3",
    "getter rest a=7,b=g,c=2,Symbol(y)=3",
    "getter rest2 a=7,b=g,Symbol(y)=3",
    "getter entries [[\"a\",7],[\"b\",\"g\"],[\"c\",2]]",
    "getter values [7,\"g\",2]",
    "getter keys [\"a\",\"b\",\"c\"]",
    "getter defs a=7,b=g,c=2",
    "getter from a=7,b=g,c=2",
];

fn expected_lines() -> Vec<String> {
    let mut out = Vec::with_capacity(KINDS.len() * BASE_LINES.len());
    for &kind in KINDS {
        for &line in BASE_LINES {
            if matches!(kind, "proxy" | "proxyfn") && line == "hide defs a=7,b=1,c=2" {
                out.push(format!("{kind} hide defs a=7,c=2"));
            } else {
                out.push(format!("{kind} {line}"));
            }
        }
    }
    out
}

fn run_and_check(label: &str, config: VmConfig, disable_jit: bool) {
    let mut realm = Realm::with_config(config).expect("failed to create realm");
    if disable_jit {
        realm.set_jit_enabled(false);
    }
    realm.eval(SCRIPT).expect("eval failed");
    let actual: Vec<String> = realm
        .console_output()
        .iter()
        .flat_map(|entry| entry.message.lines().map(str::to_owned))
        .collect();
    let expected = expected_lines();
    if actual != expected {
        let mut diffs = Vec::new();
        let max_len = actual.len().max(expected.len());
        for i in 0..max_len {
            let a = actual.get(i).map(String::as_str);
            let e = expected.get(i).map(String::as_str);
            if a != e {
                diffs.push(format!("line {}: expected={e:?} actual={a:?}", i + 1));
                if diffs.len() >= 20 {
                    break;
                }
            }
        }
        panic!(
            "mismatch in {label} (expected {} lines, got {} lines):\n{}",
            expected.len(),
            actual.len(),
            diffs.join("\n")
        );
    }
}

#[test]
fn copy_with_getter_interpreter() {
    run_and_check("interpreter", VmConfig::default(), true);
}

#[cfg(feature = "jit")]
#[test]
fn copy_with_getter_default_jit() {
    run_and_check("default_jit", VmConfig::default(), false);
}

#[cfg(feature = "jit")]
#[test]
fn copy_with_getter_hot8_sync() {
    run_and_check(
        "HOT=8 SYNC=1",
        VmConfig {
            hot_threshold: 8,
            sync_jit: true,
            sync_tier2_budget_ns_per_sec: u64::MAX,
            ..VmConfig::default()
        },
        false,
    );
}

#[cfg(feature = "jit")]
#[test]
fn copy_with_getter_nobase_hot50_sync() {
    run_and_check(
        "NOBASE=1 HOT=50 SYNC=1",
        VmConfig {
            baseline_threshold: 0,
            hot_threshold: 50,
            sync_jit: true,
            sync_tier2_budget_ns_per_sec: u64::MAX,
            ..VmConfig::default()
        },
        false,
    );
}

#[cfg(feature = "jit")]
#[test]
fn copy_with_getter_base1() {
    run_and_check(
        "BASE=1",
        VmConfig {
            baseline_threshold: 1,
            hot_threshold: u32::MAX,
            sync_jit: true,
            ..VmConfig::default()
        },
        false,
    );
}
