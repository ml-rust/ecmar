//! Regression tests for Plan 44 Part D: `Object.assign` must use `Set` semantics
//! (invoking inherited `Object.prototype.__proto__` and prototype setters) while
//! object spread (`CopyDataProperties`) continues creating own data properties.

#![cfg(feature = "jit")]
#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::{Realm, VmConfig};
use std::process::Command;

#[derive(Clone, Copy, Debug)]
enum Mode {
    Default,
    NoJit,
    Sync,
    Base,
    NoOpt,
}

impl Mode {
    const ALL: [Self; 5] = [
        Self::Default,
        Self::NoJit,
        Self::Sync,
        Self::Base,
        Self::NoOpt,
    ];
}

fn run_and_capture(mode: Mode, source: &str) -> String {
    let config = match mode {
        Mode::NoJit => VmConfig::default(),
        Mode::Default => VmConfig {
            baseline_threshold: 8,
            hot_threshold: 50,
            sync_jit: false,
            ..VmConfig::default()
        },
        Mode::Base => VmConfig {
            baseline_threshold: 8,
            hot_threshold: u32::MAX,
            sync_jit: true,
            ..VmConfig::default()
        },
        Mode::Sync => VmConfig {
            baseline_threshold: 8,
            hot_threshold: 8,
            sync_jit: true,
            sync_tier2_budget_ns_per_sec: u64::MAX,
            ..VmConfig::default()
        },
        Mode::NoOpt => VmConfig {
            baseline_threshold: u32::MAX,
            hot_threshold: 8,
            sync_jit: true,
            sync_tier2_budget_ns_per_sec: u64::MAX,
            ..VmConfig::default()
        },
    };
    let mut realm = Realm::with_config(config).expect("failed to create realm");
    if matches!(mode, Mode::NoJit) {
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

fn run_node(source: &str) -> String {
    let out = Command::new("node")
        .arg("-e")
        .arg(source)
        .output()
        .expect("failed to spawn node");
    assert!(
        out.status.success(),
        "node exited with {}: {}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout)
        .expect("node stdout was not valid UTF-8")
        .trim_end_matches('\n')
        .to_owned()
}

fn assert_matches_expected(mode: Mode, name: &str, actual: &str, expected: &str) {
    if actual != expected {
        let a_lines: Vec<&str> = actual.lines().collect();
        let e_lines: Vec<&str> = expected.lines().collect();
        let mut diff = String::new();
        let mut shown = 0usize;
        for i in 0..a_lines.len().max(e_lines.len()) {
            let a = a_lines.get(i).copied().unwrap_or("<missing>");
            let e = e_lines.get(i).copied().unwrap_or("<missing>");
            if a != e {
                diff.push_str(&format!("  line {}: expected {e:?}, got {a:?}\n", i + 1));
                shown += 1;
                if shown >= 20 {
                    diff.push_str("  ... (further diffs omitted)\n");
                    break;
                }
            }
        }
        assert_eq!(actual, expected, "[{mode:?}] {name} mismatch:\n{diff}");
    }
}

fn assert_all_modes(name: &str, source: &str, expected: &str) {
    for mode in Mode::ALL {
        let actual = run_and_capture(mode, source);
        assert_matches_expected(mode, name, &actual, expected);
    }
}

const ASSIGN_PROTO_KEY_JS: &str = r#"const src=JSON.parse('{"__proto__":{"evil":1},"k":1}');function a1(s){return Object.assign({},s)}function a2(s){return Object.assign({},{a:1},s)}function sp(s){return {...s}}
let r;for(let i=0;i<500;i++)r=[a1(src),a2(src),sp(src)];for(const o of r)console.log(Object.keys(o).join(),o.evil);"#;

const ASSIGN_ALL_JS: &str = r#"function as(a,b){return Object.assign({},a,b)}function as1(a){return Object.assign({},a)}
const sy=Symbol("s");class C{constructor(){this.p=1;this.q=2}get z(){return 9}}
const mk=[()=>({a:1}),()=>({b:2,c:3}),()=>({a:9,b:8}),()=>[1,2],()=>new String("ab"),()=>({0:"x",1:"y"}),()=>({get g(){return "G"}}),()=>Object.defineProperty({v:1},"h",{value:2}),()=>({[sy]:1,n:2}),()=>null,()=>undefined,()=>5,()=>"st",()=>new C,()=>Object.freeze({f:1}),()=>new Proxy({px:1},{}),()=>new Date(0),()=>function(){},()=>({a:1,b:2,c:3,d:4,e:5,f:6,g:7,h:8,i:9}),()=>({["__proto__"]:5,k:1}),()=>new Map,()=>(function(){return arguments})(1,2),()=>/x/g];
const sh=x=>JSON.stringify(x)+Reflect.ownKeys(x).map(String).join()+JSON.stringify(Object.getOwnPropertyDescriptors(x));
let out=[];for(let r=0;r<30;r++){out=[];for(const a of mk)for(const b of mk)out.push(sh(as(a(),b())));for(const a of mk)out.push(sh(as1(a())))}
let h=0;for(const s of out)for(let i=0;i<s.length;i++)h=(h*31+s.charCodeAt(i))|0;console.log(h);out.forEach((s,i)=>console.log(i,s.slice(0,150)));
function mono(i){const r=Object.assign({},{a:i,b:{i}},{b:{j:i},c:i+1});return r.a+r.b.j+r.c+Object.keys(r).length}let t=0;for(let i=0;i<20000;i++)t+=mono(i);console.log(t);
function tgt(t,a,b){return Object.assign(t,a,b)}for(let i=0;i<500;i++)tgt({},{a:1},{b:2});console.log(sh(tgt({z:1},{a:1},{z:2})),sh(tgt(new C,{p:5},{r:1})),sh(tgt([],{a:1},{b:1})));try{tgt(null,{},{})}catch(e){console.log(e.name)}try{tgt(Object.freeze({}),{a:1},{})}catch(e){console.log(e.name)}
Object.defineProperty(Object.prototype,"c",{set(v){console.log("setter",v)},configurable:true});as({a:1},{c:3});"#;

#[test]
fn object_assign_proto_key_matches_node() {
    let expected = run_node(ASSIGN_PROTO_KEY_JS);
    assert_eq!(expected, "k 1\na,k 1\n__proto__,k undefined");
    assert_all_modes("assign_proto_key", ASSIGN_PROTO_KEY_JS, &expected);
}

#[test]
fn object_assign_all_sources_match_node() {
    let expected = run_node(ASSIGN_ALL_JS);
    assert_all_modes("assign_all", ASSIGN_ALL_JS, &expected);
}
