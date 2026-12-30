//! Regression tests for dictionary-mode `fast_slots` probe tables across
//! interpreter and JIT tiers:
//! 1. `.agents/prep/44-repro/dictionary-reads.js` parity with `node` across all 5 modes.
//! 2. Deterministic pseudo-random sequence of inserts, deletes (first, middle, last),
//!    data->accessor, accessor->data, data->nonwritable, and re-adds verified against
//!    a reference map across all 5 modes.

#![cfg(feature = "jit")]
#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::{Realm, VmConfig};
use std::process::Command;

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

fn run_node(source: &str) -> Option<String> {
    let output = Command::new("node").arg("-e").arg(source).output().ok()?;
    if !output.status.success() {
        return None;
    }
    Some(
        String::from_utf8(output.stdout)
            .expect("node stdout utf8")
            .trim_end_matches('\n')
            .to_string(),
    )
}

fn assert_matches_expected(mode: Mode, name: &str, actual: &str, expected: &str) {
    if actual != expected {
        let a_lines: Vec<&str> = actual.lines().collect();
        let e_lines: Vec<&str> = expected.lines().collect();
        let mut diff = String::new();
        for i in 0..a_lines.len().max(e_lines.len()) {
            let a = a_lines.get(i).copied().unwrap_or("<missing>");
            let e = e_lines.get(i).copied().unwrap_or("<missing>");
            if a != e {
                diff.push_str(&format!("  line {}: expected {e:?}, got {a:?}\n", i + 1));
            }
        }
        assert_eq!(actual, expected, "[{mode:?}] {name} mismatch:\n{diff}");
    }
}

const DICTIONARY_READS_JS: &str = r##"function get(o,k){return o[k]}
const o={};const ks=[];for(let i=0;i<300;i++){ks.push("k"+i);o["k"+i]=i}
let s=0;for(let r=0;r<40;r++)for(const k of ks)s+=get(o,k);console.log(s);
const T=(n)=>{let a=0,b="";for(const k of ks){const v=get(o,k);if(typeof v==="number")a+=v;else b+=typeof v+k+","}console.log(n,a,b)};
for(let i=0;i<300;i+=3)delete o["k"+i];T("del");
for(let i=0;i<300;i+=30)o["k"+i]="s"+i;T("readd");
Object.defineProperty(o,"k1",{get(){return this===o?1000:-1},configurable:true});T("getter");
Object.defineProperty(o,"k1",{value:5,configurable:true,writable:false});T("ro");o.k1=9;T("ro2");
Object.defineProperty(o,"k2",{set(v){}});T("setter");
Object.setPrototypeOf(o,{k3:"p3",get k6(){return "g6"}});T("proto");console.log(get(o,"k3"),get(o,"k6"),get(o,"toString")===Object.prototype.toString,get(o,"nope"));
Object.freeze(o);T("frz");o.k4=1;T("frz2");
// index-like keys, symbols
const m={};for(let i=0;i<300;i++){m["x"+i]=i;}m["5"]="five";m[7]="sev";m["-1"]="neg";m["1.5"]="f";m["4294967295"]="big";m["01"]="z";const sy=Symbol();m[sy]="sym";m[""]="empty";
let r2;for(let i=0;i<3000;i++)r2=[get(m,"5"),get(m,5),get(m,"7"),get(m,"-1"),get(m,"1.5"),get(m,"4294967295"),get(m,"01"),get(m,sy),get(m,""),get(m,"x"+(i%300)),get(m,"__proto__")===Object.prototype].join();console.log(r2);
// several dict objects, gc, create and drop
let t=0;for(let r=0;r<60;r++){const d={};for(let i=0;i<150;i++)d["q"+(i*7%151)]=i+r;for(let i=0;i<151;i++){const v=get(d,"q"+i);if(v!==undefined)t+=v}delete d.q7;if(get(d,"q7")!==undefined)console.log("BAD")}console.log(t);
// class with private in dict
class C{#k0=1;constructor(){for(let i=0;i<150;i++)this["k"+i]=i;delete this.k3}g(){return this.#k0}}const c=new C;let u=0;for(let i=0;i<3000;i++)u+=get(c,"k0")+c.g()+(get(c,"k3")===undefined?1:0);console.log(u);
// null proto, functions, arrays and strings with many keys
const np=Object.create(null);for(let i=0;i<200;i++)np["k"+i]=i;const f=function(){};for(let i=0;i<200;i++)f["k"+i]=i*2;const a=[];for(let i=0;i<200;i++)a["k"+i]=i*3;
let w=0;for(let i=0;i<6000;i++){const k="k"+(i%210);for(const z of [np,f,a,o,m])w+=Number(get(z,k))||0}console.log(w,get(np,"toString"),get(f,"name"),get(a,"length"));
for(let i=0;i<300;i++)delete m["x"+i];console.log(Object.keys(m).join(),get(m,"x3"),get(m,"01"));"##;

#[test]
fn dictionary_reads_matches_node_all_modes() {
    let expected = run_node(DICTIONARY_READS_JS)
        .unwrap_or_else(|| run_and_capture(Mode::Interpreter, DICTIONARY_READS_JS));
    for mode in Mode::ALL {
        let actual = run_and_capture(mode, DICTIONARY_READS_JS);
        assert_matches_expected(mode, "dictionary-reads.js", &actual, &expected);
    }
}

#[test]
fn dictionary_probe_table_random_mutations_all_modes() {
    let script = r#"
function get(o, k) { return o[k]; }
const obj = {};
const ref = new Map();
const keys = [];
for (let i = 0; i < 160; i++) {
  const k = "p" + i;
  keys.push(k);
  obj[k] = i;
  ref.set(k, { kind: "data", val: i });
}
let seed = 0x12345678;
function next() {
  seed = (seed * 1664525 + 1013904223) >>> 0;
  return seed;
}
function check(step) {
  for (let i = 0; i < keys.length; i++) {
    const k = keys[i];
    const got = get(obj, k);
    const e = ref.get(k);
    if (!e) {
      if (got !== undefined) {
        console.log("BAD_MISSING", step, k, got);
        return false;
      }
    } else if (got !== e.val) {
      console.log("BAD_VALUE", step, k, got, e.val, e.kind);
      return false;
    }
  }
  return true;
}
let ok = true;
for (let step = 0; step < 5000 && ok; step++) {
  const op = next() % 10;
  const k = keys[next() % keys.length];
  if (op <= 1) {
    const v = step + 1;
    Object.defineProperty(obj, k, {
      value: v,
      writable: true,
      enumerable: true,
      configurable: true,
    });
    ref.set(k, { kind: "data", val: v });
  } else if (op <= 3) {
    const curKeys = Array.from(ref.keys());
    if (curKeys.length > 0) {
      const pick = next() % 3;
      const target = pick === 0
        ? curKeys[0]
        : pick === 1
          ? curKeys[(curKeys.length / 2) | 0]
          : curKeys[curKeys.length - 1];
      delete obj[target];
      ref.delete(target);
    }
  } else if (op <= 5) {
    const v = (step * 3) + 7;
    Object.defineProperty(obj, k, {
      get() { return v; },
      set() {},
      enumerable: true,
      configurable: true,
    });
    ref.set(k, { kind: "acc", val: v });
  } else if (op === 6) {
    const v = -(step + 1);
    Object.defineProperty(obj, k, {
      value: v,
      writable: false,
      enumerable: true,
      configurable: true,
    });
    ref.set(k, { kind: "ro", val: v });
  } else {
    const v = step + 10000;
    Object.defineProperty(obj, k, {
      value: v,
      writable: true,
      enumerable: true,
      configurable: true,
    });
    ref.set(k, { kind: "data", val: v });
  }
  if (step % 50 === 0 || step === 4999) {
    ok = check(step);
  }
}
console.log(ok ? "OK" : "FAIL", ref.size);
"#;
    let expected = run_node(script).unwrap_or_else(|| run_and_capture(Mode::Interpreter, script));
    assert!(expected.starts_with("OK "), "expected OK, got {expected:?}");
    for mode in Mode::ALL {
        let actual = run_and_capture(mode, script);
        assert_matches_expected(
            mode,
            "dictionary_probe_table_random_mutations",
            &actual,
            &expected,
        );
    }
}
