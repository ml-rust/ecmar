//! Regression tests for forwarding wrappers (`sp(...r)` / `ap.apply(this, arguments)`)
//! with closure-captured and global targets (`var ad`, `let ad`, getter redefinition,
//! deletion, mid-loop mutation, `Function.prototype.apply` / `Symbol.iterator` overrides,
//! Proxy, bound fn, class, null, exceptions, recursion, stack overflow).
//!
//! Compares Interpreter output against `DEFAULT`, `SYNC=1`, `NOOPT=1`, and `BASE=1`.

#![cfg(feature = "jit")]
#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::{Realm, VmConfig};

#[derive(Clone, Copy, Debug)]
enum Mode {
    Interpreter,
    Default,
    Sync,
    Base,
    NoBaselineTier2,
}

impl Mode {
    const JIT_MODES: [Self; 4] = [Self::Default, Self::Sync, Self::Base, Self::NoBaselineTier2];
}

fn run_and_capture(mode: Mode, source: &str) -> String {
    let config = match mode {
        Mode::Interpreter => VmConfig::default(),
        Mode::Default => VmConfig {
            baseline_threshold: 8,
            hot_threshold: 50,
            sync_jit: false,
            ..VmConfig::default()
        },
        Mode::Sync => VmConfig {
            baseline_threshold: 8,
            hot_threshold: 8,
            sync_jit: true,
            sync_tier2_budget_ns_per_sec: u64::MAX,
            ..VmConfig::default()
        },
        Mode::Base => VmConfig {
            baseline_threshold: 8,
            hot_threshold: u32::MAX,
            sync_jit: true,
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

fn assert_matches_interpreter(name: &str, source: &str) {
    let expected = run_and_capture(Mode::Interpreter, source);
    for mode in Mode::JIT_MODES {
        let actual = run_and_capture(mode, source);
        assert_eq!(
            actual, expected,
            "{name} diverged in mode {mode:?}\ninterpreter: {expected:?}\nactual:      {actual:?}"
        );
    }
}

#[test]
fn forwarding_repro_closure_and_edge_cases() {
    let src = r#""use strict";var out=[];const say=(...a)=>console.log(...a);
const run=(f,n)=>{let r;for(let i=0;i<(n||600);i++)r=f(i);return r};
{ // targets captured by closure
 let ad=(a,b)=>a+b;function sp(...r){return ad(...r)}function ap(){return ad.apply(this,arguments)}
 const c=i=>[sp(i,1),ap(i,2),sp(i),ap(i),sp(),ap(),sp(i,1,2,3),ap(i,1,2,3)].join();say(run(c));
 ad=function(a,b){return typeof this+":"+a+arguments.length};say(run(c));
 const o={sp,ap,n:7};const d=i=>[o.sp(i),o.ap(i,2),sp.call(o,1),ap.call(o,1)].join();say(run(d));
 ad=class{};try{sp(1)}catch(e){say(e.name)}try{ap(1)}catch(e){say(e.name)}ad=null;try{sp(1)}catch(e){say(e.name)}try{ap(1)}catch(e){say(e.name)}
 ad=new Proxy(function(a){return a},{apply:(t,th,a)=>"P"+a.length});say(run(c));ad=Math.max;say(run(c));ad=function(a,b){return a*2+(b|0)}.bind(null,5);say(run(c));
 ad=function(a){return a};ad.apply=function(t,a){return "own"+a.length};say(run(c));
 ad=function(a){return a};Object.setPrototypeOf(ad,{apply(t,a){return "pr"+a.length}});say(run(c));
 ad=(a,b=9,...z)=>a+":"+b+":"+z.length;say(run(c));ad=({x}={x:3},[y]=[4])=>x+y;say(run(i=>sp({x:i},[1])+ap()));
}
{ // thisness and sloppy callee
 const sl=(0,eval)("(function(a){return this===undefined?'u':typeof this+(this===globalThis)})");const st=function(a){return typeof this};
 for(const t of [sl,st]){function w(){return t.apply(this,arguments)}function s(...r){return t(...r)}const f=i=>[w(i),s(i),w.call(5,i),w.call("s",i),w.call(null,i),{w}.w(i)].join();say(run(f))}
}
{ // order of effects, changes in the loop
 let log=0;let g=(a,b)=>{log++;if(a===300)g=h;return a-b};const h=(a,b)=>{log+=1000;return 0};const sp=(...r)=>g(...r);let s=0;for(let i=0;i<600;i++)s+=sp(i,1);say(s,log);
 let n=0;const real=Function.prototype.apply;let k=function(a){n++;if(a===400)Function.prototype.apply=function(){return 1e6};return a};function ap(){return k.apply(this,arguments)}let t=0;for(let i=0;i<800;i++)t+=ap(i);Function.prototype.apply=real;say(t,n);
 n=0;let q=function(a){n++;if(a===400)q.apply=()=>1e6;return a};function a2(){return q.apply(this,arguments)}t=0;for(let i=0;i<800;i++)t+=a2(i);say(t,n);
 const it=Array.prototype[Symbol.iterator];let m=0;const e=a=>{if(a===400)Array.prototype[Symbol.iterator]=function*(){yield 7};m++;return a};const s2=(...r)=>e(...r);t=0;for(let i=0;i<800;i++)t+=s2(i);Array.prototype[Symbol.iterator]=it;say(t,m);
}
{ // exceptions, args effects, recursion, tdz
 let c=0;const th=a=>{c++;if(a%7==0)throw new Error("x"+a);return a};const sp=(...r)=>th(...r);function ap(){return th.apply(this,arguments)}
 let s=0;for(let i=0;i<900;i++){try{s+=sp(i)}catch(e){s+=1e3}try{s+=ap(i)}catch(e){s+=1e4}}say(s,c);
 let ord="";const v=x=>{ord+=x;return x};const id=(a,b)=>a+b;const w=(...r)=>id(...r);for(let i=0;i<300;i++){ord="";w(v("a"),v("b"),v("c"))}say(ord);
 const fact=(n)=>n<2?1:n*fw(n-1);const fw=(...r)=>fact(...r);say(run(i=>fw(i%12)));const deep=(...r)=>deep2(...r);const deep2=n=>n?deep(n-1):"end";say(run(i=>deep(50),100));let inf=(...r)=>inf2(...r),inf2=a=>inf(a)+1;try{inf(1)}catch(e){say(e.name)}
 const tz=(...r)=>late(...r);for(let i=0;i<300;i++)try{tz(1)}catch(e){if(i==299)say(e.name)}let late=a=>a;say(run(i=>tz(i)));
 function nn(...r){return id(...r)}say(run(i=>typeof new nn(1,2)));function na(){return id.apply(this,arguments)}say(run(i=>new na(1,2) instanceof na));
 const mut=function(a){"use strict";arguments[0]=5;a=a+1;return a+":"+arguments[0]};const mw=(...r)=>mut(...r);function ma(){return mut.apply(this,arguments)}say(run(i=>mw(i)+ma(i)));
 const ge=function*(a){yield a};const gw=(...r)=>ge(...r);say(run(i=>[...gw(i)][0]));const as=async a=>a;const aw=(...r)=>as(...r);say(run(i=>aw(i) instanceof Promise));
}"#;
    assert_matches_interpreter("forwarding_repro_closure_and_edge_cases", src);
}

#[test]
fn forwarding_global_var_reassign_and_redefine() {
    let src = r#"
globalThis.ad = (a, b, c) => a + b + c;
function sp(...r) { return ad(...r); }
function ap() { return ad.apply(this, arguments); }
function runSum() {
  let s = 0;
  for (let i = 0; i < 600; i++) {
    s += sp(i, 1, 2) + ap(i, 3, 4);
  }
  return s;
}
console.log("init", runSum());

// Reassign mid-loop
ad = (a, b, c) => a + b + c;
let mid = 0;
for (let i = 0; i < 600; i++) {
  if (i === 300) ad = (a, b, c) => a * 2 - b + c;
  mid += sp(i, 1, 2) + ap(i, 3, 4);
}
console.log("reassign", mid);

// Redefine global as getter
let getterCalls = 0;
Object.defineProperty(globalThis, "ad", {
  configurable: true,
  get() {
    getterCalls++;
    return (a, b, c) => a + b * 10 + c;
  },
});
let gs = 0;
for (let i = 0; i < 600; i++) {
  gs += sp(i, 1, 2) + ap(i, 3, 4);
}
console.log("getter", gs, getterCalls);

// Delete global -> ReferenceError
delete globalThis.ad;
let refErr = 0;
for (let i = 0; i < 200; i++) {
  try { sp(i, 1, 2); } catch (e) { if (e instanceof ReferenceError) refErr++; }
  try { ap(i, 1, 2); } catch (e) { if (e instanceof ReferenceError) refErr++; }
}
console.log("deleted", refErr);
"#;
    assert_matches_interpreter("forwarding_global_var_reassign_and_redefine", src);
}

#[test]
fn forwarding_global_overrides_and_targets() {
    let src = r#"
var ad = (a, b, c) => a + b + c;
function sp(...r) { return ad(...r); }
function ap() { return ad.apply(this, arguments); }

// Replace Function.prototype.apply mid-loop
const realApply = Function.prototype.apply;
let n = 0;
ad = function(a, b, c) {
  n++;
  if (a === 300) Function.prototype.apply = function() { return 1e6; };
  return a + b + c;
};
let t = 0;
for (let i = 0; i < 600; i++) t += ap(i, 1, 2);
Function.prototype.apply = realApply;
console.log("apply_override", t, n);

// Replace Array.prototype[Symbol.iterator] mid-loop
const realIter = Array.prototype[Symbol.iterator];
let m = 0;
ad = function(a, b, c) {
  m++;
  if (a === 300) Array.prototype[Symbol.iterator] = function*() { yield 7; };
  return a + (b | 0) + (c | 0);
};
t = 0;
for (let i = 0; i < 600; i++) t += sp(i, 1, 2);
Array.prototype[Symbol.iterator] = realIter;
console.log("iter_override", t, m);

// Proxy, bound function, class, null
ad = new Proxy((a, b, c) => a + b + c, {
  apply(target, thisArg, args) { return "P:" + args.length + ":" + target.apply(thisArg, args); }
});
let last = "";
for (let i = 0; i < 200; i++) last = sp(i, 1, 2) + "|" + ap(i, 1, 2);
console.log("proxy", last);

ad = function(x, a, b, c) { return x + a + b + c; }.bind(null, 100);
let bs = 0;
for (let i = 0; i < 200; i++) bs += sp(i, 1, 2) + ap(i, 1, 2);
console.log("bound", bs);

ad = class {};
try { sp(1, 2, 3); } catch (e) { console.log("class_sp", e.name); }
try { ap(1, 2, 3); } catch (e) { console.log("class_ap", e.name); }

ad = null;
try { sp(1, 2, 3); } catch (e) { console.log("null_sp", e.name); }
try { ap(1, 2, 3); } catch (e) { console.log("null_ap", e.name); }
"#;
    assert_matches_interpreter("forwarding_global_overrides_and_targets", src);
}

#[test]
fn forwarding_global_exceptions_recursion_stack_overflow() {
    let src = r#"
var ad = (a, b, c) => {
  if (a % 11 === 0) throw new Error("boom" + a);
  return a + b + c;
};
function sp(...r) { return ad(...r); }
function ap() { return ad.apply(this, arguments); }
let acc = 0;
for (let i = 0; i < 600; i++) {
  try { acc += sp(i, 1, 2); } catch (e) { acc += 100; }
  try { acc += ap(i, 1, 2); } catch (e) { acc += 1000; }
}
console.log("throws", acc);

// Recursion through global forwarding wrapper
var rec = (n) => (n <= 1 ? 1 : n + recSp(n - 1));
function recSp(...r) { return rec(...r); }
let rs = 0;
for (let i = 0; i < 200; i++) rs += recSp(i % 20);
console.log("rec", rs);

// Stack overflow through global forwarding wrapper
var inf = (x) => infSp(x) + 1;
function infSp(...r) { return inf(...r); }
try { infSp(1); } catch (e) { console.log("overflow_sp", e.name); }

var inf2 = (x) => infAp(x) + 1;
function infAp() { return inf2.apply(this, arguments); }
try { infAp(1); } catch (e) { console.log("overflow_ap", e.name); }
"#;
    assert_matches_interpreter("forwarding_global_exceptions_recursion_stack_overflow", src);
}
