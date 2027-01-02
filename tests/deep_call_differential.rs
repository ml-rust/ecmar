//! Differential tests for deep calls, argument forwarding, constructors,
//! getters, built-in callbacks, large frames, and exception unwinding across
//! interpreter and JIT compilation modes.

#![cfg(feature = "jit")]

use ecmar::{Realm, VmConfig};

/// Small deterministic PRNG (SplitMix64).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn range(&mut self, lo: usize, hi_inclusive: usize) -> usize {
        let span = (hi_inclusive - lo + 1) as u64;
        lo + (self.next() % span) as usize
    }

    fn chance(&mut self, num: u64, den: u64) -> bool {
        (self.next() % den) < num
    }
}

struct Mode {
    name: &'static str,
    cfg: fn() -> VmConfig,
    runs: usize,
}

fn hot8_sync() -> VmConfig {
    VmConfig {
        hot_threshold: 8,
        sync_jit: true,
        ..VmConfig::default()
    }
}

fn hot50_sync() -> VmConfig {
    VmConfig {
        hot_threshold: 50,
        sync_jit: true,
        ..VmConfig::default()
    }
}

fn nobase_hot50_sync() -> VmConfig {
    VmConfig {
        hot_threshold: 50,
        baseline_threshold: u32::MAX,
        sync_jit: true,
        ..VmConfig::default()
    }
}

fn base_hot8_sync() -> VmConfig {
    VmConfig {
        hot_threshold: u32::MAX,
        baseline_threshold: 8,
        sync_jit: true,
        ..VmConfig::default()
    }
}

fn bg_hot30() -> VmConfig {
    VmConfig {
        hot_threshold: 30,
        sync_jit: false,
        ..VmConfig::default()
    }
}

fn compiled_modes() -> [Mode; 5] {
    [
        Mode {
            name: "hot8_sync",
            cfg: hot8_sync,
            runs: 1,
        },
        Mode {
            name: "nobase_hot50_sync",
            cfg: nobase_hot50_sync,
            runs: 1,
        },
        Mode {
            name: "base_hot8_sync",
            cfg: base_hot8_sync,
            runs: 1,
        },
        Mode {
            name: "default",
            cfg: VmConfig::default,
            runs: 1,
        },
        Mode {
            name: "bg_hot30",
            cfg: bg_hot30,
            runs: 1,
        },
    ]
}

fn run_captured(cfg: VmConfig, jit_enabled: bool, script: &str) -> Result<String, String> {
    let mut realm = Realm::with_config(cfg).map_err(|e| format!("realm init: {e:?}"))?;
    realm.set_jit_enabled(jit_enabled);
    // Install console capture in a separate eval so strict-mode directive
    // prologues at the top of `script` remain effective.
    realm
        .eval(
            "var __p53_out = [];\n\
             var console = { log: function () {\n\
                 var parts = [];\n\
                 for (var i = 0; i < arguments.length; i++) parts.push(String(arguments[i]));\n\
                 __p53_out.push(parts.join(' '));\n\
             } };",
        )
        .map_err(|e| format!("console setup: {e:?}"))?;
    realm
        .eval(script)
        .map_err(|e| format!("script eval: {e:?}"))?;
    let val = realm
        .eval("__p53_out.join('\\n')")
        .map_err(|e| format!("output read: {e:?}"))?;
    Ok(realm.format_value(val))
}

fn assert_differential_modes(name: &str, script: &str, modes: &[Mode]) {
    let interp = run_captured(VmConfig::default(), false, script);
    for mode in modes {
        for run in 0..mode.runs {
            let got = run_captured((mode.cfg)(), true, script);
            assert_eq!(
                got, interp,
                "case={name} mode={} run={run} diverged from interpreter",
                mode.name
            );
        }
    }
}

fn assert_differential(name: &str, script: &str) {
    assert_differential_modes(name, script, &compiled_modes());
}

fn assert_differential_with_bg_repeats(name: &str, script: &str, bg_runs: usize) {
    let modes = [
        Mode {
            name: "hot8_sync",
            cfg: hot8_sync,
            runs: 1,
        },
        Mode {
            name: "nobase_hot50_sync",
            cfg: nobase_hot50_sync,
            runs: 1,
        },
        Mode {
            name: "base_hot8_sync",
            cfg: base_hot8_sync,
            runs: 1,
        },
        Mode {
            name: "default",
            cfg: VmConfig::default,
            runs: 1,
        },
        Mode {
            name: "bg_hot30",
            cfg: bg_hot30,
            runs: bg_runs,
        },
    ];
    assert_differential_modes(name, script, &modes);
}

const FIXED_337: &str = r##"let g=0,W=0;const out=[];const id=x=>x;class C{constructor(n,k){this.v=n>0?P0(n-1,k,n):k;this.w=n}get q(){return this.w}}
const H=x=>x===undefined?1:typeof x==="number"?(x%1e6)|0:typeof x==="string"?x.length:Array.isArray(x)?H(x[0])+3:typeof x==="object"&&x?(H(x.x)+(x.length|0)):7;
function P0(n,k,a,b,c,d,e){let z0=n+0;let z1=n+1;let z2=n+2;let z3=n+3;let z4=n+4;let z5=n+5;let z6=n+6;let z7=n+7;let z8=n+8;let z9=n+9;let z10=n+10;let z11=n+11;let z12=n+12;let z13=n+13;let z14=n+14;let z15=n+15;let z16=n+16;let z17=n+17;let z18=n+18;let z19=n+19;let z20=n+20;let z21=n+21;let z22=n+22;let z23=n+23;let z24=n+24;let z25=n+25;let z26=n+26;let z27=n+27;let z28=n+28;let z29=n+29;let z30=n+30;let z31=n+31;let z32=n+32;let z33=n+33;let z34=n+34;let z35=n+35;let z36=n+36;let z37=n+37;let z38=n+38;let z39=n+39;let z40=n+40;let z41=n+41;let z42=n+42;let z43=n+43;let z44=n+44;let z45=n+45;let z46=n+46;let z47=n+47;let z48=n+48;let z49=n+49;let z50=n+50;let z51=n+51;let z52=n+52;let z53=n+53;let z54=n+54;let t0=z1+z4,t1=z2,t2=z3;if(++W>600)return 1;if(n<=0)return n===0&&TH?thr(k):H(k);let r=0;for(let i=0;i<(n%40===0?2:1);i++)r=(r+H(O.P2(n-1,{x:n},[n,k],1.5))+H(t0))|0;return r+H(k)}
function P1(n,k,a){let z0=n+0;let z1=n+1;let z2=n+2;let z3=n+3;let z4=n+4;let z5=n+5;let z6=n+6;let z7=n+7;let z8=n+8;let z9=n+9;let z10=n+10;let z11=n+11;let z12=n+12;let z13=n+13;let z14=n+14;let z15=n+15;let z16=n+16;let z17=n+17;let z18=n+18;let z19=n+19;let z20=n+20;let z21=n+21;let z22=n+22;let z23=n+23;let z24=n+24;let z25=n+25;let z26=n+26;let z27=n+27;let z28=n+28;let z29=n+29;let z30=n+30;let z31=n+31;let z32=n+32;let t0=z1+z4,t1=z2,t2=z3;if(++W>600)return 1;if(n<=0)return n===0&&TH?thr(k):H(k);const r=H(Reflect.apply(P0,O,[n-1]))+(n%50===1?H(P0(3,k,a)):0);return (r+H(t2)+H(a))|0}
function P2(n,k,a){var t0=arguments.length,t1=arguments[1],t2=arguments;if(++W>600)return 1;if(n<=0){g++;return H(a)}const r=(()=>P1(n-1,"s"+(n&3),a,a))();return (H(r)+H(t0)+H(t1)+H(t2)+H(a)+H(k)+n)|0}
function P3(n,k,a,b,c,d,e){var t0=arguments.length,t1=arguments[1],t2=arguments;if(++W>600)return 1;if(n<=0)return H(k)+H(a);let r=0;for(let i=0;i<(n%40===0?2:1);i++)r=(r+H(P0(n-1,"s"+(n&3),"s"+(n&3),[n,k],n,1.5,a))+H(t0))|0;return r+H(k)}
function P4(n,k,...a){var t0=arguments.length,t1=arguments[1],t2=arguments;if(++W>600)return 1;if(n<=0)return n===0&&TH?thr(k):H(k);let r=0;for(let i=0;i<(n%40===0?2:1);i++)r=(r+H((()=>P0(n-1,{x:n},n,{x:n}))())+H(t0))|0;return r+H(k)}
function thr(k){throw new RangeError("t"+H(k))}let TH=false;function G(n,f){const o={get v(){return f(n,1,2)}};return o.v}
const O={P0,P1,P2,P3,P4};
const BP0=P0.bind(O);const BP1=P1.bind(O);const BP2=P2.bind(O);const BP3=P3.bind(O);const BP4=P4.bind(O);
for(const F of [P0,P1,P2,P3,P4])for(let i=0;i<25;i++){W=0;F(i%5,i,2)}
let L=[10,61,62,63,64,65,130,159,500,3,900,40];let m=0;for(const d of L)for(const F of [P0,P1,P2,P3,P4])for(const th of [false,true]){TH=th;W=0;let r;try{r=F(d,d&7,1.5)}catch(e){r=e.name+e.message}out.push(d+' '+r);m++}
console.log(out.join('\n'),g);
"##;

const FIXED_369: &str = r##"let g=0,W=0;const out=[];const id=x=>x;class C{constructor(n,k){this.v=n>0?P0(n-1,k,n):k;this.w=n}get q(){return this.w}}
const H=x=>x===undefined?1:typeof x==="number"?(x%1e6)|0:typeof x==="string"?x.length:Array.isArray(x)?H(x[0])+3:typeof x==="object"&&x?(H(x.x)+(x.length|0)):7;
function P0(n,k,a,b,c,d,e){let z0=n+0;let z1=n+1;let z2=n+2;let z3=n+3;let z4=n+4;let z5=n+5;let z6=n+6;let z7=n+7;let z8=n+8;let z9=n+9;let z10=n+10;let z11=n+11;let z12=n+12;let z13=n+13;let z14=n+14;let z15=n+15;let z16=n+16;let z17=n+17;let z18=n+18;let z19=n+19;let z20=n+20;let z21=n+21;let z22=n+22;let t0=z1+z4,t1=z2,t2=z3;if(++W>600)return 1;if(n<=0)return n===0&&TH?thr(k):H(k);let r=0;try{r=new C(n-1,a|0).v}catch(e){if(n%7)throw e;r=H(e.message)}return (H(r)+H(t1)+H(a))|0}
function P1(n,k=5,a=k){let t0=n*3,t1=k,t2={a,n};if(++W>600)return 1;if(n<=0)return H(k)+H(a);let r=0;for(let i=0;i<(n%40===0?2:1);i++)r=(r+H(P0.apply(null,[n-1,n,a|0]))+H(t0))|0;return r+H(k)}
function P2(n,k,a){let z0=n+0;let z1=n+1;let z2=n+2;let z3=n+3;let z4=n+4;let z5=n+5;let z6=n+6;let z7=n+7;let z8=n+8;let z9=n+9;let z10=n+10;let z11=n+11;let z12=n+12;let z13=n+13;let z14=n+14;let z15=n+15;let z16=n+16;let z17=n+17;let z18=n+18;let z19=n+19;let z20=n+20;let z21=n+21;let z22=n+22;let z23=n+23;let z24=n+24;let z25=n+25;let z26=n+26;let z27=n+27;let z28=n+28;let z29=n+29;let z30=n+30;let z31=n+31;let z32=n+32;let z33=n+33;let z34=n+34;let z35=n+35;let z36=n+36;let z37=n+37;let z38=n+38;let z39=n+39;let z40=n+40;let z41=n+41;let z42=n+42;let z43=n+43;let z44=n+44;let t0=z1+z4,t1=z2,t2=z3;if(++W>600)return 1;if(n<=0)return n===0&&TH?thr(k):H(k);let r=0;for(let i=0;i<(n%40===0?2:1);i++)r=(r+H(G(n-1,P0))+H(t0))|0;return r+H(k)}
function thr(k){throw new RangeError("t"+H(k))}let TH=false;function G(n,f){const o={get v(){return f(n,1,2)}};return o.v}
const O={P0,P1,P2};
const BP0=P0.bind(O);const BP1=P1.bind(O);const BP2=P2.bind(O);
for(const F of [P0,P1,P2])for(let i=0;i<25;i++){W=0;F(i%5,i,2)}
let L=[10,61,62,63,64,65,130,91,500,3,900,40];let m=0;for(const d of L)for(const F of [P0,P1,P2])for(const th of [false,true]){TH=th;W=0;let r;try{r=F(d,d&7,1.5)}catch(e){r=e.name+e.message}out.push(d+' '+r);m++}
console.log(out.join('\n'),g);
"##;

const FIXED_376: &str = r##"'use strict';
let g=0,W=0;const out=[];const id=x=>x;class C{constructor(n,k){this.v=n>0?P0(n-1,k,n):k;this.w=n}get q(){return this.w}}
const H=x=>x===undefined?1:typeof x==="number"?(x%1e6)|0:typeof x==="string"?x.length:Array.isArray(x)?H(x[0])+3:typeof x==="object"&&x?(H(x.x)+(x.length|0)):7;
function P0(n,k,a){var t0=arguments.length,t1=arguments[1],t2=arguments;if(++W>600)return 1;if(n<=0)return n===0&&TH?thr(k):H(k);const r=H([n].map(q=>P2(n-1,1.5,{x:n},undefined))[0])+(n%50===1?H(P0(3,k,a)):0);return (r+H(t2)+H(a))|0}
function P1(n,k,a){let t0=n*3,t1=k,t2={a,n};if(++W>600)return 1;if(n<=0){g++;return H(a)}const r=BP0(n-1,[n,k],[n,k],k*2,k*2,"s"+(n&3));return (H(r)+H(t0)+H(t1)+H(t2)+H(a)+H(k)+n)|0}
function P2(n,k,a,b,c,d,e){let z0=n+0;let z1=n+1;let z2=n+2;let z3=n+3;let z4=n+4;let z5=n+5;let z6=n+6;let z7=n+7;let z8=n+8;let z9=n+9;let z10=n+10;let z11=n+11;let z12=n+12;let z13=n+13;let z14=n+14;let z15=n+15;let z16=n+16;let z17=n+17;let z18=n+18;let z19=n+19;let z20=n+20;let z21=n+21;let z22=n+22;let z23=n+23;let z24=n+24;let z25=n+25;let z26=n+26;let z27=n+27;let z28=n+28;let z29=n+29;let z30=n+30;let z31=n+31;let z32=n+32;let z33=n+33;let z34=n+34;let z35=n+35;let z36=n+36;let z37=n+37;let z38=n+38;let z39=n+39;let z40=n+40;let z41=n+41;let z42=n+42;let z43=n+43;let z44=n+44;let z45=n+45;let z46=n+46;let z47=n+47;let z48=n+48;let z49=n+49;let z50=n+50;let z51=n+51;let z52=n+52;let z53=n+53;let z54=n+54;let t0=z1+z4,t1=z2,t2=z3;if(++W>600)return 1;if(n<=0)return n===0&&TH?thr(k):H(k);let r=0;for(let i=0;i<(n%40===0?2:1);i++)r=(r+H(Reflect.apply(P1,O,[n-1,a,undefined,n,k*2,1.5,1.5]))+H(t0))|0;return r+H(k)}
function thr(k){throw new RangeError("t"+H(k))}let TH=false;function G(n,f){const o={get v(){return f(n,1,2)}};return o.v}
const O={P0,P1,P2};
const BP0=P0.bind(O);const BP1=P1.bind(O);const BP2=P2.bind(O);
for(const F of [P0,P1,P2])for(let i=0;i<25;i++){W=0;F(i%5,i,2)}
let L=[10,61,62,63,64,65,130,96,500,3,900,40];let m=0;for(const d of L)for(const F of [P0,P1,P2])for(const th of [false,true]){TH=th;W=0;let r;try{r=F(d,d&7,1.5)}catch(e){r=e.name+e.message}out.push(d+' '+r);m++}
console.log(out.join('\n'),g);
"##;

const FIXED_387: &str = r##"'use strict';
let g=0,W=0;const out=[];const id=x=>x;class C{constructor(n,k){this.v=n>0?P0(n-1,k,n):k;this.w=n}get q(){return this.w}}
const H=x=>x===undefined?1:typeof x==="number"?(x%1e6)|0:typeof x==="string"?x.length:Array.isArray(x)?H(x[0])+3:typeof x==="object"&&x?(H(x.x)+(x.length|0)):7;
function P0(n,k,a,b,c,d,e){var t0=arguments.length,t1=arguments[1],t2=arguments;if(++W>600)return 1;if(n<=0)return H(k)+H(a);const r=P0.call(O,n-1);return (H(r)+H(t0)+H(t1)+H(t2)+H(a)+H(k)+n)|0}
function P1(n,k,a){let t0=k,t1=a,t2=[n,k];if(++W>600)return 1;if(n<=0)return n===0&&TH?thr(k):H(k);let r=0;try{r=P3(n-1,n+1,1.5)}catch(e){if(n%7)throw e;r=H(e.message)}return (H(r)+H(t1)+H(a))|0}
function P2(n,k,a,b,c,d,e){var t0=arguments.length,t1=arguments[1],t2=arguments;if(++W>600)return 1;if(n<=0){g++;return H(a)}let r=0;try{r=[n].map(q=>P3(n-1,a|0,1.5,n*0.5,k*2))[0]}catch(e){if(n%7)throw e;r=H(e.message)}return (H(r)+H(t1)+H(a))|0}
function P3(n,k,a){let z0=n+0;let z1=n+1;let z2=n+2;let z3=n+3;let z4=n+4;let z5=n+5;let z6=n+6;let z7=n+7;let z8=n+8;let z9=n+9;let z10=n+10;let z11=n+11;let z12=n+12;let z13=n+13;let z14=n+14;let z15=n+15;let z16=n+16;let z17=n+17;let z18=n+18;let z19=n+19;let z20=n+20;let z21=n+21;let z22=n+22;let z23=n+23;let z24=n+24;let z25=n+25;let z26=n+26;let z27=n+27;let z28=n+28;let z29=n+29;let z30=n+30;let z31=n+31;let z32=n+32;let z33=n+33;let z34=n+34;let z35=n+35;let z36=n+36;let z37=n+37;let z38=n+38;let z39=n+39;let z40=n+40;let z41=n+41;let z42=n+42;let z43=n+43;let z44=n+44;let z45=n+45;let t0=z1+z4,t1=z2,t2=z3;if(++W>600)return 1;if(n<=0)return n===0&&TH?thr(k):H(k);let r=0;for(let i=0;i<(n%40===0?2:1);i++)r=(r+H(P1(n-1))+H(t0))|0;return r+H(k)}
function thr(k){throw new RangeError("t"+H(k))}let TH=false;function G(n,f){const o={get v(){return f(n,1,2)}};return o.v}
const O={P0,P1,P2,P3};
const BP0=P0.bind(O);const BP1=P1.bind(O);const BP2=P2.bind(O);const BP3=P3.bind(O);
for(const F of [P0,P1,P2,P3])for(let i=0;i<25;i++){W=0;F(i%5,i,2)}
let L=[10,61,62,63,64,65,130,212,500,3,900,40];let m=0;for(const d of L)for(const F of [P0,P1,P2,P3])for(const th of [false,true]){TH=th;W=0;let r;try{r=F(d,d&7,1.5)}catch(e){r=e.name+e.message}out.push(d+' '+r);m++}
console.log(out.join('\n'),g);
"##;

const CRASH_FORWARDING: &str = r##""use strict";var out=[];const say=(...a)=>console.log(...a);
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
}
"##;

#[test]
fn fixed_337() {
    assert_differential("fixed_337", FIXED_337);
}

#[test]
fn fixed_369() {
    assert_differential("fixed_369", FIXED_369);
}

#[test]
fn fixed_376() {
    assert_differential("fixed_376", FIXED_376);
}

#[test]
fn fixed_387() {
    assert_differential("fixed_387", FIXED_387);
}

#[test]
fn crash_forwarding() {
    assert_differential("crash_forwarding", CRASH_FORWARDING);
}

// Inline regression copy of skipped-catch-small.js with console.log capture.
const SKIPPED_CATCH_SMALL: &str = r##"const out=[];class C{constructor(){}}const H=x=>x===undefined?1:typeof x==="number"?(x%1e6)+3:typeof x==="object"&&x?((x.length|0)):7
function P0(n,k=5){t2=[n,k];if(n<=0)return n===0&&TH?thr:H();try{r=P2.call(O,n-1,k)}catch(e){if(n%7)throw e;(e.message)}return (H()+H())|0}function P1(n){if(n<=0){(a)}const r=O.P2(+n)}function P2(n,k){t2=[n,k];(++W>600);if(n<=0)return n===0&&TH?thr():H();(P0(n-1))+(n%50===1?H(P0(3)):0)}function thr(){throw new RangeError("t"+H())}function G(){const o={get v(){(2)}}}const O={P2};(O)
for(const F of [P0,P2])for(let i=0;i<25;i++){W=0;(i%5)}let L=[10,61,62,63,64,65194];for(const d of L)for(const F of [P0,P1,P2])for(const th of [false,true]){TH=th;try{r=F(d)}catch(e){r=e.name+e.message}out.push(d+' '+r)}console.log(out.join('\n'))
"##;

// Inline regression copy of wrong-position.js.
const WRONG_POSITION: &str = r##"'use strict';const U=undefined,o={a:{}},K=0,FZ=Object.freeze({a:1});let sink=0;function thr(e){throw e}
const f0={m(n){if(n===T) sink=new o.a();
 sink=1+(0|0);}};
const f1=(n)=>{
 try{f0.m(n)}catch(e){throw e}};
const f2={m(n){
 if(n>=0)
  f1(n);}};
class f3{constructor(n){
 f1(n);}}
function f4(n){
 if(n>=0)
  f1(n);}
const T=40,out=[];
for(let r=0;r<44;r++){for(const F of [n=>f0.m(n),n=>f1(n),n=>f2.m(n),n=>new f3(n),n=>f4(n)]){try{F(r)}catch(e){out.push(r+' '+(e.stack+'').replace(/evalmachine\.<anonymous>/g,'<anonymous>').split('\n').filter(l=>!/node:|vmrun|file:/.test(l)).join('\n'))}}}
console.log(out.join('\n'));
"##;

// Regression guard for self-call optimization: a self-recursive function that
// overwrites its own global binding mid-recursion must invoke the new binding.
const SELF_RECURSIVE_GLOBAL_REPLACE: &str = r##"
function f(n) {
  if (n === 5) f = () => 999;
  return n <= 0 ? 0 : f(n - 1) + 1;
}
function runSloppy() {
  const orig = f;
  const out = [];
  for (let i = 0; i < 60; i++) {
    out.push(orig(3));
  }
  out.push(orig(10));
  f = orig;
  out.push(orig(70));
  f = orig;
  return out.join(',');
}
function makeStrict() {
  'use strict';
  function g(n) {
    if (n === 5) g = () => 777;
    return n <= 0 ? 0 : g(n - 1) + 1;
  }
  return g;
}
const out = [runSloppy()];
const s0 = makeStrict();
for (let i = 0; i < 60; i++) out.push(s0(3));
out.push(s0(10));
const s1 = makeStrict();
out.push(s1(70));
console.log(out.join('\n'));
"##;

// Deep catch/finally frame tracking across depths > 64.
const DEEP_CATCH_FINALLY_FRAMES: &str = r##"'use strict';
const log = [];
let catchCount = 0;
let finallyCount = 0;
function rec(n, throwAt) {
  let z0 = n + 1, z1 = n + 2, z2 = n + 3, z3 = n + 4;
  try {
    if (n <= 0) {
      if (throwAt) throw new RangeError('boom:' + z0);
      return z1;
    }
    return rec(n - 1, throwAt) + (z2 & 1);
  } catch (e) {
    catchCount++;
    log.push('C' + n + ':' + e.name);
    if (n % 7 !== 0) throw e;
    return z3;
  } finally {
    finallyCount++;
    log.push('F' + n);
  }
}
for (let i = 0; i < 40; i++) {
  try { rec(i % 5, (i & 1) === 1); } catch (e) {}
}
const results = [];
for (const d of [10, 63, 64, 65, 80, 96]) {
  for (const th of [false, true]) {
    try {
      results.push(d + ':' + th + ':' + rec(d, th));
    } catch (e) {
      results.push(d + ':' + th + ':ERR:' + e.name + ':' + e.message);
    }
  }
}
console.log(results.join('|'), catchCount, finallyCount, log.join(','));
"##;

// Deep for...of iterator closing (.return()) on throw and break at depths > 64.
const DEEP_FOR_OF_ITERATOR_CLOSE: &str = r##"'use strict';
const log = [];
function makeIter(tag, count, onReturnThrow) {
  let i = 0;
  return {
    [Symbol.iterator]() { return this; },
    next() {
      if (i >= count) return { value: undefined, done: true };
      return { value: i++, done: false };
    },
    return() {
      log.push('R:' + tag);
      if (onReturnThrow) throw new Error('ret:' + tag);
      return { value: undefined, done: true };
    }
  };
}
function walk(n, mode) {
  let acc = 0;
  for (const x of makeIter(n, 3, mode === 'retThrow' && n === 35)) {
    if (n <= 0) {
      if (mode === 'throw') throw new TypeError('leaf');
      if (mode === 'retThrow') throw new TypeError('leaf2');
      return x + 10;
    }
    if (mode === 'break' && n === 70 && x === 1) {
      acc += 100;
      break;
    }
    acc += walk(n - 1, mode);
    if (mode === 'return' && n === 40 && x === 0) return acc + 1;
    if (mode === 'break' && n === 30 && x === 0) break;
    break;
  }
  return acc;
}
for (let i = 0; i < 40; i++) {
  try { walk(i % 4, i % 3 === 0 ? 'throw' : 'normal'); } catch (e) {}
}
const results = [];
for (const d of [65, 72, 90]) {
  for (const mode of ['normal', 'throw', 'break', 'return', 'retThrow']) {
    if (mode === 'normal' && d > 10) continue;
    try {
      results.push(d + ':' + mode + ':' + walk(d, mode));
    } catch (e) {
      results.push(d + ':' + mode + ':ERR:' + e.name + ':' + e.message);
    }
  }
}
console.log(results.join('|'), log.length, log.join(','));
"##;

// Deep generator return()/throw() unwinding across depths > 64.
const DEEP_GENERATOR_RETURN_THROW: &str = r##"'use strict';
const log = [];
function* genDeep(n) {
  try {
    if (n <= 0) {
      yield 'leaf';
      return 'done';
    }
    return yield* genDeep(n - 1);
  } catch (e) {
    log.push('GC' + n + ':' + e.name);
    if (n % 11 !== 0) throw e;
    yield 'recovered:' + n;
    return 'caught:' + n;
  } finally {
    log.push('GF' + n);
  }
}
function drive(depth, action) {
  const g = genDeep(depth);
  const s0 = g.next();
  let s1;
  try {
    if (action === 'return') {
      s1 = g.return('stop:' + depth);
    } else {
      s1 = g.throw(new RangeError('gt:' + depth));
    }
  } catch (e) {
    return depth + ':' + action + ':ERR:' + e.name + ':' + e.message + ':' + s0.value;
  }
  const s2 = g.next();
  return depth + ':' + action + ':' + s0.value + ':' + s1.value + ':' + s1.done + ':' + s2.done;
}
for (let i = 0; i < 40; i++) {
  drive(i % 5, i % 2 === 0 ? 'return' : 'throw');
}
const results = [];
for (const d of [65, 72, 95]) {
  results.push(drive(d, 'return'));
  results.push(drive(d, 'throw'));
}
console.log(results.join('|'), log.length, log.join(','));
"##;

#[test]
fn skipped_catch_small() {
    let modes = [
        Mode {
            name: "nobase_hot50_sync",
            cfg: nobase_hot50_sync,
            runs: 1,
        },
        Mode {
            name: "hot8_sync",
            cfg: hot8_sync,
            runs: 1,
        },
        Mode {
            name: "bg_hot30",
            cfg: bg_hot30,
            runs: 5,
        },
    ];
    assert_differential_modes("skipped_catch_small", SKIPPED_CATCH_SMALL, &modes);
}

#[test]
fn wrong_position() {
    let modes = [
        Mode {
            name: "hot8_sync",
            cfg: hot8_sync,
            runs: 1,
        },
        Mode {
            name: "hot50_sync",
            cfg: hot50_sync,
            runs: 1,
        },
        Mode {
            name: "bg_hot30",
            cfg: bg_hot30,
            runs: 5,
        },
    ];
    assert_differential_modes("wrong_position", WRONG_POSITION, &modes);
}

#[test]
fn self_recursive_global_replace() {
    assert_differential_with_bg_repeats(
        "self_recursive_global_replace",
        SELF_RECURSIVE_GLOBAL_REPLACE,
        5,
    );
}

#[test]
fn deep_catch_finally_frames() {
    assert_differential_with_bg_repeats("deep_catch_finally_frames", DEEP_CATCH_FINALLY_FRAMES, 5);
}

#[test]
fn deep_for_of_iterator_close() {
    assert_differential_with_bg_repeats(
        "deep_for_of_iterator_close",
        DEEP_FOR_OF_ITERATOR_CLOSE,
        5,
    );
}

#[test]
fn deep_generator_return_throw() {
    assert_differential_with_bg_repeats(
        "deep_generator_return_throw",
        DEEP_GENERATOR_RETURN_THROW,
        5,
    );
}

fn generate_program(seed: u64) -> String {
    let mut rng = Rng(seed ^ 0x53d0_9e37_79b9_7f4a);
    let strict = rng.chance(1, 2);
    let num_fns = rng.range(3, 5);
    let mut src = String::with_capacity(4096);

    if strict {
        src.push_str("'use strict';\n");
    }
    src.push_str(
        "let g=0,cat=0,fin=0,W=0,TH=false;const out=[],cf=[],ff=[];\n\
         const H=x=>x===undefined?1:typeof x==='number'?(x%1e6)|0:typeof x==='string'?x.length:Array.isArray(x)?H(x[0])+3:typeof x==='object'&&x?(H(x.x)+(x.length|0)):7;\n\
         function thr(k){throw new RangeError('t'+H(k));}\n\
         function G(n,f){const o={get v(){return f(n,1,2);}};return o.v;}\n\
         class Base{constructor(n,k){this.v=n>0?P0(n-1,k,n):k;this.w=n;}get q(){return this.w;}}\n\
         class Derived extends Base{constructor(n,k){super(n,k);this.d=n+1;}}\n",
    );

    for i in 0..num_fns {
        let target = rng.range(0, num_fns - 1);
        let sig_kind = rng.range(0, 3);
        let sig = match sig_kind {
            0 => "(n,k,a)",
            1 => "(n,k,a,b,c,d,e)",
            2 => "(n,k=5,a=k)",
            _ => "(n,k,...a)",
        };
        let use_large_frame = rng.chance(1, 2);
        let use_arguments = sig_kind != 2 && rng.chance(1, 2);
        let call_kind = (i + rng.range(0, 9)) % 10;

        src.push_str(&format!("function P{i}{sig}{{"));

        if use_large_frame {
            let locals = rng.range(22, 48);
            for z in 0..locals {
                src.push_str(&format!("let z{z}=n+{z};"));
            }
            src.push_str("let t0=z1+z4,t1=z2,t2=z3;");
        } else if use_arguments {
            src.push_str("var t0=arguments.length,t1=arguments[1],t2=arguments;");
        } else {
            src.push_str("let t0=n*3,t1=k,t2={a,n};");
        }

        src.push_str("if(++W>700)return 1;");
        if rng.chance(3, 4) {
            src.push_str("if(n<=0)return n===0&&TH?thr(k):H(k);");
        } else {
            src.push_str("if(n<=0){g++;return H(a);}");
        }

        let call_expr = match call_kind {
            // Forwarding via Function.prototype.apply with `arguments`
            0 => format!("(function(){{return P{target}.apply(O,arguments);}})(n-1,k,a)"),
            // Forwarding via rest helper
            1 => "fwdRest(n-1,k,a)".to_string(),
            // Reflect.apply
            2 => format!("Reflect.apply(P{target},O,[n-1,k,a])"),
            // Function.prototype.apply with explicit array
            3 => format!("P{target}.apply(null,[n-1,n,a|0])"),
            // Spread call
            4 => format!("P{target}(...[n-1,k,a])"),
            // Bound function call
            5 => format!("BP{target}(n-1,[n,k],k*2)"),
            // Base / Derived constructor with super(...)
            6 => {
                if rng.chance(1, 2) {
                    "new Base(n-1,a|0).v".to_string()
                } else {
                    "new Derived(n-1,a|0).q".to_string()
                }
            }
            // Getter
            7 => format!("G(n-1,P{target})"),
            // Built-in callbacks: map / sort / replace
            8 => match rng.range(0, 2) {
                0 => format!("[n].map(q=>P{target}(n-1,q,a))[0]"),
                1 => format!("[n,n-1].sort((x,y)=>{{P{target}(n-1,x,y);return x-y;}})[0]"),
                _ => format!("'ab'.replace(/a/,()=>String(P{target}(n-1,k,a))).length"),
            },
            // Forwarding wrapper using arguments
            _ => "fwdArgs(n-1,k,a)".to_string(),
        };

        let body_mode = rng.range(0, 2);
        match body_mode {
            0 => {
                src.push_str(&format!(
                    "let r=0;try{{r={call_expr};}}catch(e){{cat++;cf.push('P{i}:'+n);if(n%7)throw e;r=H(e.message);}}finally{{fin++;ff.push('P{i}:'+n);}}return (H(r)+H(t1)+H(a))|0;}}\n"
                ));
            }
            1 => {
                src.push_str(&format!(
                    "let r=0;for(let j=0;j<(n%45===0?2:1);j++)r=(r+H({call_expr})+H(t0))|0;return (r+H(k))|0;}}\n"
                ));
            }
            _ => {
                src.push_str(&format!(
                    "const r=H({call_expr});return (r+H(t0)+H(t2)+H(a)+H(k)+n)|0;}}\n"
                ));
            }
        }
    }

    let obj_fields: Vec<String> = (0..num_fns).map(|i| format!("P{i}")).collect();
    let fn_list = obj_fields.join(",");
    src.push_str(&format!("const O={{{fn_list}}};\n"));
    for i in 0..num_fns {
        src.push_str(&format!("const BP{i}=P{i}.bind(O);\n"));
    }
    let fwd_args_target = rng.range(0, num_fns - 1);
    let fwd_rest_target = rng.range(0, num_fns - 1);
    src.push_str(&format!(
        "function fwdArgs(){{return P{fwd_args_target}.apply(this,arguments);}}\n\
         function fwdRest(...r){{return P{fwd_rest_target}(...r);}}\n\
         for(const F of [{fn_list}])for(let i=0;i<12;i++){{W=0;try{{F(i%4,i,2);}}catch(e){{}}}}\n\
         const L=[3,10,61,62,63,64,65,90];\n\
         for(const d of L)for(const F of [{fn_list}])for(const th of [false,true]){{\n\
           TH=th;W=0;let r;\n\
           try{{r=F(d,d&7,1.5);}}catch(e){{r=e.name+e.message;}}\n\
           out.push(d+' '+r);\n\
         }}\n\
         console.log(out.join('\\n'),g,cat,fin,cf.join(','),ff.join(','));\n"
    ));

    src
}

fn run_seed_batch(start: u64, end: u64) {
    for seed in start..end {
        let script = generate_program(seed);
        assert_differential(&format!("seed_{seed}"), &script);
    }
}

#[test]
fn generated_seeds_0_to_4() {
    run_seed_batch(0, 4);
}

#[test]
fn generated_seeds_4_to_8() {
    run_seed_batch(4, 8);
}

#[test]
fn generated_seeds_8_to_12() {
    run_seed_batch(8, 12);
}

#[test]
fn generated_seeds_12_to_16() {
    run_seed_batch(12, 16);
}
