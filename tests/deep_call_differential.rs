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

fn nobase_hot8_sync() -> VmConfig {
    VmConfig {
        hot_threshold: 8,
        baseline_threshold: u32::MAX,
        sync_jit: true,
        ..VmConfig::default()
    }
}

fn bg_hot4096() -> VmConfig {
    VmConfig {
        hot_threshold: 4096,
        sync_jit: false,
        ..VmConfig::default()
    }
}

fn self_recursion_modes() -> [Mode; 5] {
    [
        Mode {
            name: "hot8_sync",
            cfg: hot8_sync,
            runs: 1,
        },
        Mode {
            name: "nobase_hot8_sync",
            cfg: nobase_hot8_sync,
            runs: 1,
        },
        Mode {
            name: "base_hot8_sync",
            cfg: base_hot8_sync,
            runs: 1,
        },
        Mode {
            name: "bg_hot30",
            cfg: bg_hot30,
            runs: 1,
        },
        Mode {
            name: "bg_hot4096",
            cfg: bg_hot4096,
            runs: 1,
        },
    ]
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

fn run_captured(mut cfg: VmConfig, jit_enabled: bool, script: &str) -> Result<String, String> {
    cfg.max_heap_bytes = cfg.max_heap_bytes.max(64 * 1024 * 1024);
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

fn run_captured_and_check_health(
    mut cfg: VmConfig,
    jit_enabled: bool,
    script: &str,
) -> Result<String, String> {
    cfg.max_heap_bytes = cfg.max_heap_bytes.max(64 * 1024 * 1024);
    let mut realm = Realm::with_config(cfg).map_err(|e| format!("realm init: {e:?}"))?;
    realm.set_jit_enabled(jit_enabled);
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
    let out = realm.format_value(val);
    let health = realm
        .eval("1 + 2")
        .map_err(|e| format!("health check eval: {e:?}"))?;
    assert_eq!(
        realm.format_value(health),
        "3",
        "realm unhealthy after script evaluation"
    );
    Ok(out)
}

fn assert_self_recursion_differential(name: &str, script: &str) {
    let interp = run_captured_and_check_health(VmConfig::default(), false, script);
    for mode in self_recursion_modes() {
        for run in 0..mode.runs {
            let got = run_captured_and_check_health((mode.cfg)(), true, script);
            assert_eq!(
                got, interp,
                "case={name} mode={} run={run} diverged from interpreter",
                mode.name
            );
        }
    }
}

const PANIC_ENDLESS_RECURSION: &str = r##"
const out=[];let hook=null,hc=0;const H=x=>typeof x==='object'&&x?JSON.stringify(x):String(x);
function st(){return new Error('q').stack.split('\n').length}
function mk(n,l){return n?{l:mk(n-1,l),r:n%3?mk(n-2<0?0:n-2,l):null,v:n,get g(){return hook?hook(n):n},valueOf(){return hook?hook(n):n}}:null}
let f0=(n,a,b,c)=>{return n<3?-0:f0(n-1)+(a<b?1:2)};
const T0=false;const orig0=f0;
let f1=(n,a,b)=>{if(n<2)return undefined;let r=f1(n-1);if(r>46)r=r-4;return r+f1(n-2,1.5,n,2147483647)+(n>3?a:0)};
const T1=false;const orig1=f1;
let f2=(n)=>{return n<1?'':f2(n-1|0)+f2(n-3,n,-0)+n};
const T2=false;const orig2=f2;
var f3=function(n){if(!(n>0))return n+n;let r=0;for(let i=0;i<2;i++)r+=f3(n-3,n,n);return r};
const T3=false;const orig3=f3;
function t(l,f){let r;try{r=H(f())}catch(e){r=e.name+': '+e.message}out.push(l+' '+r)}
{const A=T0?mk(7):11;for(let i=0;i<40;i++)t('w0',()=>f0(A,i,2,3));
t('c0.0',()=>f0(undefined));
t('d0.0',()=>{let d=T0?null:27;return f0(d,'z',1)});
t('c0.1',()=>f0(A,null,true));
t('d0.1',()=>{let d=T0?null:23;return f0(d,0.5,1)});
t('c0.2',()=>f0(A));
t('c0.3',()=>f0(T0?{l:null,r:null}:7n,1,2));
hook=n=>{if(n==3||n==5){f0=()=>100}return n};t('h0.3',()=>f0(A,1,2));hook=null;t('k0.3',()=>f0(3,1,2));f0=orig0;
t('d0.3',()=>{let d=T0?null:20;return f0(d,0.5,1)});
t('c0.4',()=>f0(A,2147483647,1,1));
hook=n=>{if(n==3||n==5){hc+=orig0(T0?mk(2):3,1,2)|0}return n};t('h0.4',()=>f0(A,{valueOf(){return hook?hook(3):1}},2));hook=null;t('k0.4',()=>f0(3,1,2));f0=orig0;
t('c0.5',()=>f0(T0?mk(3):'7',1,2));
t('d0.5',()=>{let d=T0?null:26;return f0(d,1,1)});
t('c0.6',()=>f0(A,{},[]));
t('c0.7',()=>f0(A,1.5,2,3));
hook=n=>{if(n==3||n==5){hc+=st()>0?1:0}return n};t('h0.7',()=>f0(T0?A:{valueOf(){return hook?hook(5):5}},1,2));hook=null;t('k0.7',()=>f0(3,1,2));f0=orig0;
t('c0.8',()=>f0(A,2147483647,1,1));
t('d0.8',()=>{let d=T0?null:24;return f0(d,'z',1)});
}
{const A=T1?mk(7):11;for(let i=0;i<40;i++)t('w1',()=>f1(A,i,2,3));
t('c1.0',()=>f1(T1?A:{valueOf(){return 6}},1,2));
t('c1.1',()=>f1(A,null,true));
t('c1.2',()=>f1(A,1.5,2,3));
hook=n=>{if(n==3||n==5){if(n==3){f1=x=>7}}return n};t('h1.2',()=>f1(T1?A:{valueOf(){return hook?hook(5):5}},1,2));hook=null;t('k1.2',()=>f1(3,1,2));f1=orig1;
t('c1.3',()=>f1(A,1.5,2,3));
t('c1.4',()=>f1(A,2147483647,1,1));
hook=n=>{if(n==3||n==5){globalThis.zz14=1;f1=orig2}return n};t('h1.4',()=>f1(A,1,2));hook=null;t('k1.4',()=>f1(3,1,2));f1=orig1;
t('c1.5',()=>f1(A));
t('c1.6',()=>f1(A,2147483647,1,1));
t('c1.7',()=>f1(A,{},[]));
t('c1.8',()=>f1(T1?mk(3):'7',1,2));
}
{const A=T2?mk(7):11;for(let i=0;i<40;i++)t('w2',()=>f2(A,i,2,3));
t('c2.0',()=>f2(A,{valueOf(){hc++;return hook?hook(3):1}},{valueOf(){return 2}}));
hook=n=>{if(n==3||n==5){throw new TypeError('hk'+n)}return n};t('h2.0',()=>f2(A,{valueOf(){return hook?hook(3):1}},2));hook=null;t('k2.0',()=>f2(3,1,2));f2=orig2;
t('c2.1',()=>f2(A,2147483647,1,1));
t('d2.1',()=>{let d=T2?null:25;return f2(d,'z',1)});
t('c2.2',()=>f2(undefined));
t('c2.3',()=>f2(T2?A:{valueOf(){return 6}},1,2));
hook=n=>{if(n==3||n==5){f2=null}return n};t('h2.3',()=>f2(A,1,2));hook=null;t('k2.3',()=>f2(3,1,2));f2=orig2;
t('c2.4',()=>f2(T2?A:{valueOf(){return 6}},1,2));
t('d2.4',()=>{let d=T2?null:24;return f2(d,1,1)});
t('c2.5',()=>f2(A,{valueOf(){hc++;return hook?hook(3):1}},{valueOf(){return 2}}));
hook=n=>{if(n==3||n==5){hc+=st()>0?1:0}return n};t('h2.5',()=>f2(A,{valueOf(){return hook?hook(3):1}},2));hook=null;t('k2.5',()=>f2(3,1,2));f2=orig2;
t('c2.6',()=>f2(A,2147483647,1,1));
hook=n=>{if(n==3||n==5){hc+=orig2(T2?mk(2):3,1,2)|0}return n};t('h2.6',()=>f2(A,1,2));hook=null;t('k2.6',()=>f2(3,1,2));f2=orig2;
t('c2.7',()=>f2(A,{valueOf(){hc++;return hook?hook(3):1}},{valueOf(){return 2}}));
t('d2.7',()=>{let d=T2?null:20;return f2(d,0.5,1)});
t('c2.8',()=>f2(A,'x','y'));
hook=n=>{if(n==3||n==5){throw new TypeError('hk'+n)}return n};t('h2.8',()=>f2(A,{valueOf(){return hook?hook(3):1}},2));hook=null;t('k2.8',()=>f2(3,1,2));f2=orig2;
t('d2.8',()=>{let d=T2?null:26;return f2(d,0.5,1)});
}
{const A=T3?mk(7):11;for(let i=0;i<40;i++)t('w3',()=>f3(A,i,2,3));
t('c3.0',()=>f3(T3?{l:null,r:null}:7n,1,2));
hook=n=>{if(n==3||n==5){f3=()=>100}return n};t('h3.0',()=>f3(A,1,2));hook=null;t('k3.0',()=>f3(3,1,2));f3=orig3;
t('c3.1',()=>f3(A,2147483647,1,1));
hook=n=>{if(n==3||n==5){f3=()=>100}return n};t('h3.1',()=>f3(A,{valueOf(){return hook?hook(3):1}},2));hook=null;t('k3.1',()=>f3(3,1,2));f3=orig3;
t('c3.2',()=>f3(A,2147483647,1,1));
t('c3.3',()=>f3(A,'x','y'));
t('c3.4',()=>f3(A));
t('c3.5',()=>f3(A,Symbol.iterator,1));
hook=n=>{if(n==3||n==5){throw new TypeError('hk'+n)}return n};t('h3.5',()=>f3(A,{valueOf(){return hook?hook(3):1}},2));hook=null;t('k3.5',()=>f3(3,1,2));f3=orig3;
t('c3.6',()=>f3(T3?mk(5):9.5,1,2));
t('c3.7',()=>f3(A,1,2,3));
t('c3.8',()=>f3(A,2147483647,1,1));
}
console.log(out.join('\n'),hc);
"##;

const ENDLESS_RECURSION: &str = r##"
let f=(n)=>{return n<2?1:f(n-1|0)&&f(n-2)+(n&7)};
let g=n=>n<2?1:g(n-1)+1;
function h(n){return n<1?'':h(n-1|0)+h(n-3)+n}
for(let i=0;i<60;i++){f(i%12);g(i%12);h(i%7)}
const c={};
for(const k of [f,g,h])for(let i=0;i<5;i++){let r;try{r=String(k(undefined)).slice(0,20)}catch(e){r=e.name+': '+e.message}r=k.name+' '+r;c[r]=(c[r]||0)+1}
console.log(JSON.stringify(c));
"##;

const NOT_A_FUNCTION: &str = r##"
const out=[];const t=(l,f)=>{let r;try{r=String(f())}catch(e){r=e.name+': '+e.message}out.push(l+' '+r.slice(0,60))};
function mk(n){return n?{l:mk(n-1),r:n%3?mk(n-2<0?0:n-2):null,v:n}:null}
function a(n,k){return n?a(n.l,k+1)+a(n.r)+1:0}
function b(n,k){return n<1?k:b(n-1,k)+1}
function c(n){return n<2?n:c(n-1)+c(n-2)}
function d(n,k){return n<1?0:d(n-1,k)+k}
function e(n){return n?e(n.l)+e(n.r)+n.v:0}
const A=mk(7),S=mk(5);S.l.v='x';const D=mk(5);D.r.v=0.5;
for(let i=0;i<3000;i++){a(A,i);b(i%9,1);c(i%9);d(i%9,1);e(A)}
for(let i=0;i<40;i++)t('a',()=>a(A,i));
for(const v of ['s',1.5,undefined,null,2147483647,1n,{},-0])t('b '+typeof v,()=>b(9,v));
for(const v of [9.5,'9',true,-0,null,undefined&&0])t('c '+typeof v,()=>c(v));
for(const v of ['s',1.5,undefined,null,2147483647,{}])t('d '+typeof v,()=>d(9,v));
for(const v of [A,S,D])t('e',()=>e(v));
const g={};for(const x of out)g[x]=(g[x]||0)+1;console.log(JSON.stringify(g,null,1));
"##;

const REPLACED_FUNCTION: &str = r##"
const out=[];
function f1(n,a){return n<3?1:f1(n-1|0)+f1(n-3)+a}
const o1=f1;for(let i=0;i<40;i++)f1(11,i,2,3);
function g(n,a){return n<2?1:g(n-1,a)+a}
const og=g;for(let i=0;i<40;i++)g(9,i);
for(let i=0;i<6;i++){
 f1=()=>100;out.push('f1 replaced '+f1(3,1,2));f1=o1;out.push('f1 old, new inside '+f1(5,1));
 const v={valueOf(){f1=()=>1000;return 1}};out.push('f1 during '+f1(7,v));f1=o1;
 const w={valueOf(){g=()=>1000;return 1}};out.push('g during '+g(7,w)+' '+g(3,1));g=og;out.push('g '+g(7,1));}
console.log(out.join('\n'));
"##;

const OLD_FUNCTION_RUNS_1: &str = r##"'use strict';
const out=[];let hook=null,hc=0;const H=x=>typeof x==='object'&&x?JSON.stringify(x):String(x);
function st(){return new Error('q').stack.split('\n').length}
function mk(n,l){return n?{l:mk(n-1,l),r:n%3?mk(n-2<0?0:n-2,l):null,v:n,get g(){return hook?hook(n):n},valueOf(){return hook?hook(n):n}}:null}
var f0=function(n,a){if(n<2)return a+n;let r=f0(n-2,n,2147483647);if(r>5)r=r-3;return r+n};
const T0=false;const orig0=f0;
function f1(n,a){return n<3?1:f1(n-1|0)+f1(n-3)+a}
const T1=false;const orig1=f1;
function f2(n,a,b){return n?f2(n.l,1)+f2(n.r)+n.v*0.5:0}
const T2=true;const orig2=f2;
function f3(n,a){return n?f3(n.l,'s')+f3(n.r)+n.g:null}
const T3=true;const orig3=f3;
function t(l,f){let r;try{r=H(f())}catch(e){r=e.name+': '+e.message}out.push(l+' '+r)}
{const A=T0?mk(7):11;for(let i=0;i<40;i++)t('w0',()=>f0(A,i,2,3));
t('c0.0',()=>f0(A,1.5,2,3));
t('c0.1',()=>f0(T0?{l:null,r:null}:7n,1,2));
hook=n=>{if(n==3||n==5){if(n==3){f0=x=>7}}return n};t('h0.1',()=>f0(T0?A:{valueOf(){return hook?hook(5):5}},1,2));hook=null;t('k0.1',()=>f0(3,1,2));f0=orig0;
t('c0.2',()=>f0(A,{valueOf(){hc++;return hook?hook(3):1}},{valueOf(){return 2}}));
t('d0.2',()=>{let d=T0?null:25;return f0(d,1,1)});
t('c0.3',()=>f0(A));
hook=n=>{if(n==3||n==5){hc+=st()>0?1:0}return n};t('h0.3',()=>f0(A,{valueOf(){return hook?hook(3):1}},2));hook=null;t('k0.3',()=>f0(3,1,2));f0=orig0;
t('d0.3',()=>{let d=T0?null:22;return f0(d,0.5,1)});
t('c0.4',()=>f0(A,null,true));
hook=n=>{if(n==3||n==5){f0=()=>100}return n};t('h0.4',()=>f0(T0?A:{valueOf(){return hook?hook(5):5}},1,2));hook=null;t('k0.4',()=>f0(3,1,2));f0=orig0;
t('c0.5',()=>f0(A,{},[]));
t('d0.5',()=>{let d=T0?null:22;return f0(d,0.5,1)});
t('c0.6',()=>f0(A,Symbol.iterator,1));
t('c0.7',()=>f0(A,'x','y'));
t('c0.8',()=>f0(A,1,2,3));
}
{const A=T1?mk(7):11;for(let i=0;i<40;i++)t('w1',()=>f1(A,i,2,3));
t('c1.0',()=>f1(A,{valueOf(){hc++;return hook?hook(3):1}},{valueOf(){return 2}}));
hook=n=>{if(n==3||n==5){f1=()=>100}return n};t('h1.0',()=>f1(A,{valueOf(){return hook?hook(3):1}},2));hook=null;t('k1.0',()=>f1(3,1,2));f1=orig1;
t('c1.1',()=>f1(A,'x','y'));
t('c1.2',()=>f1(T1?A:{valueOf(){return 6}},1,2));
t('d1.2',()=>{let d=T1?null:24;return f1(d,1,1)});
t('c1.3',()=>f1(T1?{l:null,r:null}:7n,1,2));
hook=n=>{if(n==3||n==5){if(n==3){f1=x=>7}}return n};t('h1.3',()=>f1(A,{valueOf(){return hook?hook(3):1}},2));hook=null;t('k1.3',()=>f1(3,1,2));f1=orig1;
t('c1.4',()=>f1(T1?mk(5):9.5,1,2));
t('c1.5',()=>f1(A,{},[]));
hook=n=>{if(n==3||n==5){hc+=st()>0?1:0}return n};t('h1.5',()=>f1(A,{valueOf(){return hook?hook(3):1}},2));hook=null;t('k1.5',()=>f1(3,1,2));f1=orig1;
t('c1.6',()=>f1(A,{valueOf(){hc++;return hook?hook(3):1}},{valueOf(){return 2}}));
t('c1.7',()=>f1(T1?mk(3):'7',1,2));
t('c1.8',()=>f1(A,-0,-0));
}
{const A=T2?mk(7):11;for(let i=0;i<40;i++)t('w2',()=>f2(A,i,2,3));
t('c2.0',()=>f2(T2?{l:null,r:null}:7n,1,2));
t('c2.1',()=>f2(T2?A:{valueOf(){return 6}},1,2));
t('c2.2',()=>f2(A,null,true));
t('c2.3',()=>f2(T2?mk(5):9.5,1,2));
t('c2.4',()=>f2(A,null,true));
t('c2.5',()=>f2(undefined));
hook=n=>{if(n==3||n==5){globalThis.zz25=1;f2=orig3}return n};t('h2.5',()=>f2(T2?A:{valueOf(){return hook?hook(5):5}},1,2));hook=null;t('k2.5',()=>f2(3,1,2));f2=orig2;
t('c2.6',()=>f2(A,Symbol.iterator,1));
t('c2.7',()=>f2(A,Symbol.iterator,1));
t('c2.8',()=>f2(A,'x','y'));
hook=n=>{if(n==3||n==5){hc+=st()>0?1:0}return n};t('h2.8',()=>f2(A,1,2));hook=null;t('k2.8',()=>f2(3,1,2));f2=orig2;
}
{const A=T3?mk(7):11;for(let i=0;i<40;i++)t('w3',()=>f3(A,i,2,3));
t('c3.0',()=>f3(A,'x','y'));
hook=n=>{if(n==3||n==5){hc+=orig3(T3?mk(2):3,1,2)|0}return n};t('h3.0',()=>f3(A,1,2));hook=null;t('k3.0',()=>f3(3,1,2));f3=orig3;
t('c3.1',()=>f3(T3?{l:null,r:null}:7n,1,2));
t('c3.2',()=>f3(undefined));
hook=n=>{if(n==3||n==5){globalThis.zz32=1;f3=orig0}return n};t('h3.2',()=>f3(T3?A:{valueOf(){return hook?hook(5):5}},1,2));hook=null;t('k3.2',()=>f3(3,1,2));f3=orig3;
t('c3.3',()=>f3(A,-0,-0));
t('d3.3',()=>{let d=T3?null:27;return f3(d,'z',1)});
t('c3.4',()=>f3(A,2147483647,1,1));
t('c3.5',()=>f3(A,{valueOf(){hc++;return hook?hook(3):1}},{valueOf(){return 2}}));
t('c3.6',()=>f3(A,'x','y'));
t('d3.6',()=>{let d=T3?null:26;return f3(d,0.5,1)});
t('c3.7',()=>f3(A,'x','y'));
t('d3.7',()=>{let d=T3?null:27;return f3(d,0.5,1)});
t('c3.8',()=>f3(A,null,true));
}
console.log(out.join('\n'),hc);
"##;

const OLD_FUNCTION_RUNS_2: &str = r##"
const out=[];let hook=null,hc=0;const H=x=>typeof x==='object'&&x?JSON.stringify(x):String(x);
function st(){return new Error('q').stack.split('\n').length}
function mk(n,l){return n?{l:mk(n-1,l),r:n%3?mk(n-2<0?0:n-2,l):null,v:n,get g(){return hook?hook(n):n},valueOf(){return hook?hook(n):n}}:null}
function f0(n,a,b,c){if(n<2)return -0;let r=f0(n-1|0,1.5,'s');if(r>26)r=r-8;return r+(a<b?1:2)}
const T0=false;const orig0=f0;
function f1(n,a){return n<2?-0:f1(n-2,n,2147483647,n*0.5)+f1(n-3,n,n,-0)+(n>3?a:0)}
const T1=false;const orig1=f1;
function f2(n,a){if(!(n>0))return -0;let r=0;for(let i=0;i<2;i++)r+=f2(n-3,'s',n);return r-a}
const T2=false;const orig2=f2;
function f3(n){if(n<2)return '';let r=f3(n-1,n+n);if(r>0)r=r-6;return r+(n>3?n:0)}
const T3=false;const orig3=f3;
function t(l,f){let r;try{r=H(f())}catch(e){r=e.name+': '+e.message}out.push(l+' '+r)}
{const A=T0?mk(7):11;for(let i=0;i<40;i++)t('w0',()=>f0(A,i,2,3));
t('c0.0',()=>f0(A,1.5,2,3));
t('c0.1',()=>f0(A,null,true));
t('c0.2',()=>f0(A,{valueOf(){hc++;return hook?hook(3):1}},{valueOf(){return 2}}));
hook=n=>{if(n==3||n==5){throw new TypeError('hk'+n)}return n};t('h0.2',()=>f0(T0?A:{valueOf(){return hook?hook(5):5}},1,2));hook=null;t('k0.2',()=>f0(3,1,2));f0=orig0;
t('c0.3',()=>f0(A,2147483647,1,1));
t('c0.4',()=>f0(A,Symbol.iterator,1));
t('d0.4',()=>{let d=T0?null:22;return f0(d,0.5,1)});
t('c0.5',()=>f0(A,2147483647,1,1));
t('c0.6',()=>f0(T0?mk(5):9.5,1,2));
t('c0.7',()=>f0(T0?A:{valueOf(){return 6}},1,2));
hook=n=>{if(n==3||n==5){f0=()=>100}return n};t('h0.7',()=>f0(A,{valueOf(){return hook?hook(3):1}},2));hook=null;t('k0.7',()=>f0(3,1,2));f0=orig0;
t('c0.8',()=>f0(A,2147483647,1,1));
}
{const A=T1?mk(7):11;for(let i=0;i<40;i++)t('w1',()=>f1(A,i,2,3));
t('c1.0',()=>f1(T1?mk(5):9.5,1,2));
t('c1.1',()=>f1(A));
hook=n=>{if(n==3||n==5){f1=null}return n};t('h1.1',()=>f1(A,{valueOf(){return hook?hook(3):1}},2));hook=null;t('k1.1',()=>f1(3,1,2));f1=orig1;
t('c1.2',()=>f1(T1?mk(5):9.5,1,2));
t('c1.3',()=>f1(A,null,true));
t('c1.4',()=>f1(A,'x','y'));
t('c1.5',()=>f1(A,1,2,3));
t('d1.5',()=>{let d=T1?null:22;return f1(d,0.5,1)});
t('c1.6',()=>f1(A,1.5,2,3));
t('d1.6',()=>{let d=T1?null:21;return f1(d,'z',1)});
t('c1.7',()=>f1(A,'x','y'));
t('c1.8',()=>f1(undefined));
hook=n=>{if(n==3||n==5){if(n==3){f1=x=>7}}return n};t('h1.8',()=>f1(A,{valueOf(){return hook?hook(3):1}},2));hook=null;t('k1.8',()=>f1(3,1,2));f1=orig1;
}
{const A=T2?mk(7):11;for(let i=0;i<40;i++)t('w2',()=>f2(A,i,2,3));
t('c2.0',()=>f2(T2?mk(5):9.5,1,2));
t('c2.1',()=>f2(A,1.5,2,3));
t('d2.1',()=>{let d=T2?null:23;return f2(d,1,1)});
t('c2.2',()=>f2(A,2147483647,1,1));
t('c2.3',()=>f2(A,1.5,2,3));
t('c2.4',()=>f2(T2?mk(3):'7',1,2));
t('d2.4',()=>{let d=T2?null:25;return f2(d,'z',1)});
t('c2.5',()=>f2(undefined));
t('c2.6',()=>f2(T2?A:{valueOf(){return 6}},1,2));
t('c2.7',()=>f2(T2?A:{valueOf(){return 6}},1,2));
hook=n=>{if(n==3||n==5){f2=null}return n};t('h2.7',()=>f2(A,1,2));hook=null;t('k2.7',()=>f2(3,1,2));f2=orig2;
t('c2.8',()=>f2(T2?{l:null,r:null}:7n,1,2));
}
{const A=T3?mk(7):11;for(let i=0;i<40;i++)t('w3',()=>f3(A,i,2,3));
t('c3.0',()=>f3(A,Symbol.iterator,1));
hook=n=>{if(n==3||n==5){f3=null}return n};t('h3.0',()=>f3(A,1,2));hook=null;t('k3.0',()=>f3(3,1,2));f3=orig3;
t('d3.0',()=>{let d=T3?null:23;return f3(d,0.5,1)});
t('c3.1',()=>f3(A,'x','y'));
hook=n=>{if(n==3||n==5){globalThis.zz31=1;f3=orig0}return n};t('h3.1',()=>f3(A,1,2));hook=null;t('k3.1',()=>f3(3,1,2));f3=orig3;
t('c3.2',()=>f3(A,{},[]));
t('c3.3',()=>f3(A,1.5,2,3));
t('d3.3',()=>{let d=T3?null:20;return f3(d,1,1)});
t('c3.4',()=>f3(A,1,2,3));
t('c3.5',()=>f3(A,-0,-0));
t('c3.6',()=>f3(A,{valueOf(){hc++;return hook?hook(3):1}},{valueOf(){return 2}}));
t('c3.7',()=>f3(undefined));
hook=n=>{if(n==3||n==5){throw new TypeError('hk'+n)}return n};t('h3.7',()=>f3(A,{valueOf(){return hook?hook(3):1}},2));hook=null;t('k3.7',()=>f3(3,1,2));f3=orig3;
t('c3.8',()=>f3(A,{},[]));
}
console.log(out.join('\n'),hc);
"##;

const OLD_FUNCTION_RUNS_3: &str = r##"
const out=[];let hook=null,hc=0;const H=x=>typeof x==='object'&&x?JSON.stringify(x):String(x);
function st(){return new Error('q').stack.split('\n').length}
function mk(n,l){return n?{l:mk(n-1,l),r:n%3?mk(n-2<0?0:n-2,l):null,v:n,get g(){return hook?hook(n):n},valueOf(){return hook?hook(n):n}}:null}
function f0(n,a){return n<2?n:f0(n-1)+f0(n-2,undefined)*1.0000001}
const T0=false;const orig0=f0;
var f1=function(n,a){return n<2?0.5:f1(n-1,a)+a};
const T1=false;const orig1=f1;
function f2(n,a,b,c){return n<2?1:f2(n-1,n*0.5,-0,'s')+f2(n-2,-0,a)*1.0000001}
const T2=false;const orig2=f2;
function f3(n,a,b,c){return n?f3(n.l,undefined)+f3(n.r)+n.g:null}
const T3=true;const orig3=f3;
function t(l,f){let r;try{r=H(f())}catch(e){r=e.name+': '+e.message}out.push(l+' '+r)}
{const A=T0?mk(7):11;for(let i=0;i<40;i++)t('w0',()=>f0(A,i,2,3));
t('c0.0',()=>f0(undefined));
t('c0.1',()=>f0(undefined));
t('d0.1',()=>{let d=T0?null:20;return f0(d,0.5,1)});
t('c0.2',()=>f0(A,'x','y'));
t('c0.3',()=>f0(A,Symbol.iterator,1));
t('c0.4',()=>f0(T0?mk(5):9.5,1,2));
t('c0.5',()=>f0(A));
t('c0.6',()=>f0(T0?{l:null,r:null}:7n,1,2));
hook=n=>{if(n==3||n==5){if(n==3){f0=x=>7}}return n};t('h0.6',()=>f0(T0?A:{valueOf(){return hook?hook(5):5}},1,2));hook=null;t('k0.6',()=>f0(3,1,2));f0=orig0;
t('c0.7',()=>f0(A,{valueOf(){hc++;return hook?hook(3):1}},{valueOf(){return 2}}));
t('c0.8',()=>f0(T0?{l:null,r:null}:7n,1,2));
hook=n=>{if(n==3||n==5){f0=null}return n};t('h0.8',()=>f0(A,1,2));hook=null;t('k0.8',()=>f0(3,1,2));f0=orig0;
t('d0.8',()=>{let d=T0?null:26;return f0(d,'z',1)});
}
{const A=T1?mk(7):11;for(let i=0;i<40;i++)t('w1',()=>f1(A,i,2,3));
t('c1.0',()=>f1(A,1.5,2,3));
t('c1.1',()=>f1(undefined));
hook=n=>{if(n==3||n==5){f1=()=>100}return n};t('h1.1',()=>f1(A,1,2));hook=null;t('k1.1',()=>f1(3,1,2));f1=orig1;
t('c1.2',()=>f1(A));
hook=n=>{if(n==3||n==5){throw new TypeError('hk'+n)}return n};t('h1.2',()=>f1(A,{valueOf(){return hook?hook(3):1}},2));hook=null;t('k1.2',()=>f1(3,1,2));f1=orig1;
t('d1.2',()=>{let d=T1?null:27;return f1(d,'z',1)});
t('c1.3',()=>f1(T1?A:{valueOf(){return 6}},1,2));
t('c1.4',()=>f1(A,1,2,3));
t('c1.5',()=>f1(A,null,true));
t('c1.6',()=>f1(A,2147483647,1,1));
t('d1.6',()=>{let d=T1?null:27;return f1(d,'z',1)});
t('c1.7',()=>f1(A));
hook=n=>{if(n==3||n==5){if(n==3){f1=x=>7}}return n};t('h1.7',()=>f1(T1?A:{valueOf(){return hook?hook(5):5}},1,2));hook=null;t('k1.7',()=>f1(3,1,2));f1=orig1;
t('c1.8',()=>f1(A,Symbol.iterator,1));
}
{const A=T2?mk(7):11;for(let i=0;i<40;i++)t('w2',()=>f2(A,i,2,3));
t('c2.0',()=>f2(A,'x','y'));
t('c2.1',()=>f2(A,{valueOf(){hc++;return hook?hook(3):1}},{valueOf(){return 2}}));
hook=n=>{if(n==3||n==5){globalThis.zz21=1;f2=orig3}return n};t('h2.1',()=>f2(T2?A:{valueOf(){return hook?hook(5):5}},1,2));hook=null;t('k2.1',()=>f2(3,1,2));f2=orig2;
t('c2.2',()=>f2(A,1,2,3));
hook=n=>{if(n==3||n==5){hc+=st()>0?1:0}return n};t('h2.2',()=>f2(A,{valueOf(){return hook?hook(3):1}},2));hook=null;t('k2.2',()=>f2(3,1,2));f2=orig2;
t('d2.2',()=>{let d=T2?null:20;return f2(d,0.5,1)});
t('c2.3',()=>f2(A,{},[]));
t('d2.3',()=>{let d=T2?null:23;return f2(d,'z',1)});
t('c2.4',()=>f2(A,1.5,2,3));
hook=n=>{if(n==3||n==5){if(n==3){f2=x=>7}}return n};t('h2.4',()=>f2(A,1,2));hook=null;t('k2.4',()=>f2(3,1,2));f2=orig2;
t('c2.5',()=>f2(A,null,true));
hook=n=>{if(n==3||n==5){hc+=st()>0?1:0}return n};t('h2.5',()=>f2(T2?A:{valueOf(){return hook?hook(5):5}},1,2));hook=null;t('k2.5',()=>f2(3,1,2));f2=orig2;
t('c2.6',()=>f2(A,1.5,2,3));
t('c2.7',()=>f2(T2?A:{valueOf(){return 6}},1,2));
hook=n=>{if(n==3||n==5){hc+=orig2(T2?mk(2):3,1,2)|0}return n};t('h2.7',()=>f2(T2?A:{valueOf(){return hook?hook(5):5}},1,2));hook=null;t('k2.7',()=>f2(3,1,2));f2=orig2;
t('c2.8',()=>f2(A,2147483647,1,1));
hook=n=>{if(n==3||n==5){hc+=orig2(T2?mk(2):3,1,2)|0}return n};t('h2.8',()=>f2(A,{valueOf(){return hook?hook(3):1}},2));hook=null;t('k2.8',()=>f2(3,1,2));f2=orig2;
}
{const A=T3?mk(7):11;for(let i=0;i<40;i++)t('w3',()=>f3(A,i,2,3));
t('c3.0',()=>f3(T3?A:{valueOf(){return 6}},1,2));
hook=n=>{if(n==3||n==5){hc+=orig3(T3?mk(2):3,1,2)|0}return n};t('h3.0',()=>f3(T3?A:{valueOf(){return hook?hook(5):5}},1,2));hook=null;t('k3.0',()=>f3(3,1,2));f3=orig3;
t('c3.1',()=>f3(A,null,true));
hook=n=>{if(n==3||n==5){f3=null}return n};t('h3.1',()=>f3(A,{valueOf(){return hook?hook(3):1}},2));hook=null;t('k3.1',()=>f3(3,1,2));f3=orig3;
t('d3.1',()=>{let d=T3?null:22;return f3(d,'z',1)});
t('c3.2',()=>f3(undefined));
t('c3.3',()=>f3(A));
hook=n=>{if(n==3||n==5){hc+=orig3(T3?mk(2):3,1,2)|0}return n};t('h3.3',()=>f3(T3?A:{valueOf(){return hook?hook(5):5}},1,2));hook=null;t('k3.3',()=>f3(3,1,2));f3=orig3;
t('c3.4',()=>f3(T3?{l:null,r:null}:7n,1,2));
hook=n=>{if(n==3||n==5){f3=()=>100}return n};t('h3.4',()=>f3(T3?A:{valueOf(){return hook?hook(5):5}},1,2));hook=null;t('k3.4',()=>f3(3,1,2));f3=orig3;
t('c3.5',()=>f3(A,{},[]));
hook=n=>{if(n==3||n==5){hc+=orig3(T3?mk(2):3,1,2)|0}return n};t('h3.5',()=>f3(A,1,2));hook=null;t('k3.5',()=>f3(3,1,2));f3=orig3;
t('d3.5',()=>{let d=T3?null:21;return f3(d,0.5,1)});
t('c3.6',()=>f3(A,'x','y'));
t('c3.7',()=>f3(T3?mk(3):'7',1,2));
t('c3.8',()=>f3(undefined));
t('d3.8',()=>{let d=T3?null:21;return f3(d,'z',1)});
}
console.log(out.join('\n'),hc);
"##;

#[test]
fn panic_endless_recursion() {
    let out =
        match run_captured_and_check_health(VmConfig::default(), false, PANIC_ENDLESS_RECURSION) {
            Ok(v) => v,
            Err(e) => {
                assert_eq!(e, "", "interpreter failed");
                return;
            }
        };
    assert!(
        out.contains("RangeError: Maximum call stack size exceeded"),
        "expected RangeError message, got:\n{out}"
    );
    assert_self_recursion_differential("panic_endless_recursion", PANIC_ENDLESS_RECURSION);
}

#[test]
fn endless_recursion() {
    let out = match run_captured_and_check_health(VmConfig::default(), false, ENDLESS_RECURSION) {
        Ok(v) => v,
        Err(e) => {
            assert_eq!(e, "", "interpreter failed");
            return;
        }
    };
    assert!(
        out.contains("RangeError: Maximum call stack size exceeded"),
        "expected RangeError message, got:\n{out}"
    );
    assert_self_recursion_differential("endless_recursion", ENDLESS_RECURSION);
}

#[test]
fn not_a_function() {
    assert_self_recursion_differential("not_a_function", NOT_A_FUNCTION);
}

#[test]
fn replaced_function() {
    assert_self_recursion_differential("replaced_function", REPLACED_FUNCTION);
}

#[test]
fn old_function_runs_1() {
    assert_self_recursion_differential("old_function_runs_1", OLD_FUNCTION_RUNS_1);
}

#[test]
fn old_function_runs_2() {
    assert_self_recursion_differential("old_function_runs_2", OLD_FUNCTION_RUNS_2);
}

#[test]
fn old_function_runs_3() {
    assert_self_recursion_differential("old_function_runs_3", OLD_FUNCTION_RUNS_3);
}

fn sanitize_params(expr: &str, params: &[&str]) -> String {
    let mut out = String::with_capacity(expr.len());
    let bytes = expr.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if (b == b'a' || b == b'b' || b == b'c')
            && (i == 0 || !bytes[i - 1].is_ascii_alphanumeric() && bytes[i - 1] != b'_')
            && (i + 1 == bytes.len()
                || !bytes[i + 1].is_ascii_alphanumeric() && bytes[i + 1] != b'_')
        {
            let ch = b as char;
            if params.iter().any(|p| p.len() == 1 && p.starts_with(ch)) {
                out.push(ch);
            } else {
                out.push('n');
            }
        } else {
            out.push(b as char);
        }
        i += 1;
    }
    out
}

fn pick<'a>(rng: &mut Rng, items: &'a [&'a str]) -> &'a str {
    items[rng.range(0, items.len() - 1)]
}

fn generate_self_recursion_program(seed: u64) -> String {
    const PARAMS: [&str; 4] = ["n", "a", "b", "c"];
    const DECS: [&str; 4] = ["n-1", "n-1", "n-2", "n-1|0"];
    const RAW_ARGS: [&str; 12] = [
        "a",
        "n",
        "a+1",
        "1.5",
        "b",
        "'s'",
        "a+b",
        "undefined",
        "n*0.5",
        "c",
        "-0",
        "2147483647",
    ];
    const TREE_TERMS: [&str; 6] = ["n.v", "n.g", "1", "+n", "n.v*0.5", "n.v+''"];
    const TREE_BASES: [&str; 5] = ["0", "1", "0.5", "''", "null"];
    const BASES: [&str; 8] = ["n", "1", "a", "0.5", "a+b", "-0", "undefined", "''"];
    const EXTRAS: [&str; 9] = [
        "",
        "+a",
        "+n",
        "-a",
        "|0",
        "*1.0000001",
        "+(a<b?1:2)",
        "+(a&7)",
        "+(n>3?a:0)",
    ];
    const CALL_ARGS: [&str; 15] = [
        "A,1,2,3",
        "A,1.5,2,3",
        "A,'x','y'",
        "A",
        "A,{},[]",
        "A,2147483647,1,1",
        "A,-0,-0",
        "A,null,true",
        "T?mk(5):9.5,1,2",
        "T?mk(3):'7',1,2",
        "T?{l:null,r:null}:7n,1,2",
        "A,Symbol.iterator,1",
        "T?A:{valueOf(){return 6}},1,2",
        "undefined",
        "A,{valueOf(){hc++;return hook?hook(3):1}},{valueOf(){return 2}}",
    ];
    const DEEP_SECOND: [&str; 3] = ["1", "0.5", "'z'"];
    const HOOK_CALL_ARGS: [&str; 3] = [
        "A,{valueOf(){return hook?hook(3):1}},2",
        "A,1,2",
        "T?A:{valueOf(){return hook?hook(5):5}},1,2",
    ];

    let mut rng = Rng(seed ^ 0x51a7_c0de_f00d_cafe);
    let mut o = String::with_capacity(4096);

    if rng.chance(1, 2) {
        o.push_str("'use strict';\n");
    }
    o.push_str(
        "const out=[];let hook=null,hc=0;const H=x=>typeof x==='object'&&x?JSON.stringify(x):String(x);\n\
         function st(){return new Error('q').stack.split('\\n').length}\n\
         function mk(n,l){return n?{l:mk(n-1,l),r:n%3?mk(n-2<0?0:n-2,l):null,v:n,get g(){return hook?hook(n):n},valueOf(){return hook?hook(n):n}}:null}\n",
    );

    let mut trees = [false; 4];
    for (i, is_tree) in trees.iter_mut().enumerate() {
        let f = format!("f{i}");
        let tree = rng.chance(1, 3);
        *is_tree = tree;
        let np = rng.range(1, 4);
        let ps = &PARAMS[..np];
        let ps_joined = ps.join(",");
        let dec = pick(&mut rng, &DECS);

        let make_call = |rng: &mut Rng, d: &str| -> String {
            let extra_cnt = rng.range(0, 4);
            let mut args = vec![d.to_string()];
            for _ in 0..extra_cnt {
                args.push(sanitize_params(pick(rng, &RAW_ARGS), ps));
            }
            let max_len = rng.range(1, 5);
            args.truncate(max_len);
            format!("{f}({})", args.join(","))
        };

        let body = if tree {
            let t = pick(&mut rng, &TREE_TERMS);
            let base = pick(&mut rng, &TREE_BASES);
            let extra = if np > 1 {
                let raw = sanitize_params(pick(&mut rng, &RAW_ARGS), ps);
                let replaced = match raw.as_str() {
                    "n" => "1".to_string(),
                    "n*0.5" => "1*0.5".to_string(),
                    _ => raw,
                };
                format!(",{replaced}")
            } else {
                String::new()
            };
            format!("return n?{f}(n.l{extra})+{f}(n.r)+{t}:{base}")
        } else {
            let base = sanitize_params(pick(&mut rng, &BASES), ps);
            let ex = sanitize_params(pick(&mut rng, &EXTRAS), ps);
            let c2 = match rng.range(0, 3) {
                0 => String::new(),
                1 => format!("+{}", make_call(&mut rng, "n-2")),
                2 => format!("+{}", make_call(&mut rng, "n-3")),
                _ => format!("&&{}", make_call(&mut rng, "n-2")),
            };
            match rng.range(0, 2) {
                0 => format!(
                    "return n<{threshold}?{base}:{call}{c2}{ex}",
                    threshold = rng.range(1, 3),
                    call = make_call(&mut rng, dec)
                ),
                1 => format!(
                    "if(n<2)return {base};let r={call};if(r>{lim})r=r-{sub};return r{c2}{ex}",
                    call = make_call(&mut rng, dec),
                    lim = rng.range(0, 49),
                    sub = rng.range(0, 8)
                ),
                _ => format!(
                    "if(!(n>0))return {base};let r=0;for(let i=0;i<2;i++)r+={call};return r{ex}",
                    call = make_call(&mut rng, "n-3")
                ),
            }
        };

        match rng.range(0, 3) {
            0 => o.push_str(&format!("var {f}=function({ps_joined}){{{body}}};\n")),
            1 => o.push_str(&format!("let {f}=({ps_joined})=>{{{body}}};\n")),
            _ => o.push_str(&format!("function {f}({ps_joined}){{{body}}}\n")),
        }
        o.push_str(&format!("const T{i}={tree};const orig{i}={f};\n"));
    }

    o.push_str(
        "function t(l,f){let r;try{r=H(f())}catch(e){r=e.name+': '+e.message}out.push(l+' '+r)}\n",
    );

    for i in 0..4 {
        let f = format!("f{i}");
        o.push_str(&format!(
            "{{const A=T{i}?mk(7):11;for(let i=0;i<40;i++)t('w{i}',()=>{f}(A,i,2,3));\n"
        ));
        for j in 0..9 {
            let a = pick(&mut rng, &CALL_ARGS).replace("T?", &format!("T{i}?"));
            o.push_str(&format!("t('c{i}.{j}',()=>{f}({a}));\n"));
            if rng.chance(1, 3) {
                let act = match rng.range(0, 6) {
                    0 => format!("{f}=()=>100"),
                    1 => format!("{f}=null"),
                    2 => "throw new TypeError('hk'+n)".to_string(),
                    3 => format!("hc+=orig{i}(T{i}?mk(2):3,1,2)|0"),
                    4 => "hc+=st()>0?1:0".to_string(),
                    5 => format!("if(n==3){{{f}=x=>7}}"),
                    _ => format!("globalThis.zz{i}{j}=1;{f}=orig{}", (i + 1) % 4),
                };
                let ha = pick(&mut rng, &HOOK_CALL_ARGS).replace("T?", &format!("T{i}?"));
                o.push_str(&format!(
                    "hook=n=>{{if(n==3||n==5){{{act}}}return n}};t('h{i}.{j}',()=>{f}({ha}));hook=null;t('k{i}.{j}',()=>{f}(3,1,2));{f}=orig{i};\n"
                ));
            }
            if rng.chance(1, 5) {
                let d_val = rng.range(20, 27);
                let d2 = pick(&mut rng, &DEEP_SECOND);
                o.push_str(&format!(
                    "t('d{i}.{j}',()=>{{let d=T{i}?null:{d_val};return {f}(d,{d2},1)}});\n"
                ));
            }
        }
        o.push_str("}\n");
    }

    o.push_str("console.log(out.join('\\n'),hc);\n");
    o
}

fn run_self_rec_seed_batch(start: u64, end: u64) {
    for seed in start..end {
        let script = generate_self_recursion_program(seed);
        assert_self_recursion_differential(&format!("self_rec_seed_{seed}"), &script);
    }
}

#[test]
fn self_rec_seeds_0_to_3() {
    run_self_rec_seed_batch(0, 3);
}

#[test]
fn self_rec_seeds_3_to_6() {
    run_self_rec_seed_batch(3, 6);
}

#[test]
fn self_rec_seeds_6_to_9() {
    run_self_rec_seed_batch(6, 9);
}

#[test]
fn self_rec_seeds_9_to_12() {
    run_self_rec_seed_batch(9, 12);
}

fn plan56_modes() -> [Mode; 5] {
    [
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
            name: "base_hot8_sync",
            cfg: base_hot8_sync,
            runs: 1,
        },
        Mode {
            name: "nobase_hot8_sync",
            cfg: nobase_hot8_sync,
            runs: 1,
        },
        Mode {
            name: "bg_hot30",
            cfg: bg_hot30,
            runs: 3,
        },
    ]
}

fn call_graph_modes() -> [Mode; 5] {
    [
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
            name: "base_hot8_sync",
            cfg: base_hot8_sync,
            runs: 1,
        },
        Mode {
            name: "nobase_hot8_sync",
            cfg: nobase_hot8_sync,
            runs: 1,
        },
        Mode {
            name: "bg_hot30",
            cfg: bg_hot30,
            runs: 2,
        },
    ]
}

fn assert_plan56_differential(name: &str, script: &str) {
    assert_differential_modes(name, script, &plan56_modes());
}

// Inline regression copy of .agents/prep/56-repro/reduced-100.js.
const REDUCED_100: &str = r##"const out=[];let hook=null,hc=0,G=0,W=0;const H=x=>{try{return typeof x==='object'&&x?JSON.stringify():typeof x==='function'?'fn':String()}catch(e){}}
class C0{p(n){if((n>0))(n);if(n===3&&hook)throw new Q().w+n}}var I0=new C0
let f2=(n)=>{if(++W>800||!(n>0))return n;const h=x=>x<n;return h(I0.p(n-1))}
function t(l,f){try{r=H(f())}catch(e){r=e.name+': '+e.message}out.push(l+' '+r+' '+G+' '+hc)}const t2=x=>f2(x)
for(let i=0;i<60;i++)t('w22',()=>t2(i%7))
console.log(out.join("\n"))"##;

// Inline regression copy of .agents/prep/56-repro/reduced-62.js.
const REDUCED_62: &str = r##"const out=[];let hook=null,hc=0,G=0,W=0;const H=x=>{try{return typeof x==='object'&&x?JSON.stringify():typeof x==='function'?'fn':String(x)}catch(e){}};function esc(n){(n)}var f0=function(n){if(++W>800||!(n>0));esc();const h=x=>x<n;return h(f2(n-1))}
let f1=()=>{if((n>0))switch(n%3){case 0:return O.m4()}return new K3(...[n-1,'s'])}
function f2(n){if((n>0))return f2(0.5)===1}function t(l,f){try{r=H(f())}catch(e){}out.push(l+' '+r+' '+G+' '+hc)}const t0=x=>f0.apply(null,[x,true])
for(let i=0;i<60;i++)t('w20',()=>t0(i%7))
for(let i=0;i<60;i++)('w22',()=>t2())
{('s23',()=>t3());('u23',()=>t3())}console.log(out.join())"##;

// Inline regression copy of .agents/prep/56-repro/reduced-374.js.
const REDUCED_374: &str = r##"const out=[];let hook=null,hc=0,G=0,W=0;const H=x=>{try{return typeof x==='object'&&x?JSON.stringify():typeof x==='function'?'fn':String(x)}catch(e){}};function esc(){(hook)()}class K2{constructor(n){this.w=(()=>{if((n>0))(n);var z={get y(){return I3.p(n-1,G)}};return z.y*n})()}}class C3{p(n){if((n>0))G++;const h=x=>x<n;return h(I4.p())}}var I3=new C3
class C4{p(n){((n>0));const h=x=>x+n;return h((n-1))}}var I4=new C4
const O={m0(){if((n>0))var z={get y(){(n-1|0)}};try{(n-2)}finally{(n)}}}
function t(l,f){try{r=H(f())}catch(e){}out.push(l+' '+r+' '+G+' '+hc)}const t2=x=>new K2(x).w
for(let i=0;i<60;i++)t('w22',()=>t2(i%7))
console.log(out.join("\n"))"##;

// Inline regression copy of .agents/prep/56-repro/seed-234.js.
const SEED_234: &str = r##"'use strict';
const out=[];let hook=null,hc=0,G=0,W=0;const H=x=>{try{return typeof x==='object'&&x?JSON.stringify(x):typeof x==='function'?'fn':String(x)}catch(e){return e.name}};
class Q extends Error{};function esc(n){if(hook)hook(n);return n}
class C0{x=1;p(n,a,b){if(++W>800||!(n>0))return undefined;G=n;try{var r=f3(n-2)}finally{G=n;hc++}return r===undefined}};var I0=new C0;
class C1{x=1;p(n,a,b,c){if(++W>800||!(n>0))return 1;G++;try{var r=f2(n>>1,2147483647,a,G)}finally{G++;hc++}return r||[n]}};var I1=new C1;
let f2=(n,a,b)=>{if(++W>800||!(n>0))return n;return [1,2].map(x=>x===f2.call(O,n-1,{v:n})).length+null};
var f3=function(n,a,b,c){if(++W>800||!(n>0))return a;esc(n);try{var r=f3.apply(null,[n-1,n])}finally{esc(n);hc++}return r<null};
function f4(n,a,b){if(++W>800||!(n>0))return 0.5;esc(n);const h=x=>x<n;return h(I0.p(n-1,undefined,n))}
const O={};
function t(l,f){let r;W=0;try{r=H(f())}catch(e){r=e.name+': '+e.message}out.push(l+' '+r+' '+G+' '+hc)}
const t0=x=>I0.p(x,{v:x},[x],2147483647);
const t1=x=>I1.p(x);
const t2=x=>f2.apply(null,[x,x]);
const t3=x=>f3(x);
const t4=x=>f4.call(O,x);
for(let i=0;i<40;i++)t('w00',()=>t0(i%7));
for(let i=0;i<40;i++)t('w01',()=>t1(i%7));
for(let i=0;i<40;i++)t('w02',()=>t2(i%7));
for(let i=0;i<40;i++)t('w03',()=>t3(i%7));
for(let i=0;i<40;i++)t('w04',()=>t4(i%7));
hook=n=>{throw new Q('hk'+n)};t('e00',()=>t4(3));hook=null;
hook=n=>{throw new Q('hk'+n)};t('e01',()=>t3(5));hook=null;
{const sv=f4;hook=n=>{hook=null;f4=()=>100};t('h02',()=>t0(5));hook=null;t('i02',()=>t0(5));f4=sv;t('j02',()=>t0(5))}
{const sv=f4;hook=n=>{hook=null;f4=(a,b)=>b};t('h03',()=>t2(7));hook=null;t('i03',()=>t2(7));f4=sv;t('j03',()=>t2(7))}
hook=n=>{throw new Q('hk'+n)};t('e04',()=>t3(3));hook=null;
for(let i=0;i<25;i++)t('w10',()=>t0(i%7));
for(let i=0;i<25;i++)t('w11',()=>t1(i%7));
for(let i=0;i<25;i++)t('w12',()=>t2(i%7));
for(let i=0;i<25;i++)t('w13',()=>t3(i%7));
for(let i=0;i<25;i++)t('w14',()=>t4(i%7));
{const sv=f3;hook=n=>{hook=null;f3=null};t('h10',()=>t4(5));hook=null;t('i10',()=>t4(5));f3=sv;t('j10',()=>t4(5))}
hook=n=>{throw new Q('hk'+n)};t('e11',()=>t2(5));hook=null;
{const sv=C0.prototype.p;hook=n=>{hook=null;C0.prototype.p=()=>100};t('h12',()=>t2(5));hook=null;t('i12',()=>t2(5));delete I0.p;C0.prototype.p=sv;t('j12',()=>t2(5))}
{const sv=C1.prototype.p;I1.p=sv;t('s13',()=>t0(3));delete I1.p;C1.prototype.p=sv;t('u13',()=>t0(3))}
{const sv=C1.prototype.p;hook=n=>{hook=null;C1.prototype.p=null};t('h14',()=>t1(3));hook=null;t('i14',()=>t1(3));delete I1.p;C1.prototype.p=sv;t('j14',()=>t1(3))}
for(let i=0;i<60;i++)t('w20',()=>t0(i%7));
for(let i=0;i<60;i++)t('w21',()=>t1(i%7));
for(let i=0;i<60;i++)t('w22',()=>t2(i%7));
for(let i=0;i<60;i++)t('w23',()=>t3(i%7));
for(let i=0;i<60;i++)t('w24',()=>t4(i%7));
{const sv=f4;hook=n=>{hook=null;f4=sv};t('h20',()=>t1('3'));hook=null;t('i20',()=>t1('3'));f4=sv;t('j20',()=>t1('3'))}
t('d21',()=>t0(undefined));
hook=n=>{throw new Q('hk'+n)};t('e22',()=>t2(7));hook=null;
t('d23',()=>t1(-0));
{const sv=f4;f4=sv;t('s24',()=>t0(4.5));f4=sv;t('u24',()=>t0(4.5))}
console.log(out.join('\n'));"##;

// Inline regression copy of .agents/prep/56-repro/seed-457.js.
const SEED_457: &str = r##"'use strict';
const out=[];let hook=null,hc=0,G=0,W=0;const H=x=>{try{return typeof x==='object'&&x?JSON.stringify(x):typeof x==='function'?'fn':String(x)}catch(e){return e.name}};
class Q extends Error{};function esc(n){if(hook)hook(n);return n}
class C0{x=1;p(n,a,b){if(++W>800||!(n>0))return '';if(n===2)esc(n);try{return f1(n>>1,true,n,1)}catch(e){if(n===2)esc(n);return e.message.length}}};var I0=new C0;
var f1=function(n,a,b){if(++W>800||!(n>0))return n;hc++;let r=I0.p(n>>1);hc++;return r===I0.p(n>>1,-0,n)};
class K2{constructor(n,a){this.w=(()=>{if(++W>800||!(n>0))return undefined;hc++;try{return f4(n-1,[n],0.5,{v:n})}catch(e){hc++;return e.message.length}})()}}
var f3=function(n,a,b,c){if(++W>800||!(n>0))return n;const h=x=>x<n;return h(new K2(n>>1,2147483647).w)};
var f4=function(n,a,b){if(++W>800||!(n>0))return b;esc(n);const h=x=>x&&n;return h(new K2(n-1|0,null,1,'s').w)};
const O={};
function t(l,f){let r;W=0;try{r=H(f())}catch(e){r=e.name+': '+e.message}out.push(l+' '+r+' '+G+' '+hc)}
const t0=x=>I0.p(...[x,[x]]);
const t1=x=>f1.apply(null,[x,[x]]);
const t2=x=>new K2(x,2147483647).w;
const t3=x=>f3.call(O,x);
const t4=x=>f4.call(O,x);
for(let i=0;i<40;i++)t('w00',()=>t0(i%7));
for(let i=0;i<40;i++)t('w01',()=>t1(i%7));
for(let i=0;i<40;i++)t('w02',()=>t2(i%7));
for(let i=0;i<40;i++)t('w03',()=>t3(i%7));
for(let i=0;i<40;i++)t('w04',()=>t4(i%7));
{const sv=f3;hook=n=>{hook=null;f3=()=>100};t('h00',()=>t4(4.5));hook=null;t('i00',()=>t4(4.5));f3=sv;t('j00',()=>t4(4.5))}
hook=n=>{throw new Q('hk'+n)};t('e01',()=>t2(6));hook=null;
{const sv=f1;f1=sv;t('s02',()=>t0(4.5));f1=sv;t('u02',()=>t0(4.5))}
t('d03',()=>t4(90));
{const sv=K2;hook=n=>{hook=null;K2=class{constructor(n){this.w=n}}};t('h04',()=>t0(4.5));hook=null;t('i04',()=>t0(4.5));K2=sv;t('j04',()=>t0(4.5))}
for(let i=0;i<25;i++)t('w10',()=>t0(i%7));
for(let i=0;i<25;i++)t('w11',()=>t1(i%7));
for(let i=0;i<25;i++)t('w12',()=>t2(i%7));
for(let i=0;i<25;i++)t('w13',()=>t3(i%7));
for(let i=0;i<25;i++)t('w14',()=>t4(i%7));
hook=n=>{throw new Q('hk'+n)};t('e10',()=>t2(6));hook=null;
{const sv=f1;f1=null;t('s11',()=>t1(4.5));f1=sv;t('u11',()=>t1(4.5))}
{const sv=f4;hook=n=>{hook=null;f4=function(n){return n+1}};t('h12',()=>t2(5));hook=null;t('i12',()=>t2(5));f4=sv;t('j12',()=>t2(5))}
{const sv=f1;f1=function(n){return n+1};t('s13',()=>t3(5));f1=sv;t('u13',()=>t3(5))}
{const sv=f4;f4=null;t('s14',()=>t0(5));f4=sv;t('u14',()=>t0(5))}
for(let i=0;i<60;i++)t('w20',()=>t0(i%7));
for(let i=0;i<60;i++)t('w21',()=>t1(i%7));
for(let i=0;i<60;i++)t('w22',()=>t2(i%7));
for(let i=0;i<60;i++)t('w23',()=>t3(i%7));
for(let i=0;i<60;i++)t('w24',()=>t4(i%7));
t('d20',()=>t0({valueOf(){return 4}}));
t('d21',()=>t1('x'));
t('d22',()=>t1(1e9));
{const sv=f4;f4=()=>100;t('s23',()=>t1(5));f4=sv;t('u23',()=>t1(5))}
hook=n=>{throw new Q('hk'+n)};t('e24',()=>t2(5));hook=null;
console.log(out.join('\n'));"##;

// Inline regression copy of .agents/prep/56-repro/local-arrow.js.
// Warmup loop is scaled from 20000 to 500 to stay fast in debug mode while
// still exceeding all tested JIT hot thresholds.
const LOCAL_ARROW: &str = r##"// A local arrow function gets the result of another call. The result changes its type after the code is compiled.
const out=[];const t=(l,f)=>{let r;try{r=String(f())}catch(e){r=e.name+': '+e.message}out.push(l+' '+r)};
let mode=0;
function v(n){return mode===0?n-1:mode===1?undefined:mode===2?n-0.5:mode===3?'x':mode===4?null:{valueOf(){return n-1}}}
function lt(n){const h=x=>x<n;return h(v(n))}
function add(n){const h=x=>x+n;return h(v(n))}
function two(n,k){const h=x=>x+n+k;return h(v(n))+h(v(k))}
function obj(n){const o={a:n,f:x=>x+n};return o.f(v(n))+o.a}
function mut(n){let c=n;const h=x=>{c+=1;return x+c};const r=h(v(n));return r+'/'+c}
function arr(n){const a=[n,n+1];const h=x=>x+a[1];return h(v(n))}
function rec(n){if(!(n>0))return n;const h=x=>x<n;return h(rec(n-1))}
function cond(n){const h=x=>x<n;return n>1?h(v(n)):h(n)}
const F={lt,add,two,obj,mut,arr,rec,cond};
for(const k in F){mode=0;for(let i=0;i<500;i++)F[k](i%7+1,3);
 for(mode=1;mode<6;mode++)for(const n of [1,5,9])t(k+' mode '+mode+' n '+n,()=>F[k](n,3));mode=0;t(k+' again',()=>F[k](6,3))}
for(const k in F){const f=F[k];for(let i=0;i<60;i++){mode=0;t(k+' mixed '+i%7,()=>f(i%7,3))}}
const g={};for(const l of out)g[l]=(g[l]||0)+1;
const L=Object.entries(g).map(x=>x.join(' x'));for(let i=0;i<L.length;i+=40)console.log(L.slice(i,i+40).join('\n'));"##;

#[test]
fn reduced_100() {
    assert_plan56_differential("reduced_100", REDUCED_100);
}

#[test]
fn reduced_62() {
    assert_plan56_differential("reduced_62", REDUCED_62);
}

#[test]
fn reduced_374() {
    assert_plan56_differential("reduced_374", REDUCED_374);
}

#[test]
fn seed_234() {
    assert_plan56_differential("seed_234", SEED_234);
}

#[test]
fn seed_457() {
    assert_plan56_differential("seed_457", SEED_457);
}

#[test]
fn local_arrow() {
    assert_plan56_differential("local_arrow", LOCAL_ARROW);
}

fn replace_ident_n(expr: &str, replacement: &str) -> String {
    let bytes = expr.as_bytes();
    let mut out = String::with_capacity(expr.len());
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'n'
            && (i == 0 || !bytes[i - 1].is_ascii_alphanumeric() && bytes[i - 1] != b'_')
            && (i + 1 == bytes.len()
                || !bytes[i + 1].is_ascii_alphanumeric() && bytes[i + 1] != b'_')
        {
            out.push_str(replacement);
        } else {
            out.push(b as char);
        }
        i += 1;
    }
    out
}

fn cg_val<'a>(rng: &mut Rng, ps: &[&'a str]) -> &'a str {
    const LITERALS: [&str; 12] = [
        "n",
        "1",
        "0.5",
        "'s'",
        "undefined",
        "null",
        "-0",
        "2147483647",
        "G",
        "[n]",
        "{v:n}",
        "true",
    ];
    let idx = rng.range(0, ps.len() + LITERALS.len() - 1);
    if idx < ps.len() {
        ps[idx]
    } else {
        LITERALS[idx - ps.len()]
    }
}

fn cg_call(rng: &mut Rng, ks: &[usize], target: usize, d: &str, ps: &[&str]) -> String {
    let k = ks[target];
    let extra_cnt = rng.range(0, 3);
    let mut args = Vec::with_capacity(1 + extra_cnt);
    args.push(d.to_string());
    for _ in 0..extra_cnt {
        args.push(cg_val(rng, ps).to_string());
    }
    let a = args.join(",");
    let sp = if rng.chance(1, 8) {
        format!("...[{a}]")
    } else {
        a.clone()
    };
    if k < 3 {
        match rng.range(0, 3) {
            0 | 1 => format!("f{target}({sp})"),
            2 => format!("f{target}.call(O,{a})"),
            _ => format!("f{target}.apply(null,[{a}])"),
        }
    } else if k == 3 {
        if rng.chance(1, 2) {
            format!("O.m{target}({sp})")
        } else {
            format!("O['m{target}']({sp})")
        }
    } else if k == 4 {
        format!("I{target}.p({sp})")
    } else {
        format!("new K{target}({sp}).w")
    }
}

/// Deterministic call-graph generator modeled on `.agents/prep/56-repro/calls/make.mjs`.
/// Covers calls between functions, methods, local arrow closures capturing locals,
/// classes, getters, array callbacks, replacing functions during/between calls,
/// throws, try/finally, and switch.
fn generate_call_graph_program(seed: u64) -> String {
    const PARAMS: [&str; 4] = ["n", "a", "b", "c"];
    const DECS: [&str; 5] = ["n-1", "n-1", "n-2", "n-1|0", "n>>1"];
    const OPS: [&str; 9] = ["+", "+", "-", "*", "&&", "||", "|", "<", "==="];
    const GUARDS: [&str; 7] = [
        "",
        "",
        "G=n;",
        "G++;",
        "esc(n);",
        "hc++;",
        "if(n===2)esc(n);",
    ];
    const BASE_LITS: [&str; 5] = ["n", "1", "0.5", "''", "undefined"];
    const NEW_FNS: [&str; 5] = [
        "()=>100",
        "function(n){return n+1}",
        "null",
        "(a,b)=>b",
        "orig",
    ];
    const CALL_XS: [&str; 6] = ["3", "5", "6", "4.5", "'3'", "7"];
    const EDGE_XS: [&str; 9] = [
        "40",
        "90",
        "-0",
        "undefined",
        "NaN",
        "1e9",
        "[5]",
        "{valueOf(){return 4}}",
        "'x'",
    ];
    const WARMUPS: [usize; 3] = [40, 25, 60];

    let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xca11_6a4a_0056_b00d);
    let mut o = String::with_capacity(4096);

    if rng.chance(1, 2) {
        o.push_str("'use strict';\n");
    }
    o.push_str(
        "const out=[];let hook=null,hc=0,G=0,W=0;const H=x=>{try{return typeof x==='object'&&x?JSON.stringify(x):typeof x==='function'?'fn':String(x)}catch(e){return e.name}};\n\
         class Q extends Error{};function esc(n){if(hook)hook(n);return n}\n",
    );

    let n_fns = rng.range(4, 6);
    let mut ks = Vec::with_capacity(n_fns);
    let mut nps = Vec::with_capacity(n_fns);
    for _ in 0..n_fns {
        ks.push(rng.range(0, 5));
        nps.push(rng.range(1, 4));
    }

    let mut methods = Vec::new();
    for i in 0..n_fns {
        let ps = &PARAMS[..nps[i]];
        let ps_joined = ps.join(",");
        let g = pick(&mut rng, &GUARDS);
        let base_idx = rng.range(0, BASE_LITS.len() + (ps.len() - 1) - 1);
        let base = if base_idx < BASE_LITS.len() {
            BASE_LITS[base_idx]
        } else {
            ps[1 + (base_idx - BASE_LITS.len())]
        };

        let make_call = |rng: &mut Rng| -> String {
            let target = rng.range(0, n_fns - 1);
            let dec = pick(rng, &DECS);
            cg_call(rng, &ks, target, dec, ps)
        };

        let b = match rng.range(0, 9) {
            0 => {
                let c = make_call(&mut rng);
                let op = pick(&mut rng, &OPS);
                let v = cg_val(&mut rng, ps);
                format!("return {c}{op}{v}")
            }
            1 => {
                let c1 = make_call(&mut rng);
                let op = pick(&mut rng, &OPS);
                let c2 = make_call(&mut rng);
                format!("let r={c1};{g}return r{op}{c2}")
            }
            2 => {
                let limit = rng.range(1, 3);
                let c = make_call(&mut rng);
                format!("let r=0;for(let i=0;i<{limit};i++)r+={c};return r")
            }
            3 => {
                let c = make_call(&mut rng);
                format!("try{{return {c}}}catch(e){{{g}return e.message.length}}")
            }
            4 => {
                let c = make_call(&mut rng);
                let op = pick(&mut rng, &OPS);
                let v = cg_val(&mut rng, ps);
                format!("try{{var r={c}}}finally{{{g}hc++}}return r{op}{v}")
            }
            5 => {
                let op = pick(&mut rng, &OPS);
                let c = make_call(&mut rng);
                format!("const h=x=>x{op}n;return h({c})")
            }
            6 => {
                let c = make_call(&mut rng);
                let op = pick(&mut rng, &OPS);
                format!("if(n===3&&hook)throw new Q('q'+n);return {c}{op}n")
            }
            7 => {
                let c1 = make_call(&mut rng);
                let v = cg_val(&mut rng, ps);
                let c2 = make_call(&mut rng);
                let op = pick(&mut rng, &OPS);
                format!("switch(n%3){{case 0:return {c1};case 1:{g}return {v}}}return {c2}{op}1")
            }
            8 => {
                let op = pick(&mut rng, &OPS);
                let c = make_call(&mut rng);
                let v = cg_val(&mut rng, ps);
                format!("return [1,2].map(x=>x{op}{c}).length+{v}")
            }
            _ => {
                let c = make_call(&mut rng);
                let op = pick(&mut rng, &OPS);
                format!("var z={{get y(){{return {c}}}}};return z.y{op}n")
            }
        };

        let body = format!("if(++W>800||!(n>0))return {base};{g}{b}");
        match ks[i] {
            0 => o.push_str(&format!("function f{i}({ps_joined}){{{body}}}\n")),
            1 => o.push_str(&format!("let f{i}=({ps_joined})=>{{{body}}};\n")),
            2 => o.push_str(&format!("var f{i}=function({ps_joined}){{{body}}};\n")),
            3 => methods.push(format!("m{i}({ps_joined}){{{body}}}")),
            4 => o.push_str(&format!(
                "class C{i}{{x=1;p({ps_joined}){{{body}}}}};var I{i}=new C{i};\n"
            )),
            _ => o.push_str(&format!(
                "class K{i}{{constructor({ps_joined}){{this.w=(()=>{{{body}}})()}}}}\n"
            )),
        }
    }

    o.push_str(&format!("const O={{{}}};\n", methods.join(",")));
    o.push_str(
        "function t(l,f){let r;W=0;try{r=H(f())}catch(e){r=e.name+': '+e.message}out.push(l+' '+r+' '+G+' '+hc)}\n",
    );

    for i in 0..n_fns {
        let top_call = cg_call(&mut rng, &ks, i, "x", &["x"]);
        o.push_str(&format!(
            "const t{i}=x=>{};\n",
            replace_ident_n(&top_call, "x")
        ));
    }

    for (r, &warmup) in WARMUPS.iter().enumerate() {
        for i in 0..n_fns {
            o.push_str(&format!(
                "for(let i=0;i<{warmup};i++)t('w{r}{i}',()=>t{i}(i%7));\n"
            ));
        }
        for q in 0..5 {
            let i = rng.range(0, n_fns - 1);
            let k = ks[i];
            let nf = pick(&mut rng, &NEW_FNS);
            let nv = if nf == "orig" { "sv" } else { nf };
            let get = if k < 3 {
                format!("f{i}")
            } else if k == 3 {
                format!("O.m{i}")
            } else if k == 4 {
                format!("C{i}.prototype.p")
            } else {
                format!("K{i}")
            };
            let set = if k < 3 {
                format!("f{i}={nv}")
            } else if k == 3 {
                format!("O.m{i}={nv}")
            } else if k == 4 {
                if rng.chance(1, 2) {
                    format!("I{i}.p={nv}")
                } else {
                    format!("C{i}.prototype.p={nv}")
                }
            } else if nv == "null" {
                format!("K{i}=null")
            } else {
                format!("K{i}=class{{constructor(n){{this.w=n}}}}")
            };
            let hook_set = if k == 5 {
                format!("K{i}=class{{constructor(n){{this.w=n}}}}")
            } else {
                set.clone()
            };
            let und = if k == 4 {
                format!("delete I{i}.p;C{i}.prototype.p=sv")
            } else {
                format!("{get}=sv")
            };
            let j = rng.range(0, n_fns - 1);
            let x = pick(&mut rng, &CALL_XS);

            match rng.range(0, 3) {
                0 => o.push_str(&format!(
                    "{{const sv={get};hook=n=>{{hook=null;{hook_set}}};t('h{r}{q}',()=>t{j}({x}));hook=null;t('i{r}{q}',()=>t{j}({x}));{und};t('j{r}{q}',()=>t{j}({x}))}}\n"
                )),
                1 => o.push_str(&format!(
                    "{{const sv={get};{set};t('s{r}{q}',()=>t{j}({x}));{und};t('u{r}{q}',()=>t{j}({x}))}}\n"
                )),
                2 => o.push_str(&format!(
                    "hook=n=>{{throw new Q('hk'+n)}};t('e{r}{q}',()=>t{j}({x}));hook=null;\n"
                )),
                _ => {
                    let ex = pick(&mut rng, &EDGE_XS);
                    o.push_str(&format!("t('d{r}{q}',()=>t{j}({ex}));\n"));
                }
            }
        }
    }

    o.push_str("console.log(out.join('\\n'));\n");
    o
}

fn run_call_graph_seed_batch(start: u64, end: u64) {
    let modes = call_graph_modes();
    for seed in start..end {
        let script = generate_call_graph_program(seed);
        assert_differential_modes(&format!("call_graph_seed_{seed}"), &script, &modes);
    }
}

#[test]
fn call_graph_seeds_0_to_2() {
    run_call_graph_seed_batch(0, 2);
}

#[test]
fn call_graph_seeds_2_to_4() {
    run_call_graph_seed_batch(2, 4);
}

#[test]
fn call_graph_seeds_4_to_6() {
    run_call_graph_seed_batch(4, 6);
}

#[test]
fn call_graph_seeds_6_to_8() {
    run_call_graph_seed_batch(6, 8);
}
