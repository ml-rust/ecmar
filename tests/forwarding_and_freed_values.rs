//! Regression tests for rest/spread call forwarding, `[].slice.call(arguments)`,
//! `hasOwnProperty` / `Object.hasOwn`, property/operator semantics, nested arrow
//! `super()` calls, `globalThis` overflow-storage minor-GC safety, and large
//! `apply` argument counts across interpreter and JIT tiers.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::{Realm, VmConfig};

#[derive(Clone, Copy, Debug)]
enum Mode {
    Interpreter,
    #[cfg(feature = "jit")]
    DefaultJit,
    #[cfg(feature = "jit")]
    SyncBaseline,
    #[cfg(feature = "jit")]
    SyncTier2,
    #[cfg(feature = "jit")]
    NoBaselineTier2,
}

impl Mode {
    #[cfg(feature = "jit")]
    const ALL: [Self; 5] = [
        Self::Interpreter,
        Self::DefaultJit,
        Self::SyncBaseline,
        Self::SyncTier2,
        Self::NoBaselineTier2,
    ];

    #[cfg(not(feature = "jit"))]
    const ALL: [Self; 1] = [Self::Interpreter];
}

fn run_and_capture(mode: Mode, source: &str) -> String {
    let config = match mode {
        Mode::Interpreter => VmConfig::default(),
        #[cfg(feature = "jit")]
        Mode::DefaultJit => VmConfig {
            baseline_threshold: 8,
            hot_threshold: 50,
            sync_jit: false,
            ..VmConfig::default()
        },
        #[cfg(feature = "jit")]
        Mode::SyncBaseline => VmConfig {
            baseline_threshold: 8,
            hot_threshold: u32::MAX,
            sync_jit: true,
            ..VmConfig::default()
        },
        #[cfg(feature = "jit")]
        Mode::SyncTier2 => VmConfig {
            baseline_threshold: 8,
            hot_threshold: 8,
            sync_jit: true,
            sync_tier2_budget_ns_per_sec: u64::MAX,
            ..VmConfig::default()
        },
        #[cfg(feature = "jit")]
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

const FWD_JS: &str = r#"var log=(typeof print==='function')?print:console.log;
function T(n,f){var a;try{for(var i=0;i<120;i++)a=f(i);a=JSON.stringify(a)}catch(e){a=e.name}log(n+' '+a)}
function g(){return [this===undefined||this===globalThis?'u':(this&&this.id)].concat([].slice.call(arguments))}
var o={id:'o',g:g,h:{id:'h',g:g},n:null};
// callee forms
T('ident',()=>(function(...r){return g(...r)})(1,2,3));
T('member',()=>(function(...r){return o.g(...r)})(1,2,3));
T('index',()=>(function(...r){return o['g'](...r)})(1,2));
T('deep',()=>(function(...r){return o.h.g(...r)})(1,2));
T('optmem',()=>(function(...r){return o?.g(...r)})(1,2));
T('optmem2',()=>(function(...r){return o?.h.g(...r)})(1,2));
T('optnull',()=>(function(...r){return [o.n?.g(...r)]})(1,2));
T('optnull2',()=>(function(...r){return [o.n?.x.g(...r)]})(1,2));
T('optidx',()=>(function(...r){return [o.n?.['g'](...r), o?.['g'](...r)]})(1,2));
T('optcall',()=>(function(...r){return [o.g?.(...r), o.zz?.(...r)]})(1,2));
T('paren',()=>(function(...r){return (o.g)(...r)})(1,2));
T('parenopt',()=>(function(...r){return (o?.g)(...r)})(1,2));
T('comma',()=>(function(...r){return (0,o.g)(...r)})(1,2));
T('new',()=>(function(...r){function K(...a){this.a=a} return new K(...r)})(1,2));
T('chain',()=>(function(...r){return g(...r).concat(...r)})(1,2));
T('nest',()=>(function(...r){return g(g(...r))})(1,2));
T('tag',()=>(function(...r){return g`${r}`.length})(1,2));
// with
var w=Function('o','g','return (function(){with(o){return function(...r){return g(...r)}}})()')(o,g);
T('with-outer',()=>w(1,2));
var w2=Function('o','with(o){return (...r)=>g(...r)}')(o);
T('with-arrow',()=>w2(1,2));
// eval in arrow
var e1=(...r)=>{g(...r);return eval('r.length')};T('eval-arrow',()=>e1(1,2,3));
var e2=(...r)=>eval(...r);T('eval-spread',()=>e2('1+1'));
var e3=function(...r){return eval(...r)};T('eval-spread-fn',()=>e3('typeof r'));
var e4=(...r)=>{var f=()=>eval('r');g(...r);return f()};T('eval-inner',()=>e4(1,2));
var e5=(...r)=>{var f=function(){return eval('r')};g(...r);return f()};T('eval-inner-fn',()=>e5(1,2));
var e6=function(...r){var f=function(){return eval('r')};g(...r);return f()};T('eval-inner-fn2',()=>e6(1,2));
var e7=(...r)=>{g(...r);return (()=>eval('typeof arguments'))()};T('eval-args',()=>e7(1));
// escapes in patterns
T('pat1',()=>(function(...r){g(...r);var {a=r}={};return a})(1,2));
T('pat2',()=>(function(...r){g(...r);let [a=r.length]=[];return a})(1,2));
T('pat3',()=>(function(...r){g(...r);function k({a=r}){return a}return k({})})(1,2));
T('pat4',()=>(function(...r){g(...r);function k([a=r]){return a}return k([])})(1,2));
T('pat5',()=>(function(...r){g(...r);try{throw {}}catch({a=r}){return a}})(1,2));
T('pat6',()=>(function(...r){g(...r);for(let {a=r} of [{}])return a})(1,2));
T('pat7',()=>(function(...r){g(...r);for(let {a=r}={},i=0;i<1;i++)return a})(1,2));
T('pat8',()=>(function(...r){g(...r);let {[r.length]:q}={2:'two'};return q})(1,2));
T('pat9',()=>(function(...r){g(...r);let a;({a=r}={});return a})(1,2));
T('pat10',()=>(function(...r){g(...r);class A{m({a=r}){return a}}return new A().m({})})(1,2));
T('pat11',()=>(function(...r){g(...r);let k=({a=r})=>a;return k({})})(1,2));
T('pat12',()=>(function(...r){g(...r);let k={m({a=r}){return a}};return k.m({})})(1,2));
T('pat13',()=>(function(...r){g(...r);for(let {a=r} in {x:1})return a})(1,2));
T('pat14',()=>(function(...r){g(...r);for(var k of [1]){[r[0]]=[9]}return r})(1,2));
T('pat15',()=>(function(...r){g(...r);for(r[0] of [7]);return r})(1,2));
T('pat16',()=>(function(...r){g(...r);for(r[0] in {z:1});return r})(1,2));
T('short',()=>(function(...r){g(...r);return {r}})(1,2));
T('typeof',()=>(function(...r){g(...r);return typeof r})(1,2));
T('tmpl',()=>(function(...r){g(...r);return `${r}`})(1,2));
T('fnbody',()=>(function(...r){g(...r);function k(){return r}return k()})(1,2));
T('assign',()=>(function(...r){var x=g(...r);r=[4];return [x,g(...r)]})(1,2));
T('fndecl',()=>(function(...r){function r(){return 1}return typeof r})(1,2));
T('varr',()=>(function(...r){var r;return g(...r)})(1,2));
T('blockr',()=>(function(...r){{let r=[8];g(...r)}return g(...r)})(1,2));
T('catchr',()=>(function(...r){try{throw [5]}catch(r){return g(...r)}})(1,2));
T('forr',()=>(function(...r){for(let r of [[6]])return g(...r)})(1,2));
T('gen',()=>[...(function*(...r){yield g(...r);yield* g(...r)})(1,2)]);
T('len',()=>(function(...r){return g(...r)}).length);
T('callee-r',()=>(function(...r){return r[0](...r)})(g,2));
T('callee-r2',()=>(function(...r){return r.concat(...r)})([1],2));
T('selfname',()=>{var f=function r(...r){return g(...r)};return f(1)});
T('derived',()=>{class A{constructor(...a){this.a=a}}class B extends A{constructor(...r){super(...r)}}return new B(1,2)});
T('supm',()=>{class A{m(...a){return [a,this.id]}}class B extends A{m(...r){return super.m(...r)}}var b=new B;b.id=3;return b.m(1,2)});
T('priv',()=>{class A{#p(...a){return a}m(...r){return this.#p(...r)}}return new A().m(1,2)});
T('noargs',()=>(function(...r){return g(...r)})());
T('many',()=>(function(...r){return g(...r).length})(...Array(700).fill(1)));
T('many2',()=>(function(...r){return g(...r).length}).apply(null,Array(70000).fill(1)));
T('notfn',()=>(function(...r){return o.zz(...r)})(1));
T('undefcallee',()=>(function(...r){return undefinedName(...r)})(1));
T('nullobj',()=>(function(...r){return o.n.g(...r)})(1));
T('prim',()=>(function(...r){return 'abc'.slice(...r)})(1,2));
T('math',()=>(function(...r){return Math.max(...r)})(1,5,2));
T('reent',()=>{function f(...r){return r0(...r)}function r0(n,a){return n?f(n-1,a+1):a}return f(20,0)});
T('throw',()=>{function f(...r){try{return th(...r)}catch(e){return e+g(...r)}}function th(a){throw a}return f(1,2)});
T('two',()=>(function(...r){var a=g(...r),b=o.g(...r);return [a,b]})(1,{a:2}));
T('calleearg',()=>{function f(...r){return (function(a){a=9;arguments[1]=8;return [a,arguments[1]]})(...r).concat(g(...r))}return f(1,2)});
T('async',()=>{var z=[];(async(...r)=>{z.push(g(...r));})(1,2);return z});
// iterator patched
T('iterget',()=>{var c=0,q={get f(){c++;return g}};var x=(function(...r){return q.f(...r)})(1);return [x,c]});
var AI=Array.prototype[Symbol.iterator];
var fw=function(...r){return g(...r)};for(let i=0;i<200;i++)fw(1,2);
Array.prototype[Symbol.iterator]=function*(){yield 'p';yield this.length};
var z1=fw(1,2);Array.prototype[Symbol.iterator]=AI;log(z1.join());
var AP=Object.getPrototypeOf([][Symbol.iterator]()),nx=AP.next,cn=0;
AP.next=function(){cn++;return nx.call(this)};var z2=fw(1,2);AP.next=nx;log(z2.join()+cn);log(fw(1,2).join());
delete Array.prototype[Symbol.iterator];try{fw(1)}catch(e){log(e.name)}Array.prototype[Symbol.iterator]=AI;"#;

// Matches Node `vm.runInNewContext` output verbatim except:
// - `eval-args` is `"undefined"` in script mode (matching `vm.runInNewContext`, not CJS).
// - `eval-spread-fn` returns `"object"` per ECMAScript direct eval (`eval(...r)`).
const FWD_EXPECTED: &str = r#"ident ["u",1,2,3]
member ["o",1,2,3]
index ["o",1,2]
deep ["h",1,2]
optmem ["o",1,2]
optmem2 ["h",1,2]
optnull [null]
optnull2 [null]
optidx [null,["o",1,2]]
optcall [["o",1,2],null]
paren ["o",1,2]
parenopt ["o",1,2]
comma ["u",1,2]
new {"a":[1,2]}
chain ["u",1,2,1,2]
nest ["u",["u",1,2]]
tag 3
with-outer ["o",1,2]
with-arrow ["o",1,2]
eval-arrow 3
eval-spread 2
eval-spread-fn "object"
eval-inner [1,2]
eval-inner-fn [1,2]
eval-inner-fn2 [1,2]
eval-args "undefined"
pat1 [1,2]
pat2 2
pat3 [1,2]
pat4 [1,2]
pat5 [1,2]
pat6 [1,2]
pat7 [1,2]
pat8 "two"
pat9 [1,2]
pat10 [1,2]
pat11 [1,2]
pat12 [1,2]
pat13 [1,2]
pat14 [9,2]
pat15 [7,2]
pat16 ["z",2]
short {"r":[1,2]}
typeof "object"
tmpl "1,2"
fnbody [1,2]
assign [["u",1,2],["u",4]]
fndecl "function"
varr ["u",1,2]
blockr ["u",1,2]
catchr ["u",5]
forr ["u",6]
gen [["u",1,2],"u",1,2]
len 0
callee-r [null,null,2]
callee-r2 [[1],2,1,2]
selfname ["u",1]
derived {"a":[1,2]}
supm [[1,2],3]
priv [1,2]
noargs ["u"]
many 701
many2 RangeError
notfn TypeError
undefcallee ReferenceError
nullobj TypeError
prim "b"
math 5
reent 20
throw "1u,1,2"
two [["u",1,{"a":2}],["o",1,{"a":2}]]
calleearg [9,8,"u",1,2]
async [["u",1,2]]
iterget [[null,1],1]
u,p,2
u,1,23
u,1,2
TypeError"#;

const SL_JS: &str = r#"var log=(typeof print==='function')?print:console.log;
function T(n,f){var a;try{for(var i=0;i<120;i++)a=f(i);a=JSON.stringify(a)}catch(e){a=e.name}log(n+' '+a)}
T('0',()=>(function(){return [].slice.call(arguments)})(1,2,3));
T('1',()=>(function(){return [].slice.call(arguments,1)})(1,2,3));
T('2',()=>(function(){return [].slice.call(arguments,1,2)})(1,2,3));
for(const v of [-1,-9,0,5,1.7,-1.5,NaN,Infinity,-Infinity,null,undefined,'1','x',true,{valueOf(){return 1}},[2],-0,4294967297,-4294967297]){
 T('s'+String(v),()=>(function(){return [].slice.call(arguments,v)})(1,2,3,4));
 T('e'+String(v),()=>(function(){return [].slice.call(arguments,0,v)})(1,2,3,4));
 T('se'+String(v),()=>(function(){return [].slice.call(arguments,1,v)})(1,2,3,4));}
T('sym',()=>(function(){return [].slice.call(arguments,Symbol())})(1));
T('big',()=>(function(){return [].slice.call(arguments,1n)})(1));
T('mapped',()=>(function(a){a=9;return [].slice.call(arguments)})(1,2));
T('mapped2',()=>(function(a,b){'use strict';a=9;return [].slice.call(arguments)})(1,2));
T('mapped3',()=>(function(a){var f=()=>{a=7};f();return [].slice.call(arguments)})(1,2));
T('mapped4',()=>(function(a){a++;return [].slice.call(arguments,0)})(1,2));
T('mapped5',()=>(function(a){return [].slice.call(arguments,(a=5,0))})(1,2));
T('mapped6',()=>(function(a){[a]=[6];return [].slice.call(arguments)})(1,2));
T('mapped7',()=>(function(a){for(a of [3]);return [].slice.call(arguments)})(1,2));
T('shadow',()=>(function(){var arguments=[4];return [].slice.call(arguments)})(1,2));
T('shadow2',()=>(function(arguments){return [].slice.call(arguments)})([1,2]));
T('shadow3',()=>(function(){arguments=[4];return [].slice.call(arguments)})(1,2));
T('arrow',()=>(function(){return (()=>[].slice.call(arguments))()})(1,2));
T('len',()=>(function(){arguments.length=1;return [].slice.call(arguments)})(1,2));
T('idx',()=>(function(){arguments[0]=5;return [].slice.call(arguments)})(1,2));
T('more',()=>(function(a,b,c){return [[].slice.call(arguments),arguments.length]})(1));
T('many',()=>(function(){var x=[].slice.call(arguments);return [x.length,x[699]]}).apply(null,Array.from({length:700},(_, i)=>i)));
T('push',()=>(function(){var x=[].slice.call(arguments);x.push(4);x[7]=1;x.length=6;return x})(1,2,3));
T('grow',()=>(function(){var x=[].slice.call(arguments,3);x.push(4);x.unshift(3);return x})(1,2,3));
T('nested',()=>(function(){return [].slice.call(arguments,[].slice.call(arguments,1).length)})(1,2,3));
T('4a',()=>(function(){return [].slice.call(arguments,1,3,9)})(1,2,3));
T('gc',()=>(function(){return [].slice.call(arguments,{valueOf(){var q=[];for(var i=0;i<300;i++)q.push({i});return 0}})})({a:1},'x'+Math.PI,[1]));
T('valthrow',()=>(function(){return [].slice.call(arguments,{valueOf(){throw new RangeError}})})(1));
T('order',()=>{var l=[];(function(){return [].slice.call(arguments,{valueOf(){l.push('s');return 0}},{valueOf(){l.push('e');return 1}})})(1);return l});
T('new',()=>{function K(){this.a=[].slice.call(arguments)}return new K(1,2)});
T('proto',()=>{var x=(function(){return [].slice.call(arguments)})(1);return [Array.isArray(x),Object.getPrototypeOf(x)===Array.prototype,x instanceof Array]});
T('gen',()=>[...(function*(){yield [].slice.call(arguments)})(1,2)]);
T('ctor',()=>{class A{constructor(){this.a=[].slice.call(arguments)}}class B extends A{constructor(){super(...[].slice.call(arguments,1))}}return new B(1,2,3)});
var f=function(){return [].slice.call(arguments,1)};for(var i=0;i<200;i++)f(1,2);
var sl=Array.prototype.slice;Array.prototype.slice=function(){return 'P'+this.length+arguments.length};log(f(1,2));Array.prototype.slice=sl;log(f(1,2)+'');
var ca=Function.prototype.call;Function.prototype.call=function(a,b){return 'C'+a.length+b+(this===sl)};var r=f(1,2);Function.prototype.call=ca;log(r);log(f(1,2)+'');
sl.call=function(a,b){return 'O'+a.length+b};log(f(1,2));delete sl.call;log(f(1,2)+'');
Object.defineProperty(Array.prototype,'slice',{get(){return ()=>0},configurable:true});log(f(1,2)+'');Object.defineProperty(Array.prototype,'slice',{value:sl,writable:true,configurable:true});log(f(1,2)+'');
Object.setPrototypeOf(sl,{call(){return 'Q'}});log(f(1,2)+'');Object.setPrototypeOf(sl,Function.prototype);log(f(1,2)+'');
var h=function(){return [].slice.call(arguments,(Array.prototype.slice=()=>'late',0))};log(h(1,2)+'');Array.prototype.slice=sl;"#;

const SL_EXPECTED: &str = r#"0 [1,2,3]
1 [2,3]
2 [2]
s-1 [4]
e-1 [1,2,3]
se-1 [2,3]
s-9 [1,2,3,4]
e-9 []
se-9 []
s0 [1,2,3,4]
e0 []
se0 []
s5 []
e5 [1,2,3,4]
se5 [2,3,4]
s1.7 [2,3,4]
e1.7 [1]
se1.7 []
s-1.5 [4]
e-1.5 [1,2,3]
se-1.5 [2,3]
sNaN [1,2,3,4]
eNaN []
seNaN []
sInfinity []
eInfinity [1,2,3,4]
seInfinity [2,3,4]
s-Infinity [1,2,3,4]
e-Infinity []
se-Infinity []
snull [1,2,3,4]
enull []
senull []
sundefined [1,2,3,4]
eundefined [1,2,3,4]
seundefined [2,3,4]
s1 [2,3,4]
e1 [1]
se1 []
sx [1,2,3,4]
ex []
sex []
strue [2,3,4]
etrue [1]
setrue []
s[object Object] [2,3,4]
e[object Object] [1]
se[object Object] []
s2 [3,4]
e2 [1,2]
se2 [2]
s0 [1,2,3,4]
e0 []
se0 []
s4294967297 []
e4294967297 [1,2,3,4]
se4294967297 [2,3,4]
s-4294967297 [1,2,3,4]
e-4294967297 []
se-4294967297 []
sym TypeError
big TypeError
mapped [9,2]
mapped2 [1,2]
mapped3 [7,2]
mapped4 [2,2]
mapped5 [5,2]
mapped6 [6,2]
mapped7 [3,2]
shadow [4]
shadow2 [1,2]
shadow3 [4]
arrow [1,2]
len [1]
idx [5,2]
more [[1],1]
many [700,699]
push [1,2,3,4,null,null]
grow [3,4]
nested [3]
4a [2,3]
gc [{"a":1},"x3.141592653589793",[1]]
valthrow RangeError
order ["s","e"]
new {"a":[1,2]}
proto [true,true,true]
gen [[1,2]]
ctor {"a":[2,3]}
P21
2
C21true
2
O21
2
0
2
Q
2
1,2"#;

const HOP_JS: &str = r#"var log=(typeof print==='function')?print:console.log;
var H=Object.prototype.hasOwnProperty;var S=Symbol('s');
class C{constructor(){this.x=1}get acc(){return 1}static st(){}}
function mk(){var d={};for(var i=0;i<100;i++)d['k'+i]=i;delete d.k5;var ac={get g(){return 1},set s(v){}};
var fr=Object.freeze({a:1,x:undefined});var pr=Object.create({a:1,x:2});
return {plain:{a:1,x:2},empty:{},dict:d,acc:ac,frozen:fr,inh:pr,nul:Object.create(null),arr:[1,2,3],arrx:Object.assign([1],{x:1,a:2}),fn:function(a,b){},arrow:()=>1,cls:C,inst:new C,str:new String('abc'),prim:'abc',num:5,bool:true,args:(function(){return arguments})(1,2),re:/a/g,date:new Date(0),map:new Map([['a',1]]),ta:new Uint8Array(3),err:new Error('m'),err2:new Error(),
proxy:new Proxy({a:1},{getOwnPropertyDescriptor(t,k){return k==='x'?undefined:Reflect.getOwnPropertyDescriptor(t,k)}}),proxy2:new Proxy({a:1},{}),glob:globalThis,math:Math,bound:function(){}.bind(null),oproto:Object.prototype,und:undefined,nl:null,native:Math.max,json:JSON,ref:Reflect,prom:Promise.resolve(1),sym:Symbol.iterator,big:1n,inhfn:Object.create(function(){}),gen:function*(){}}}
var O=mk();var K=['a','x','length','name','prototype','message','stack2','k3','k5','0','1','3','-1','1.5','lastIndex','g','s','acc','st','constructor','toString','hasOwnProperty','__proto__','PI','size','callee','H',S,0,1,2,7,-1,1.5,null,undefined,true,'max','undefined','abc'];
O.plain[S]=1;
function c1(o,k){return H.call(o,k)}
function c2(o,k){return Object.prototype.hasOwnProperty.call(o,k)}
function c3(o,k){return o.hasOwnProperty(k)}
function c4(o,k){return ({}).hasOwnProperty.call(o,k)}
function c5(o,k){var n=0;for(var i=0;i<3;i++)n+=H.call(o,k)?1:0;return n}
function c6(o,k){return Object.hasOwn(o,k)}
var fs=[c1,c2,c3,c4,c5,c6];
for(var w=0;w<3;w++)for(var n in O){var out='';for(var f of fs){for(var k of K){var v;for(var i=0;i<6;i++){try{v=f(O[n],k);v=v===true?1:v===false?0:v}catch(e){v=e.name[0]}}out+=v}out+=' '}if(w==2)log(n+' '+out)}
// changes over time
function ch(o,k){return H.call(o,k)}
var r='';for(var i=0;i<400;i++){var o={a:1};var s='';s+=+ch(o,'q');o.q=1;s+=+ch(o,'q');delete o.q;s+=+ch(o,'q');Object.defineProperty(o,'q',{get(){return 1},configurable:true});s+=+ch(o,'q');delete o.q;s+=+ch(o,'q');o.q=undefined;s+=+ch(o,'q');Object.freeze(o);s+=+ch(o,'z');if(r!==s){log(i+' '+s);r=s}}
// patch
function pt(o,k){return o.hasOwnProperty(k)}for(var i=0;i<300;i++)pt(O.plain,'a');
Object.prototype.hasOwnProperty=function(k){return 'P'+k};log(pt(O.plain,'a'),c2(O.plain,'a'),c1(O.plain,'a'));Object.prototype.hasOwnProperty=H;log(pt(O.plain,'a'),c2(O.plain,'a'));
var ca=Function.prototype.call;Function.prototype.call=function(a,k){return 'C'+k};var z=c1(O.plain,'a')+c2(O.plain,'x');Function.prototype.call=ca;log(z);
H.call=function(a,k){return 'H'+k};log(c1(O.plain,'a'),c2(O.plain,'a'));delete H.call;log(c1(O.plain,'a'),c2(O.plain,'zz'));
var own={hasOwnProperty:function(k){return 'own'+k},a:1};log(pt(own,'a'),c1(own,'a'));
var tk={toString(){return 'a'}};var tt=0;for(var i=0;i<200;i++)tt+=c1(O.plain,tk);log(tt);
var ke={toString(){throw new RangeError}};for(var i=0;i<200;i++)try{c1(O.plain,ke)}catch(e){tt=e.name}log(tt);
var cs='';for(var i=0;i<200;i++)cs=[c1(O.plain,'a'+''),c1(O.dict,'k'+(i%100)),c1(O.arr,''+(i%5)),c1(O.plain,('xa').slice(1))].join();log(cs);"#;

const HOP_EXPECTED: &str = "plain 1100000000000000000000000001000000000000 1100000000000000000000000001000000000000 1100000000000000000000000001000000000000 1100000000000000000000000001000000000000 3300000000000000000000000003000000000000 1100000000000000000000000001000000000000 \n\
empty 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 \n\
dict 0000000100000000000000000000000000000000 0000000100000000000000000000000000000000 0000000100000000000000000000000000000000 0000000100000000000000000000000000000000 0000000300000000000000000000000000000000 0000000100000000000000000000000000000000 \n\
acc 0000000000000001100000000000000000000000 0000000000000001100000000000000000000000 0000000000000001100000000000000000000000 0000000000000001100000000000000000000000 0000000000000003300000000000000000000000 0000000000000001100000000000000000000000 \n\
frozen 1100000000000000000000000000000000000000 1100000000000000000000000000000000000000 1100000000000000000000000000000000000000 1100000000000000000000000000000000000000 3300000000000000000000000000000000000000 1100000000000000000000000000000000000000 \n\
inh 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 \n\
nul 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 \n\
arr 0010000001100000000000000000111000000000 0010000001100000000000000000111000000000 0010000001100000000000000000111000000000 0010000001100000000000000000111000000000 0030000003300000000000000000333000000000 0010000001100000000000000000111000000000 \n\
arrx 1110000001000000000000000000100000000000 1110000001000000000000000000100000000000 1110000001000000000000000000100000000000 1110000001000000000000000000100000000000 3330000003000000000000000000300000000000 1110000001000000000000000000100000000000 \n\
fn 0011100000000000000000000000000000000000 0011100000000000000000000000000000000000 0011100000000000000000000000000000000000 0011100000000000000000000000000000000000 0033300000000000000000000000000000000000 0011100000000000000000000000000000000000 \n\
arrow 0011000000000000000000000000000000000000 0011000000000000000000000000000000000000 0011000000000000000000000000000000000000 0011000000000000000000000000000000000000 0033000000000000000000000000000000000000 0011000000000000000000000000000000000000 \n\
cls 0011100000000000001000000000000000000000 0011100000000000001000000000000000000000 0011100000000000001000000000000000000000 0011100000000000001000000000000000000000 0033300000000000003000000000000000000000 0011100000000000001000000000000000000000 \n\
inst 0100000000000000000000000000000000000000 0100000000000000000000000000000000000000 0100000000000000000000000000000000000000 0100000000000000000000000000000000000000 0300000000000000000000000000000000000000 0100000000000000000000000000000000000000 \n\
str 0010000001100000000000000000111000000000 0010000001100000000000000000111000000000 0010000001100000000000000000111000000000 0010000001100000000000000000111000000000 0030000003300000000000000000333000000000 0010000001100000000000000000111000000000 \n\
prim 0010000001100000000000000000111000000000 0010000001100000000000000000111000000000 0010000001100000000000000000111000000000 0010000001100000000000000000111000000000 0030000003300000000000000000333000000000 0010000001100000000000000000111000000000 \n\
num 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 \n\
bool 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 \n\
args 0010000001100000000000000100110000000000 0010000001100000000000000100110000000000 0010000001100000000000000100110000000000 0010000001100000000000000100110000000000 0030000003300000000000000300330000000000 0010000001100000000000000100110000000000 \n\
re 0000000000000010000000000000000000000000 0000000000000010000000000000000000000000 0000000000000010000000000000000000000000 0000000000000010000000000000000000000000 0000000000000030000000000000000000000000 0000000000000010000000000000000000000000 \n\
date 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 \n\
map 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 \n\
ta 0000000001100000000000000000111000000000 0000000001100000000000000000111000000000 0000000001100000000000000000111000000000 0000000001100000000000000000111000000000 0000000003300000000000000000333000000000 0000000001100000000000000000111000000000 \n\
err 0000010000000000000000000000000000000000 0000010000000000000000000000000000000000 0000010000000000000000000000000000000000 0000010000000000000000000000000000000000 0000030000000000000000000000000000000000 0000010000000000000000000000000000000000 \n\
err2 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 \n\
proxy 1000000000000000000000000000000000000000 1000000000000000000000000000000000000000 1000000000000000000000000000000000000000 1000000000000000000000000000000000000000 3000000000000000000000000000000000000000 1000000000000000000000000000000000000000 \n\
proxy2 1000000000000000000000000000000000000000 1000000000000000000000000000000000000000 1000000000000000000000000000000000000000 1000000000000000000000000000000000000000 3000000000000000000000000000000000000000 1000000000000000000000000000000000000000 \n\
glob 0000000000000000100000000010000000010010 0000000000000000100000000010000000010010 0000000000000000100000000010000000010010 0000000000000000100000000010000000010010 0000000000000000300000000030000000030030 0000000000000000100000000010000000010010 \n\
math 0000000000000000000000010000000000000100 0000000000000000000000010000000000000100 0000000000000000000000010000000000000100 0000000000000000000000010000000000000100 0000000000000000000000030000000000000300 0000000000000000000000010000000000000100 \n\
bound 0011000000000000000000000000000000000000 0011000000000000000000000000000000000000 0011000000000000000000000000000000000000 0011000000000000000000000000000000000000 0033000000000000000000000000000000000000 0011000000000000000000000000000000000000 \n\
oproto 0000000000000000000111100000000000000000 0000000000000000000111100000000000000000 0000000000000000000111100000000000000000 0000000000000000000111100000000000000000 0000000000000000000333300000000000000000 0000000000000000000111100000000000000000 \n\
und TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT \n\
nl TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT \n\
native 0011000000000000000000000000000000000000 0011000000000000000000000000000000000000 0011000000000000000000000000000000000000 0011000000000000000000000000000000000000 0033000000000000000000000000000000000000 0011000000000000000000000000000000000000 \n\
json 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 \n\
ref 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 \n\
prom 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 \n\
sym 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 \n\
big 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 \n\
inhfn 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 \n\
gen 0011100000000000000000000000000000000000 0011100000000000000000000000000000000000 0011100000000000000000000000000000000000 0011100000000000000000000000000000000000 0033300000000000000000000000000000000000 0011100000000000000000000000000000000000 \n\
0 0101010\n\
Pa Pa true\n\
true true\n\
CaCx\n\
Ha Ha\n\
true false\n\
owna true\n\
200\n\
RangeError\n\
true,true,false,true";

const OPS_JS: &str = r#"var log=(typeof print==='function')?print:console.log;
function T(n,f){var a;try{for(var i=0;i<150;i++)a=f(i);a=JSON.stringify(a)}catch(e){a=e.name+':'+e.message.length*0}log(n+' '+a)}
function P(x,y){this.x=x;this.y=y}function R(){return {r:1}}function Rp(){this.k=1;return 5}
class A{constructor(a){this.a=a;this.nt=new.target.name}}class B extends A{f=2;constructor(...q){super(q[0]);this.b=q}}
T('new1',()=>new P(1,2));T('new2',()=>[new R,new Rp]);T('new3',()=>new B(1,2));
T('new4',()=>{try{new (()=>1)}catch(e){return e.name}});T('new5',()=>{try{new Math.max}catch(e){return e.name}});T('new6',()=>{try{A()}catch(e){return e.name}});
T('new7',()=>{var f=()=>x;var x=new P(f,1);return [f()===x,x.y]});
T('new8',()=>{var a;var f=()=>a;a=new P(1,f);return a.y()===a});
T('new9',()=>{try{new P(1,(()=>{throw 3})())}catch(e){return e}finally{}});
T('newthrow',()=>{function Q(){throw {q:1}}var z=4;try{z=new Q()}catch(e){return [e,z]}});
T('newmany',()=>{function Q(){this.n=arguments.length;this.l=arguments[29]}return new Q(1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30)});
T('newnat',()=>[new Array(3).length,new Array(1,2),new Map([[1,2]]).size,new Date(5).getTime(),new String('a').length,new Set([1,1]).size,new Error('z').message]);
T('newb',()=>{var Bp=P.bind(null,7);return new Bp(8)});T('newpx',()=>{var c=0;var X=new Proxy(P,{construct(t,a,n){c++;return Reflect.construct(t,a,n)}});return [new X(1,2),c]});
T('spr1',()=>({...{a:1,b:2},c:3}));T('spr2',()=>({a:0,...null,...undefined,...'hi',...[5,6],...5}));
T('spr3',()=>{var c=0;var o={get x(){c++;return c},y:2};return [{...o},c]});
T('spr4',()=>{var o={...{get z(){throw new TypeError}}}});T('spr5',()=>({...{a:1},a:2,...{a:3},__proto__:null}));
T('spr6',()=>{var a={q:1};var f=()=>a;a={...a,w:2};return f()});T('spr7',()=>{var s=Symbol();return {...{[s]:1}}[s]});
T('spr8',()=>({...new Proxy({a:1,b:2},{ownKeys(){return ['b','a']}})}));T('spr9',()=>{let {a,...r}={a:1,b:2,c:3};return {...r,a}});
T('spr10',()=>{var o={};for(var i=0;i<70;i++)o['k'+i]=i;var z={...o};return Object.keys(z).length+z.k69});
T('forin1',()=>{var s='';for(var k in {a:1,b:2,2:1,1:1})s+=k;return s});
T('forin2',()=>{var o={a:1,b:2,c:3},s='';for(var k in o){s+=k;delete o.b;o.d=1}return s});
T('forin3',()=>{var s='';for(var k in Object.create({p:1,a:2},{a:{value:1,enumerable:false},q:{value:1,enumerable:true}}))s+=k;return s});
T('forin4',()=>{var s='';for(var i of [{a:1},{b:1,c:2},[1,2],'xy',null,undefined,5])for(var k in i)s+=k;return s});
T('forin5',()=>{var s='',o={a:1,b:2};for(var k in o)for(var j in o)s+=k+j;return s});
T('forin6',()=>{var f=[];for(let k in {a:1,b:2})f.push(()=>k);return f.map(g=>g())});
T('forin7',()=>{var o={a:1,b:2,c:3},s='';for(var k in o){if(k==='b')continue;try{if(k==='c')break;s+=k}finally{s+='f'}}return s});
T('forin8',()=>{var s='';try{for(var k in new Proxy({},{ownKeys(){throw new RangeError}}))s+=k}catch(e){s+=e.name}for(var k in {z:1})s+=k;return s});
T('forin9',()=>{var o={},n=0;for(var i=0;i<90;i++)o['k'+i]=1;for(var k in o){n++;if(n==3)for(var i=50;i<60;i++)delete o['k'+i]}return n});
T('keys',()=>Object.keys({a:1,b:2}).concat(Object.values({c:3}),Object.entries({d:4})));
T('keysgetter',()=>{var t='';var o={a:1,get b(){delete this.c;return 2},c:3};for(var k in o)t+=k+o[k];return t});
var cache={};for(var i=0;i<500;i++)cache['id'+i]=i;function gi(k){return cache[k]}var sum=0;for(var i=0;i<5000;i++)sum+=gi('id'+(i%500));log(sum);cache.id7=undefined;delete cache.id8;Object.defineProperty(cache,'id9',{get(){return 'G'}});cache.__proto__={id8:'pr'};log([gi('id7'),gi('id8'),gi('id9'),gi('nope'),gi('toString')===Object.prototype.toString].join());
var gg=0;globalThis.zz1=5;function gx(o,k){return o[k]}for(var i=0;i<300;i++)gg+=gx(globalThis,'zz1');zz1=6;log(gg,gx(globalThis,'zz1'),gx([1,2],'length'),gx('abc','length'));"#;

const OPS_EXPECTED: &str = r#"new1 {"x":1,"y":2}
new2 [{"r":1},{"k":1}]
new3 {"a":1,"nt":"B","f":2,"b":[1,2]}
new4 "TypeError"
new5 "TypeError"
new6 "TypeError"
new7 [true,1]
new8 true
new9 3
newthrow [{"q":1},4]
newmany {"n":30,"l":30}
newnat [3,[1,2],1,5,1,1,"z"]
newb {"x":7,"y":8}
newpx [{"x":1,"y":2},1]
spr1 {"a":1,"b":2,"c":3}
spr2 {"0":5,"1":6,"a":0}
spr3 [{"x":1,"y":2},1]
spr4 TypeError:0
spr5 {"a":3}
spr6 {"q":1,"w":2}
spr7 1
spr8 {"b":2,"a":1}
spr9 {"b":2,"c":3,"a":1}
spr10 139
forin1 "12ab"
forin2 "ac"
forin3 "qp"
forin4 "abc0101"
forin5 "aaabbabb"
forin6 ["a","b"]
forin7 "aff"
forin8 "RangeErrorz"
forin9 80
keys ["a","b",3,["d",4]]
keysgetter "a1b2"
1247500
,pr,G,,true
1500 6 2 3"#;

const PROPERTIES_JS: &str = r#"var log=(typeof print==="function")?print:console.log;
class Z{static ['a'+1]=()=>1;['b'+1]=function(){};static [Symbol('d')]=()=>3}
log(Z.a1.name,new Z().b1.name);
log(Object.hasOwn(new Map,'size'),Object.hasOwn(new Uint8Array(2),'length'),Object.hasOwn(new Error('m'),'name'));
var o={id:1,g(){return this===o}};log((o?.g)(),(o?.['g'])());"#;

const PROPERTIES_EXPECTED: &str = "a1 b1\nfalse false false\ntrue true";

const SUPER_NESTED_ARROW_JS: &str = r#"var log=(typeof print==="function")?print:console.log;
class B{constructor(...a){this.n=a.length}}
class K1 extends B{constructor(){(()=>(()=>super())())()}}
class K2 extends B{constructor(){(()=>{let f=()=>super(1);f()})();}}
class K3 extends B{constructor(){(()=>{(()=>{(()=>super(1,2,3))()})()})()}}
for(const K of [K1,K2,K3]){var a;try{for(var i=0;i<300;i++)a=JSON.stringify(new K)}catch(e){a=i+String(e)}log(K.name,a)}"#;

const SUPER_NESTED_ARROW_EXPECTED: &str = "K1 {\"n\":0}\nK2 {\"n\":1}\nK3 {\"n\":3}";

const FREED_JS: &str = r#"var log=(typeof print==='function')?print:console.log;
var H=Object.prototype.hasOwnProperty;var S=Symbol('s');
class C{constructor(){this.x=1}get acc(){return 1}static st(){}}
function mk(){var d={};for(var i=0;i<100;i++)d['k'+i]=i;delete d.k5;var ac={get g(){return 1},set s(v){}};
var fr=Object.freeze({a:1,x:undefined});var pr=Object.create({a:1,x:2});
return {plain:{a:1,x:2},empty:{},dict:d,acc:ac,frozen:fr,inh:pr,nul:Object.create(null),arr:[1,2,3],arrx:Object.assign([1],{x:1,a:2}),fn:function(a,b){},arrow:()=>1,cls:C,inst:new C,str:new String('abc'),prim:'abc',num:5,bool:true,args:(function(){return arguments})(1,2),re:/a/g,date:new Date(0),map:new Map([['a',1]]),ta:new Uint8Array(3),err:new Error('m'),err2:new Error(),
proxy:new Proxy({a:1},{getOwnPropertyDescriptor(t,k){return k==='x'?undefined:Reflect.getOwnPropertyDescriptor(t,k)}}),proxy2:new Proxy({a:1},{}),glob:globalThis,math:Math,bound:function(){}.bind(null),oproto:Object.prototype,und:undefined,nl:null,native:Math.max,json:JSON,ref:Reflect,prom:Promise.resolve(1),sym:Symbol.iterator,big:1n,inhfn:Object.create(function(){}),gen:function*(){}}}
var O=mk();var K=['a','x','length','name','prototype','message','stack2','k3','k5','0','1','3','-1','1.5','lastIndex','g','s','acc','st','constructor','toString','hasOwnProperty','__proto__','PI','size','callee','H',S,0,1,2,7,-1,1.5,null,undefined,true,'max','undefined','abc'];
O.plain[S]=1;var OO=O;O={};for(var q of ["empty","dict","acc","frozen","inh","arr","arrx","fn","arrow","cls","inst","str","prim","num","bool","args","re","date","map","ta","err","err2","math","bound","oproto","und","nl","ref","prom","sym","gen"])O[q]=OO[q];K=K.filter((_, i)=>[3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39].includes(i));
function c1(o,k){return H.call(o,k)}
function c2(o,k){return Object.prototype.hasOwnProperty.call(o,k)}
function c3(o,k){return o.hasOwnProperty(k)}
function c4(o,k){return ({}).hasOwnProperty.call(o,k)}
function c5(o,k){var n=0;for(var i=0;i<3;i++)n+=H.call(o,k)?1:0;return n}
function c6(o,k){return Object.hasOwn(o,k)}
var fs=[c2,c3,c4,c5];
for(var w=0;w<3;w++)for(var n in O){var out='';for(var f of fs){for(var k of K){var v;for(var i=0;i<6;i++){try{v=f(O[n],k);v=v===true?1:v===false?0:v}catch(e){v=e.name[0]}}out+=v}out+=' '}}"#;

const FREED_NOOPT_JS: &str = r#"var log=(typeof print==='function')?print:console.log;
var H=Object.prototype.hasOwnProperty;var S=Symbol('s');
class C{constructor(){this.x=1}get acc(){return 1}static st(){}}
function mk(){var d={};for(var i=0;i<100;i++)d['k'+i]=i;delete d.k5;var ac={get g(){return 1},set s(v){}};
var fr=Object.freeze({a:1,x:undefined});var pr=Object.create({a:1,x:2});
return {plain:{a:1,x:2},empty:{},dict:d,acc:ac,frozen:fr,inh:pr,nul:Object.create(null),arr:[1,2,3],arrx:Object.assign([1],{x:1,a:2}),fn:function(a,b){},arrow:()=>1,cls:C,inst:new C,str:new String('abc'),prim:'abc',num:5,bool:true,args:(function(){return arguments})(1,2),re:/a/g,date:new Date(0),map:new Map([['a',1]]),ta:new Uint8Array(3),err:new Error('m'),err2:new Error(),
proxy:new Proxy({a:1},{getOwnPropertyDescriptor(t,k){return k==='x'?undefined:Reflect.getOwnPropertyDescriptor(t,k)}}),proxy2:new Proxy({a:1},{}),glob:globalThis,math:Math,bound:function(){}.bind(null),oproto:Object.prototype,und:undefined,nl:null,native:Math.max,json:JSON,ref:Reflect,prom:Promise.resolve(1),sym:Symbol.iterator,big:1n,inhfn:Object.create(function(){}),gen:function*(){}}}
var O=mk();var K=['a','x','length','name','prototype','message','stack2','k3','k5','0','1','3','-1','1.5','lastIndex','g','s','acc','st','constructor','toString','hasOwnProperty','__proto__','PI','size','callee','H',S,0,1,2,7,-1,1.5,null,undefined,true,'max','undefined','abc'];
O.plain[S]=1;
function c1(o,k){return H.call(o,k)}
function c2(o,k){return Object.prototype.hasOwnProperty.call(o,k)}
function c3(o,k){return o.hasOwnProperty(k)}
function c4(o,k){return ({}).hasOwnProperty.call(o,k)}
function c5(o,k){var n=0;for(var i=0;i<3;i++)n+=H.call(o,k)?1:0;return n}
function c6(o,k){return Object.hasOwn(o,k)}
var fs=[c1,c2,c3,c4,c5,c6];
for(var w=0;w<3;w++)for(var n in O){var out='';for(var f of fs){for(var k of K){var v;for(var i=0;i<6;i++){try{v=f(O[n],k);v=v===true?1:v===false?0:v}catch(e){v=e.name[0]}}out+=v}out+=' '}if(w==2)log(n+' '+out)}"#;

const FREED_NOOPT_EXPECTED: &str = "plain 1100000000000000000000000001000000000000 1100000000000000000000000001000000000000 1100000000000000000000000001000000000000 1100000000000000000000000001000000000000 3300000000000000000000000003000000000000 1100000000000000000000000001000000000000 \n\
empty 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 \n\
dict 0000000100000000000000000000000000000000 0000000100000000000000000000000000000000 0000000100000000000000000000000000000000 0000000100000000000000000000000000000000 0000000300000000000000000000000000000000 0000000100000000000000000000000000000000 \n\
acc 0000000000000001100000000000000000000000 0000000000000001100000000000000000000000 0000000000000001100000000000000000000000 0000000000000001100000000000000000000000 0000000000000003300000000000000000000000 0000000000000001100000000000000000000000 \n\
frozen 1100000000000000000000000000000000000000 1100000000000000000000000000000000000000 1100000000000000000000000000000000000000 1100000000000000000000000000000000000000 3300000000000000000000000000000000000000 1100000000000000000000000000000000000000 \n\
inh 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 \n\
nul 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 \n\
arr 0010000001100000000000000000111000000000 0010000001100000000000000000111000000000 0010000001100000000000000000111000000000 0010000001100000000000000000111000000000 0030000003300000000000000000333000000000 0010000001100000000000000000111000000000 \n\
arrx 1110000001000000000000000000100000000000 1110000001000000000000000000100000000000 1110000001000000000000000000100000000000 1110000001000000000000000000100000000000 3330000003000000000000000000300000000000 1110000001000000000000000000100000000000 \n\
fn 0011100000000000000000000000000000000000 0011100000000000000000000000000000000000 0011100000000000000000000000000000000000 0011100000000000000000000000000000000000 0033300000000000000000000000000000000000 0011100000000000000000000000000000000000 \n\
arrow 0011000000000000000000000000000000000000 0011000000000000000000000000000000000000 0011000000000000000000000000000000000000 0011000000000000000000000000000000000000 0033000000000000000000000000000000000000 0011000000000000000000000000000000000000 \n\
cls 0011100000000000001000000000000000000000 0011100000000000001000000000000000000000 0011100000000000001000000000000000000000 0011100000000000001000000000000000000000 0033300000000000003000000000000000000000 0011100000000000001000000000000000000000 \n\
inst 0100000000000000000000000000000000000000 0100000000000000000000000000000000000000 0100000000000000000000000000000000000000 0100000000000000000000000000000000000000 0300000000000000000000000000000000000000 0100000000000000000000000000000000000000 \n\
str 0010000001100000000000000000111000000000 0010000001100000000000000000111000000000 0010000001100000000000000000111000000000 0010000001100000000000000000111000000000 0030000003300000000000000000333000000000 0010000001100000000000000000111000000000 \n\
prim 0010000001100000000000000000111000000000 0010000001100000000000000000111000000000 0010000001100000000000000000111000000000 0010000001100000000000000000111000000000 0030000003300000000000000000333000000000 0010000001100000000000000000111000000000 \n\
num 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 \n\
bool 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 \n\
args 0010000001100000000000000100110000000000 0010000001100000000000000100110000000000 0010000001100000000000000100110000000000 0010000001100000000000000100110000000000 0030000003300000000000000300330000000000 0010000001100000000000000100110000000000 \n\
re 0000000000000010000000000000000000000000 0000000000000010000000000000000000000000 0000000000000010000000000000000000000000 0000000000000010000000000000000000000000 0000000000000030000000000000000000000000 0000000000000010000000000000000000000000 \n\
date 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 \n\
map 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 \n\
ta 0000000001100000000000000000111000000000 0000000001100000000000000000111000000000 0000000001100000000000000000111000000000 0000000001100000000000000000111000000000 0000000003300000000000000000333000000000 0000000001100000000000000000111000000000 \n\
err 0000010000000000000000000000000000000000 0000010000000000000000000000000000000000 0000010000000000000000000000000000000000 0000010000000000000000000000000000000000 0000030000000000000000000000000000000000 0000010000000000000000000000000000000000 \n\
err2 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 \n\
proxy 1000000000000000000000000000000000000000 1000000000000000000000000000000000000000 1000000000000000000000000000000000000000 1000000000000000000000000000000000000000 3000000000000000000000000000000000000000 1000000000000000000000000000000000000000 \n\
proxy2 1000000000000000000000000000000000000000 1000000000000000000000000000000000000000 1000000000000000000000000000000000000000 1000000000000000000000000000000000000000 3000000000000000000000000000000000000000 1000000000000000000000000000000000000000 \n\
glob 0000000000000000000000000010000000010010 0000000000000000000000000010000000010010 0000000000000000000000000010000000010010 0000000000000000000000000010000000010010 0000000000000000000000000030000000030030 0000000000000000000000000010000000010010 \n\
math 0000000000000000000000010000000000000100 0000000000000000000000010000000000000100 0000000000000000000000010000000000000100 0000000000000000000000010000000000000100 0000000000000000000000030000000000000300 0000000000000000000000010000000000000100 \n\
bound 0011000000000000000000000000000000000000 0011000000000000000000000000000000000000 0011000000000000000000000000000000000000 0011000000000000000000000000000000000000 0033000000000000000000000000000000000000 0011000000000000000000000000000000000000 \n\
oproto 0000000000000000000111100000000000000000 0000000000000000000111100000000000000000 0000000000000000000111100000000000000000 0000000000000000000111100000000000000000 0000000000000000000333300000000000000000 0000000000000000000111100000000000000000 \n\
und TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT \n\
nl TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT \n\
native 0011000000000000000000000000000000000000 0011000000000000000000000000000000000000 0011000000000000000000000000000000000000 0011000000000000000000000000000000000000 0033000000000000000000000000000000000000 0011000000000000000000000000000000000000 \n\
json 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 \n\
ref 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 \n\
prom 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 \n\
sym 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 \n\
big 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 \n\
inhfn 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 0000000000000000000000000000000000000000 \n\
gen 0011100000000000000000000000000000000000 0011100000000000000000000000000000000000 0011100000000000000000000000000000000000 0011100000000000000000000000000000000000 0033300000000000000000000000000000000000 0011100000000000000000000000000000000000 ";

const BIG_JS: &str = r#"var log=(typeof print==='function')?print:console.log;
function n(){return arguments.length}function m(...r){return r.length}function s(){return [].slice.call(arguments).length}function f(...r){return n(...r)}function ap(){return n.apply(this,arguments)}function last(){return arguments[arguments.length-1]}
for(var c of [65534,65535,65536,65537,66000]){var a=Array(c).fill(0);a[c-1]='L';var o=[c];for(var g of [n,m,s,f,ap,last]){try{o.push(g.apply(null,a))}catch(e){o.push(e.name)}}log(o.join())}"#;

#[test]
fn fwd_matches_expected_across_modes() {
    for mode in Mode::ALL {
        let actual = run_and_capture(mode, FWD_JS);
        assert_matches_expected(mode, "fwd.js", &actual, FWD_EXPECTED);
    }
}

#[test]
fn sl_matches_node_across_modes() {
    for mode in Mode::ALL {
        let actual = run_and_capture(mode, SL_JS);
        assert_matches_expected(mode, "sl.js", &actual, SL_EXPECTED);
    }
}

#[test]
fn hop_matches_node_across_modes() {
    for mode in Mode::ALL {
        let actual = run_and_capture(mode, HOP_JS);
        assert_matches_expected(mode, "hop.js", &actual, HOP_EXPECTED);
    }
}

#[test]
fn ops_matches_node_across_modes() {
    for mode in Mode::ALL {
        let actual = run_and_capture(mode, OPS_JS);
        assert_matches_expected(mode, "ops.js", &actual, OPS_EXPECTED);
    }
}

#[test]
fn properties_matches_node_across_modes() {
    for mode in Mode::ALL {
        let actual = run_and_capture(mode, PROPERTIES_JS);
        assert_matches_expected(mode, "properties.js", &actual, PROPERTIES_EXPECTED);
    }
}

#[test]
fn super_nested_arrow_matches_node_across_modes() {
    for mode in Mode::ALL {
        let actual = run_and_capture(mode, SUPER_NESTED_ARROW_JS);
        assert_matches_expected(
            mode,
            "super-nested-arrow.js",
            &actual,
            SUPER_NESTED_ARROW_EXPECTED,
        );
    }
}

#[test]
fn freed_noopt_matches_node_across_modes() {
    for mode in Mode::ALL {
        let actual = run_and_capture(mode, FREED_NOOPT_JS);
        assert_matches_expected(mode, "freed-noopt.js", &actual, FREED_NOOPT_EXPECTED);
    }
}

#[test]
fn freed_survives_gc_layouts_across_modes() {
    const PADS: [usize; 8] = [0, 2, 6, 10, 13, 18, 20, 21];
    for mode in Mode::ALL {
        for p in PADS {
            let n = p * 37;
            let source =
                format!("var PAD=[];for(var pi=0;pi<{n};pi++)PAD.push('p'+pi);\n{FREED_JS}");
            let actual = run_and_capture(mode, &source);
            assert_eq!(
                actual, "",
                "[{mode:?}] freed.js with PAD={p} (N={n}) produced unexpected output"
            );
        }
    }
}

#[test]
fn big_apply_never_drops_values_across_modes() {
    const COUNTS: [&str; 5] = ["65534", "65535", "65536", "65537", "66000"];
    for mode in Mode::ALL {
        let actual = run_and_capture(mode, BIG_JS);
        let lines: Vec<&str> = actual.lines().collect();
        assert_eq!(
            lines.len(),
            COUNTS.len(),
            "[{mode:?}] big.js expected {} lines, got {}: {actual:?}",
            COUNTS.len(),
            lines.len()
        );
        for (line, &expected_count) in lines.iter().zip(&COUNTS) {
            let fields: Vec<&str> = line.split(',').collect();
            assert_eq!(
                fields.len(),
                7,
                "[{mode:?}] big.js line for {expected_count} expected 7 fields: {line:?}"
            );
            assert_eq!(
                fields[0], expected_count,
                "[{mode:?}] big.js count mismatch: {line:?}"
            );
            let must_preserve = matches!(expected_count, "65534" | "65535");
            for (idx, &field) in fields[1..=5].iter().enumerate() {
                if must_preserve {
                    assert_eq!(
                        field, expected_count,
                        "[{mode:?}] big.js ({expected_count}) fn[{idx}] dropped value: {line:?}"
                    );
                } else {
                    assert!(
                        field == expected_count || field == "RangeError",
                        "[{mode:?}] big.js ({expected_count}) fn[{idx}] silently dropped value ({field:?}): {line:?}"
                    );
                }
            }
            let last = fields[6];
            if must_preserve {
                assert_eq!(
                    last, "L",
                    "[{mode:?}] big.js ({expected_count}) last() dropped value: {line:?}"
                );
            } else {
                assert!(
                    last == "L" || last == "RangeError",
                    "[{mode:?}] big.js ({expected_count}) last() silently dropped value ({last:?}): {line:?}"
                );
            }
        }
    }
}
