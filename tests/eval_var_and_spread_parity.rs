//! Parity tests comparing `ecmar` against Node.js across interpreter and JIT tiers
//! for direct `eval` `var`/function scoping (including `with` and generators/async)
//! and rest/spread/`arguments` fast paths.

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

fn run_and_capture(mode: Mode, source: &str, drain_microtasks: bool) -> String {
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
    if drain_microtasks {
        realm.drain_microtasks().expect("drain_microtasks failed");
    }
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
        "{name} output mismatch in mode {mode:?}"
    );
}

const EVAL_VAR_JS: &str = r#"var T={
basic(){eval("var x=1");return [x,typeof globalThis.x]},
fn(){eval("function h(){return this===undefined||this===globalThis}");return [h(),typeof globalThis.h,typeof h]},
del(){eval("var x=1");var a=delete x;return [a,typeof x]},
del2(){var y=1;eval("var y=2");return [delete y,y]},
shadow(){var x=1;(function(){eval("var x=2");x=3})();return x},
closure(){eval("var c=1");var f=()=>++c;f();return [f(),c]},
before(){var f=()=>typeof late;var a=f();eval("var late=5");return [a,f(),late]},
arrow(){var g=()=>{eval("var q=1");return q};return [g(),typeof q]},
arrowArgs(){return (()=>{eval("var arguments=7");return arguments})()},
param(a=eval("var p=5"),b=p,c=()=>p){return [b,c(),typeof p]},
params2(){function f(a=eval("var z=1;2"),b=()=>z){var z=9;return [a,b(),z]}return f()},
args(){return (function(a){eval("var a");return a})(4)},
argsSet(){return (function(a){eval("var a=6");return [a,arguments[0]]})(4)},
letConf(){try{let k=1;eval("var k=2");return k}catch(e){return e.name}},
letConf2(){try{{let k=1;{eval("var k=2")}}}catch(e){return e.name}},
catchP(){try{throw 1}catch(e){eval("var e=2");return e}},
catchP2(){try{throw 1}catch({e}){try{eval("var e=2");return 'no'}catch(x){return x.name}}},
withIn(){var o={x:1};with(o){eval("var x=2")}return [o.x,x]},
withOut(){eval("var w=3");with({w:4}){var a=w;}return [a,w]},
withFn(){var o={m:1,f(){return this===o}};with(o){eval("function g2(){return this}");return [f(),g2()===globalThis]}},
nested(){eval("eval('var n=1');var m=n+1");return [n,m,typeof globalThis.n]},
nestedFn(){eval("var a1=1;var f=function(){eval('var a1=2');return a1}");return [f(),a1]},
strict(){return (function(){'use strict';eval("var s=1");return typeof s})()},
strictIn(){eval("'use strict';var s=1");return typeof s},
indirect(){(0,eval)("var gg=1");var r=[gg,typeof globalThis.gg];delete globalThis.gg;return r},
loop(){var r=[];for(let i=0;i<3;i++){eval("var v"+i+"="+i);r.push(eval("v"+i))}return [r,v0,v2]},
loopBody(){var fs=[];for(let i=0;i<3;i++){eval("var u=i");fs.push(()=>u)}return fs.map(f=>f())},
annexB(){eval("{function bb(){return 1}}");return [bb(),typeof globalThis.bb]},
annexB2(){eval("if(1){function bb(){return 1}}");return typeof bb},
annexSkip(){let bb=5;eval("{function bb(){return 1}}");return bb},
gen(){function*g(){eval("var x=1");yield x;x++;yield x;eval("var y=x");yield y}return [...g()]},
genWith(){function*g(){with({x:1}){eval("var t=x");yield t;yield x}yield t}return [...g()]},
genWithThrow(){function*g(){with({x:1}){try{yield x}catch(e){yield e+x}finally{yield 'f'+x}}yield typeof x}var i=g();return [i.next().value,i.throw(5).value,i.next().value,i.next().value]},
genDeleg(){function*a(){with({x:'in'}){yield x;yield* b();yield x}}function*b(){with({x:'b'}){yield x;yield x}}return [...a()]},
genInter(){function*g(o){with(o){for(var i=0;i<3;i++)yield x+i}}var p=g({x:'p'}),q=g({x:'q'}),r=[];for(var i=0;i<3;i++)r.push(p.next().value,q.next().value);return r},
genArrow(){function*g(){with({x:1}){var f=()=>x;yield f();x=5;yield f()}}return [...g()]},
genNested(){function*g(){with({x:1}){with({y:2}){yield x+y}yield typeof y;with({x:8}){yield x}yield x}}return [...g()]},
genRet(){var l=[];function*g(){with({x:1}){try{yield 1}finally{l.push(x)}}}for(var a of g())break;return l},
genAssign(){var o={x:1};function*g(){with(o){x=yield;yield x;eval("var x=9")}yield x}var i=g();i.next();return [i.next(7).value,i.next().value,o.x]},
genMethodThis(){var o={x:3,m(){return this===o}};function*g(){with(o){yield m();yield m()}}return [...g()]},
symUnsc(){function*g(){with({a:1,[Symbol.unscopables]:{a:true}}){yield typeof a;yield typeof a}}return [...g()]},
typeofU(){eval("");return typeof nope},
refErr(){try{eval("var zz1=1");delete zz1;return zz1}catch(e){return e.name}},
inc(){eval("var x=1");x++;x+=2;x**=2;x??=5;x&&=x+1;return x},
destr(){eval("var {a,b:[c]}={a:1,b:[2]}");return [a,c]},
forVar(){eval("for(var i=0;i<3;i++);for(var k in {p:1});for(var o of [7]);");return [i,k,o]},
cls(){eval("var x=1");class A{a=x;static s=x+1;m(){return x+2}}return [new A().a,A.s,new A().m()]},
clsField(){class A{a=eval("var x=3;x")}return [new A().a,typeof x]},
callArg(){eval("var f=(...a)=>a.length");return [f(...[1,2]),f`q`,new Function("return typeof f")()]},
newT(){eval("function K(){this.v=new.target===K}");return new K().v},
tdzc(){try{eval("const c1=1");return typeof c1}catch(e){return e.name}},
dup(){eval("var x=1");eval("var x");eval("var x=x+1");return x},
fnOver(){var f=1;eval("function f(){return 2}");return typeof f},
fnName(){return (function me(){eval("var me=1");return me})()},
globShadow(){eval("var parseInt=()=>'mine'");return [parseInt('5'),globalThis.parseInt('5')]},
undef(){eval("var undefined");return undefined},
};
for(var k in T){var r=[];for(var i=0;i<150;i++){var v;try{v=JSON.stringify(T[k]())}catch(e){v=e.name+':'+e.message.slice(0,60)}if(r[r.length-1]!==v)r.push(v)}console.log(k,r.join(' || '))}
(async()=>{var o=[];async function f(){with({x:1}){o.push(x);await 0;o.push(x);try{await Promise.reject(2)}catch(e){o.push(e+x)}eval("var t=x+1");await 0;o.push(t)}o.push(typeof x,t)}await f();async function*g(){with({x:3}){yield x;await 0;yield x}}for await(var a of g())o.push(a);console.log('async',JSON.stringify(o))})();"#;

const EVAL_VAR_EXPECTED: &str = r#"basic [1,"undefined"]
fn [true,"undefined","function"]
del [true,"undefined"]
del2 [false,2]
shadow 1
closure [3,3]
before ["undefined","number",5]
arrow [1,"undefined"]
arrowArgs 7
param [5,5,"number"]
params2 [2,1,9]
args 4
argsSet [6,6]
letConf "SyntaxError"
letConf2 "SyntaxError"
catchP 2
catchP2 "SyntaxError"
withIn [2,null]
withOut [4,3]
withFn [true,true]
nested [1,2,"undefined"]
nestedFn [2,1]
strict "undefined"
strictIn "undefined"
indirect [1,"number"]
loop [[0,1,2],0,2]
loopBody [2,2,2]
annexB [1,"undefined"]
annexB2 "function"
annexSkip 5
gen [1,2,2]
genWith [1,1,1]
genWithThrow [1,6,"f1","undefined"]
genDeleg ["in","b","b","in"]
genInter ["p0","q0","p1","q1","p2","q2"]
genArrow [1,5]
genNested [3,"undefined",8,1]
genRet [1]
genAssign [7,null,9]
genMethodThis [true,true]
symUnsc ["undefined","undefined"]
typeofU "undefined"
refErr "ReferenceError"
inc 17
destr [1,2]
forVar [3,"p",7]
cls [1,2,3]
clsField [3,"undefined"]
callArg [2,1,"undefined"]
newT true
tdzc "undefined"
dup 2
fnOver "function"
fnName 1
globShadow ["mine",5]
undef 
async [1,1,3,2,"undefined",2,3,3]"#;

const SPREAD_JS: &str = r#"// new fast paths: rest, spread, arguments
var out=[];function sum(...r){var s=0;for(var x of r)s+=x;return s+':'+r.length}
function sp(...r){return sum(...r)} function sp2(a,...r){return sum(a,...r,1)} function ap(){return sum.apply(this,arguments)}
function th(...r){return this&&this.k+r.length} function ap2(){return th.apply(this,arguments)}
function mod(a,b){arguments[0]=9;return ap3.apply(null,arguments)+a} function ap3(a,b,c){return [a,b,c]+''}
function esc(){var x=arguments;return function(){return x.length+':'+x[0]}} function defs(a=1,...r){return [a,r.length,arguments.length]+''}
function sl(){return [].slice.call(arguments,1)} function thr(...r){if(r[0]>5)throw r;return r[0]} function ct(...r){try{return thr(...r)}catch(e){return e===r?'same':e.length}}
function N(...r){this.r=r;this.t=new.target===N} function mk(){return new N(...arguments)} function rec(...r){return r.length?rec(...r.slice(1))+1:0}
function retr(...r){return r} function keep(...r){r.push(1);return retr(...r)}
class A{constructor(...a){this.a=a}m(...a){return this.a.length+a.length}}class B extends A{constructor(...a){super(...a,0)}m(){return super.m(...arguments)}}
for(var i=0;i<3000;i++){var a=[];for(var j=0;j<i%7;j++)a.push(j+i);var o={k:i,ap2};
var s=[sp(...a),sp(),sp(i,2),sp2(i,...a),ap(...a),ap(i,1),o.ap2(1,...a),mod(i,2),esc(i,1)(),defs(),defs(undefined,1,...a),sl(1,i,...a)+'',ct(i%9,1),mk(1,i).r.length,mk().t,rec(...a),keep(...a).length,new B(...a).m(...a)].join('|');if(i%200<9)out.push(s)}
var it={*[Symbol.iterator](){yield 1;yield 2}};out.push(sp(...it),sp(...'ab'),sp(...new Set([1,2])),sp(...[,1]));
var big=Array.from({length:3000},(_, i)=>i);out.push(sp(...big),ap.apply(null,big));
Array.prototype[Symbol.iterator]=function*(){yield 100};out.push(sum(...[1,2]),(function(...r){return Math.max(...r)})(5,6));
console.log(out.join('\n'));"#;

const SPREAD_EXPECTED: &str = r#"0:0|0:0|2:2|1:2|0:0|1:2|1|9,2,9|2:0|1,0,0|1,1,2|0|0|2|true|0|1|1
1:1|0:0|3:2|3:3|1:1|2:2|3|9,2,9|2:1|1,0,0|1,2,3|1,1|1|2|true|1|2|3
5:2|0:0|4:2|8:4|5:2|3:2|5|9,2,9|2:2|1,0,0|1,3,4|2,2,3|2|2|true|2|3|5
12:3|0:0|5:2|16:5|12:3|4:2|7|9,2,9|2:3|1,0,0|1,4,5|3,3,4,5|3|2|true|3|4|7
22:4|0:0|6:2|27:6|22:4|5:2|9|9,2,9|2:4|1,0,0|1,5,6|4,4,5,6,7|4|2|true|4|5|9
35:5|0:0|7:2|41:7|35:5|6:2|11|9,2,9|2:5|1,0,0|1,6,7|5,5,6,7,8,9|5|2|true|5|6|11
51:6|0:0|8:2|58:8|51:6|7:2|13|9,2,9|2:6|1,0,0|1,7,8|6,6,7,8,9,10,11|2|2|true|6|7|13
0:0|0:0|9:2|8:2|0:0|8:2|8|9,2,9|2:7|1,0,0|1,1,2|7|2|2|true|0|1|1
8:1|0:0|10:2|17:3|8:1|9:2|10|9,2,9|2:8|1,0,0|1,2,3|8,8|2|2|true|1|2|3
806:4|0:0|202:2|1007:6|806:4|201:2|205|9,2,9|2:200|1,0,0|1,5,6|200,200,201,202,203|2|2|true|4|5|9
1015:5|0:0|203:2|1217:7|1015:5|202:2|207|9,2,9|2:201|1,0,0|1,6,7|201,201,202,203,204,205|3|2|true|5|6|11
1227:6|0:0|204:2|1430:8|1227:6|203:2|209|9,2,9|2:202|1,0,0|1,7,8|202,202,203,204,205,206,207|4|2|true|6|7|13
0:0|0:0|205:2|204:2|0:0|204:2|204|9,2,9|2:203|1,0,0|1,1,2|203|5|2|true|0|1|1
204:1|0:0|206:2|409:3|204:1|205:2|206|9,2,9|2:204|1,0,0|1,2,3|204,204|2|2|true|1|2|3
411:2|0:0|207:2|617:4|411:2|206:2|208|9,2,9|2:205|1,0,0|1,3,4|205,205,206|2|2|true|2|3|5
621:3|0:0|208:2|828:5|621:3|207:2|210|9,2,9|2:206|1,0,0|1,4,5|206,206,207,208|2|2|true|3|4|7
834:4|0:0|209:2|1042:6|834:4|208:2|212|9,2,9|2:207|1,0,0|1,5,6|207,207,208,209,210|0|2|true|4|5|9
1050:5|0:0|210:2|1259:7|1050:5|209:2|214|9,2,9|2:208|1,0,0|1,6,7|208,208,209,210,211,212|1|2|true|5|6|11
400:1|0:0|402:2|801:3|400:1|401:2|402|9,2,9|2:400|1,0,0|1,2,3|400,400|4|2|true|1|2|3
803:2|0:0|403:2|1205:4|803:2|402:2|404|9,2,9|2:401|1,0,0|1,3,4|401,401,402|5|2|true|2|3|5
1209:3|0:0|404:2|1612:5|1209:3|403:2|406|9,2,9|2:402|1,0,0|1,4,5|402,402,403,404|2|2|true|3|4|7
1618:4|0:0|405:2|2022:6|1618:4|404:2|408|9,2,9|2:403|1,0,0|1,5,6|403,403,404,405,406|2|2|true|4|5|9
2030:5|0:0|406:2|2435:7|2030:5|405:2|410|9,2,9|2:404|1,0,0|1,6,7|404,404,405,406,407,408|2|2|true|5|6|11
2445:6|0:0|407:2|2851:8|2445:6|406:2|412|9,2,9|2:405|1,0,0|1,7,8|405,405,406,407,408,409,410|0|2|true|6|7|13
0:0|0:0|408:2|407:2|0:0|407:2|407|9,2,9|2:406|1,0,0|1,1,2|406|1|2|true|0|1|1
407:1|0:0|409:2|815:3|407:1|408:2|409|9,2,9|2:407|1,0,0|1,2,3|407,407|2|2|true|1|2|3
817:2|0:0|410:2|1226:4|817:2|409:2|411|9,2,9|2:408|1,0,0|1,3,4|408,408,409|3|2|true|2|3|5
3010:5|0:0|602:2|3611:7|3010:5|601:2|606|9,2,9|2:600|1,0,0|1,6,7|600,600,601,602,603,604|2|2|true|5|6|11
3621:6|0:0|603:2|4223:8|3621:6|602:2|608|9,2,9|2:601|1,0,0|1,7,8|601,601,602,603,604,605,606|2|2|true|6|7|13
0:0|0:0|604:2|603:2|0:0|603:2|603|9,2,9|2:602|1,0,0|1,1,2|602|2|2|true|0|1|1
603:1|0:0|605:2|1207:3|603:1|604:2|605|9,2,9|2:603|1,0,0|1,2,3|603,603|0|2|true|1|2|3
1209:2|0:0|606:2|1814:4|1209:2|605:2|607|9,2,9|2:604|1,0,0|1,3,4|604,604,605|1|2|true|2|3|5
1818:3|0:0|607:2|2424:5|1818:3|606:2|609|9,2,9|2:605|1,0,0|1,4,5|605,605,606,607|2|2|true|3|4|7
2430:4|0:0|608:2|3037:6|2430:4|607:2|611|9,2,9|2:606|1,0,0|1,5,6|606,606,607,608,609|3|2|true|4|5|9
3045:5|0:0|609:2|3653:7|3045:5|608:2|613|9,2,9|2:607|1,0,0|1,6,7|607,607,608,609,610,611|4|2|true|5|6|11
3663:6|0:0|610:2|4272:8|3663:6|609:2|615|9,2,9|2:608|1,0,0|1,7,8|608,608,609,610,611,612,613|5|2|true|6|7|13
1601:2|0:0|802:2|2402:4|1601:2|801:2|803|9,2,9|2:800|1,0,0|1,3,4|800,800,801|2|2|true|2|3|5
2406:3|0:0|803:2|3208:5|2406:3|802:2|805|9,2,9|2:801|1,0,0|1,4,5|801,801,802,803|0|2|true|3|4|7
3214:4|0:0|804:2|4017:6|3214:4|803:2|807|9,2,9|2:802|1,0,0|1,5,6|802,802,803,804,805|1|2|true|4|5|9
4025:5|0:0|805:2|4829:7|4025:5|804:2|809|9,2,9|2:803|1,0,0|1,6,7|803,803,804,805,806,807|2|2|true|5|6|11
4839:6|0:0|806:2|5644:8|4839:6|805:2|811|9,2,9|2:804|1,0,0|1,7,8|804,804,805,806,807,808,809|3|2|true|6|7|13
0:0|0:0|807:2|806:2|0:0|806:2|806|9,2,9|2:805|1,0,0|1,1,2|805|4|2|true|0|1|1
806:1|0:0|808:2|1613:3|806:1|807:2|808|9,2,9|2:806|1,0,0|1,2,3|806,806|5|2|true|1|2|3
1615:2|0:0|809:2|2423:4|1615:2|808:2|810|9,2,9|2:807|1,0,0|1,3,4|807,807,808|2|2|true|2|3|5
2427:3|0:0|810:2|3236:5|2427:3|809:2|812|9,2,9|2:808|1,0,0|1,4,5|808,808,809,810|2|2|true|3|4|7
6015:6|0:0|1002:2|7016:8|6015:6|1001:2|1007|9,2,9|2:1000|1,0,0|1,7,8|1000,1000,1001,1002,1003,1004,1005|1|2|true|6|7|13
0:0|0:0|1003:2|1002:2|0:0|1002:2|1002|9,2,9|2:1001|1,0,0|1,1,2|1001|2|2|true|0|1|1
1002:1|0:0|1004:2|2005:3|1002:1|1003:2|1004|9,2,9|2:1002|1,0,0|1,2,3|1002,1002|3|2|true|1|2|3
2007:2|0:0|1005:2|3011:4|2007:2|1004:2|1006|9,2,9|2:1003|1,0,0|1,3,4|1003,1003,1004|4|2|true|2|3|5
3015:3|0:0|1006:2|4020:5|3015:3|1005:2|1008|9,2,9|2:1004|1,0,0|1,4,5|1004,1004,1005,1006|5|2|true|3|4|7
4026:4|0:0|1007:2|5032:6|4026:4|1006:2|1010|9,2,9|2:1005|1,0,0|1,5,6|1005,1005,1006,1007,1008|2|2|true|4|5|9
5040:5|0:0|1008:2|6047:7|5040:5|1007:2|1012|9,2,9|2:1006|1,0,0|1,6,7|1006,1006,1007,1008,1009,1010|2|2|true|5|6|11
6057:6|0:0|1009:2|7065:8|6057:6|1008:2|1014|9,2,9|2:1007|1,0,0|1,7,8|1007,1007,1008,1009,1010,1011,1012|2|2|true|6|7|13
0:0|0:0|1010:2|1009:2|0:0|1009:2|1009|9,2,9|2:1008|1,0,0|1,1,2|1008|0|2|true|0|1|1
3603:3|0:0|1202:2|4804:5|3603:3|1201:2|1204|9,2,9|2:1200|1,0,0|1,4,5|1200,1200,1201,1202|3|2|true|3|4|7
4810:4|0:0|1203:2|6012:6|4810:4|1202:2|1206|9,2,9|2:1201|1,0,0|1,5,6|1201,1201,1202,1203,1204|4|2|true|4|5|9
6020:5|0:0|1204:2|7223:7|6020:5|1203:2|1208|9,2,9|2:1202|1,0,0|1,6,7|1202,1202,1203,1204,1205,1206|5|2|true|5|6|11
7233:6|0:0|1205:2|8437:8|7233:6|1204:2|1210|9,2,9|2:1203|1,0,0|1,7,8|1203,1203,1204,1205,1206,1207,1208|2|2|true|6|7|13
0:0|0:0|1206:2|1205:2|0:0|1205:2|1205|9,2,9|2:1204|1,0,0|1,1,2|1204|2|2|true|0|1|1
1205:1|0:0|1207:2|2411:3|1205:1|1206:2|1207|9,2,9|2:1205|1,0,0|1,2,3|1205,1205|2|2|true|1|2|3
2413:2|0:0|1208:2|3620:4|2413:2|1207:2|1209|9,2,9|2:1206|1,0,0|1,3,4|1206,1206,1207|0|2|true|2|3|5
3624:3|0:0|1209:2|4832:5|3624:3|1208:2|1211|9,2,9|2:1207|1,0,0|1,4,5|1207,1207,1208,1209|1|2|true|3|4|7
4838:4|0:0|1210:2|6047:6|4838:4|1209:2|1213|9,2,9|2:1208|1,0,0|1,5,6|1208,1208,1209,1210,1211|2|2|true|4|5|9
0:0|0:0|1402:2|1401:2|0:0|1401:2|1401|9,2,9|2:1400|1,0,0|1,1,2|1400|5|2|true|0|1|1
1401:1|0:0|1403:2|2803:3|1401:1|1402:2|1403|9,2,9|2:1401|1,0,0|1,2,3|1401,1401|2|2|true|1|2|3
2805:2|0:0|1404:2|4208:4|2805:2|1403:2|1405|9,2,9|2:1402|1,0,0|1,3,4|1402,1402,1403|2|2|true|2|3|5
4212:3|0:0|1405:2|5616:5|4212:3|1404:2|1407|9,2,9|2:1403|1,0,0|1,4,5|1403,1403,1404,1405|2|2|true|3|4|7
5622:4|0:0|1406:2|7027:6|5622:4|1405:2|1409|9,2,9|2:1404|1,0,0|1,5,6|1404,1404,1405,1406,1407|0|2|true|4|5|9
7035:5|0:0|1407:2|8441:7|7035:5|1406:2|1411|9,2,9|2:1405|1,0,0|1,6,7|1405,1405,1406,1407,1408,1409|1|2|true|5|6|11
8451:6|0:0|1408:2|9858:8|8451:6|1407:2|1413|9,2,9|2:1406|1,0,0|1,7,8|1406,1406,1407,1408,1409,1410,1411|2|2|true|6|7|13
0:0|0:0|1409:2|1408:2|0:0|1408:2|1408|9,2,9|2:1407|1,0,0|1,1,2|1407|3|2|true|0|1|1
1408:1|0:0|1410:2|2817:3|1408:1|1409:2|1410|9,2,9|2:1408|1,0,0|1,2,3|1408,1408|4|2|true|1|2|3
6406:4|0:0|1602:2|8007:6|6406:4|1601:2|1605|9,2,9|2:1600|1,0,0|1,5,6|1600,1600,1601,1602,1603|2|2|true|4|5|9
8015:5|0:0|1603:2|9617:7|8015:5|1602:2|1607|9,2,9|2:1601|1,0,0|1,6,7|1601,1601,1602,1603,1604,1605|2|2|true|5|6|11
9627:6|0:0|1604:2|11230:8|9627:6|1603:2|1609|9,2,9|2:1602|1,0,0|1,7,8|1602,1602,1603,1604,1605,1606,1607|0|2|true|6|7|13
0:0|0:0|1605:2|1604:2|0:0|1604:2|1604|9,2,9|2:1603|1,0,0|1,1,2|1603|1|2|true|0|1|1
1604:1|0:0|1606:2|3209:3|1604:1|1605:2|1606|9,2,9|2:1604|1,0,0|1,2,3|1604,1604|2|2|true|1|2|3
3211:2|0:0|1607:2|4817:4|3211:2|1606:2|1608|9,2,9|2:1605|1,0,0|1,3,4|1605,1605,1606|3|2|true|2|3|5
4821:3|0:0|1608:2|6428:5|4821:3|1607:2|1610|9,2,9|2:1606|1,0,0|1,4,5|1606,1606,1607,1608|4|2|true|3|4|7
6434:4|0:0|1609:2|8042:6|6434:4|1608:2|1612|9,2,9|2:1607|1,0,0|1,5,6|1607,1607,1608,1609,1610|5|2|true|4|5|9
8050:5|0:0|1610:2|9659:7|8050:5|1609:2|1614|9,2,9|2:1608|1,0,0|1,6,7|1608,1608,1609,1610,1611,1612|2|2|true|5|6|11
1800:1|0:0|1802:2|3601:3|1800:1|1801:2|1802|9,2,9|2:1800|1,0,0|1,2,3|1800,1800|0|2|true|1|2|3
3603:2|0:0|1803:2|5405:4|3603:2|1802:2|1804|9,2,9|2:1801|1,0,0|1,3,4|1801,1801,1802|1|2|true|2|3|5
5409:3|0:0|1804:2|7212:5|5409:3|1803:2|1806|9,2,9|2:1802|1,0,0|1,4,5|1802,1802,1803,1804|2|2|true|3|4|7
7218:4|0:0|1805:2|9022:6|7218:4|1804:2|1808|9,2,9|2:1803|1,0,0|1,5,6|1803,1803,1804,1805,1806|3|2|true|4|5|9
9030:5|0:0|1806:2|10835:7|9030:5|1805:2|1810|9,2,9|2:1804|1,0,0|1,6,7|1804,1804,1805,1806,1807,1808|4|2|true|5|6|11
10845:6|0:0|1807:2|12651:8|10845:6|1806:2|1812|9,2,9|2:1805|1,0,0|1,7,8|1805,1805,1806,1807,1808,1809,1810|5|2|true|6|7|13
0:0|0:0|1808:2|1807:2|0:0|1807:2|1807|9,2,9|2:1806|1,0,0|1,1,2|1806|2|2|true|0|1|1
1807:1|0:0|1809:2|3615:3|1807:1|1808:2|1809|9,2,9|2:1807|1,0,0|1,2,3|1807,1807|2|2|true|1|2|3
3617:2|0:0|1810:2|5426:4|3617:2|1809:2|1811|9,2,9|2:1808|1,0,0|1,3,4|1808,1808,1809|2|2|true|2|3|5
10010:5|0:0|2002:2|12011:7|10010:5|2001:2|2006|9,2,9|2:2000|1,0,0|1,6,7|2000,2000,2001,2002,2003,2004|2|2|true|5|6|11
12021:6|0:0|2003:2|14023:8|12021:6|2002:2|2008|9,2,9|2:2001|1,0,0|1,7,8|2001,2001,2002,2003,2004,2005,2006|3|2|true|6|7|13
0:0|0:0|2004:2|2003:2|0:0|2003:2|2003|9,2,9|2:2002|1,0,0|1,1,2|2002|4|2|true|0|1|1
2003:1|0:0|2005:2|4007:3|2003:1|2004:2|2005|9,2,9|2:2003|1,0,0|1,2,3|2003,2003|5|2|true|1|2|3
4009:2|0:0|2006:2|6014:4|4009:2|2005:2|2007|9,2,9|2:2004|1,0,0|1,3,4|2004,2004,2005|2|2|true|2|3|5
6018:3|0:0|2007:2|8024:5|6018:3|2006:2|2009|9,2,9|2:2005|1,0,0|1,4,5|2005,2005,2006,2007|2|2|true|3|4|7
8030:4|0:0|2008:2|10037:6|8030:4|2007:2|2011|9,2,9|2:2006|1,0,0|1,5,6|2006,2006,2007,2008,2009|2|2|true|4|5|9
10045:5|0:0|2009:2|12053:7|10045:5|2008:2|2013|9,2,9|2:2007|1,0,0|1,6,7|2007,2007,2008,2009,2010,2011|0|2|true|5|6|11
12063:6|0:0|2010:2|14072:8|12063:6|2009:2|2015|9,2,9|2:2008|1,0,0|1,7,8|2008,2008,2009,2010,2011,2012,2013|1|2|true|6|7|13
4401:2|0:0|2202:2|6602:4|4401:2|2201:2|2203|9,2,9|2:2200|1,0,0|1,3,4|2200,2200,2201|4|2|true|2|3|5
6606:3|0:0|2203:2|8808:5|6606:3|2202:2|2205|9,2,9|2:2201|1,0,0|1,4,5|2201,2201,2202,2203|5|2|true|3|4|7
8814:4|0:0|2204:2|11017:6|8814:4|2203:2|2207|9,2,9|2:2202|1,0,0|1,5,6|2202,2202,2203,2204,2205|2|2|true|4|5|9
11025:5|0:0|2205:2|13229:7|11025:5|2204:2|2209|9,2,9|2:2203|1,0,0|1,6,7|2203,2203,2204,2205,2206,2207|2|2|true|5|6|11
13239:6|0:0|2206:2|15444:8|13239:6|2205:2|2211|9,2,9|2:2204|1,0,0|1,7,8|2204,2204,2205,2206,2207,2208,2209|2|2|true|6|7|13
0:0|0:0|2207:2|2206:2|0:0|2206:2|2206|9,2,9|2:2205|1,0,0|1,1,2|2205|0|2|true|0|1|1
2206:1|0:0|2208:2|4413:3|2206:1|2207:2|2208|9,2,9|2:2206|1,0,0|1,2,3|2206,2206|1|2|true|1|2|3
4415:2|0:0|2209:2|6623:4|4415:2|2208:2|2210|9,2,9|2:2207|1,0,0|1,3,4|2207,2207,2208|2|2|true|2|3|5
6627:3|0:0|2210:2|8836:5|6627:3|2209:2|2212|9,2,9|2:2208|1,0,0|1,4,5|2208,2208,2209,2210|3|2|true|3|4|7
14415:6|0:0|2402:2|16816:8|14415:6|2401:2|2407|9,2,9|2:2400|1,0,0|1,7,8|2400,2400,2401,2402,2403,2404,2405|2|2|true|6|7|13
0:0|0:0|2403:2|2402:2|0:0|2402:2|2402|9,2,9|2:2401|1,0,0|1,1,2|2401|2|2|true|0|1|1
2402:1|0:0|2404:2|4805:3|2402:1|2403:2|2404|9,2,9|2:2402|1,0,0|1,2,3|2402,2402|2|2|true|1|2|3
4807:2|0:0|2405:2|7211:4|4807:2|2404:2|2406|9,2,9|2:2403|1,0,0|1,3,4|2403,2403,2404|0|2|true|2|3|5
7215:3|0:0|2406:2|9620:5|7215:3|2405:2|2408|9,2,9|2:2404|1,0,0|1,4,5|2404,2404,2405,2406|1|2|true|3|4|7
9626:4|0:0|2407:2|12032:6|9626:4|2406:2|2410|9,2,9|2:2405|1,0,0|1,5,6|2405,2405,2406,2407,2408|2|2|true|4|5|9
12040:5|0:0|2408:2|14447:7|12040:5|2407:2|2412|9,2,9|2:2406|1,0,0|1,6,7|2406,2406,2407,2408,2409,2410|3|2|true|5|6|11
14457:6|0:0|2409:2|16865:8|14457:6|2408:2|2414|9,2,9|2:2407|1,0,0|1,7,8|2407,2407,2408,2409,2410,2411,2412|4|2|true|6|7|13
0:0|0:0|2410:2|2409:2|0:0|2409:2|2409|9,2,9|2:2408|1,0,0|1,1,2|2408|5|2|true|0|1|1
7803:3|0:0|2602:2|10404:5|7803:3|2601:2|2604|9,2,9|2:2600|1,0,0|1,4,5|2600,2600,2601,2602|2|2|true|3|4|7
10410:4|0:0|2603:2|13012:6|10410:4|2602:2|2606|9,2,9|2:2601|1,0,0|1,5,6|2601,2601,2602,2603,2604|0|2|true|4|5|9
13020:5|0:0|2604:2|15623:7|13020:5|2603:2|2608|9,2,9|2:2602|1,0,0|1,6,7|2602,2602,2603,2604,2605,2606|1|2|true|5|6|11
15633:6|0:0|2605:2|18237:8|15633:6|2604:2|2610|9,2,9|2:2603|1,0,0|1,7,8|2603,2603,2604,2605,2606,2607,2608|2|2|true|6|7|13
0:0|0:0|2606:2|2605:2|0:0|2605:2|2605|9,2,9|2:2604|1,0,0|1,1,2|2604|3|2|true|0|1|1
2605:1|0:0|2607:2|5211:3|2605:1|2606:2|2607|9,2,9|2:2605|1,0,0|1,2,3|2605,2605|4|2|true|1|2|3
5213:2|0:0|2608:2|7820:4|5213:2|2607:2|2609|9,2,9|2:2606|1,0,0|1,3,4|2606,2606,2607|5|2|true|2|3|5
7824:3|0:0|2609:2|10432:5|7824:3|2608:2|2611|9,2,9|2:2607|1,0,0|1,4,5|2607,2607,2608,2609|2|2|true|3|4|7
10438:4|0:0|2610:2|13047:6|10438:4|2609:2|2613|9,2,9|2:2608|1,0,0|1,5,6|2608,2608,2609,2610,2611|2|2|true|4|5|9
0:0|0:0|2802:2|2801:2|0:0|2801:2|2801|9,2,9|2:2800|1,0,0|1,1,2|2800|1|2|true|0|1|1
2801:1|0:0|2803:2|5603:3|2801:1|2802:2|2803|9,2,9|2:2801|1,0,0|1,2,3|2801,2801|2|2|true|1|2|3
5605:2|0:0|2804:2|8408:4|5605:2|2803:2|2805|9,2,9|2:2802|1,0,0|1,3,4|2802,2802,2803|3|2|true|2|3|5
8412:3|0:0|2805:2|11216:5|8412:3|2804:2|2807|9,2,9|2:2803|1,0,0|1,4,5|2803,2803,2804,2805|4|2|true|3|4|7
11222:4|0:0|2806:2|14027:6|11222:4|2805:2|2809|9,2,9|2:2804|1,0,0|1,5,6|2804,2804,2805,2806,2807|5|2|true|4|5|9
14035:5|0:0|2807:2|16841:7|14035:5|2806:2|2811|9,2,9|2:2805|1,0,0|1,6,7|2805,2805,2806,2807,2808,2809|2|2|true|5|6|11
16851:6|0:0|2808:2|19658:8|16851:6|2807:2|2813|9,2,9|2:2806|1,0,0|1,7,8|2806,2806,2807,2808,2809,2810,2811|2|2|true|6|7|13
0:0|0:0|2809:2|2808:2|0:0|2808:2|2808|9,2,9|2:2807|1,0,0|1,1,2|2807|2|2|true|0|1|1
2808:1|0:0|2810:2|5617:3|2808:1|2809:2|2810|9,2,9|2:2808|1,0,0|1,2,3|2808,2808|0|2|true|1|2|3
3:2
0ab:2
3:2
NaN:2
4498500:3000
4498500:3000
100:1
100"#;

#[test]
fn eval_var_matches_node_across_modes() {
    for mode in Mode::ALL {
        let actual = run_and_capture(mode, EVAL_VAR_JS, true);
        assert_matches_node(mode, "eval-var", &actual, EVAL_VAR_EXPECTED);
    }
}

#[test]
fn spread_rest_arguments_matches_node_across_modes() {
    for mode in Mode::ALL {
        let actual = run_and_capture(mode, SPREAD_JS, false);
        assert_matches_node(mode, "spread", &actual, SPREAD_EXPECTED);
    }
}
