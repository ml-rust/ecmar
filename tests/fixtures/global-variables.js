var out=[];function P(t,v){out.push(t+": "+(typeof v==="number"?v:String(v)))}
function T(f){try{return f()}catch(e){return e.name+"|"+e.message.slice(0,45)}}
var G=globalThis;
var a=1; let L=1; const C=7;
function ra(){return a} function wa(x){a=x} function rl(){return L} function wl(x){L=x} function rc(){return C}
function loop(f,n,x){var r;for(var i=0;i<n;i++)r=f(x);return r}
function warm(){loop(ra,6000);for(var i=0;i<6000;i++)wa(i);loop(rl,6000);for(var i=0;i<6000;i++)wl(i);loop(rc,6000)}
warm();P("warm",ra()+","+rl()+","+rc());
// slot growth of the global object, with objects as values and garbage
for(var k=0;k<3000;k++){G["g_"+k]={k:k};if(k%50===0){wa({v:k});wl({v:k});var t=[];for(var j=0;j<300;j++)t.push({j:j});if(ra().v!==k||rl().v!==k)P("BAD grow",k)}}
P("grow",ra().v+","+rl().v);
// young object kept only by a global
function churn(n){var s=0;for(var i=0;i<n;i++){var o={a:i,b:[i,i+1]};s+=o.b[1]}return s}
for(var r=0;r<60;r++){wa({deep:{r:r}});wl([{r:r}]);churn(5000);if(ra().deep.r!==r||rl()[0].r!==r)P("BAD gc",r)}
P("gc","ok");
// configurable globals made by assignment: delete, recreate, accessor, readonly
b1=1;function rb(){return b1} function wb(x){b1=x} function tb(){return typeof b1}
for(var i=0;i<6000;i++){wb(i);rb();tb()}
P("b1",rb());P("del",delete G.b1);P("typeof",tb());P("read",T(rb));P("write sloppy",T(function(){wb(5);return rb()}));
for(var i=0;i<6000;i++){wb(i);rb()}
var log=0;Object.defineProperty(G,"b1",{get:function(){log++;return "acc"},set:function(v){log+=100},configurable:true});
P("acc",rb());wb(3);P("log",log);for(var i=0;i<3000;i++){rb();wb(1)}P("log2",log);
Object.defineProperty(G,"b1",{value:9,writable:false,configurable:true});
P("ro",(wb(10),rb()));P("ro strict",T(function(){"use strict";b1=4;return 1}));
Object.defineProperty(G,"b1",{value:11,writable:true,configurable:true,enumerable:true});P("rw",(wb(12),rb()));
// strict write to a deleted global
c1=1;function wc(x){"use strict";c1=x;return c1}
for(var i=0;i<6000;i++)wc(i);delete G.c1;P("strict del",T(function(){return wc(1)}));P("has",("c1" in G));
// var made readonly after warm
Object.defineProperty(G,"a",{writable:false});P("a ro",(wa(77),JSON.stringify(ra())));
P("a strict",T(function(){"use strict";a=1}));
// write through globalThis / Object.assign / Reflect
var d=1;function rd(){return d}loop(rd,6000);G.d=2;P("d2",rd());Object.assign(G,{d:3});P("d3",rd());Reflect.set(G,"d",4);P("d4",rd());G["d"]=5.5;P("d5",rd());
Object.defineProperty(G,"d",{value:"str"});P("d6",rd());
// new let through indirect eval hides a configurable global
e1="prop";function re(){return e1}loop(re,6000);
P("fn eval",new Function("return e1")());
// prototype of the global object
Object.prototype.pp="p0";function rp(){return pp}P("pp",loop(rp,6000));Object.prototype.pp="p1";P("pp1",rp());G.pp="own";P("pp own",rp());delete G.pp;P("pp back",rp());delete Object.prototype.pp;P("pp gone",T(rp));
// builtins replaced
function mx(){return Math.max(1,2)}loop(mx,6000);var oM=Math;Math={max:function(){return "mine"}};P("Math",mx());Math=oM;P("Math2",mx());
function isn(){return isNaN(NaN)}loop(isn,6000);isNaN=function(){return "x"};P("isNaN",isn());
// undefined, NaN and Infinity
function u(){undefined=1;NaN=2;return undefined+"|"+NaN}P("undef",loop(u,6000));
// TDZ
function tz(){return Z}var tzr=[];for(var i=0;i<3000;i++){try{tz();tzr.push(1)}catch(e){if(i%2999===0)tzr.push(e.name)}}P("tdz",tzr);let Z=5;P("tdz after",loop(tz,3000));
function cw(){C=1}var cn=0;for(var i=0;i<3000;i++){try{cw()}catch(e){if(e instanceof TypeError)cn++}}P("const write",cn+","+C);
// compound
var n1=0;let n2=0;function inc(){n1++;n2+=2;n1+=1.5}for(var i=0;i<20000;i++)inc();P("inc",n1+","+n2);
var st="";let sl="";for(var i=0;i<5000;i++){st+="x";sl+=i%10}P("str",st.length+","+sl.slice(-5));
// delete many -> dictionary mode
for(var k=0;k<3000;k+=2)delete G["g_"+k];P("after del",[d,n1,rd(),g_1.k,typeof g_2]);
for(var i=0;i<3000;i++){wb(i);inc()}P("after del2",rb()+","+n1);
P("still",(wb("q"),rb()));
console.log("end")
console.log(out.join("\n"));