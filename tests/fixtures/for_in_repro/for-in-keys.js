function sorted(o){var n=0;for(var k in o)n+=o[k];var ks=Object.keys(o);ks.reverse();var s='';for(var i=0;i<ks.length;i++)s+=ks[i]+o[ks[i]];return n+s}
function assign(o){var n=0;for(var k in o)n+=o[k];var ks=Object.keys(o);ks[0]='b';ks[1]='a';return n+':'+o[ks[0]]+o[ks[1]]}
function back(o){var r='';for(var k in o)r+=o[k];delete o.b;o.c=7;for(var q in o){if(q==='c'){delete o.c;o.b=9;r+='|'+o[q]}else r+='|'+o[q]}return r}
function branch(o,f){var r='';if(f){for(var k in o)r+=o[k]}else{for(var q in o)r+=o[q]+'-'}for(var z in o)r+=o[z]+'+';return r}
function nested(o){var r='';for(var k in o)for(var q in o)r+=o[k]+o[q];return r}
function twice(o,p){var r='';for(var k in o){var x=o[k];o[k]=x+1;r+=o[k];o[k]=x;if(k in p)r+=p[k]}return r}
function del(o){var r='';for(var k in o){r+=k+o[k];delete o.b}return r}
function add(o){var r='';for(var k in o){r+=k+o[k];o.zz=5}return r}
function swap(o,p){var r='';for(var k in o){r+=o[k];o=p;r+=o[k]}return r}
function prev(o){var r='',l;for(var k in o){if(l)r+=o[l]+',';l=k;r+=o[k]}return r+o[l]+o[k]}
function mutk(o){var r='';for(var k in o){k=k+'';r+=o[k];k='a';r+=o[k]}return r}
function acc(){var o={a:1};Object.defineProperty(o,'h',{value:5,enumerable:false});o.b=2;Object.defineProperty(o,'g',{get(){return 'G'+this.b},enumerable:true});o.c=3;return o}
function sym(){var o={a:1};o[Symbol.iterator]=9;o.b=2;return o}
function num(){var o={b:1,a:2};o[5]=5;o[1]=11;o.z=3;return o}
function big(){var o={};for(var i=0;i<14;i++)o['p'+i]=i;return o}
class P{#x=1;a=1;b=2;get(){return this.#x}}
function all(o){var r='';for(var k in o)r+=k+o[k];return r}
var par=Object.create({inh:4,a:0});par.a=1;par.b=2;
var out=[];
for(var t=0;t<400;t++){var l=[sorted({a:1,b:2,c:3}),assign({a:1,b:2}),back({a:1,b:2}),branch({a:1,b:2},t&1),nested({a:1,b:2}),twice({a:1,b:2},{a:5}),del({a:1,b:2,c:3}),add({a:1,b:2}),swap({a:1,b:2},{b:3,a:4}),prev({a:1,b:2,c:3}),mutk({a:1,b:2}),all(acc()),all(sym()),all(num()),all(big()),all(new P),all(par),all([4,5]),all('xy'),all({}),nested(acc())].join(' ');if(t&1)l=l;if(out[out.length-1]!==l&&out[out.length-2]!==l)out.push(l)}
console.log(out.join('\n'));
Object.prototype.EX=1;console.log(all({a:1}),nested({a:1}));delete Object.prototype.EX;console.log(all({a:1}),all(par));
Object.defineProperty(Object.prototype,'a',{value:1,enumerable:false,writable:true,configurable:true});console.log(all({a:1,b:2}),del({a:1,b:2,c:3}));delete Object.prototype.a;
