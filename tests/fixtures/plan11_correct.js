// Every change below must be seen at once by hot code. Compare with node in six modes.
var log=typeof console!=="undefined"?function(s){console.log(s)}:print;
class A{m(){return 1}get g(){return 10}}class B extends A{}class C extends B{constructor(){super();this.x=1;}}
function hot(o){return o.m()+o.g+(o.z||0)+(o instanceof A?100:0);}
function has(o){return 'z' in o;}function put(o){o.w=5;return Object.keys(o).length;}
var o=new C,p=new C,out=[];
function run(t,k){var s=0,h=0,w=0;for(var i=0;i<6000;i++){s=hot(o);h=has(o);w=put(new C);}out.push(t+':'+s+','+h+','+w+(k?','+k():''));}
run('base');A.prototype.m=function(){return 2};run('top method');
B.prototype.m=function(){return 3};run('shadow in middle');delete B.prototype.m;run('unshadow');
Object.defineProperty(A.prototype,'g',{get(){return 20},configurable:true});run('getter');
Object.prototype.z=7;run('Object.prototype');delete Object.prototype.z;run('delete');
Object.defineProperty(B.prototype,'w',{set(v){},configurable:true});run('setter on chain');delete B.prototype.w;run('setter gone');
Object.setPrototypeOf(B.prototype,{m(){return 4},g:30});run('chain change');Object.setPrototypeOf(B.prototype,A.prototype);run('chain back');
Object.setPrototypeOf(o,{m(){return 5},g:40});run('own proto',()=>hot(p));Object.setPrototypeOf(o,C.prototype);run('own proto back');
Object.setPrototypeOf(o,new Proxy(C.prototype,{get(t,k,r){return k=='z'?1000:Reflect.get(t,k,r)}}));run('proxy proto');Object.setPrototypeOf(o,C.prototype);
var d=Object.create(null);for(var i=0;i<200;i++)A.prototype['k'+i]=i;run('dictionary proto');A.prototype.m=function(){return 6};run('dictionary change');
Object.freeze(B.prototype);run('frozen');o.m=()=>8;run('own prop');delete o.m;run('own prop gone');
(function(){function F(){}var a=new F;F.prototype={q:2};var b=new F;var s='';for(var i=0;i<6000;i++)s=(a.q||0)+','+b.q+','+(a instanceof F)+','+(b instanceof F);out.push(s);})();
(function(){var r=[];for(var j=0;j<40;j++){var P={v:j};var x=Object.create(P);function f(o){return o.v}for(var i=0;i<300;i++)f(x);P.v=-j;r.push(f(x));P=null;x=null;}out.push(r.join());})();
log(out.join('\n'));
