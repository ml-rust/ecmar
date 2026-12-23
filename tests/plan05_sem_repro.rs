//! Integration tests for Plan 05 item K.1: verbatim `sem-*.js` repros
//! asserted against fixed Node expected outputs across all execution modes.

use ecmar::{EcmaResult, Realm, VmConfig};

fn run_with_config(source: &str, config: VmConfig) -> EcmaResult<String> {
    let mut realm = Realm::with_config(config)?;
    let wrapped = format!(
        "const __out = [];\nconst __log = (...a) => {{ __out.push(a.join(' ')); }};\n{source}\n__out.join('\\n');"
    );
    let value = realm.eval(&wrapped)?;
    Ok(realm.format_value(value))
}

fn modes() -> [(&'static str, VmConfig); 4] {
    [
        (
            "interpreter",
            VmConfig {
                hot_threshold: u32::MAX,
                baseline_threshold: u32::MAX,
                jit_loop_free_threshold: u32::MAX,
                max_jit_code_bytes: 0,
                ..VmConfig::default()
            },
        ),
        ("default", VmConfig::default()),
        (
            "sync_jit",
            VmConfig {
                sync_jit: true,
                ..VmConfig::default()
            },
        ),
        (
            "nobase_cranelift",
            VmConfig {
                sync_jit: true,
                hot_threshold: 50,
                baseline_threshold: u32::MAX,
                ..VmConfig::default()
            },
        ),
    ]
}

fn assert_all_modes(name: &str, source: &str, expected: &str) -> EcmaResult<()> {
    for (mode, config) in modes() {
        let got = run_with_config(source, config)?;
        assert_eq!(got, expected, "{name} [{mode}]");
    }
    Ok(())
}

const SEM_CONSTRUCT_JS: &str = r#"const P=(n,f)=>{let r;try{r=f()}catch(e){r='throw '+e.name+': '+e.message.slice(0,50)}__log(n+' | '+r)};
const map=new Map,prox=new Proxy({},{}),pr=Promise.resolve(1),dt=new Date(1),nat=Math.max,ws=new WeakSet,ab=new ArrayBuffer(1),it=[][Symbol.iterator](),gn=(function*(){})(),dv=new DataView(ab),wr=new WeakRef({}),st=new Set;
function A(){return map} function B(){return prox} function C(){return pr} function D(){return nat} function Ew(){return ws} function F(){return ab} function G(){return it} function H(){return gn} function I(){return dv} function J(){return dt} function K(){return wr} class L{constructor(){return st}}
function t(K,want){let bad=0;for(let i=0;i<20000;i++){if(new K()!==want)bad++}return bad}
function t1(){let b=0;for(let i=0;i<20000;i++)if(new A()!==map)b++;return b}
function t2(){let b=0;for(let i=0;i<20000;i++)if(new B()!==prox)b++;return b}
function t3(){let b=0;for(let i=0;i<20000;i++)if(new C()!==pr)b++;return b}
function t4(){let b=0;for(let i=0;i<20000;i++)if(new D()!==nat)b++;return b}
function t5(){let b=0;for(let i=0;i<20000;i++)if(new Ew()!==ws)b++;return b}
function t6(){let b=0;for(let i=0;i<20000;i++)if(new F()!==ab)b++;return b}
function t7(){let b=0;for(let i=0;i<20000;i++)if(new G()!==it)b++;return b}
function t8(){let b=0;for(let i=0;i<20000;i++)if(new H()!==gn)b++;return b}
function t9(){let b=0;for(let i=0;i<20000;i++)if(new I()!==dv)b++;return b}
function t10(){let b=0;for(let i=0;i<20000;i++)if(new J()!==dt)b++;return b}
function t11(){let b=0;for(let i=0;i<20000;i++)if(new K()!==wr)b++;return b}
function t12(){let b=0;for(let i=0;i<20000;i++)if(new L()!==st)b++;return b}
class Obs{constructor(){this.v=1;return new Proxy(this,{get:(t,k)=>k==='z'?'trap':t[k]})}}
function t13(){let b=0;for(let i=0;i<20000;i++)if(new Obs().z!=='trap')b++;return b}
[t1,t2,t3,t4,t5,t6,t7,t8,t9,t10,t11,t12,t13].forEach((f,i)=>P(['Map','Proxy','Promise','native fn','WeakSet','ArrayBuffer','Iterator','Generator','DataView','Date','WeakRef','class Set','class returns Proxy'][i],f));
function app(f,x){return f.apply(null,x)}
P('apply accessor hot',()=>{const f=(a,b)=>a+':'+b;for(let i=0;i<20000;i++)app(f,[1,2]);const a=[1,2];Object.defineProperty(a,0,{get:()=>'G'});return app(f,a)+app(f,[1,2])});
P('apply hole hot',()=>{const f=(a,b)=>a+':'+b;for(let i=0;i<20000;i++)app(f,[1,2]);Array.prototype[1]='H';const r=app(f,[5,,]);delete Array.prototype[1];return r});
P('deep ctor overflow',()=>{let d=0;class Z{constructor(){d++;this.a=new Z}}let r='';for(let i=0;i<3;i++)try{new Z}catch(e){r+=e.name}return r});
P('rest overflow+gc',()=>{let n=0;const f=(k,...r)=>k?f(k-1,...r,k).length+1:r;let x;for(let i=0;i<3000;i++)x=f(7);return JSON.stringify(x)});
function mk(d){return d?{l:mk(d-1),r:mk(d-1)}:null}
P('ctor gc nested',()=>{class T{constructor(d){this.l=d?new T(d-1):null;this.x=[d];this.r=d?new T(d-1):null}c(){return this.x[0]+(this.l?this.l.c()+this.r.c():0)}}let s=0;for(let i=0;i<120;i++)s+=new T(9).c();return s});
P('call in rest gc',()=>{const f=(...r)=>{const o={r};return o};let s=0;let keep=[];for(let i=0;i<300000;i++){const o=f({i},[i]);if(i%50000==0)keep.push(o)}return keep.map(o=>o.r[0].i+':'+o.r[1][0]).join()});
P('ctor override kinds',()=>{const mk={Map:()=>new Map,Set:()=>new Set,Promise:()=>Promise.resolve(),WeakMap:()=>new WeakMap,WeakSet:()=>new WeakSet,WeakRef:()=>new WeakRef({}),Date:()=>new Date,AB:()=>new ArrayBuffer(1),DV:()=>new DataView(new ArrayBuffer(1)),U8:()=>new Uint8Array(1),Err:()=>new Error('x'),Proxy:()=>new Proxy({},{}),FnProxy:()=>new Proxy(()=>1,{}),native:()=>Math.max,bound:()=>(()=>1).bind(),gen:()=>(function*(){})(),iter:()=>[][Symbol.iterator](),miter:()=>new Map().values(),arr:()=>[1],re:()=>/a/,args:()=>(function(){return arguments})(),str:()=>new String('a'),sym:()=>Object(Symbol()),prim:()=>'s',symp:()=>Symbol(),big:()=>1n,nul:()=>null};const o=[];for(const k in mk){const v=mk[k]();function F(){this.q=1;return v}class C{constructor(){this.q=1;return v}}let a,b;for(let i=0;i<400;i++){a=new F;b=new C}o.push(k+(a===v)+(b===v))}return o.join(' ')});
P('ctor override proxy inherit',()=>{class Obs{constructor(){return new Proxy(this,{get:(t,k)=>k==='z'?'trap':t[k]})}}class S extends Obs{constructor(){super();this.a=1}}let r,q;for(let i=0;i<400;i++){r=new S().z;q=new Obs().z}return r+q});
P('apply accessor',()=>{const f=(a,b)=>a+':'+b;const a=[1,2];const g=x=>f.apply(null,x);for(let i=0;i<400;i++)g([1,2]);Object.defineProperty(a,0,{get:()=>'G'});return g(a)+f(...a)});
P('apply hole proto',()=>{const f=(a,b)=>a+':'+b;const g=x=>f.apply(null,x);for(let i=0;i<400;i++)g([1,2]);Array.prototype[1]='H';const r=g([5,,]);delete Array.prototype[1];return r});
P('apply len',()=>{const f=function(){return arguments.length};const g=x=>f.apply(null,x);const a=[1,2];a.length=6;const r=[g(a)];const b=[];b[4]=1;r.push(g(b));const s=[];s[100]=1;r.push(g(s));return r});
P('apply subclass',()=>{class A extends Array{get length(){return 1}}const f=(a,b)=>a+':'+b;let r;const a=new A;for(let i=0;i<400;i++)r=f.apply(null,a);return r});
P('getter ctor chain',()=>{class A{constructor(){this.t=new.target.name}}class B extends A{}class C extends B{}let r;for(let i=0;i<400;i++)r=new C().t+new B().t+new A().t;return r});
P('same class twice',()=>{const M=B=>class extends B{};class R{constructor(){this.r=1}}const X=M(R);let r;for(let i=0;i<400;i++)r=new X().r;return r});
P('fn ctor inherits',()=>{function A(x){this.a=x}function B(x,y){A.call(this,x);this.b=y}B.prototype=Object.create(A.prototype);B.prototype.constructor=B;let r;for(let i=0;i<400;i++)r=new B(1,2);return [r,r instanceof A]});
P('new w/ this escape',()=>{let k;class A{constructor(){k=this;throw 1}}let c=0;for(let i=0;i<400;i++){try{new A}catch{c+=k instanceof A}}return c});
P('new nested gc',()=>{class T{constructor(d){this.l=d?new T(d-1):null;this.r=d?new T(d-1):null}c(){return 1+(this.l?this.l.c()+this.r.c():0)}}let s=0;for(let i=0;i<60;i++)s+=new T(9).c();return s});"#;

const SEM_CONSTRUCT_EXPECTED: &str = r#"Map | 0
Proxy | 0
Promise | 0
native fn | 0
WeakSet | 0
ArrayBuffer | 0
Iterator | 0
Generator | 0
DataView | 0
Date | 0
WeakRef | 0
class Set | 0
class returns Proxy | 0
apply accessor hot | G:21:2
apply hole hot | 5:H
deep ctor overflow | RangeErrorRangeErrorRangeError
rest overflow+gc | null
ctor gc nested | 121560
call in rest gc | 0:0,50000:50000,100000:100000,150000:150000,200000:200000,250000:250000
ctor override kinds | Maptruetrue Settruetrue Promisetruetrue WeakMaptruetrue WeakSettruetrue WeakReftruetrue Datetruetrue ABtruetrue DVtruetrue U8truetrue Errtruetrue Proxytruetrue FnProxytruetrue nativetruetrue boundtruetrue gentruetrue itertruetrue mitertruetrue arrtruetrue retruetrue argstruetrue strtruetrue symtruetrue primfalsefalse sympfalsefalse bigfalsefalse nulfalsefalse
ctor override proxy inherit | traptrap
apply accessor | G:2G:2
apply hole proto | 5:H
apply len | 6,5,101
apply subclass | undefined:undefined
getter ctor chain | CBA
same class twice | 1
fn ctor inherits | [object Object],true
new w/ this escape | 400
new nested gc | 61380"#;

const SEM_MIXINS_JS: &str = r#"const P=(n,f)=>{let r;try{r=f()}catch(e){r='throw '+e.name+e.message.slice(0,40)}__log(n+' | '+(typeof r==='string'?r:JSON.stringify(r)))};
class A{h(){return 'A'}static s(){return 'sA'}}
P('mix1',()=>{const M=B=>class extends B{h(){return 'M'+super.h()}};return new(M(A))().h()});
P('mix2',()=>{const M=B=>class extends B{h(){return 'M'+super.h()}};return new(M(M(A)))().h()});
P('mix2 named',()=>{const M=B=>class Z extends B{h(){return 'M'+super.h()}};return new(M(M(A)))().h()});
P('two mixins',()=>{const M=B=>class extends B{h(){return 'M'+super.h()}},K=B=>class extends B{h(){return 'K'+super.h()}};return new(K(M(A)))().h()});
P('two instances',()=>{const M=B=>class extends B{h(){return 'M'+super.h()}};class Z{h(){return 'Z'}};const x=M(A),y=M(Z);return new x().h()+new y().h()+new x().h()});
P('mix ctor',()=>{const M=B=>class extends B{constructor(){super();this.n=(this.n||0)+1}};return new(M(M(A)))().n});
P('mix fields',()=>{const M=B=>class extends B{x=(super.h?1:0)};return new(M(M(A)))().x});
P('loop classes',()=>{let C=A;for(let i=0;i<3;i++){const B=C;C=class extends B{h(){return i+super.h()}}}return new C().h()});
P('loop classes2',()=>{let C=A;for(let i=0;i<3;i++){C=class extends C{h(){return i+super.h()}}}return new C().h()});
P('reassigned base',()=>{let B=class{h(){return 1}};class C extends B{h(){return super.h()}}B=class{h(){return 2}};return new C().h()});
P('derived chain',()=>{class B extends A{h(){return 'B'+super.h()}}class C extends B{h(){return 'C'+super.h()}}return new C().h()});
P('method moved',()=>{class B extends A{h(){return super.h()}}const o={h:B.prototype.h,__proto__:{h:()=>'no'}};return o.h()});
P('ctor super reproto',()=>{class B extends A{constructor(){super()}}Object.setPrototypeOf(B,function(){this.k=1});return new B().k});
P('spread arr n',()=>[...Array(3)].map((_,i)=>i));
P('spread keys',()=>[...Array(3).keys()]);
P('math spread',()=>Math.max(...[1,,3]));
P('d:B captured',()=>{const M=(B,n)=>class extends B{static nm=n;h(){return n+(B.nm||'root')}};const X=M(A,1),Y=M(X,2);return new Y().h()+new X().h()});
P('d:B.prototype',()=>{const M=(B,n)=>class extends B{h(){return n+B.prototype.h.call(this)}};return new(M(M(A,1),2))().h()});
P('d:gpo',()=>{const M=(B,n)=>class extends B{};const X=M(A,1),Y=M(X,2);return[Object.getPrototypeOf(Y)===X,Object.getPrototypeOf(X)===A,Object.getPrototypeOf(Y.prototype)===X.prototype]});
P('d:super static',()=>{const M=(B,n)=>class extends B{static s(){return n+super.s()}};return M(M(A,1),2).s()});
P('d:super.h once',()=>{const M=(B,n)=>class extends B{h(){return n+super.h()}};const X=M(A,1);const Y=M(X,2);return new X().h()});
P('d:super.h order',()=>{const M=(B,n)=>class extends B{h(){return n+super.h()}};const X=M(A,1);const x=new X().h();const Y=M(X,2);return x+new X().h()+new Y().h()});
P('d:computed',()=>{const M=(B,n)=>class extends B{h(){return n+super['h']()}};return new(M(M(A,1),2))().h()});
P('d:arrow in',()=>{const M=(B,n)=>class extends B{h(){return n+(()=>super.h())()}};return new(M(M(A,1),2))().h()});
P('d:fnexpr',()=>{function M(B,n){return class extends B{h(){return n+super.h()}}}return new(M(M(A,1),2))().h()});
P('d:stmt',()=>{function M(B,n){class Q extends B{h(){return n+super.h()}}return Q}return new(M(M(A,1),2))().h()});
P('d:call expr heritage',()=>{const id=x=>x;const M=(B,n)=>class extends id(B){h(){return n+super.h()}};return new(M(M(A,1),2))().h()});
P('d:two-arg ctor',()=>{const M=(B,n)=>class extends B{constructor(){super();this.l=(this.l||'')+n}};return new(M(M(A,1),2))().l});"#;

const SEM_MIXINS_EXPECTED: &str = r#"mix1 | MA
mix2 | MMA
mix2 named | MMA
two mixins | KMA
two instances | MAMZMA
mix ctor | 2
mix fields | 1
loop classes | 210A
loop classes2 | 210A
reassigned base | 1
derived chain | CBA
method moved | A
ctor super reproto | 1
spread arr n | [0,1,2]
spread keys | [0,1,2]
math spread | null
d:B captured | 31root
d:B.prototype | 21A
d:gpo | [true,true,true]
d:super static | 21sA
d:super.h once | 1A
d:super.h order | 1A1A21A
d:computed | 21A
d:arrow in | 21A
d:fnexpr | 21A
d:stmt | 21A
d:call expr heritage | 21A
d:two-arg ctor | 12"#;

const SEM_ITER_SUPER_JS: &str = r#"const N=400;const P=(n,f)=>{let r;try{r=f()}catch(e){r='throw '+e.message}__log(n+' | '+(typeof r==='string'?r:JSON.stringify(r)))};
P('size cold',()=>{const m=new Map([[1,1]]);return[m.size,new Set([1]).size]});
P('size loop top',()=>{const m=new Map([[1,1]]);let r=[];for(let i=0;i<3;i++)r.push(m.size);return r});
P('size create',()=>{const m=new Map;try{return String(Object.create(m).size)}catch(e){return e.name}});
P('size s+=',()=>{const m=new Map([[1,1]]);let s=0;for(let i=0;i<5;i++)s+=m.size;return s});
P('size after Map.prototype patched',()=>{const o=Map.prototype.get;Map.prototype.get=1;Map.prototype.get=o;const m=new Map([[1,1]]);return String(m.size)});
P('size own',()=>{const m=new Map([[1,1]]);m.foo=1;return String(m.size)});
P('regexp getters',()=>{const r=/a/g;r.foo=1;return r.flags+r.source+r.global+E(()=>Object.create(r).flags)});
function E(f){try{return String(f())}catch(e){return e.name}}
P('super 1',()=>{class A{m(){return 1}}class B extends A{m(){return super.m()}}const b=new B;b.m();Object.setPrototypeOf(B.prototype,{m:()=>3});return b.m()});
P('super 1b',()=>{class A{m(){return 1}}class B extends A{m(){return super.m()}}Object.setPrototypeOf(B.prototype,{m:()=>3});return new B().m()});
P('super missing',()=>{class A{}class B extends A{get p(){return super.zz}}return String(new B().p)});
P('super after setproto null',()=>{class A{}class B extends A{p(){return super.zz}}Object.setPrototypeOf(B.prototype,null);const o=Object.create(B.prototype);return E(()=>o.p())});
P('super static',()=>{class A{static f(){return 1}}class B extends A{static f(){return super.f()}}B.f();Object.setPrototypeOf(B,{f:()=>3});return B.f()});
P('super ctor reproto',()=>{class A{constructor(){this.k='A'}}class B extends A{constructor(){super()}}new B;Object.setPrototypeOf(B,class C{constructor(){this.k='C'}});return new B().k});
P('super set',()=>{class A{}class B extends A{s(){super.q=1}}const o={set q(v){this.got=v}};Object.setPrototypeOf(B.prototype,o);const b=new B;b.s();return b});
P('spread holes',()=>{const a=[...[1,,3]],b=[...Array(3)];return[1 in a,Object.keys(b).length,b.map(()=>1)]});
P('spread holes hot',()=>{let r;for(let i=0;i<N;i++){const h=[1,,3];r=[...h]}return 1 in r});
P('rest holes',()=>{const[a,...r]=[1,,3];return 0 in r});
P('from holes',()=>{return[1 in Array.from([1,,3]),0 in Array.of(undefined),1 in ((...r)=>r)(...[1,,3])]});
P('it.next in loop',()=>{let r;for(let k=0;k<N;k++){r=[];const it=[1,2,3,4,5,6][Symbol.iterator]();for(const x of it){r.push(x);it.next()}}return r});
P('it partially used',()=>{let r;for(let k=0;k<N;k++){r=[];const it=[1,2,3,4,5][Symbol.iterator]();it.next();for(const x of it){r.push(x);if(x==3)break}r.push(...it)}return r});
P('it break resume',()=>{const it=[1,2,3,4,5].values();const r=[];for(const x of it){r.push(x);break}for(const x of it){r.push(x);break}const [q]=it;r.push(q);return r.concat([...it])});
P('entries/keys',()=>{let r;for(let k=0;k<N;k++){r=[];for(const [i,x] of ['a','b'].entries())r.push(i+x);for(const i of [7,8].keys())r.push(i)}return r});
P('exhausted then push',()=>{const a=[1];const it=a.values();for(const x of it);a.push(2);return[it.next(),it.next()]});
P('exhausted hot',()=>{let r;for(let k=0;k<N;k++){const a=[1,2];const it=a.values();for(const x of it);a.push(5);r=it.next()}return r});
P('iter with gc',()=>{let bad=0;for(let k=0;k<3000;k++){let s=0;for(const x of [1,2,3,4]){const g=[];for(let j=0;j<20;j++)g.push({j});s+=x}if(s!==10)bad++}return bad});
P('Array subclass plain',()=>{class A extends Array{}const a=new A;a.push(1,2);let s=0;for(const x of a)s+=x;return s});
P('Array subclass override',()=>{class A extends Array{*[Symbol.iterator](){yield 7}}const a=new A;a.push(1);const r=[];for(const x of a)r.push(x);return r});
P('Map subclass override',()=>{class A extends Map{*[Symbol.iterator](){yield 7}}const a=new A;a.set(1,1);const r=[];for(const x of a)r.push(x);return r.concat([...a],Array.from(a),new Set(a).size,Object.keys([...a]).length)});
P('Array subclass Array.from',()=>{class A extends Array{*[Symbol.iterator](){yield 7}}const a=new A;a.push(1);return[Array.from(a),[...a],[...new Set(a)],Math.max(...a)]});
P('array elem getter idx',()=>{const a=[1,2];Object.defineProperty(a,1,{get:()=>'G'});const [x,y]=a;return[y,[...a][1],Array.from(a)[1],Math.max.apply(0,[1]),((...r)=>r[1])(...a)]});
P('new.target fns',()=>{let r;function A(){return{t:typeof new.target}}for(let i=0;i<N;i++)r=[new A().t,A().t];return r});"#;

const SEM_ITER_SUPER_EXPECTED: &str = r#"size cold | [1,1]
size loop top | [1,1,1]
size create | TypeError
size s+= | 5
size after Map.prototype patched | 1
size own | 1
regexp getters | gatrueTypeError
super 1 | 3
super 1b | 3
super missing | undefined
super after setproto null | TypeError
super static | 3
super ctor reproto | C
super set | {"got":1}
spread holes | [true,3,[1,1,1]]
spread holes hot | true
rest holes | true
from holes | [true,true,true]
it.next in loop | [1,3,5]
it partially used | [2,3,4,5]
it break resume | [1,2,3,4,5]
entries/keys | ["0a","1b",0,1]
exhausted then push | [{"done":true},{"done":true}]
exhausted hot | {"done":true}
iter with gc | 0
Array subclass plain | 3
Array subclass override | [7]
Map subclass override | [7,7,7,1,1]
Array subclass Array.from | [[7],[7],[7],7]
array elem getter idx | ["G","G","G",1,"G"]
new.target fns | ["function","undefined"]"#;

const SEM_PROTO_STRINGS_JS: &str = r#"const P=(n,f)=>{let r;try{r=f()}catch(e){r='throw '+e.name+e.message.slice(0,40)}__log(n+' | '+(typeof r==='string'?r:JSON.stringify(r)))};
const E=f=>{try{return String(f())}catch(e){return e.name}};
P('proto=array',()=>{const o=Object.create([1,2]);return[E(()=>o.length),E(()=>o[0]),E(()=>typeof o.push),E(()=>o.join()),0 in o,'length' in o,'push' in o]});
P('proto=array sub',()=>{function S(){}S.prototype=[];const s=new S;s.push(1,2);return[E(()=>s.length),E(()=>s[0]),E(()=>typeof s.map),s instanceof Array]});
P('proto=fn',()=>{const f=function q(a){};f.k=1;const o=Object.create(f);return[E(()=>o.k),E(()=>typeof o.call),E(()=>o.name),E(()=>o.length),'k' in o]});
P('proto=map',()=>{const m=new Map;m.k=1;const o=Object.create(m);return[E(()=>o.k),E(()=>typeof o.get),E(()=>o.size),'k' in o]});
P('proto=proxy',()=>{const o=Object.create(new Proxy({},{get:(t,k)=>'P'+String(k)}));return E(()=>o.zz)});
P('proto=regexp',()=>{const o=Object.create(/a/);return[E(()=>o.source),E(()=>typeof o.test),E(()=>o.lastIndex)]});
P('proto=date',()=>E(()=>Object.create(new Date).getTime()));
P('proto=string obj',()=>{const o=Object.create(new String('ab'));return[E(()=>o.length),E(()=>o[1])]});
P('proto=typed',()=>{const o=Object.create(new Uint8Array(2));return[E(()=>o[0]),E(()=>o.length)]});
P('forin proto=array',()=>{const r=[];for(const k in Object.create([5,6]))r.push(k);return r});
P('array setproto',()=>{const a=[1];Object.setPrototypeOf(a,{z:1,f(){return 2}});return[a.z,a.f(),typeof a.push,a instanceof Array]});
P('sur lit',()=>['\ud83d'.length,'\ud83d'.charCodeAt(0),'\ud83d'==='\ude00','\ud83d\ude00'==='😀',('\ud83d'+'\ude00')==='😀',JSON.stringify('\ud83d')]);
P('sur split',()=>{const a='a😀b'.split('');return[a.length,a[1].charCodeAt(0),a.join('')==='a😀b']});
P('sur slice',()=>{const s='a😀b';return[s.slice(0,2).length,s.slice(0,2).charCodeAt(1),s.slice(2).charCodeAt(0),(s.slice(0,2)+s.slice(2))===s,s.substring(1,2).length]});
P('sur charAt',()=>['😀'.charAt(0).charCodeAt(0),'😀'.at(1).charCodeAt(0),'😀'.at(1).length]);
P('sur fromCharCode',()=>{const h=String.fromCharCode(0xd83d),l=String.fromCharCode(0xde00);return[h.length,h.charCodeAt(0),h===l,h+l==='😀',[h,l].join('')==='😀',String.fromCharCode(0xd83d,0xde00)==='😀',(h+l).length]});
P('sur rev',()=>'a😀b'.split('').reverse().join('').length);
P('sur build',()=>{let o='';const s='x😀é';for(let i=0;i<s.length;i++)o+=s[i];return[o===s,o.length]});
P('sur build2',()=>{let o='';const s='x😀é';for(let i=0;i<s.length;i++)o+=String.fromCharCode(s.charCodeAt(i));return[o===s,o.length]});
P('sur regex pair',()=>['a😀'.replace(/[\ud800-\udbff][\udc00-\udfff]/g,'_'),encodeURIComponent('😀')]);
P('sur key',()=>{const o={};o['\ud83d']=1;o['\ude00']=2;return Object.keys(o).length});
P('sur well',()=>['\ud83d'.isWellFormed(),'\ud83d'.toWellFormed().charCodeAt(0),E(()=>encodeURIComponent('\ud83d'))]);
P('acc idx',()=>{const a=[1,2];Object.defineProperty(a,0,{get:()=>'G'});let r=[];for(const x of a)r.push(x);return[r,a.slice(),a.map(x=>x),a.indexOf('G'),a.join(),JSON.stringify(a),a.concat([3]),Array.from(a)]});
P('super prop kinds',()=>{const R=[];class A{get g(){return 'g'+this.i}static s=5;m(){return 'm'}}class B extends A{i=1;t(){return super.g+super['m']()+typeof super.toString+super.constructor.name}static t(){return super.s}}R.push(new B().t(),B.t());return R});
P('super mixin',()=>{const M=B=>class extends B{h(){return 'M'+super.h()}};class A{h(){return 'A'}}class C extends M(M(A)){h(){return 'C'+super.h()}}return new C().h()});"#;

const SEM_PROTO_STRINGS_EXPECTED: &str = r#"proto=array | ["2","1","function","1,2",true,true,true]
proto=array sub | ["2","1","function",true]
proto=fn | ["1","function","q","1",true]
proto=map | ["1","function","TypeError",true]
proto=proxy | Pzz
proto=regexp | ["TypeError","function","0"]
proto=date | TypeError
proto=string obj | ["2","b"]
proto=typed | ["0","TypeError"]
forin proto=array | ["0","1"]
array setproto | [1,2,"undefined",false]
sur lit | [1,55357,false,true,true,"\"\\ud83d\""]
sur split | [4,55357,true]
sur slice | [2,55357,56832,true,1]
sur charAt | [55357,56832,1]
sur fromCharCode | [1,55357,false,true,true,true,2]
sur rev | 4
sur build | [true,4]
sur build2 | [true,4]
sur regex pair | ["a_","%F0%9F%98%80"]
sur key | 2
sur well | [false,65533,"URIError"]
acc idx | [["G",2],["G",2],["G",2],0,"G,2","[\"G\",2]",["G",2,3],["G",2]]
super prop kinds | ["g1mfunctionA",5]
super mixin | CMMA"#;

const SEM_PATHS_JS: &str = r#"// Plan 04 review: attacks on the new fast paths. One line per case. Compared with Node in all modes.
const N=400;
function T(name,f){let r;try{r=f()}catch(e){r='throw '+(e&&e.name)+':'+(e&&e.message)}__log(name+' | '+(typeof r==='string'?r:JSON.stringify(r)))}
function E(f){try{return f()}catch(e){return e.name}}
// iterator guard
const AIP=Object.getPrototypeOf([][Symbol.iterator]()),MIP=Object.getPrototypeOf(new Map()[Symbol.iterator]()),SIP=Object.getPrototypeOf(new Set()[Symbol.iterator]()),STP=Object.getPrototypeOf(''[Symbol.iterator]()),IP=Object.getPrototypeOf(AIP);
function sum(a){let s=0;for(const x of a)s+=x;return s}
function des(a){const [x,y=9,...z]=a;return x+':'+y+':'+z}
for(let i=0;i<N;i++){sum([1,2]);des([1,2,3,4])}
T('iter grow',()=>{const a=[1,2,3];let n=0;for(const x of a){if(n++<5)a.push(x)}return n+','+a.length});
T('iter shrink',()=>{const a=[1,2,3,4,5];const o=[];for(const x of a){o.push(x);a.length=2}return o});
T('iter holes',()=>{const o=[];for(let k=0;k<N;k++){o.length=0;for(const x of [1,,3])o.push(String(x))}return o});
T('iter hole proto',()=>{Array.prototype[1]='P';const o=[];for(let k=0;k<N;k++){o.length=0;for(const x of [1,,3])o.push(x)}const [a,b]=[1,,3];delete Array.prototype[1];return o.join()+b});
T('iter to sparse',()=>{const a=[1,2,3];const o=[];for(const x of a){o.push(x);if(o.length==1){a[5000]=7;delete a[1]}if(o.length>4)break}return o.map(String)});
T('iter to getter',()=>{const a=[1,2,3];const o=[];for(const x of a){o.push(x);Object.defineProperty(a,2,{get(){return 'G'},configurable:true})}return o});
T('iter proxy',()=>{const t=[];const p=new Proxy([1,2],{get(o,k,r){t.push(String(k));return Reflect.get(o,k,r)}});const s=sum(p);return s+t.join()});
T('iter subclass',()=>{class A extends Array{*[Symbol.iterator](){yield 7}}const a=new A(1,2,3);return sum(a)+','+des(a)+[...a]+Math.max(...a)});
T('iter own',()=>{const a=[1,2];a[Symbol.iterator]=function*(){yield 5};return sum(a)+','+des(a)+[...a]});
T('iter setproto',()=>{const a=[1,2];Object.setPrototypeOf(a,{[Symbol.iterator]:function*(){yield 8}});return sum(a)});
T('iter setproto null',()=>{const a=[1,2];Object.setPrototypeOf(a,null);return E(()=>sum(a))+E(()=>des(a))+E(()=>[...a])+E(()=>Math.max(...a))});
T('iter next patched mid',()=>{const old=AIP.next;const o=[];try{for(const x of [1,2,3,4]){o.push(x);if(x==2)AIP.next=function(){return{done:true}}}for(const x of [1,2])o.push(x)}finally{AIP.next=old}for(const x of [8])o.push(x);return o});
T('iter next deleted',()=>{const d=Object.getOwnPropertyDescriptor(AIP,'next');delete AIP.next;const r=E(()=>sum([1]))+E(()=>[...[1]])+E(()=>des([1]));Object.defineProperty(AIP,'next',d);return r+sum([1,2])});
T('iter next getter',()=>{const d=Object.getOwnPropertyDescriptor(AIP,'next');let c=0;Object.defineProperty(AIP,'next',{get(){c++;return d.value},configurable:true});sum([1,2,3]);des([1,2]);const k=c;Object.defineProperty(AIP,'next',d);return k});
T('iter return added',()=>{let c=0;AIP.return=function(){c++;return{}};for(const x of [1,2])break;const [q]=[1,2];const r=c;delete AIP.return;return r});
T('iter return on IP',()=>{let c=0;IP.return=function(){c++;return{}};for(const x of [1,2])break;const [q]=[1,2];try{for(const x of [1])throw 1}catch{}const r=c;delete IP.return;return r});
T('iter return on Object.prototype',()=>{let c=0;Object.prototype.return=function(){c++;return{}};for(const x of [1,2])break;const [q]=[1,2];for(const x of new Map([[1,2]]))break;const r=c;delete Object.prototype.return;return r});
T('AP iterator replaced',()=>{const o=Array.prototype[Symbol.iterator];Array.prototype[Symbol.iterator]=function*(){yield 42};const r=[sum([1]),Math.max(...[1]),des([1])];Array.prototype[Symbol.iterator]=o;return r.join('/')+sum([1])});
T('AP proto swapped',()=>{const o=Object.getPrototypeOf(AIP);const c={next(){return{done:true}}};Object.setPrototypeOf(AIP,c);const r=sum([1,2]);Object.setPrototypeOf(AIP,o);return r});
T('Reflect.set next',()=>{const old=AIP.next;Reflect.set(AIP,'next',()=>({done:true}));const r=sum([1,2]);Reflect.set(AIP,'next',old);return r+','+sum([1,2])});
T('Object.assign next',()=>{const old=AIP.next;Object.assign(AIP,{next:()=>({done:true})});const r=sum([1,2]);AIP.next=old;return r+','+sum([1,2])});
T('map next patched',()=>{const old=MIP.next;MIP.next=()=>({done:true});const m=new Map([[1,2]]);let c=0;for(const x of m)c++;const r=[c,[...m].length,Array.from(m).length,new Map(m).size];MIP.next=old;return r.concat([...m].length)});
T('set next patched',()=>{const old=SIP.next;SIP.next=()=>({done:true});const m=new Set([1,2]);const r=[[...m].length,Array.from(m).length,new Set(m).size];SIP.next=old;return r.concat([...m].length)});
T('str next patched',()=>{const old=STP.next;STP.next=()=>({done:true});const r=[[...'abc'].length,Array.from('abc').length,des('abc')];STP.next=old;return r.concat([...'abc'].length)});
T('map mutate in loop',()=>{const m=new Map([[1,1],[2,2],[3,3]]);const o=[];for(const [k] of m){o.push(k);if(k==1){m.delete(2);m.set(4,4)}if(k==3){m.delete(1);m.set(1,1)}if(o.length>9)break}return o});
T('map clear in loop',()=>{const m=new Map([[1,1],[2,2]]);const o=[];for(const [k] of m){o.push(k);if(o.length<3){m.clear();m.set(k+10,1)}}return o});
T('nested same array',()=>{const a=[1,2,3];let s='';for(const x of a)for(const y of a)s+=x*y+' ';return s});
T('many nested iters',()=>{const a=[1,2];let s=0;for(const b of a)for(const c of a)for(const d of a)for(const e of a)for(const f of a)for(const g of a)for(const h of a)for(const i of a)for(const j of a)s+=j*b;return s});
T('iter escapes gen',()=>{function*g(){for(const x of [1,2,3])yield x}const a=[...Array(40)].map(()=>g());let s='';for(let k=0;k<4;k++)for(const q of a){const r=q.next();s+=r.done?'d':r.value}return s});
T('iter recursion',()=>{const t=[1,[2,[3,[4]],5],6];function f(a){let s='';for(const x of a)s+=typeof x==='object'?f(x):x;return s}let r;for(let i=0;i<N;i++)r=f(t);return r});
T('destr default eval',()=>{let c=0;const f=a=>{const [x=(c++,7),y=(c++,8)]=a;return x+y};let r;for(let i=0;i<N;i++)r=f([undefined,null]);return r+','+c});
T('destr swap',()=>{let a=[1,2,3];for(let i=0;i<N+1;i++)[a[0],a[2]]=[a[2],a[0]];return a});
T('destr elision',()=>{const f=a=>{const [,b,,d]=a;return b+','+d};let r;for(let i=0;i<N;i++)r=f([1,2,3]);return r});
T('typedarray iter',()=>{const u=new Uint8Array([1,2,3]);let r;for(let i=0;i<N;i++)r=sum(u);const o=u.constructor.prototype;return r+des(u)});
T('arguments iter',()=>{function f(){let s=0;for(const x of arguments)s+=x;return s+Math.max(...arguments)}let r;for(let i=0;i<N;i++)r=f(1,2,3);return r});
// ctor
T('ctor proto swap',()=>{class A{constructor(){this.x=1}}let r;for(let i=0;i<N;i++)r=new A;const f=function F(){this.x=1};for(let i=0;i<N;i++)new f;f.prototype={k:7};const a=new f;f.prototype=5;const b=new f;return a.k+','+(Object.getPrototypeOf(b)===Object.prototype)});
T('ctor returns obj',()=>{class A{constructor(k){this.x=1;if(k)return{y:2};}}let o=[];for(let i=0;i<N;i++)o=[new A(0),new A(1)];return o});
T('ctor returns prim',()=>{function A(){this.x=1;return 5}let o;for(let i=0;i<N;i++)o=new A;return o});
T('ctor class call',()=>{class A{};const c=f=>f();for(let i=0;i<N;i++)E(()=>c(A));return E(()=>c(A))+E(()=>A.call({}))+E(()=>A.apply({},[]))});
T('ctor fields order',()=>{const t=[];class A{a=t.push('a');['b'+1]=t.push('b');#c=t.push('c');constructor(){t.push('ctor')}}let r;for(let i=0;i<N;i++){t.length=0;r=new A}return t.join()+JSON.stringify(r)});
T('ctor new.target',()=>{function A(){this.t=new.target===A}const g=()=>new A;let r;for(let i=0;i<N;i++)r=g().t;const o={};A.call(o);const z=Reflect.construct(A,[],Object);return[r,o.t,z.t]});
T('ctor Reflect newtarget',()=>{class A{constructor(){this.n=new.target.name}}class B{}for(let i=0;i<N;i++)new A;const r=Reflect.construct(A,[],B);return r.n+(r instanceof B)});
T('derived',()=>{class A{constructor(a){this.a=a}m(){return 1}}class B extends A{constructor(a){super(a);this.b=2}m(){return super.m()+1}}let r;for(let i=0;i<N;i++)r=new B(i);return JSON.stringify(r)+r.m()});
T('derived this tdz',()=>{class A{}class B extends A{constructor(k){if(k)super();return}}for(let i=0;i<N;i++)new B(1);return E(()=>new B(0))+E(()=>{class C extends A{constructor(){super();super()}}new C})});
T('derived null',()=>{class C extends null{constructor(){super()}}return E(()=>new C)});
T('ctor throws',()=>{class A{constructor(k){if(k)throw new RangeError('z');this.a=1}}let c=0;for(let i=0;i<N;i++)try{new A(i&1)}catch(e){c++}return c});
T('ctor proto setter',()=>{let g=0;function A(){this.v=1}for(let i=0;i<N;i++)new A;Object.defineProperty(A.prototype,'v',{set(x){g+=x},configurable:true});const o=new A;return g+JSON.stringify(o)});
T('ctor proto frozen prop',()=>{'use strict';function A(){this.v=1}for(let i=0;i<N;i++)new A;Object.defineProperty(A.prototype,'v',{value:9,writable:false});return E(()=>new A().v)});
T('ctor getter prototype',()=>{let c=0;const F=function(){}.bind();Object.defineProperty(F,'prototype',{get(){c++;return null}});new F;const P=new Proxy(class{},{get(o,k,r){c+=k==='prototype'?10:0;return Reflect.get(o,k,r)}});new P;return c});
// call/apply/spread/rest
function th(){return typeof this}function ths(){'use strict';return typeof this}function ar(){return arguments.length+':'+[].join.call(arguments)}
T('call this',()=>{let r;for(let i=0;i<N;i++)r=[th.call(1),ths.call(1),th.call(null),ths.call(null),ths.call('s'),th.call(),ths.call()];return r});
T('call missing args',()=>{const f=(a,b=5,c)=>a+','+b+','+c;let r;for(let i=0;i<N;i++)r=f.call(0,1)+f.apply(0,[1,undefined,3])+f.apply(0)+f.apply(0,null)+f(...[1]);return r});
T('apply arguments',()=>{let r;for(let i=0;i<N;i++)r=ar.apply(0,[1,2])+ar.apply(0,{length:2,0:'a'})+ar.apply(0,[,1])+ar(...[1,,3])+ar.call(0,1,2,3);return r});
T('apply holes proto',()=>{const g=a=>ar.apply(0,a)+ar(...a);for(let i=0;i<N;i++)g([1,2]);Array.prototype[0]='Z';const r=g([,1]);delete Array.prototype[0];return r});
T('apply 7-10',()=>{let r='';for(let n=6;n<11;n++){const a=Array.from({length:n},(_,i)=>i);for(let i=0;i<N;i++)ar.apply(0,a);r+=ar.apply(0,a)+ar(...a)+' '}return r});
T('call own prop',()=>{const f=()=>1;const g=h=>h.call();for(let i=0;i<N;i++)g(f);f.call=()=>2;return g(f)+''+g({call(){return 3}})});
T('call patched',()=>{const f=()=>1;const g=h=>h.call(0)+h.apply(0,[]);for(let i=0;i<N;i++)g(f);const o=Function.prototype.call,p=Function.prototype.apply;Function.prototype.call=()=>7;Function.prototype.apply=()=>8;const r=g(f);Function.prototype.call=o;Function.prototype.apply=p;return r+','+g(f)});
T('call nonfn',()=>{const g=h=>h.call(0);const f=()=>1;for(let i=0;i<N;i++)g(f);return E(()=>g(5))+E(()=>g({}))+E(()=>g(undefined))+E(()=>Function.prototype.call.call(5))});
T('call call',()=>{const f=function(a){return this+a};let r;for(let i=0;i<N;i++)r=Function.prototype.call.call(f,'x','y')+f.call.call(f,'p','q')+f.call.apply(f,['m','n']);return r});
T('rest',()=>{const f=(a,...r)=>a+'|'+r.length+'|'+r;let r;for(let i=0;i<N;i++)r=f()+f(1)+f(1,2)+f(1,2,3,4,5,6,7,8,9,10);return r});
T('rest is fresh',()=>{const f=(...r)=>{r.push(1);return r};let p;for(let i=0;i<N;i++){const q=f(1);if(q===p||q.length!==2)return'bad';p=q}return'ok'});
T('rest+arguments',()=>{function f(a,...r){r[0]=9;return arguments.length+':'+arguments[1]+r}let r;for(let i=0;i<N;i++)r=f(1,2,3);return r});
T('spread evaluation',()=>{const t=[];const f=(...a)=>a.length;const g=()=>f(...(t.push(1),[1,2]),t.push(2),...'ab');let r;for(let i=0;i<N;i++){t.length=0;r=g()}return r+t.join()});
T('spread new',()=>{class A{constructor(...a){this.a=a}}let r;for(let i=0;i<N;i++)r=new A(...[1,2],3);return r});
T('apply mutates array',()=>{const f=function(a,b){arr.length=0;arr.push(9);return a+b};const arr=[1,2];let r=0;for(let i=0;i<N;i++){arr.length=0;arr.push(1,2);r+=f.apply(0,arr)}return r});
T('call throw stack',()=>{const f=function(k){if(k==399)throw new Error('q');return k};let r=0;try{for(let i=0;i<N;i++)r+=f.call(0,i)}catch(e){return e.message+r}});
// private
T('private brand',()=>{class A{#x=1;#m(){return this.#x}static t(o){return o.#m()}static h(o){return #x in o}}const a=new A;for(let i=0;i<N;i++)A.t(a);return A.t(a)+E(()=>A.t({}))+A.h({})+A.h(a)});
T('private two classes',()=>{const mk=()=>class{#p=1;#m(){return this.#p++}t(o){return o.#m()}};const A=mk(),B=mk();const a=new A,b=new B;for(let i=0;i<N;i++){a.t(a);b.t(b)}return a.t(a)+E(()=>a.t(b))});
T('private accessor',()=>{class A{#v=1;get #g(){return this.#v}set #g(x){this.#v=x*2}get #r(){return 1}w(){this.#r=1}t(){this.#g=this.#g+1;return this.#v}}const a=new A;let r;for(let i=0;i<20;i++)r=a.t();return r+E(()=>a.w())});
// ctx slots
T('tdz closure hot',()=>{const f=()=>x;let r=[];for(let i=0;i<N;i++)E(f);r.push(E(f));let x=1;for(let i=0;i<N;i++)f();r.push(f());return r});
T('tdz store',()=>{const f=()=>{x=2};let r=E(f);for(let i=0;i<N;i++)E(f);let x=1;for(let i=0;i<N;i++)f();return r+x});
T('const store',()=>{const x=1;const f=()=>{x=2};for(let i=0;i<N;i++)E(f);return E(f)+x});
T('per-iter let',()=>{const a=[];for(let i=0;i<5;i++){a.push(()=>i++)}let s='';for(let k=0;k<N;k++)s=a.map(f=>f()).join();return s});
// property ICs
T('map get replaced',()=>{const m=new Map([[1,'a']]);const g=o=>o.get(1);for(let i=0;i<N;i++)g(m);const old=Map.prototype.get;Map.prototype.get=()=>'R';const r=g(m);Map.prototype.get=old;m.get=()=>'O';const q=g(m);delete m.get;return r+q+g(m)});
T('map subclass',()=>{class M extends Map{get(k){return 's'+super.get(k)}}const g=o=>o.get(1);const a=new Map([[1,1]]),b=new M([[1,1]]);let r;for(let i=0;i<N;i++)r=g(a)+g(b);Object.setPrototypeOf(a,{get:()=>'P'});return r+g(a)+g({get:()=>'L'})});
T('map size getter',()=>{const m=new Map([[1,1]]);let s=0;for(let i=0;i<N;i++)s+=m.size;return s+E(()=>Object.create(m).size)});
T('static inherit',()=>{class A{static f(){return 1}}class B extends A{}const g=()=>B.f();for(let i=0;i<N;i++)g();A.f=()=>2;const x=g();B.f=()=>3;const y=g();delete B.f;Object.setPrototypeOf(B,{f:()=>4});return[x,y,g()]});
T('fn virtual props',()=>{function f(a,b){}const g=h=>h.name+h.length+typeof h.prototype;let r;for(let i=0;i<N;i++)r=g(f);Object.defineProperty(f,'name',{value:'z'});Object.defineProperty(f,'length',{value:9});const s=g(f);delete f.name;delete f.length;return r+s+g(f)+g(()=>1)+g(class Q{static name='S'})});
T('fn own data',()=>{function f(){}f.c=0;const g=()=>{f.c++;return f.c};for(let i=0;i<N;i++)g();Object.defineProperty(f,'c',{get:()=>'G',configurable:true});return f.c+g()});
T('super replaced',()=>{class A{m(){return 1}}class B extends A{m(){return super.m()}get p(){return super.zz}}const b=new B;for(let i=0;i<N;i++){b.m();b.p}A.prototype.m=()=>2;const x=b.m();A.prototype.zz=5;Object.setPrototypeOf(B.prototype,{m:()=>3});return[x,b.m(),String(b.p)]});
T('super getter this',()=>{class A{get v(){return this.q}set v(x){this.q=x}}class B extends A{get v(){return super.v+1}set v(x){super.v=x*2}}const b=new B;let r;for(let i=0;i<N;i++){b.v=i;r=b.v}return r});
T('super object lit',()=>{const a={m(){return 'a'+this.k}},c={__proto__:a,k:1,m(){return super.m()}};let r;for(let i=0;i<N;i++)r=c.m();Object.setPrototypeOf(c,{m(){return 'n'}});return r+c.m()});
T('proto shadow mid',()=>{const A={x:1},B=Object.create(A),C=Object.create(B);const g=()=>C.x;for(let i=0;i<N;i++)g();B.x=2;const r=g();delete B.x;return r+','+g()});
T('date promise ic',()=>{const d=new Date(5);const g=o=>o.getTime();for(let i=0;i<N;i++)g(d);d.getTime=()=>1;return g(d)+E(()=>g({}))+typeof Promise.resolve().then});
T('missing prop ic',()=>{const m=new Map;const g=o=>o.zzz;for(let i=0;i<N;i++)g(m);Map.prototype.zzz=1;const a=g(m);delete Map.prototype.zzz;Object.prototype.zzz=2;const b=g(m)+g(g);delete Object.prototype.zzz;return[a,b,String(g(m))]});
// strings
T('str index',()=>{const g=(s,i)=>s[i];for(let i=0;i<N;i++)g('abc',i%4);return[g('é1',0),g('é1',1),g('日本',1),String(g('abc',-1)),String(g('abc',1.5)),g('abc','1'),String(g('',0)),g('a'.repeat(50)+'z',50),g('\0x',0)]});
T('str surrogates',()=>{const s='a😀b';return[s.length,s.charCodeAt(1),s.charCodeAt(2),s[3],s[1]==='\ud83d',s[2]==='\ude00',(s[1]+s[2])===('😀'),s[1].length]});
T('str eq forms',()=>{const a='hello world this is long',b='hello '+'world this is long',c=('x'+a).slice(1),d=[...a].join('');const e=(x,y)=>x===y;let r;for(let i=0;i<N;i++)r=[e(a,b),e(a,c),e(b,d),e(c,d+''),e(a,a+'!'),e('é','e\u0301'),e('',''.slice(0)),e('1',1)];return r});
T('str neq kinds',()=>{const e=(x,y)=>[x===y,x!==y,x==y];let r;for(let i=0;i<N;i++)r=[e('a',null),e(1n,1n),e(2n**80n,2n**80n),e(NaN,NaN),e(0,-0),e('1',1),e({},'[object Object]')];return r});
T('typeof lit',()=>{const f=x=>[typeof x==='string',typeof x=='object',typeof x!=='function',typeof x==='undefined',typeof x==='bigint',typeof x==='symbol',typeof x==='number',typeof x==='boolean','nope'===typeof x].map(Number).join('');let r;for(let i=0;i<N;i++)r=['s',1,1.5,NaN,null,undefined,{},[],()=>1,class{},1n,2n**99n,Symbol(),true,new Proxy(()=>1,{}),new Proxy({},{}),Math.max].map(f).join();return r});
T('typeof undeclared',()=>{let r;for(let i=0;i<N;i++)r=typeof nope==='undefined';return r+E(()=>{typeof q==='x';let q})});
T('switch str',()=>{const f=s=>{switch(s){case'a':return 1;case'bb':return 2;case'é':return 3;default:return 0}};let r;for(let i=0;i<N;i++)r=[f('a'),f('b'+'b'),f('é'),f(1),f('xbb'.slice(1))];return r});
// for-in
T('forin mutate',()=>{const f=o=>{const r=[];for(const k in o){r.push(k);if(k==='a'){delete o.b;o.z=1}}return r};let r;for(let i=0;i<N;i++)r=f({a:1,b:2,c:3});return r});
T('forin proto',()=>{const p={x:1,y:2};const f=o=>{const r=[];for(const k in o){r.push(k);if(k==='a')delete p.y}return r};for(let i=0;i<N;i++)f({a:1});const o=Object.create(p);o.a=1;return f(o)});
T('forin shadow',()=>{const p={x:1};const o=Object.create(p,{x:{value:1,enumerable:false}});o.q=1;const f=()=>{const r=[];for(const k in o)r.push(k);return r};let r;for(let i=0;i<N;i++)r=f();return r});
T('forin nested same',()=>{const o={a:1,b:2};let s='';for(const x in o)for(const y in o)s+=x+y+' ';return s});
T('forin array',()=>{const a=[1,2,3];a.k=1;const r=[];for(const i in a){r.push(i);if(i==='0')a.length=2}return r});
T('forin kinds',()=>{const r=[];for(const o of ['ab',5,null,undefined,new Uint8Array(2),new Map,()=>1])for(const k in o)r.push(k);return r});
T('forin proxy',()=>{const t=[];const p=new Proxy({a:1,b:2},{ownKeys(o){t.push('k');return Reflect.ownKeys(o)},getOwnPropertyDescriptor(o,k){t.push('d'+k);return Reflect.getOwnPropertyDescriptor(o,k)}});const r=[];for(const k in p)r.push(k);return r});
T('forin gen',()=>{function*g(o){for(const k in o)yield k}const o={a:1,b:2,c:3};const a=g(o),b=g(o);const r=[a.next().value,b.next().value];delete o.b;return r.concat(a.next().value,b.next().value,a.next().done)});
// calls
T('deep recursion',()=>{const f=n=>f(n+1)+1;const r=[E(()=>f(0)),E(()=>f(0))];const o={m(){return this.m()+1}};r.push(E(()=>o.m()));class A{constructor(){new A}}r.push(E(()=>new A));const g=(...a)=>g(...a)+1;r.push(E(()=>g(1,2)));const h=function(){return h.call(this)+1};r.push(E(()=>h()));return r});
T('throw through',()=>{const f=(n)=>{if(!n)throw new TypeError('x'+n);return f(n-1)+1};let c=0;for(let i=0;i<N;i++)try{f(i%60)}catch(e){c+=e.message.length}return c});
T('finally order',()=>{const t=[];const f=n=>{try{if(!n)throw 1;f(n-1)}finally{t.push(n)}};for(let i=0;i<200;i++){t.length=0;try{f(4)}catch{}}return t});
T('deopt inner',()=>{const f=(n,x)=>n?f(n-1,x)+x:x*2;for(let i=0;i<N;i++)f(5,1);return[f(5,1.5),f(5,'a'),String(f(5,2**31-1)),String(E(()=>f(5,1n)))]});
T('mutual with ctx',()=>{let c=0;const a=n=>{c++;return n?b(n-1):c},b=n=>{const k=n;return n?a(n-1)+(()=>k)():c};let r;for(let i=0;i<N;i++){c=0;r=a(20)}return r});
T('reentrant sort/tostring',()=>{const o={v:3,toString(){return [3,1,2].sort((a,b)=>a-b).join('')},valueOf(){return this.v}};const f=(a,b)=>a+b+`${a}`;let r;for(let i=0;i<N;i++)r=f(o,1);return r});
T('many args',()=>{const f=(a,b,c,d,e,f,g,h,i,j)=>[a,b,c,d,e,f,g,h,i,j].join();let r;for(let i=0;i<N;i++)r=f(1,2,3)+f(1,2,3,4,5,6,7,8,9,10,11,12);return r});
T('gc in ctor',()=>{class P{constructor(a){this.a=[a];this.b={a}}}let k=[];for(let i=0;i<60000;i++){const p=new P(i);if(i%6000==0)k.push(p)}return k.map(p=>p.a[0]+p.b.a)});
T('gc in rest/spread',()=>{const f=(...r)=>r;const k=[];for(let i=0;i<60000;i++){const r=f(...[{i},{i:i+1}],[i]);if(i%6000==0)k.push(r)}return k.map(r=>r[0].i+r[1].i+r[2][0])});"#;

const SEM_PATHS_EXPECTED: &str = r#"iter grow | 8,8
iter shrink | [1,2]
iter holes | ["1","undefined","3"]
iter hole proto | 1,P,3P
iter to sparse | ["1","undefined","3","undefined","undefined"]
iter to getter | [1,2,"G"]
iter proxy | 3Symbol(Symbol.iterator),length,0,length,1,length
iter subclass | 7,7:9:77
iter own | 5,5:9:5
iter setproto | 8
iter setproto null | TypeErrorTypeErrorTypeErrorTypeError
iter next patched mid | [1,2,3,4,8]
iter next deleted | TypeErrorTypeErrorTypeError3
iter next getter | 2
iter return added | 2
iter return on IP | 3
iter return on Object.prototype | 3
AP iterator replaced | 42/42/42:9:1
AP proto swapped | 3
Reflect.set next | 0,3
Object.assign next | 0,3
map next patched | [0,0,0,0,1]
set next patched | [0,0,0,2]
str next patched | [0,0,"undefined:9:",3]
map mutate in loop | [1,3,4,1]
map clear in loop | [1,11,21]
nested same array | 1 2 3 2 4 6 3 6 9 
many nested iters | 1152
iter escapes gen | 111111111111111111111111111111111111111122222222222222222222222222222222222222223333333333333333333333333333333333333333dddddddddddddddddddddddddddddddddddddddd
iter recursion | 123456
destr default eval | 7,400
destr swap | [3,2,1]
destr elision | 2,undefined
typedarray iter | 61:2:3
arguments iter | 9
ctor proto swap | 7,true
ctor returns obj | [{"x":1},{"y":2}]
ctor returns prim | {"x":1}
ctor class call | TypeErrorTypeErrorTypeError
ctor fields order | a,b,c,ctor{"a":1,"b1":2}
ctor new.target | [true,false,false]
ctor Reflect newtarget | Btrue
derived | {"a":399,"b":2}2
derived this tdz | ReferenceErrorReferenceError
derived null | TypeError
ctor throws | 200
ctor proto setter | 1{}
ctor proto frozen prop | TypeError
ctor getter prototype | 10
call this | ["object","number","object","object","string","object","undefined"]
call missing args | 1,5,undefined1,5,3undefined,5,undefinedundefined,5,undefined1,5,undefined
apply arguments | 2:1,22:a,2:,13:1,,33:1,2,3
apply holes proto | 2:Z,12:Z,1
apply 7-10 | 6:0,1,2,3,4,56:0,1,2,3,4,5 7:0,1,2,3,4,5,67:0,1,2,3,4,5,6 8:0,1,2,3,4,5,6,78:0,1,2,3,4,5,6,7 9:0,1,2,3,4,5,6,7,89:0,1,2,3,4,5,6,7,8 10:0,1,2,3,4,5,6,7,8,910:0,1,2,3,4,5,6,7,8,9 
call own prop | 23
call patched | 15,2
call nonfn | TypeErrorTypeErrorTypeErrorTypeError
call call | xypqmn
rest | undefined|0|1|0|1|1|21|9|2,3,4,5,6,7,8,9,10
rest is fresh | ok
rest+arguments | 3:29,3
spread evaluation | 51,2
spread new | {"a":[1,2,3]}
apply mutates array | 1200
call throw stack | q79401
private brand | 1TypeErrorfalsetrue
private two classes | 401TypeError
private accessor | 3145726TypeError
tdz closure hot | ["ReferenceError",1]
tdz store | ReferenceError2
const store | TypeError1
per-iter let | 399,400,401,402,403
map get replaced | ROa
map subclass | 1s1PL
map size getter | 400TypeError
static inherit | [2,3,4]
fn virtual props | f2objectz9object0object0undefinedS0object
fn own data | GG
super replaced | [2,3,"undefined"]
super getter this | 799
super object lit | a1n
proto shadow mid | 2,1
date promise ic | 1TypeErrorfunction
missing prop ic | [1,4,"undefined"]
str index | ["é","1","本","undefined","undefined","b","undefined","z","\u0000"]
str surrogates | [4,55357,56832,"b",true,true,true,1]
str eq forms | [true,true,true,true,false,false,true,false]
str neq kinds | [[false,true,false],[true,false,true],[true,false,true],[false,true,false],[true,false,true],[false,true,true],[false,true,true]]
typeof lit | 101000000,001000100,001000100,001000100,011000000,001100000,011000000,011000000,000000000,000000000,001010000,001010000,001001000,001000010,000000000,011000000,000000000
typeof undeclared | trueReferenceError
switch str | [1,2,3,0,2]
forin mutate | ["a","c"]
forin proto | ["a","x"]
forin shadow | ["q"]
forin nested same | aa ab ba bb 
forin array | ["0","1","k"]
forin kinds | ["0","1","0","1"]
forin proxy | ["a","b"]
forin gen | ["a","a","c","c",true]
deep recursion | ["RangeError","RangeError","RangeError","RangeError","RangeError","RangeError"]
throw through | 800
finally order | [0,1,2,3,4]
deopt inner | [10.5,"NaNaaaaa","15032385529","TypeError"]
mutual with ctx | 111
reentrant sort/tostring | 4123
many args | 1,2,3,,,,,,,1,2,3,4,5,6,7,8,9,10
gc in ctor | [0,12000,24000,36000,48000,60000,72000,84000,96000,108000]
gc in rest/spread | [1,18001,36001,54001,72001,90001,108001,126001,144001,162001]"#;

#[test]
fn sem_construct_matches_node() -> EcmaResult<()> {
    assert_all_modes("sem-construct", SEM_CONSTRUCT_JS, SEM_CONSTRUCT_EXPECTED)
}

#[test]
fn sem_mixins_matches_node() -> EcmaResult<()> {
    assert_all_modes("sem-mixins", SEM_MIXINS_JS, SEM_MIXINS_EXPECTED)
}

#[test]
fn sem_iter_super_matches_node() -> EcmaResult<()> {
    assert_all_modes("sem-iter-super", SEM_ITER_SUPER_JS, SEM_ITER_SUPER_EXPECTED)
}

#[test]
fn sem_proto_strings_matches_node() -> EcmaResult<()> {
    assert_all_modes(
        "sem-proto-strings",
        SEM_PROTO_STRINGS_JS,
        SEM_PROTO_STRINGS_EXPECTED,
    )
}

#[test]
fn sem_paths_matches_node() -> EcmaResult<()> {
    assert_all_modes("sem-paths", SEM_PATHS_JS, SEM_PATHS_EXPECTED)
}
