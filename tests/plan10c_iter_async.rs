//! Integration tests for Plan 10c Item 3 (iterator fast paths, OSR in for-of, constructors, and async iteration).

use ecmar::{EcmaError, EcmaResult, Realm, VmConfig};

const ITER_PRELUDE: &str = r#"
var log = typeof console!=='undefined' ? function(s){console.log(s)} : print;
var N=9000, R=[];
function t(n,f){var r;try{r=f();}catch(e){r='THROW '+(e&&e.name)+':'+(e&&e.message&&String(e.message).length>0);}log(n+' '+r);}
"#;

fn run_with_config(source: &str, config: VmConfig, jit_enabled: bool) -> EcmaResult<String> {
    let mut realm = Realm::with_config(config)?;
    if !jit_enabled {
        realm.set_jit_enabled(false);
    }
    realm.eval(source)?;
    realm.drain_microtasks()?;
    let lines: Vec<&str> = realm
        .console_output()
        .iter()
        .map(|entry| entry.message.as_str())
        .collect();
    Ok(lines.join("\n"))
}

fn modes() -> [(&'static str, VmConfig, bool); 6] {
    [
        (
            "hot_50",
            VmConfig {
                hot_threshold: 50,
                sync_jit: false,
                ..VmConfig::default()
            },
            true,
        ),
        (
            "hot_50_sync",
            VmConfig {
                hot_threshold: 50,
                sync_jit: true,
                ..VmConfig::default()
            },
            true,
        ),
        (
            "nojit",
            VmConfig {
                hot_threshold: u32::MAX,
                baseline_threshold: u32::MAX,
                jit_loop_free_threshold: u32::MAX,
                max_jit_code_bytes: 0,
                ..VmConfig::default()
            },
            false,
        ),
        (
            "nobase_sync_hot_50",
            VmConfig {
                hot_threshold: 50,
                sync_jit: true,
                baseline_threshold: u32::MAX,
                ..VmConfig::default()
            },
            true,
        ),
        (
            "hot_4096",
            VmConfig {
                hot_threshold: 4096,
                sync_jit: false,
                ..VmConfig::default()
            },
            true,
        ),
        (
            "nobase_hot_300",
            VmConfig {
                hot_threshold: 300,
                sync_jit: false,
                baseline_threshold: u32::MAX,
                ..VmConfig::default()
            },
            true,
        ),
    ]
}

fn assert_all_modes(script: &str, expected: &str) -> EcmaResult<()> {
    for (mode, config, jit_enabled) in modes() {
        let got = run_with_config(script, config, jit_enabled)?;
        if got != expected {
            return Err(EcmaError::TypeError(format!(
                "mode {mode}: expected:\n{expected}\ngot:\n{got}"
            )));
        }
    }
    Ok(())
}

fn assert_iter_modes(body: &str, expected: &str) -> EcmaResult<()> {
    let script = format!("{ITER_PRELUDE}\n{body}");
    assert_all_modes(&script, expected)
}

#[test]
fn iter_mutation_and_holes() -> EcmaResult<()> {
    let body = r#"
t('grow',()=>{var a=[1],s=0;for(var x of a){s=(s*31+x)|0;if(a.length<N)a.push(x+1);}return s+','+a.length;});
t('shrink',()=>{var a=[];for(var i=0;i<N;i++)a.push(i);var s=0;for(var x of a){s=(s*31+x)|0;if(x%3==0)a.pop();}return s+','+a.length;});
t('truncate',()=>{var a=[];for(var i=0;i<N*2;i++)a.push(i);var c=0;for(var x of a){c++;if(x==N)a.length=N+5;}return c;});
t('holes',()=>{var a=[];a[N]=7;var u=0,s=0;for(var x of a){if(x===undefined)u++;else s+=x;}return u+','+s;});
t('nested',()=>{var a=[];for(var i=0;i<130;i++)a.push(i);var s=0;for(var x of a)for(var y of a){if(y>x)break;s=(s*7+y)|0;}return s;});
t('nested same iter',()=>{var a=[];for(var i=0;i<N;i++)a.push(i);var it=a[Symbol.iterator](),s=0,c=0;for(var x of it){s=(s*3+x)|0;var n=it.next();if(!n.done)s=(s*5+n.value)|0;c++;}return s+','+c;});
"#;
    let expected = [
        "grow 454904852,9000",
        "shrink -1101270737,6750",
        "truncate 9005",
        "holes 9000,7",
        "nested 750195777",
        "nested same iter -730806248,4500",
    ]
    .join("\n");
    assert_iter_modes(body, &expected)
}

#[test]
fn iter_control_flow_and_closures() -> EcmaResult<()> {
    let body = r#"
t('throw out/resume iter',()=>{var a=[];for(var i=0;i<N;i++)a.push(i);var it=a[Symbol.iterator](),s=0,k=0;
  for(;;){try{var any=false;for(var x of it){any=true;s=(s*3+x)|0;if(x%977==5)throw k++;}if(!any)break;}catch(e){s=(s+e*11)|0;}}return s+','+k;});
t('try in for-of',()=>{var a=[];for(var i=0;i<N;i++)a.push(i);var s=0,f=0;for(var x of a){try{if(x%5==0)continue;if(x%7==0)throw x;s=(s+x)|0;}catch(e){s=(s^e)|0;}finally{f++;}}return s+','+f;});
t('return in finally',()=>{function g(a){for(var x of a){try{if(x==N-3)return x;}finally{if(x==N-3)x=1;}}return -1;}var a=[];for(var i=0;i<N;i++)a.push(i);return g(a)+','+g(a);});
t('labelled',()=>{var a=[];for(var i=0;i<300;i++)a.push(i);var s=0;o:for(var x of a){for(var y of a){if(y==x)continue o;if(x+y>400)break o;s=(s*13+y)|0;}}return s;});
t('captured',()=>{var a=[];for(var i=0;i<N;i++)a.push(i);var fs=[];for(let x of a){if(x%1000==0)fs.push(()=>x);}return fs.map(f=>f()).join();});
t('elements change',()=>{var a=[];for(var i=0;i<N;i++)a.push(i);var s=0;for(var x of a){if(x==5000)a[8000]='str';if(x==6000)a[8500]=1.5;s+=typeof x=='string'?1:x;}return s;});
t('gc in loop',()=>{var a=[];for(var i=0;i<N;i++)a.push({v:i});var s=0;for(var o of a){var g=[];for(var k=0;k<30;k++)g.push({k,o});s=(s*3+g[29].o.v)|0;}return s;});
"#;
    let expected = [
        "throw out/resume iter -295938855,10",
        "try in for-of 27793984,9000",
        "return in finally 8997,8997",
        "labelled -1774793168",
        "captured 0,1000,2000,3000,4000,5000,6000,7000,8000",
        "elements change 40479002.5",
        "gc in loop -977068172",
    ]
    .join("\n");
    assert_iter_modes(body, &expected)
}

#[test]
fn iter_destructuring() -> EcmaResult<()> {
    let body = r#"
t('destr',()=>{var s=0;for(var i=0;i<N;i++){var [a,b=9,...c]=i%4?[i,i+1,i+2,3]:[i];s=(s*3+a+b+c.length)|0;}return s;});
t('destr swap',()=>{var a=1,b=2,s=0;for(var i=0;i<N;i++){[a,b]=[b,(a+b)|0];s^=a;}return s;});
t('destr nested default',()=>{var s=0;for(var i=0;i<N;i++){var [[x,y]=[i,1],z]=i%3?[[i,2],3]:[undefined,4];s=(s*5+x*y+z)|0;}return s;});
t('destr closes',()=>{var closed=0,s=0;function mk(){var n=0;return{[Symbol.iterator](){return{next(){return{value:n++,done:false}},return(){closed++;return{};}}}}}for(var i=0;i<N;i++){var [a,b]=i%2?[i,1]:mk();s+=a+b;}return closed+','+s;});
t('destr setter throws',()=>{var c=0,k=0,o={set p(v){if(v%100==0)throw 1;}};var it={[Symbol.iterator](){return{next(){return{value:k,done:false}},return(){c++;return{};}}}};for(k=0;k<N;k++){try{[o.p]=k%2?[k]:it;}catch(e){}}return c;});
"#;
    let expected = [
        "destr 881582224",
        "destr swap -1780014560",
        "destr nested default -2000828516",
        "destr closes 4500,20259000",
        "destr setter throws 4500",
    ]
    .join("\n");
    assert_iter_modes(body, &expected)
}

#[test]
fn iter_collections_gen_and_subclasses() -> EcmaResult<()> {
    let body = r#"
t('map/set',()=>{var m=new Map,s=0;for(var i=0;i<N;i++)m.set(i,i*2);for(var [k,v] of m){s=(s*3+k+v)|0;if(k%2)m.delete(k);}var q=new Set([1]);for(var x of q){s+=x;if(q.size<N)q.add(x+1);}return s+','+m.size+','+q.size;});
t('generator',()=>{function*g(a){for(var x of a){var r=yield x;if(r)x+=r;}}var a=[];for(var i=0;i<N;i++)a.push(i);var s=0;for(var x of g(a))s=(s*3+x)|0;var it=g(a);it.next();for(i=0;i<50;i++)s+=it.next(i).value;it.return(3);return s+','+it.next().done;});
t('typed+str+args',()=>{var s=0;for(var x of new Float32Array(N).fill(1.5))s+=x;for(var c of 'aé😀'.repeat(3000))s+=c.length;(function(){for(var x of arguments)s+=x;}).apply(null,Array(3000).fill(2));return s;});
t('subclass arr',()=>{class A extends Array{*[Symbol.iterator](){yield 1;yield 2;}}var s=0;for(var i=0;i<N;i++){var a=i%3?[5,6]:A.of(9,9);var [p,q]=a;for(var x of a)s+=x;s+=p*q;}return s;});
t('own iterator prop',()=>{var a=[1,2,3],s=0;for(var i=0;i<N;i++){if(i==7000)a[Symbol.iterator]=function*(){yield 100;};for(var x of a)s+=x;}return s;});
"#;
    let expected = [
        "map/set 1404267280,4500,9000",
        "generator -977066897,true",
        "typed+str+args 31500",
        "subclass arr 261000",
        "own iterator prop 242000",
    ]
    .join("\n");
    assert_iter_modes(body, &expected)
}

#[test]
fn ctor_returns_and_super() -> EcmaResult<()> {
    let body = r#"
t('ctor return obj',()=>{function F(i){this.a=i;if(i%2)return{a:-i};}var s=0;for(var i=0;i<N;i++)s=(s*3+new F(i).a)|0;return s;});
t('ctor return prim',()=>{function F(i){this.a=i;return 5;}var s=0;for(var i=0;i<N;i++)s=(s*3+new F(i).a)|0;return s;});
t('proto swap',()=>{function F(){this.x=1;}F.prototype.k=1;var s=0;for(var i=0;i<N;i++){if(i==4000)F.prototype={k:10};if(i==6000)F.prototype=5;s+=new F().k||100;}return s;});
t('derived returns',()=>{class A{constructor(i){this.i=i;}}class B extends A{constructor(i){if(i%5==0){super(i);return{i:1};}super(i+1);}}var s=0;for(var i=0;i<N;i++)s=(s*3+new B(i).i)|0;return s;});
t('derived no super',()=>{class A{}class B extends A{constructor(i){if(i%2)super();}}var c=0;for(var i=0;i<N;i++){try{new B(i);}catch(e){if(e instanceof ReferenceError)c++;}}return c;});
t('super twice',()=>{class A{}class B extends A{constructor(i){super();if(i%2)super();}}var c=0;for(var i=0;i<N;i++){try{new B(i);}catch(e){if(e instanceof ReferenceError)c++;}}return c;});
t('arrow super',()=>{class A{constructor(i){this.i=i;}}class B extends A{constructor(i){var f=()=>super(i*2);f();this.j=new.target===B?1:2;}}var s=0;for(var i=0;i<N;i++){var b=new B(i);s=(s+b.i+b.j)|0;}return s;});
"#;
    let expected = [
        "ctor return obj -829478156",
        "ctor return prim -977068172",
        "proto swap 324000",
        "derived returns 384311504",
        "derived no super 4500",
        "super twice 4500",
        "arrow super 81000000",
    ]
    .join("\n");
    assert_iter_modes(body, &expected)
}

#[test]
fn ctor_new_target() -> EcmaResult<()> {
    let body = r#"
t('newtarget',()=>{function F(){this.t=new.target===F?1:new.target===undefined?0:2;}function G(){}var s='';var c=[0,0,0];for(var i=0;i<N;i++){c[new F().t]++;c[Reflect.construct(F,[],G).t]++;var o={};F.call(o);c[o.t]++;}return c.join();});
t('newtarget nested arrow',()=>{function F(){var g=()=>()=>new.target;this.t=g()();}var c=0;for(var i=0;i<N;i++)if(new F().t===F)c++;return c;});
t('newtarget default param',()=>{function F(a=new.target){this.a=a;}var c=0;for(var i=0;i<N;i++)if(new F().a===F)c++;return c;});
t('newtarget eval arrow',()=>{function F(){var g=()=>eval('new.target');this.t=g();}var c=0;for(var i=0;i<1500;i++)if(new F().t===F)c++;return c;});
t('newtarget field',()=>{class A{t=new.target;u=()=>new.target;}var c=0;for(var i=0;i<N;i++){var a=new A();if(a.t===undefined&&a.u()===undefined)c++;}return c;});
"#;
    let expected = [
        "newtarget 9000,9000,9000",
        "newtarget nested arrow 9000",
        "newtarget default param 9000",
        "newtarget eval arrow 1500",
        "newtarget field 9000",
    ]
    .join("\n");
    assert_iter_modes(body, &expected)
}

#[test]
fn ctor_classes_bound_priv_spread() -> EcmaResult<()> {
    let body = r#"
t('swap ctor site',()=>{class A{constructor(){this.k=1;}}class B{constructor(){this.z=0;this.k=2;}}function C(){this.k=3;}var L=[A,B,C],s=0;for(var i=0;i<N;i++){var K=i<5000?A:L[i%3];s=(s*3+new K().k)|0;}return s;});
t('ctor on class call',()=>{class A{}var c=0;for(var i=0;i<N;i++){try{A();}catch(e){c++;}}for(i=0;i<N;i++){try{new (()=>1)();}catch(e){c++;}}return c;});
t('extends change',()=>{class A{constructor(){this.k=1;}}class Z{constructor(){this.k=2;}}class B extends A{}var s=0;for(var i=0;i<N;i++){if(i==5000)Object.setPrototypeOf(B,Z);s+=new B().k;}return s;});
t('extends builtins',()=>{class E extends Error{constructor(m){super(m);this.q=1;}}class M extends Map{constructor(){super();this.set(1,2);}}class Ar extends Array{}var s=0;for(var i=0;i<2000;i++){s+=new E('x').message.length+new M().get(1);var a=new Ar();a.push(1,2);s+=a.length+(a instanceof Ar);}return s;});
t('throw in ctor',()=>{class A{constructor(i){this.i=i;if(i%9==0)throw new TypeError('x');}}class B extends A{f=this.i;constructor(i){super(i);this.g=this.f;}}var s=0,c=0;for(var i=0;i<N;i++){try{s=(s+new B(i).g)|0;}catch(e){c++;}}return s+','+c;});
t('bound',()=>{function F(a,b){this.a=a;this.b=b;}var s=0;for(var i=0;i<N;i++){var B=F.bind(null,i);var o=new B(2);s=(s+o.a*o.b+(o instanceof F))|0;var h=(function(x){return this.v+x;}).bind({v:i});s=(s+h(1))|0;}return s+B.name+B.length;});
t('bind shapes',()=>{function f(){}f.bind(1);var P=Object.getOwnPropertyNames(f.bind(1)).join();Object.setPrototypeOf(f,{zz:5});return P+f.bind(1).zz;});
t('priv dup',()=>{class Base{constructor(o){return o;}}class C extends Base{#x=1;static has(o){return #x in o;}}var c=0;for(var i=0;i<3000;i++){var o={};new C(o);try{new C(o);}catch(e){if(e instanceof TypeError&&C.has(o))c++;}}return c;});
t('spread',()=>{var c=0;for(var i=0;i<3000;i++){for(var v of [5,null,undefined,{}]){try{[...v];}catch(e){if(e instanceof TypeError)c++;}try{Math.max(...v);}catch(e){if(e instanceof TypeError)c++;}}c+=[...'ab',...[,1],...new Set([1,1])].length;}return c;});
"#;
    let expected = [
        "swap ctor site -877465805",
        "ctor on class call 18000",
        "extends change 13000",
        "extends builtins 12000",
        "throw in ctor 36000000,1000",
        "bound 121504500bound F1",
        "bind shapes THROW TypeError:true",
        "priv dup 3000",
        "spread 39000",
    ]
    .join("\n");
    assert_iter_modes(body, &expected)
}

#[test]
fn async_for_of_and_async_gen() -> EcmaResult<()> {
    let script = r#"
var log = typeof console!=='undefined' ? function(s){console.log(s)} : print;
(async function(){var a=[];for(var i=0;i<9000;i++)a.push(i);var s=0;
for(var x of a){if(x%50==0)await null;s=(s*3+x)|0;}log('await in for-of '+s);
var c=0;for(var y of a){try{if(y%60==0)await Promise.reject(y);s=(s+y)|0;}catch(e){c++;s^=e;}}log('reject '+s+' '+c);
async function w(n){var t=0;for(var k of a){if(k>n)break;t+=k;if(k%2000==0)await 1;}return t;}
var r=await Promise.all([w(8000),w(3000),w(8999)]);log('interleaved '+r);
async function*g(){for(var x of a){yield x;}}var z=0;for await(var q of g()){z=(z*3+q)|0;if(q>3000)break;}log('asyncgen '+z);
})();
"#;
    let expected = [
        "await in for-of -977068172",
        "reject -937257264 150",
        "interleaved 32004000,4501500,40495500",
        "asyncgen -570364867",
    ]
    .join("\n");
    assert_all_modes(script, &expected)
}
