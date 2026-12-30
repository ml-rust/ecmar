//! Regression tests for global write IC invalidation and `typeof` missing-global caching.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::{EcmaResult, Realm, VmConfig};

#[cfg(feature = "jit")]
static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(feature = "jit")]
struct NoOptGuard {
    _lock: std::sync::MutexGuard<'static, ()>,
    prev: Option<std::ffi::OsString>,
}

#[cfg(feature = "jit")]
impl NoOptGuard {
    fn enter(enable_noopt: bool) -> Self {
        let lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev = std::env::var_os("NOOPT");
        // SAFETY: serialized by ENV_LOCK within this integration test binary.
        unsafe {
            if enable_noopt {
                std::env::set_var("NOOPT", "1");
            } else {
                std::env::remove_var("NOOPT");
            }
        }
        Self { _lock: lock, prev }
    }
}

#[cfg(feature = "jit")]
impl Drop for NoOptGuard {
    fn drop(&mut self) {
        // SAFETY: serialized by ENV_LOCK held until `_lock` drops after this method.
        unsafe {
            match self.prev.take() {
                Some(v) => std::env::set_var("NOOPT", v),
                None => std::env::remove_var("NOOPT"),
            }
        }
    }
}

struct Mode {
    name: &'static str,
    make_cfg: fn() -> VmConfig,
    #[cfg(feature = "jit")]
    noopt_env: bool,
}

impl Mode {
    fn cfg(&self) -> VmConfig {
        (self.make_cfg)()
    }
}

fn modes() -> Vec<Mode> {
    #[allow(unused_mut)]
    let mut out = vec![Mode {
        name: "nojit",
        make_cfg: || VmConfig {
            hot_threshold: u32::MAX,
            baseline_threshold: u32::MAX,
            jit_loop_free_threshold: u32::MAX,
            max_jit_code_bytes: 0,
            ..VmConfig::default()
        },
        #[cfg(feature = "jit")]
        noopt_env: false,
    }];
    #[cfg(feature = "jit")]
    {
        out.push(Mode {
            name: "noopt",
            make_cfg: || VmConfig {
                sync_jit: true,
                ..VmConfig::default()
            },
            noopt_env: true,
        });
        out.push(Mode {
            name: "default",
            make_cfg: VmConfig::default,
            noopt_env: false,
        });
        out.push(Mode {
            name: "sync",
            make_cfg: || VmConfig {
                sync_jit: true,
                ..VmConfig::default()
            },
            noopt_env: false,
        });
        out.push(Mode {
            name: "nobase_hot8_sync",
            make_cfg: || VmConfig {
                sync_jit: true,
                baseline_threshold: u32::MAX,
                hot_threshold: 8,
                ..VmConfig::default()
            },
            noopt_env: false,
        });
    }
    out
}

fn eval_captured(mode: &Mode, script: &str) -> EcmaResult<String> {
    #[cfg(feature = "jit")]
    let _guard = NoOptGuard::enter(mode.noopt_env);
    let wrapped = format!(
        "var __out = [];\n\
         var print = function () {{\n\
             var parts = [];\n\
             for (var i = 0; i < arguments.length; i++) parts.push(String(arguments[i]));\n\
             __out.push(parts.join(' '));\n\
         }};\n\
         {script}\n\
         __out.join('\\n');"
    );
    let mut realm = Realm::with_config(mode.cfg())?;
    let val = realm.eval(&wrapped)?;
    Ok(realm.format_value(val))
}

/// Global-write epoch invalidation matrix (assign, defineProperty, delete, getter, built-in overwrite).
const EPOCH_JS: &str = r#"var log=(typeof print==='function')?print:console.log;
var w=0;globalThis.foo='A';
function wr(n){for(let i=0;i<n;i++)w=i}
function rd(){return foo}
function rm(){return Math}
for(var i=0;i<300;i++){wr(3);rd();rm()}
var bad=[];
for(var n=0;n<8;n++)for(var m=0;m<8;m++)for(const how of ['assign','define','delete','getter','math']){
  globalThis.foo='A';rd();wr(n);rd();rd();
  var exp;
  if(how==='assign'){globalThis['fo'+'o']='B';exp='B'}
  else if(how==='define'){Object.defineProperty(globalThis,'foo',{value:'C',writable:true,configurable:true});exp='C'}
  else if(how==='delete'){delete globalThis.foo;exp='ReferenceError'}
  else if(how==='getter'){Object.defineProperty(globalThis,'foo',{get(){return 'G'},configurable:true});exp='G'}
  else {var M=Math;rm();wr(m);rm();globalThis['Mat'+'h']=5;var z=rm();Math=M;if(z!==5)bad.push('math'+n+m);continue}
  wr(0);var r;try{r=rd()}catch(e){r=e.name}
  if(r!==exp)bad.push(how+n+':'+r);
  delete globalThis.foo;
}
log(bad.length,[...new Set(bad)].slice(0,12).join());"#;

#[test]
fn short_circuit_compound_assignment_global_var() -> EcmaResult<()> {
    const SRC: &str = r#"
var gAnd = 1;
var gOr = 0;
var gNull = null;
var log = [];

function stepAnd(v) {
    for (var i = 0; i < 4; i++) {
        gAnd &&= v;
    }
    return gAnd;
}

function stepOr(v) {
    for (var i = 0; i < 4; i++) {
        gOr ||= v;
    }
    return gOr;
}

function stepNull(v) {
    for (var i = 0; i < 4; i++) {
        gNull ??= v;
    }
    return gNull;
}

for (var i = 0; i < 200; i++) {
    gAnd = (i % 3 === 0) ? 0 : 1;
    var rAnd = stepAnd(i + 1);
    if (i % 3 === 0) {
        if (rAnd !== 0 || gAnd !== 0) log.push('and0:' + i + ':' + rAnd);
    } else {
        if (rAnd !== i + 1 || gAnd !== i + 1) log.push('and1:' + i + ':' + rAnd);
    }

    gOr = (i % 3 === 0) ? 0 : (i + 100);
    var rOr = stepOr(i + 2);
    if (i % 3 === 0) {
        if (rOr !== i + 2 || gOr !== i + 2) log.push('or0:' + i + ':' + rOr);
    } else {
        if (rOr !== i + 100 || gOr !== i + 100) log.push('or1:' + i + ':' + rOr);
    }

    gNull = (i % 4 === 0) ? null : ((i % 4 === 1) ? undefined : (i % 4 === 2 ? 0 : false));
    var rNull = stepNull(i + 3);
    if (i % 4 === 0 || i % 4 === 1) {
        if (rNull !== i + 3 || gNull !== i + 3) log.push('null0:' + i + ':' + rNull);
    } else if (i % 4 === 2) {
        if (rNull !== 0 || gNull !== 0) log.push('null2:' + i + ':' + rNull);
    } else {
        if (rNull !== false || gNull !== false) log.push('null3:' + i + ':' + rNull);
    }
}
print(log.length === 0 ? 'ok' : log.slice(0, 5).join(','));
"#;
    for mode in modes() {
        let out = eval_captured(&mode, SRC)?;
        assert_eq!(out, "ok", "mode={} got {out:?}", mode.name);
    }
    Ok(())
}

#[test]
fn epoch_global_write_invalidation() -> EcmaResult<()> {
    for mode in modes() {
        let out = eval_captured(&mode, EPOCH_JS)?;
        assert_eq!(out, "0 ", "mode={} got {out:?}", mode.name);
    }
    Ok(())
}

#[test]
fn shared_script_two_realms_global_invalidation() -> EcmaResult<()> {
    const SHARED: &str = r#"
(function (tag) {
    var w = 0;
    globalThis.foo = 'A_' + tag;
    function wr(n) { for (let i = 0; i < n; i++) w = i; }
    function rd() { return foo; }
    function rm() { return Math; }
    for (var i = 0; i < 300; i++) { wr(3); rd(); rm(); }
    var bad = [];
    for (var n = 0; n < 8; n++) {
        for (var m = 0; m < 8; m++) {
            for (const how of ['assign', 'define', 'delete', 'getter', 'math']) {
                globalThis.foo = 'A_' + tag;
                var init = rd();
                if (init !== 'A_' + tag) bad.push('init' + n + ':' + init);
                wr(n);
                rd();
                rd();
                var exp;
                if (how === 'assign') { globalThis['fo' + 'o'] = 'B_' + tag; exp = 'B_' + tag; }
                else if (how === 'define') {
                    Object.defineProperty(globalThis, 'foo', { value: 'C_' + tag, writable: true, configurable: true });
                    exp = 'C_' + tag;
                }
                else if (how === 'delete') { delete globalThis.foo; exp = 'ReferenceError'; }
                else if (how === 'getter') {
                    Object.defineProperty(globalThis, 'foo', { get() { return 'G_' + tag; }, configurable: true });
                    exp = 'G_' + tag;
                }
                else {
                    var M = Math;
                    rm();
                    wr(m);
                    rm();
                    globalThis['Mat' + 'h'] = 5;
                    var z = rm();
                    Math = M;
                    if (z !== 5) bad.push('math' + n + m);
                    continue;
                }
                wr(0);
                var r;
                try { r = rd(); } catch (e) { r = e.name; }
                if (r !== exp) bad.push(how + n + ':' + r);
                delete globalThis.foo;
            }
        }
    }
    globalThis.marker = tag;
    return bad.length + ' ' + [...new Set(bad)].slice(0, 12).join();
})(globalThis.__TAG);
"#;
    for mode in modes() {
        #[cfg(feature = "jit")]
        let _guard = NoOptGuard::enter(mode.noopt_env);
        let mut host = Realm::with_config(mode.cfg())?;
        let r1 = host.create_realm()?;
        let r2 = host.create_realm()?;
        host.eval_in_realm(r1, "globalThis.__TAG = 'R1';")?;
        host.eval_in_realm(r2, "globalThis.__TAG = 'R2';")?;
        let v1 = host.eval_in_realm(r1, SHARED)?;
        let v2 = host.eval_in_realm(r2, SHARED)?;
        assert_eq!(host.format_value(v1), "0 ", "mode={} realm1", mode.name);
        assert_eq!(host.format_value(v2), "0 ", "mode={} realm2", mode.name);
        let m1 = host.eval_in_realm(r1, "globalThis.marker")?;
        let m2 = host.eval_in_realm(r2, "globalThis.marker")?;
        assert_eq!(host.format_value(m1), "R1", "mode={} marker1", mode.name);
        assert_eq!(host.format_value(m2), "R2", "mode={} marker2", mode.name);
    }
    Ok(())
}

#[test]
fn typeof_missing_global_invalidation() -> EcmaResult<()> {
    for mode in modes() {
        #[cfg(feature = "jit")]
        let _guard = NoOptGuard::enter(mode.noopt_env);
        let mut realm = Realm::with_config(mode.cfg())?;

        // (a) Creating missingA via globalThis.missingA = 42.
        let a = realm.eval(
            r#"
function readA() { return typeof missingA; }
var ok = true;
for (var i = 0; i < 300; i++) {
    if (readA() !== 'undefined') ok = false;
}
globalThis.missingA = 42;
var afterA = readA();
delete globalThis.missingA;
var afterDelA = readA();
ok && afterA === 'number' && afterDelA === 'undefined';
"#,
        )?;
        assert_eq!(a.as_bool(), Some(true), "mode={} case (a)", mode.name);

        // (b) Creating missingB via Object.defineProperty(globalThis, ...).
        let b = realm.eval(
            r#"
function readB() { return typeof missingB; }
var ok = true;
for (var i = 0; i < 300; i++) {
    if (readB() !== 'undefined') ok = false;
}
Object.defineProperty(globalThis, 'missingB', { value: 'hi', configurable: true });
var afterB = readB();
delete globalThis.missingB;
var afterDelB = readB();
ok && afterB === 'string' && afterDelB === 'undefined';
"#,
        )?;
        assert_eq!(b.as_bool(), Some(true), "mode={} case (b)", mode.name);

        // (c) Creating missingC on Object.prototype, then deleting it.
        let c = realm.eval(
            r#"
function readC() { return typeof missingC; }
var ok = true;
for (var i = 0; i < 300; i++) {
    if (readC() !== 'undefined') ok = false;
}
Object.prototype.missingC = true;
var afterC = readC();
delete Object.prototype.missingC;
var afterDelC = readC();
ok && afterC === 'boolean' && afterDelC === 'undefined';
"#,
        )?;
        assert_eq!(c.as_bool(), Some(true), "mode={} case (c)", mode.name);

        // (d) Creating missingD via a second eval with lexical `let`.
        let d_before = realm.eval(
            r#"
function readD() { return typeof missingD; }
var ok = true;
for (var i = 0; i < 300; i++) {
    if (readD() !== 'undefined') ok = false;
}
ok;
"#,
        )?;
        assert_eq!(
            d_before.as_bool(),
            Some(true),
            "mode={} case (d) before",
            mode.name
        );
        realm.eval("let missingD = 7;")?;
        let d_after = realm.eval("readD() === 'number';")?;
        assert_eq!(
            d_after.as_bool(),
            Some(true),
            "mode={} case (d) after",
            mode.name
        );

        // (e) `typeof missingE` must never suppress ReferenceError on bare `missingE`.
        let e = realm.eval(
            r#"
function checkE(doThrow) {
    var t = typeof missingE;
    if (doThrow) {
        return missingE;
    }
    return t;
}
var ok = true;
for (var i = 0; i < 300; i++) {
    if (checkE(false) !== 'undefined') ok = false;
}
var threw = false;
try {
    checkE(true);
} catch (err) {
    threw = (err && err.name === 'ReferenceError');
}
ok && threw;
"#,
        )?;
        assert_eq!(e.as_bool(), Some(true), "mode={} case (e)", mode.name);
    }
    Ok(())
}

#[test]
fn typeof_global_prototype_mutations_match_node() -> EcmaResult<()> {
    let script = r#"
const g=(0,eval)("this");function t(){return typeof zzq}const hot=()=>{let r;for(let i=0;i<2000;i++)r=t();return r};
const ob=Object.getPrototypeOf(g);hot();Object.setPrototypeOf(g,Object.create(ob,{zzq:{value:"x"}}));print("p2",hot());Object.setPrototypeOf(g,ob);print("back",hot());g.__proto__={zzq:1,__proto__:ob};print("proto",hot());g.__proto__=ob;hot();
const q=Object.create(ob);Object.setPrototypeOf(g,q);hot();Object.setPrototypeOf(q,{zzq:1n,__proto__:ob});print("deep",hot());
Object.setPrototypeOf(g,ob);hot();Object.setPrototypeOf(g,new Proxy({},{has:(_,k)=>k==="zzq",get:(_,k)=>k==="zzq"?7:undefined}));print("px",hot());
"#;
    let expected = "\
p2 string
back undefined
proto number
deep bigint
px number";
    for mode in modes() {
        let actual = eval_captured(&mode, script)?;
        assert_eq!(actual, expected, "mode={}", mode.name);
    }
    Ok(())
}

#[test]
fn typeof_global_all_mutations_match_node() -> EcmaResult<()> {
    let script = r#"
const g=(0,eval)("this");function t(){return typeof zzq}function t2(){return typeof zzp}
const hot=()=>{let r;for(let i=0;i<3000;i++)r=t();return r};const say=n=>print(n,hot(),t2());
say("miss");g.zzq=1;say("set");delete g.zzq;say("del");Object.prototype.zzq="s";say("op");delete Object.prototype.zzq;say("op del");
Object.defineProperty(g,"zzq",{get(){return {}},configurable:true});say("getter");delete g.zzq;say("del");
Object.defineProperty(Object.prototype,"zzq",{get(){return 1n},configurable:true});say("proto getter");delete Object.prototype.zzq;say("d");
(0,eval)("var zzp=5");say("var");(0,eval)("zzq=3");say("sloppy");delete g.zzq;say("d");
for(let i=0;i<300;i++)Object.prototype["f"+i]=1;say("dict");Object.prototype.zzq=true;say("dict op");Object.prototype.zzq="s";say("dict op2");delete Object.prototype.zzq;say("dict del");for(let i=0;i<300;i++)delete Object.prototype["f"+i];
Object.assign(g,{zzq:()=>1});say("assign");Reflect.deleteProperty(g,"zzq");say("rd");Reflect.set(g,"zzq",1);say("rs");Reflect.deleteProperty(g,"zzq");say("rd");
Object.defineProperties(Object.prototype,{zzq:{value:1,configurable:true}});say("dp");delete Object.prototype.zzq;say("d");
const ob=Object.getPrototypeOf(g);try{const p={};Object.setPrototypeOf(p,ob);Object.setPrototypeOf(g,p);say("sp");p.zzq=1;say("p set");delete p.zzq;say("p del");const p2=Object.create(ob,{zzq:{value:"x"}});Object.setPrototypeOf(g,p2);say("p2");Object.setPrototypeOf(g,ob);say("back");Object.setPrototypeOf(p,{zzq:1});Object.setPrototypeOf(g,p);say("deep");Object.setPrototypeOf(g,ob)}catch(e){print(e.name)}
function rr(){return zzr}try{rr()}catch(e){print(e.name)}for(let i=0;i<500;i++)try{rr()}catch(e){}g.zzr=4;print(rr());
"#;
    let expected = "\
miss undefined undefined
set number undefined
del undefined undefined
op string undefined
op del undefined undefined
getter object undefined
del undefined undefined
proto getter bigint undefined
d undefined undefined
var undefined number
sloppy number number
d undefined number
dict undefined number
dict op boolean number
dict op2 string number
dict del undefined number
assign function number
rd undefined number
rs number number
rd undefined number
dp number number
d undefined number
sp undefined number
p set number number
p del undefined number
p2 string number
back undefined number
deep number number
ReferenceError
4";
    for mode in modes() {
        let actual = eval_captured(&mode, script)?;
        assert_eq!(actual, expected, "mode={}", mode.name);
    }
    Ok(())
}
