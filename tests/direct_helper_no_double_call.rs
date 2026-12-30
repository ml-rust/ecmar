//! Regression test verifying direct native helper fast paths never run user
//! conversions twice when an exception is thrown during coercion.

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
                hot_threshold: 8,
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
                hot_threshold: 8,
                ..VmConfig::default()
            },
            noopt_env: false,
        });
        out.push(Mode {
            name: "base",
            make_cfg: || VmConfig {
                baseline_threshold: 1,
                hot_threshold: u32::MAX,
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
         var console = {{ log: function () {{\n\
             var parts = [];\n\
             for (var i = 0; i < arguments.length; i++) parts.push(String(arguments[i]));\n\
             __out.push(parts.join(' '));\n\
         }} }};\n\
         {script}\n\
         __out.join('\\n');"
    );
    let mut realm = Realm::with_config(mode.cfg())?;
    let val = realm.eval(&wrapped)?;
    Ok(realm.format_value(val))
}

/// Embedded repro from `.agents/prep/44-repro/called-twice.js`.
const CALLED_TWICE_JS: &str = r#"// each conversion must run once, also when it throws
let n=0;const mk=()=>({toString(){n++;if(n%50==0)throw new Error("t");return "ABC"},valueOf(){n++;if(n%50==0)throw new Error("v");return 1}});
const S=String.prototype,x=mk();for(const k of ["toLowerCase","toUpperCase","trim","indexOf","slice","split","charAt","charCodeAt","replace","substring","startsWith","includes"])x[k]=S[k];
const T={
 lowerRecv:()=>x.toLowerCase(),upperRecv:()=>x.toUpperCase(),trimRecv:()=>x.trim(),idxRecv:()=>x.indexOf("B"),idxArg:()=>"ABC".indexOf(x),sliceArg:()=>"ABC".slice(x),slice2:()=>"ABC".slice(0,x),sliceRecv:()=>x.slice(1),
 splitArg:()=>"ABC".split(x),splitRecv:()=>x.split("B"),charAtArg:()=>"ABC".charAt(x),charAtRecv:()=>x.charAt(1),ccArg:()=>"ABC".charCodeAt(x),ccRecv:()=>x.charCodeAt(0),repRecv:()=>x.replace("A","B"),repArg:()=>"ABC".replace("A",x),
 substr:()=>"ABC".substring(x),starts:()=>"ABC".startsWith(x),join:()=>[1,2].join(x),join2:()=>[x,1].join("-"),aslice:()=>[1,2,3].slice(x),fcc:()=>String.fromCharCode(x),str:()=>String(x),num:()=>Number(x),abs:()=>Math.abs(x),max:()=>Math.max(x,1),floor:()=>Math.floor(x),has:()=>({}).hasOwnProperty(x),pint:()=>parseInt(x),aidx:()=>[1,2].indexOf(1,x),
 assignGet:()=>Object.assign({},{get a(){return x+""}}),assign3:()=>Object.assign({},{b:1},{get a(){return x+""}}),assignSet:()=>Object.assign({set a(v){x+""}},{a:1},{b:1}),push:()=>{const a=[];Object.defineProperty(a,"0",{set(v){x+""}});return a.push(1)},
 proxy:()=>new Proxy({},{get(){return x+""}}).foo};
for(const k in T){const f=(0,eval)("("+T[k].toString()+")");n=0;let e=0;const g=T[k];for(let i=0;i<2000;i++)try{g()}catch(_){e++}console.log(k,n,e)}"#;

const EXPECTED: &str = "\
lowerRecv 2000 40
upperRecv 2000 40
trimRecv 2000 40
idxRecv 2000 40
idxArg 2000 40
sliceArg 2000 40
slice2 2000 40
sliceRecv 2000 40
splitArg 2000 40
splitRecv 2000 40
charAtArg 2000 40
charAtRecv 2000 40
ccArg 2000 40
ccRecv 2000 40
repRecv 2000 40
repArg 2000 40
substr 2000 40
starts 2000 40
join 2000 40
join2 2000 40
aslice 2000 40
fcc 2000 40
str 2000 40
num 2000 40
abs 2000 40
max 2000 40
floor 2000 40
has 2000 40
pint 2000 40
aidx 2000 40
assignGet 2000 40
assign3 2000 40
assignSet 2000 40
push 0 0
proxy 2000 40";

#[test]
fn direct_helpers_never_run_conversion_twice() -> EcmaResult<()> {
    for mode in modes() {
        let actual = eval_captured(&mode, CALLED_TWICE_JS)?;
        assert_eq!(actual, EXPECTED, "mode {}", mode.name);
    }
    Ok(())
}
