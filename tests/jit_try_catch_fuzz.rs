#![cfg(feature = "jit")]
//! Regression and fuzz tests for try/catch/finally exception handling,
//! unwinding, getters/Proxy traps, inlined array callbacks, generators,
//! async functions, and deopt-time throws across all execution tiers.

use ecmar::{EcmaResult, Realm, VmConfig};

static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct NoOptGuard {
    _lock: std::sync::MutexGuard<'static, ()>,
    prev: Option<std::ffi::OsString>,
}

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

#[derive(Clone, Copy)]
struct Mode {
    name: &'static str,
    make_cfg: fn() -> VmConfig,
    noopt_env: bool,
}

fn nojit_cfg() -> VmConfig {
    VmConfig {
        hot_threshold: u32::MAX,
        baseline_threshold: u32::MAX,
        jit_loop_free_threshold: u32::MAX,
        max_jit_code_bytes: 0,
        ..VmConfig::default()
    }
}

const INTERP: Mode = Mode {
    name: "NOJIT",
    make_cfg: nojit_cfg,
    noopt_env: false,
};

const JIT_MODES: [Mode; 3] = [
    Mode {
        name: "HOT=8 SYNC=1",
        make_cfg: || VmConfig {
            sync_jit: true,
            hot_threshold: 8,
            ..VmConfig::default()
        },
        noopt_env: false,
    },
    Mode {
        name: "NOBASE=1 HOT=8 SYNC=1",
        make_cfg: || VmConfig {
            sync_jit: true,
            baseline_threshold: u32::MAX,
            hot_threshold: 8,
            ..VmConfig::default()
        },
        noopt_env: false,
    },
    Mode {
        name: "NOOPT=1 HOT=8 SYNC=1",
        make_cfg: || VmConfig {
            sync_jit: true,
            hot_threshold: 8,
            ..VmConfig::default()
        },
        noopt_env: true,
    },
];

fn eval_captured(mode: Mode, script: &str) -> EcmaResult<String> {
    let _guard = NoOptGuard::enter(mode.noopt_env);
    let wrapped = format!(
        "var __tc_out = [];\n\
         var console = {{ log: function () {{\n\
             var parts = [];\n\
             for (var i = 0; i < arguments.length; i++) parts.push(String(arguments[i]));\n\
             __tc_out.push(parts.join(' '));\n\
         }} }};\n\
         {script}\n\
         __tc_out.join('\\n');"
    );
    let mut realm = Realm::with_config((mode.make_cfg)())?;
    let val = realm.eval(&wrapped)?;
    Ok(realm.format_value(val))
}

fn eval_captured_async(mode: Mode, script: &str) -> EcmaResult<String> {
    let _guard = NoOptGuard::enter(mode.noopt_env);
    let wrapped = format!(
        "var __tc_out = [];\n\
         var console = {{ log: function () {{\n\
             var parts = [];\n\
             for (var i = 0; i < arguments.length; i++) parts.push(String(arguments[i]));\n\
             __tc_out.push(parts.join(' '));\n\
         }} }};\n\
         {script}\n"
    );
    let mut realm = Realm::with_config((mode.make_cfg)())?;
    realm.eval(&wrapped)?;
    realm.drain_microtasks()?;
    let val = realm.eval("__tc_out.join('\\n');")?;
    Ok(realm.format_value(val))
}

fn assert_matches_interp(label: &str, script: &str) {
    let expected = eval_captured(INTERP, script);
    for mode in JIT_MODES {
        let actual = eval_captured(mode, script);
        assert_eq!(
            actual, expected,
            "{label}: mismatch in mode {}",
            mode.name
        );
    }
}

fn assert_matches_interp_async(label: &str, script: &str) {
    let expected = eval_captured_async(INTERP, script);
    for mode in JIT_MODES {
        let actual = eval_captured_async(mode, script);
        assert_eq!(
            actual, expected,
            "{label}: mismatch in mode {}",
            mode.name
        );
    }
}

/// Exact port of `.agents/prep/40-repro/tc.mjs`.
struct TcGen {
    s: u32,
    id: u32,
}

impl TcGen {
    const NF: usize = 5;
    const CONDS: [&'static str; 8] = [
        "k===5", "k===4", "t", "t===2", "(t&1)", "k>t", "k!==4&&t", "m[k]",
    ];

    fn new(seed: u32) -> Self {
        Self {
            s: seed.wrapping_mul(2_654_435_761).wrapping_add(777),
            id: 0,
        }
    }

    fn r(&mut self, n: usize) -> usize {
        self.s ^= self.s << 13;
        self.s ^= self.s >> 17;
        self.s ^= self.s << 5;
        (self.s as usize) % n
    }

    fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        let idx = self.r(items.len());
        items[idx]
    }

    fn cond(&mut self) -> &'static str {
        self.pick(&Self::CONDS)
    }

    fn thr(&mut self) -> String {
        self.id += 1;
        let id = self.id;
        match self.r(5) {
            0 => format!("throw new Error(\"e{id}\")"),
            1 => format!("throw new Q({id})"),
            2 => format!("throw {id}"),
            3 => format!("null.x{id}"),
            _ => format!("und{id}()"),
        }
    }

    fn st(&mut self, d: usize, f: usize) -> String {
        let c = self.r(if d > 3 { 5 } else { 11 });
        match c {
            0 | 1 => {
                let cond = self.cond();
                let thr = self.thr();
                format!("if({cond}){thr};")
            }
            2 => {
                let k = self.r(9);
                format!("r=r*3+{k}|0;")
            }
            3 => {
                if f > 0 {
                    let g = self.r(f);
                    format!("r=r+g{g}(t)|0;")
                } else {
                    "r^=k;".to_string()
                }
            }
            4 => {
                self.id += 1;
                format!("L.push({});", self.id)
            }
            5 => {
                let cond = self.cond();
                let then_b = self.block(d + 1, f);
                let else_b = self.block(d + 1, f);
                format!("if({cond}){{{then_b}}}else{{{else_b}}}")
            }
            6 | 7 => {
                self.id += 1;
                let a = self.id;
                let try_b = self.block(d + 1, f);
                let rethrow = if self.r(3) == 0 {
                    let cond = self.cond();
                    format!("if({cond})throw e;")
                } else {
                    String::new()
                };
                let catch_b = self.block(d + 2, f);
                format!("try{{{try_b}}}catch(e){{L.push(\"c{a}:\"+M(e));{rethrow}{catch_b}}}")
            }
            8 => {
                let try_b = self.block(d + 1, f);
                self.id += 1;
                let fin_id = self.id;
                let ret = if self.r(5) == 0 {
                    let cond = self.cond();
                    format!("if({cond})return r;")
                } else {
                    String::new()
                };
                format!("try{{{try_b}}}finally{{L.push({fin_id});{ret}}}")
            }
            9 => {
                self.id += 1;
                let v = self.id;
                let body = self.block(d + 1, f);
                format!("for(var i{v}=0;i{v}<3;i{v}++){{{body}}}")
            }
            _ => {
                let cond = self.cond();
                let add = self.r(9);
                format!("if({cond})return r+{add};")
            }
        }
    }

    fn block(&mut self, d: usize, f: usize) -> String {
        let count = 1 + self.r(3);
        let mut out = String::new();
        for _ in 0..count {
            out.push_str(&self.st(d, f));
        }
        out
    }

    fn generate(seed: u32) -> String {
        let mut g = Self::new(seed);
        let mut out = String::from(
            "class Q{constructor(n){this.n=n}};function M(e){return typeof e==='object'?(e instanceof Q?'Q'+e.n:e.constructor.name+(e instanceof TypeError||e instanceof ReferenceError?'':e.message)):String(e)}\n\
             var L=[],H=0,m=[0,1,0,1,0,1];\n\
             function round(k){\n",
        );
        for f in 0..Self::NF {
            let body = g.block(0, f);
            out.push_str(&format!("function g{f}(t){{var r={f};{body}return r}}\n"));
        }
        out.push_str(&format!(
            "for(var w=0;w<20;w++){{try{{L.push(g{}(0))}}catch(e){{L.push(M(e))}}}}\n\
             for(var t=0;t<4;t++)for(var q=0;q<{};q++){{try{{L.push([g0,g1,g2,g3,g4][q](t))}}catch(e){{L.push(\"T\"+M(e))}}}}}}\n\
             var out=[];for(var z=0;z<6;z++){{L=[];round(z%6);var x=L.join();H=0;for(var i=0;i<x.length;i++)H=(H*31+x.charCodeAt(i))|0;out.push(H)}}console.log(out.join());",
            Self::NF - 1,
            Self::NF
        ));
        out
    }
}

#[test]
fn tc_fuzz_seeds_match_interpreter() {
    for seed in [1u32, 2, 95, 155] {
        let script = TcGen::generate(seed);
        let label = format!("tc seed {seed}");
        assert_matches_interp(&label, &script);
    }
}

#[test]
fn repro_min155_matches_interpreter() {
    let script = r#"
class Q{constructor(n){this.n=n}};function M(e){return typeof e==='object'?(e instanceof Q?'Q'+e.n:e.constructor.name+(e instanceof TypeError||e instanceof ReferenceError?'':e.message)):String(e)}
var L=[],H=0,m=[0,1,0,1,0,1];
function round(k){
function g3(t){var r=3;if((t&1))return r+1;r=r*3+0|0;return r}
function g4(t){var r=4;try{try{if(m[k]){try{r=r+g1(t)|0;}catch(e){}}try{for(var i88=0;i88<3;i88++){r=r+g3(t)|0;}}catch(e){}}catch(e){}}catch(e){}return r}
for(var w=0;w<60;w++){try{L.push(g4(0))}catch(e){L.push(M(e))}}
for(var t=0;t<4;t++)for(var q=0;q<5;q++){try{L.push([g0,g1,g2,g3,g4][q](t))}catch(e){L.push("T"+M(e))}}}
var out=[];for(var z=0;z<24;z++){L=[];round(z%6);var x=L.join();H=0;for(var i=0;i<x.length;i++)H=(H*31+x.charCodeAt(i))|0;out.push(H)}console.log(out.join());
"#;
    assert_matches_interp("min155", script);
}

#[test]
fn repro_min95_matches_interpreter() {
    let script = r#"
class Q{constructor(n){this.n=n}};function M(e){return typeof e==='object'?(e instanceof Q?'Q'+e.n:e.constructor.name+(e instanceof TypeError||e instanceof ReferenceError?'':e.message)):String(e)}
var L=[],H=0,m=[0,1,0,1,0,1];
function round(k){
function g0(t){}
function g1(t){var r=1;if(k===5)throw new Error("e17");try{if(m[k]){}else{}}catch(e){}return r}
function g2(t){}
function g3(t){}
function g4(t){return r}
for(var w=0;w<60;w++){try{L.push(g4(0))}catch(e){L.push(M(e))}}
for(var t=0;t<4;t++)for(var q=0;q<5;q++){try{L.push([g0,g1,g2,g3,g4][q](t))}catch(e){L.push("T"+M(e))}}}
var out=[];for(var z=0;z<24;z++){L=[];round(z%6);var x=L.join();H=0;for(var i=0;i<x.length;i++)H=(H*31+x.charCodeAt(i))|0;out.push(H)}console.log(out.join());
"#;
    assert_matches_interp("min95", script);
}

#[test]
fn repro_min5_matches_interpreter() {
    let script = r#"
class Q{constructor(n){this.n=n}};function M(e){return typeof e==='object'?(e instanceof Q?'Q'+e.n:e.constructor.name+(e instanceof TypeError||e instanceof ReferenceError?'':e.message)):String(e)}
var L=[],H=0,m=[0,1,0,1,0,1];
function round(k){
function g0(t){}
function g1(t){}
function g2(t){if(k===5)return r+4;if(m[k]){r=r*3+6|0;if(k>t)return r+0;}else{if(t===2)throw 3;L.push(5);}try{if(k===4)return r+4;}catch(e){}return r}
function g3(t){}
function g4(t){}
for(var w=0;w<60;w++){try{L.push(g4(0))}catch(e){L.push(M(e))}}
for(var t=0;t<4;t++)for(var q=0;q<5;q++){try{L.push([g0,g1,g2,g3,g4][q](t))}catch(e){L.push("T"+M(e))}}}
var out=[];for(var z=0;z<24;z++){L=[];round(z%6);var x=L.join();H=0;for(var i=0;i<x.length;i++)H=(H*31+x.charCodeAt(i))|0;out.push(H)}console.log(out.join());
"#;
    assert_matches_interp("min5", script);
}

#[test]
fn repro_min17_matches_interpreter() {
    let script = r#"
class Q{constructor(n){this.n=n}};function M(e){return typeof e==='object'?(e instanceof Q?'Q'+e.n:e.constructor.name+(e instanceof TypeError||e instanceof ReferenceError?'':e.message)):String(e)}
var L=[],H=0,m=[0,1,0,1,0,1];
function round(k){
function g0(t){var r=0;r^=k;for(var i1=0;i1<3;i1++){L.push(2);}r^=k;return r}
function g1(t){var r=1;if(k===5)throw 3;try{try{}catch(e){L.push("c12:"+M(e));}}finally{L.push(17);}r=r*3+8|0;return r}
function g2(t){}
function g3(t){}
function g4(t){}
for(var w=0;w<60;w++){try{L.push(g4(0))}catch(e){L.push(M(e))}}
for(var t=0;t<4;t++)for(var q=0;q<5;q++){try{L.push([g0,g1,g2,g3,g4][q](t))}catch(e){L.push("T"+M(e))}}}
var out=[];for(var z=0;z<24;z++){L=[];round(z%6);var x=L.join();H=0;for(var i=0;i<x.length;i++)H=(H*31+x.charCodeAt(i))|0;out.push(H)}console.log(out.join());
"#;
    assert_matches_interp("min17", script);
}

#[test]
fn repro_c1_matches_interpreter() {
    let script = r#"
function R(k){function g(t){if(k===5){try{if(t)throw new Error("b")}catch(e){return "IN"}}if(t)throw new Error("b");return 0}
function f(t){var r;if(k===4){try{r=g(t)}catch(e){r="OUT:"+e.message}}else r=g(t);return r}
for(var w=0;w<80;w++)f(false);return f(true)}
var bad={};for(var z=0;z<200;z++){var k=z%2?4:5,x=R(k),w=k===4?"OUT:b":"IN";if(x!==w)bad[k+" "+x]=(bad[k+" "+x]||0)+1}
console.log(JSON.stringify(bad));
"#;
    assert_matches_interp("c1", script);
}

#[test]
fn repro_e2_matches_interpreter() {
    let script = r#"
function R(k){function g(t){if(k===5){try{if(t)throw new Error("first")}catch(e){return "IN k="+k+" "+e.message}}if(t)throw new Error("second");return 0}
function f(t){var r;if(k===4){try{r=g(t)}catch(e){r="OUT:"+e.message}}else r=g(t);return r}
for(var w=0;w<80;w++)f(false);return f(true)}
var l={};for(var z=0;z<200;z++){var k=z%2?4:5,x=R(k);if(x!==(k===4?"OUT:second":"IN k=5 first"))l[x]=z}
console.log(JSON.stringify(l));
"#;
    assert_matches_interp("e2", script);
}

#[test]
fn repro_five20_matches_interpreter() {
    let script = r#"
function all(){
    function runCase(catchDepth) {
        function makeLocals(seed) {
            return {
                i: seed * 10 + 1,
                d: seed + 0.5,
                s: "str-" + seed,
                o: { k: seed * 3 },
                a: [seed, seed + 1, seed + 2]
            };
        }
        function checkLocals(tag, i, d, s, o, a, seed) {
            if (i !== seed * 10 + 1) throw new Error(tag + ":i:" + i);
            if (d !== seed + 0.5) throw new Error(tag + ":d:" + d);
            if (s !== "str-" + seed) throw new Error(tag + ":s:" + s);
            if (o.k !== seed * 3) throw new Error(tag + ":o:" + o.k);
            if (a.length !== 3 || a[0] !== seed || a[1] !== seed + 1 || a[2] !== seed + 2) {
                throw new Error(tag + ":a:" + a);
            }
        }
        function f5(doThrow) {
            var i = 51, d = 5.5, s = "str-5", o = { k: 15 }, a = [5, 6, 7];
            var caught = "none";
            if (catchDepth === 5) {
                try {
                    if (doThrow) throw new Error("boom5");
                } catch (e) {
                    caught = e.message;
                }
                checkLocals("f5", i, d, s, o, a, 5);
                return caught;
            }
            if (doThrow) throw new Error("boom5");
            checkLocals("f5", i, d, s, o, a, 5);
            return caught;
        }
        function f4(doThrow) {
            var i = 41, d = 4.5, s = "str-4", o = { k: 12 }, a = [4, 5, 6];
            var r;
            if (catchDepth === 4) {
                try { r = f5(doThrow); } catch (e) { r = "c4:" + e.message; }
            } else {
                r = f5(doThrow);
            }
            checkLocals("f4", i, d, s, o, a, 4);
            return r;
        }
        function f3(doThrow) {
            var i = 31, d = 3.5, s = "str-3", o = { k: 9 }, a = [3, 4, 5];
            var r;
            if (catchDepth === 3) {
                try { r = f4(doThrow); } catch (e) { r = "c3:" + e.message; }
            } else {
                r = f4(doThrow);
            }
            checkLocals("f3", i, d, s, o, a, 3);
            return r;
        }
        function f2(doThrow) {
            var i = 21, d = 2.5, s = "str-2", o = { k: 6 }, a = [2, 3, 4];
            var r;
            if (catchDepth === 2) {
                try { r = f3(doThrow); } catch (e) { r = "c2:" + e.message; }
            } else {
                r = f3(doThrow);
            }
            checkLocals("f2", i, d, s, o, a, 2);
            return r;
        }
        function f1(doThrow) {
            var i = 11, d = 1.5, s = "str-1", o = { k: 3 }, a = [1, 2, 3];
            var r;
            if (catchDepth === 1) {
                try { r = f2(doThrow); } catch (e) { r = "c1:" + e.message; }
            } else {
                r = f2(doThrow);
            }
            checkLocals("f1", i, d, s, o, a, 1);
            return r;
        }
        function f0(doThrow) {
            var i = 1, d = 0.5, s = "str-0", o = { k: 0 }, a = [0, 1, 2];
            var r;
            if (catchDepth === 0) {
                try { r = f1(doThrow); } catch (e) { r = "c0:" + e.message; }
            } else {
                r = f1(doThrow);
            }
            checkLocals("f0", i, d, s, o, a, 0);
            return r;
        }
        for (var w = 0; w < 80; w++) {
            f0(false);
        }
        return f0(true);
    }
    var out = [];
    for (var d = 0; d <= 5; d++) {
        out.push(runCase(d));
    }
    return out.join("|");
}
var bad={};for(var z=0;z<12;z++){var r=all();if(r!=='c0:boom5|c1:boom5|c2:boom5|c3:boom5|c4:boom5|boom5')bad[r]=(bad[r]||0)+1}
console.log(JSON.stringify(bad));
"#;
    assert_matches_interp("five20", script);
}

#[test]
fn scenario_getters_and_proxy_traps_throw() {
    let script = r#"
var log = [];

function makeGetterObj(shouldThrow) {
    return {
        get x() {
            if (shouldThrow) throw new Error("getter-boom");
            return 42;
        }
    };
}

function readGetter(obj, inTry) {
    var r = -1;
    if (inTry) {
        try {
            r = obj.x;
        } catch (e) {
            log.push("g-in:" + e.message);
            return -2;
        } finally {
            log.push("g-fin");
        }
    } else {
        r = obj.x;
    }
    return r;
}

var okObj = makeGetterObj(false);
var badObj = makeGetterObj(true);
for (var w = 0; w < 40; w++) {
    readGetter(okObj, (w & 1) === 0);
}
log.push("g1=" + readGetter(badObj, true));
try {
    readGetter(badObj, false);
} catch (e) {
    log.push("g-out:" + e.message);
}

function makeProxy(mode) {
    return new Proxy(function () { return 7; }, {
        get: function (t, p) {
            if (mode === "get") throw new Error("p-get");
            return 11;
        },
        set: function (t, p, v) {
            if (mode === "set") throw new Error("p-set");
            t[p] = v;
            return true;
        },
        has: function (t, p) {
            if (mode === "has") throw new Error("p-has");
            return p in t;
        },
        apply: function (t, thisArg, args) {
            if (mode === "apply") throw new Error("p-apply");
            return t.apply(thisArg, args);
        }
    });
}

function exerciseProxy(p, op, inTry) {
    if (inTry) {
        try {
            if (op === "get") return p.foo;
            if (op === "set") { p.foo = 99; return 1; }
            if (op === "has") return ("foo" in p) ? 1 : 0;
            return p();
        } catch (e) {
            log.push("p-in-" + op + ":" + e.message);
            return -1;
        } finally {
            log.push("p-fin-" + op);
        }
    }
    if (op === "get") return p.foo;
    if (op === "set") { p.foo = 99; return 1; }
    if (op === "has") return ("foo" in p) ? 1 : 0;
    return p();
}

var okProxy = makeProxy("none");
var ops = ["get", "set", "has", "apply"];
for (var w = 0; w < 40; w++) {
    exerciseProxy(okProxy, ops[w & 3], (w & 1) === 0);
}
for (var i = 0; i < ops.length; i++) {
    var op = ops[i];
    var badProxy = makeProxy(op);
    log.push("res-" + op + "=" + exerciseProxy(badProxy, op, true));
    try {
        exerciseProxy(badProxy, op, false);
    } catch (e) {
        log.push("p-out-" + op + ":" + e.message);
    }
}

console.log(log.join("|"));
"#;
    assert_matches_interp("getters_and_proxy_traps_throw", script);
}

#[test]
fn scenario_inlined_array_callbacks_throw() {
    let script = r#"
var log = [];
var arr = [0, 1, 2, 3, 4];

function runMap(k, inTry) {
    var side = [];
    if (inTry) {
        try {
            var res = arr.map(function (v, idx) {
                side.push("m" + idx);
                if (idx === k) throw new Error("map-" + k);
                return v * 2;
            });
            return side.join(",") + "=>" + res.join(",");
        } catch (e) {
            return side.join(",") + "=>c:" + e.message;
        }
    }
    var res2 = arr.map(function (v, idx) {
        side.push("M" + idx);
        if (idx === k) throw new Error("MAP-" + k);
        return v * 2;
    });
    return side.join(",") + "=>" + res2.join(",");
}

function runForEach(k, inTry) {
    var side = [];
    if (inTry) {
        try {
            arr.forEach(function (v, idx) {
                side.push("f" + idx);
                if (idx === k) throw new Error("fe-" + k);
            });
            return side.join(",") + "=>ok";
        } catch (e) {
            return side.join(",") + "=>c:" + e.message;
        }
    }
    arr.forEach(function (v, idx) {
        side.push("F" + idx);
        if (idx === k) throw new Error("FE-" + k);
    });
    return side.join(",") + "=>ok";
}

function runFilter(k, inTry) {
    var side = [];
    if (inTry) {
        try {
            var res = arr.filter(function (v, idx) {
                side.push("l" + idx);
                if (idx === k) throw new Error("flt-" + k);
                return (v & 1) === 0;
            });
            return side.join(",") + "=>" + res.join(",");
        } catch (e) {
            return side.join(",") + "=>c:" + e.message;
        }
    }
    var res2 = arr.filter(function (v, idx) {
        side.push("L" + idx);
        if (idx === k) throw new Error("FLT-" + k);
        return (v & 1) === 0;
    });
    return side.join(",") + "=>" + res2.join(",");
}

for (var w = 0; w < 40; w++) {
    runMap(99, true);
    runMap(99, false);
    runForEach(99, true);
    runForEach(99, false);
    runFilter(99, true);
    runFilter(99, false);
}

for (var k = 0; k < arr.length; k++) {
    log.push(runMap(k, true));
    try { log.push(runMap(k, false)); } catch (e) { log.push("out:" + e.message); }
    log.push(runForEach(k, true));
    try { log.push(runForEach(k, false)); } catch (e) { log.push("out:" + e.message); }
    log.push(runFilter(k, true));
    try { log.push(runFilter(k, false)); } catch (e) { log.push("out:" + e.message); }
}

console.log(log.join("|"));
"#;
    assert_matches_interp("inlined_array_callbacks_throw", script);
}

#[test]
fn scenario_return_in_finally() {
    let script = r#"
var log = [];

function throwThenReturn(doThrow, val) {
    try {
        if (doThrow) throw new Error("swallowed");
        return 100;
    } finally {
        log.push("f1:" + doThrow);
        if (val !== null) return val;
    }
}

function returnOverride(a, b, cond) {
    try {
        return a;
    } finally {
        log.push("f2:" + cond);
        if (cond) return b;
    }
}

function innerFin(mode) {
    try {
        if (mode === 0) throw new Error("e0");
        if (mode === 1) throw new Error("e1");
        return "normal";
    } finally {
        log.push("if:" + mode);
        if (mode === 0) return "override-throw";
    }
}

function outerCall(mode) {
    try {
        return "outer:" + innerFin(mode);
    } catch (e) {
        return "caught:" + e.message;
    } finally {
        log.push("of:" + mode);
        if (mode === 2) return "outer-override";
    }
}

function loopFinally(n) {
    var acc = 0;
    for (var i = 0; i < n; i++) {
        try {
            acc += i;
            if (i === 5) throw new Error("mid");
            if (i === 7) return acc + 1000;
        } finally {
            acc += 10;
            if (i === 5) return acc + 500;
        }
    }
    return acc;
}

for (var w = 0; w < 40; w++) {
    log.push("a=" + throwThenReturn(false, null));
    log.push("b=" + returnOverride(1, 2, (w & 1) === 0));
    log.push("c=" + outerCall(w % 3));
    log.push("d=" + loopFinally((w % 8) + 1));
    if ((w % 7) === 0) {
        log.push("e=" + throwThenReturn(true, 77));
    }
    try {
        throwThenReturn(true, null);
    } catch (e) {
        log.push("u=" + e.message);
    }
}

console.log(log.join("|"));
"#;
    assert_matches_interp("return_in_finally", script);
}

#[test]
fn scenario_nested_functions_mixed_try_catch() {
    let script = r#"
function run(k, doThrow) {
    function inner(t) {
        if (k === 1) {
            try {
                if (t) throw new Error("inner-1");
            } catch (e) {
                return "I1:" + e.message;
            }
            return "I1:ok";
        }
        if (t) throw new Error("inner-2");
        return "I2:ok";
    }
    function outer(t) {
        var r;
        if (k === 2) {
            try {
                r = inner(t);
            } catch (e) {
                r = "O2:" + e.message;
            }
        } else {
            r = inner(t);
        }
        return r;
    }
    function outerCatchAlways(t) {
        function innerMaybe(u) {
            if (k === 3) {
                try {
                    if (u) throw new Error("m-3");
                } catch (e) {
                    return "IM3:" + e.message;
                }
            }
            if (u) throw new Error("m-other");
            return "IM:ok";
        }
        try {
            return "OA:" + innerMaybe(t);
        } catch (e) {
            return "OAC:" + e.message;
        }
    }
    for (var w = 0; w < 40; w++) {
        outer(false);
        outerCatchAlways(false);
    }
    var a;
    try {
        a = outer(doThrow);
    } catch (e) {
        a = "TOP:" + e.message;
    }
    var b = outerCatchAlways(doThrow);
    return a + "/" + b;
}

var out = [];
for (var z = 0; z < 40; z++) {
    out.push(run(z % 4, (z & 1) === 1));
}
console.log(out.join("|"));
"#;
    assert_matches_interp("nested_functions_mixed_try_catch", script);
}

#[test]
fn scenario_generators_and_async_exceptions() {
    let script = r#"
var log = [];

function* genTryFinally(mode) {
    try {
        yield 1;
        if (mode === "body-throw") throw new Error("gen-body");
        yield 2;
        return "gen-ret";
    } finally {
        log.push("gf:" + mode);
        if (mode === "fin-throw") throw new Error("gen-fin");
    }
}

function runGen(mode) {
    var g = genTryFinally(mode);
    try {
        var r1 = g.next();
        log.push("g1:" + r1.value + ":" + r1.done);
        var r2 = (mode === "ext-throw" || mode === "fin-throw")
            ? g.throw(new Error("gen-ext"))
            : g.next();
        log.push("g2:" + r2.value + ":" + r2.done);
        var r3 = g.next();
        log.push("g3:" + r3.value + ":" + r3.done);
    } catch (e) {
        log.push("gc:" + e.message);
    }
}

for (var w = 0; w < 20; w++) {
    runGen("ok");
    runGen("body-throw");
    runGen("ext-throw");
    runGen("fin-throw");
}

function maybeReject(shouldThrow, tag) {
    if (shouldThrow) return Promise.reject(new Error("rej-" + tag));
    return Promise.resolve("ok-" + tag);
}

async function asyncCase(mode) {
    if (mode === "in-try") {
        try {
            var v = await maybeReject(true, "in");
            return "bad:" + v;
        } catch (e) {
            return "ac:" + e.message;
        } finally {
            log.push("af:in");
        }
    }
    if (mode === "out-try") {
        var v2 = await maybeReject(true, "out");
        return "bad2:" + v2;
    }
    if (mode === "ok") {
        try {
            var v3 = await maybeReject(false, "ok");
            return "av:" + v3;
        } finally {
            log.push("af:ok");
        }
    }
    try {
        await Promise.resolve(1);
        throw new Error("sync-async");
    } finally {
        log.push("af:fin-ret");
        return "fin-override";
    }
}

var asyncResults = [];
var modes = ["in-try", "out-try", "ok", "fin-ret"];
var pending = modes.length * 10;
function finish() {
    pending--;
    if (pending === 0) {
        console.log(log.join("|") + "||" + asyncResults.join("|"));
    }
}
for (var i = 0; i < 10; i++) {
    for (var j = 0; j < modes.length; j++) {
        (function (idx, m) {
            asyncCase(m).then(
                function (val) {
                    asyncResults[idx] = "R:" + val;
                    finish();
                },
                function (err) {
                    asyncResults[idx] = "E:" + err.message;
                    finish();
                }
            );
        })(i * modes.length + j, modes[j]);
    }
}
"#;
    assert_matches_interp_async("generators_and_async_exceptions", script);
}

#[test]
fn scenario_error_during_deopt() {
    let script = r#"
var log = [];

function readShape(o, inTry) {
    if (inTry) {
        try {
            return o.a + o.b;
        } catch (e) {
            log.push("sh-in:" + e.message);
            return -1;
        } finally {
            log.push("sh-fin");
        }
    }
    return o.a + o.b;
}

function readArr(arr, idx, inTry) {
    if (inTry) {
        try {
            return arr[idx] + 1;
        } catch (e) {
            log.push("ar-in:" + e.message);
            return -2;
        } finally {
            log.push("ar-fin");
        }
    }
    return arr[idx] + 1;
}

var mono = { a: 10, b: 20 };
var dense = [1, 2, 3, 4];

for (var w = 0; w < 60; w++) {
    readShape(mono, (w & 1) === 0);
    readArr(dense, w & 3, (w & 1) === 0);
}

var shapeWithThrowingGetter = {
    a: 10,
    extra: 99,
    get b() {
        throw new Error("deopt-getter");
    }
};
var proxyObj = new Proxy({ a: 1, b: 2 }, {
    get: function (t, p) {
        if (p === "b") throw new Error("deopt-proxy");
        return t[p];
    }
});

log.push("s1=" + readShape(shapeWithThrowingGetter, true));
try {
    readShape(shapeWithThrowingGetter, false);
} catch (e) {
    log.push("s1-out:" + e.message);
}

log.push("s2=" + readShape(proxyObj, true));
try {
    readShape(proxyObj, false);
} catch (e) {
    log.push("s2-out:" + e.message);
}

var proxyArr = new Proxy([10, 20, 30], {
    get: function (t, p) {
        if (p === "1") throw new Error("deopt-arr-proxy");
        return t[p];
    }
});

log.push("a1=" + readArr(proxyArr, 1, true));
try {
    readArr(proxyArr, 1, false);
} catch (e) {
    log.push("a1-out:" + e.message);
}

console.log(log.join("|"));
"#;
    assert_matches_interp("error_during_deopt", script);
}
