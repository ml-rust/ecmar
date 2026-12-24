//! Regression tests for Plan 14: make the script cache work on real pages.
//!
//! Item A adds one regression test for each row in Plan 14 §1, plus `two.js`.
//! On base `e282b44`, `sc_hash_comment_script_is_cached` passes once Item B lands,
//! while tests for Items C–F fail for the stated root causes until those items land.

#![allow(clippy::panic, clippy::unwrap_used)]

use ecmar::{EcmaResult, PropertyAttributes, Realm, VmConfig};

fn new_realm(config: VmConfig, jit_enabled: bool) -> EcmaResult<Realm> {
    let mut realm = Realm::with_config(config)?;
    if !jit_enabled {
        realm.set_jit_enabled(false);
    }
    #[cfg(feature = "gc-verify-edges")]
    realm.set_verify_minor_gc_edges(true);
    Ok(realm)
}

fn modes() -> [(&'static str, VmConfig, bool); 4] {
    [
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
            "baseline",
            VmConfig {
                hot_threshold: 50,
                sync_jit: false,
                ..VmConfig::default()
            },
            true,
        ),
        (
            "sync_jit",
            VmConfig {
                hot_threshold: 50,
                sync_jit: true,
                ..VmConfig::default()
            },
            true,
        ),
        (
            "nobase_sync_jit",
            VmConfig {
                hot_threshold: 50,
                sync_jit: true,
                baseline_threshold: u32::MAX,
                ..VmConfig::default()
            },
            true,
        ),
    ]
}

/// Embedded copy of `.agents/prep/14-repro/two.js`.
const TWO_JS: &str = r#"// Two or more live copies of one cached script. Output must match node.
var log=function(n,v){console.log(n+': '+(typeof v==='string'?v:JSON.stringify(v)))};
var ev=function(s){return (0,eval)(s)};
// 1 template identity of an older copy
var T='(function(){function id(s){return s} return {a:function(){return id`x${1}y`}, b:()=>()=>id`q`}})()';
var t1=ev(T),x1=t1.a(),y1=t1.b()(),t2=ev(T),x2=t2.a(),y2=t2.b()();
log('tpl',[x1===t1.a(),x2===t2.a(),x1!==x2,y1===t1.b()(),y2===t2.b()(),y1!==y2,t1.a()===t1.a()]);
// 2 closures: same prototype ids, other environments
var C='(function(k){var n=0;class P{constructor(v){this.v=v;n++} get dbl(){return this.v*k} m(x){return this.v*k+x} static s(){return n} } class Q extends P{constructor(v){super(v+1);this.q=k} m(x){return super.m(x)+k} } function add(a){return a+k} return {P,Q,mk:v=>new P(v),mq:v=>new Q(v),run(o,c){var s=0;for(var i=0;i<c;i++){s=(s+o.m(i)+o.dbl+add(i))|0}return s},n:()=>n,both(a,c){var s=0;for(var i=0;i<c;i++){var z=i&1?new P(i):new Q(i);s=(s+z.m(1))|0}return s}}})';
var A=[];for(var k=1;k<=6;k++)A.push(ev(C)(k));
for(var r=0;r<40;r++)for(var j=0;j<A.length;j++){A[j].run(A[j].mk(j+r),200);A[j].run(A[j].mq(j+r),200);A[j].both(0,200)}
log('closures',A.map(a=>[a.run(a.mk(3),500),a.run(a.mq(3),500),a.both(0,301),a.n()]));
// 3 objects of one copy in the code of another
log('cross',A.map((a,i)=>a.run(A[(i+1)%6].mq(7),300)));
log('inst',A.map((a,i)=>[a.mk(1) instanceof a.P,a.mk(1) instanceof A[(i+1)%6].P,a.mq(1) instanceof a.P,a.mq(1).constructor===a.Q]));
// 4 patch the prototype of one copy when warm
A[2].P.prototype.m=function(){return 1000};A[3].Q.prototype.extra=1;Object.defineProperty(A[4].P.prototype,'dbl',{get(){return -5}});
A[1].P.prototype.m=A[0].P.prototype.m;
log('patched',A.map(a=>[a.run(a.mk(3),500),a.run(a.mq(3),500)]));
Object.setPrototypeOf(A[5].Q.prototype,A[0].P.prototype);Object.setPrototypeOf(A[5].Q,A[0].P);
log('reproto',A.map(a=>[a.run(a.mq(3),500),a.both(0,99)]));
// 5 replace .prototype of a function constructor in one copy
var F='(function(k){function N(x){this.x=x}N.prototype.g=function(){return this.x+k};return {N,mk:x=>new N(x),run(c){var s=0;for(var i=0;i<c;i++)s=(s+this.mk(i).g())|0;return s}}})';
var B=[];for(k=1;k<=5;k++)B.push(ev(F)(k));for(r=0;r<60;r++)for(j=0;j<5;j++)B[j].run(150);
B[1].N.prototype={g(){return 7}};B[2].N.prototype=B[0].N.prototype;B[3].N.prototype=null;
log('fnproto',B.map((b,i)=>{try{return [b.run(300),b.mk(1) instanceof b.N]}catch(e){return e.name}}));
// 6 private members: copies must reject each other
var V='(function(){class X{#a=1;#m(){return this.#a} static has(o){return #a in o} static get(o){return o.#a} static call(o){return o.#m()} } return X})()';
var X1=ev(V),X2=ev(V),tr=f=>{try{return f()}catch(e){return e.name}};
log('private',[X1.has(new X1),X1.has(new X2),X2.has(new X1),tr(()=>X1.get(new X2)),tr(()=>X2.call(new X1)),X2.call(new X2)]);
var W='(function(){return function(){class X{#a=1;static get(o){return o.#a}}return X}})()';var w1=ev(W),w2=ev(W),K1=w1(),K2=w2(),K3=w1();
log('private lazy',[tr(()=>K1.get(new K1)),tr(()=>K1.get(new K2)),tr(()=>K1.get(new K3)),tr(()=>K2.get(new K1))]);
// 7 declarations on each load
log('redecl',[tr(()=>ev('let zz1=1;zz1')),tr(()=>ev('let zz1=1;zz1')),tr(()=>ev('var gg=(typeof gg==="undefined"?0:gg)+1;gg')),tr(()=>ev('var gg=(typeof gg==="undefined"?0:gg)+1;gg')),tr(()=>{delete globalThis.gg;return ev('var gg=(typeof gg==="undefined"?0:gg)+1;gg')})]);
// 8 globals that change between loads
globalThis.gv=1;var G='(function(){return {rd(){var s=0;for(var i=0;i<300;i++)s+=gv;return s},rf(){var s=0;for(var i=0;i<300;i++)s+=gf(i);return s}}})()';globalThis.gf=x=>x;
var g1=ev(G);for(r=0;r<50;r++){g1.rd();g1.rf()}var o=[g1.rd(),g1.rf()];globalThis.gv=2;globalThis.gf=x=>x+1;var g2=ev(G);o.push(g2.rd(),g2.rf(),g1.rd(),g1.rf());
Object.defineProperty(globalThis,'gv',{get(){return 5},configurable:true});var g3=ev(G);o.push(g3.rd(),g1.rd());delete globalThis.gv;o.push(tr(()=>g3.rd()),tr(()=>ev(G).rd()));log('globals',o);
// 9 regexp lastIndex, generators, async order, function properties, arguments, toString
var R='(function(){var re=/a/g;function f(){return re.test("aa")+":"+re.lastIndex}f.c=0;function*g(){var i=0;while(i<3)yield i++}return {f,g,bump(){return ++f.c},u:(function(){return arguments.length})}})()';
var r1=ev(R),r2=ev(R);log('state',[r1.f(),r1.f(),r2.f(),r1.f(),r1.bump(),r1.bump(),r2.bump(),[...r1.g()],r2.u(1,2),r1.f.toString()===r2.f.toString(),r1.f===r2.f,r1.f.name]);
// 10 new Function
var n1=new Function('a','return a+1'),n2=new Function('a','return a+1');n1.z=1;log('newfn',[n1===n2,n2.z===undefined,n1(1),n2(2),n1.toString()===n2.toString(),new Function('a','b','return a')(1),new Function('a,b','return b')(1,2)]);
// 11 a script that loads itself
globalThis.depth=0;var Z='(function(){depth++;var d=depth;var h=()=>d;var inner=d<4?(0,eval)(Zs):null;return {h,inner}})()';globalThis.Zs=Z;var z=ev(Z),zs=[];while(z){zs.push(z.h());z=z.inner}log('self',zs);
"#;

const TWO_JS_EXPECTED: [&str; 14] = [
    "tpl: [true,true,true,true,true,true,true]",
    "closures: [[253000,254500,45753,8383],[256500,259500,91205,8383],[260000,264500,136657,8383],[263500,269500,182109,8383],[267000,274500,227561,8383],[270500,279500,273013,8383]]",
    "cross: [100200,105600,111000,116400,121800,96600]",
    "inst: [[true,false,true,true],[true,false,true,true],[true,false,true,true],[true,false,true,true],[true,false,true,true],[true,false,true,true]]",
    "patched: [[253000,254500],[255000,257500],[630750,633750],[263500,269500],[257000,262000],[270500,279500]]",
    "reproto: [[254500,5050],[257500,5100],[633750,99150],[269500,19903],[262000,24854],[259500,17305]]",
    "fnproto: [[45150,true],[2100,true],[45150,true],\"TypeError\",[46350,true]]",
    "private: [true,false,false,\"TypeError\",\"TypeError\",1]",
    "private lazy: [1,\"TypeError\",\"TypeError\",\"TypeError\"]",
    "redecl: [1,1,1,2,1]",
    "globals: [300,44850,600,45150,600,45150,1500,1500,\"ReferenceError\",\"ReferenceError\"]",
    "state: [\"true:1\",\"true:2\",\"true:1\",\"false:0\",1,2,1,[0,1,2],2,true,false,\"f\"]",
    "newfn: [false,true,2,3,true,1,2]",
    "self: [1,2,3,4]",
];

/// 1. All 14 output lines of `two.js` must match Node across all 4 execution modes.
///    On base `e282b44`, line `tpl` fails because copy 1 receives copy 2's template object.
#[test]
fn two_live_copies_match_node() -> EcmaResult<()> {
    for (mode, config, jit_enabled) in modes() {
        let mut realm = new_realm(config, jit_enabled)?;
        let _ = realm.eval(TWO_JS)?;
        realm.drain_microtasks()?;
        let lines: Vec<&str> = realm
            .console_output()
            .iter()
            .map(|entry| entry.message.as_str())
            .collect();
        assert_eq!(lines, TWO_JS_EXPECTED, "mode {mode} output mismatch");
    }
    Ok(())
}

/// 2. Plan 14 Item B: a script containing `/* #fff */` and lazy functions must hit
///    the script cache and avoid recompiling on every evaluation.
#[test]
fn sc_hash_comment_script_is_cached() -> EcmaResult<()> {
    let config = VmConfig {
        hot_threshold: 50,
        sync_jit: true,
        ..VmConfig::default()
    };
    let mut realm = new_realm(config, true)?;
    let _ = realm.eval(
        r#"
        var SRC = "/* #fff */ (function(){\n"
            + "function inner(n) { var s = 0; for (var i = 0; i < n; i++) s += (i * 3) ^ 7; return s; }\n"
            + "function lazy() { return inner(120); }\n"
            + "return lazy;\n"
            + "})()";
        for (var i = 0; i < 10; i++) {
            var fn = (0, eval)(SRC);
            fn();
        }
        "#,
    )?;
    realm.drain_microtasks()?;
    let stats = realm.stats();
    let jit_total_compiles =
        stats.jit_baseline_compiles + stats.jit_tier1_compiles + stats.jit_tier2_compiles;
    assert!(
        stats.script_cache_hits >= 9,
        "expected >= 9 script cache hits, got {stats:?}"
    );
    assert!(
        stats.script_cache_misses <= 2,
        "expected <= 2 script cache misses, got {stats:?}"
    );
    assert!(
        jit_total_compiles <= 20,
        "expected <= 20 total JIT compiles, got {jit_total_compiles} ({stats:?})"
    );
    Ok(())
}

/// 3. Plan 14 Item C: a live heap larger than `script_cache_cap()` must not evict
///    a warm script during a full GC when the heap is well below `max_heap_bytes`.
#[test]
fn large_heap_does_not_evict_warm_script() -> EcmaResult<()> {
    let config = VmConfig {
        max_heap_bytes: 64 * 1024 * 1024,
        ..VmConfig::default()
    };
    let mut realm = new_realm(config, false)?;
    let _ = realm.eval(
        r#"
        globalThis.KEEP = [];
        for (var i = 0; i < 12; i++) {
            globalThis.KEEP.push(new Uint8Array(1024 * 1024));
        }
        globalThis.WARM_SRC = "(function(){ function f(x){ return x + 1; } return f; })()";
        var f1 = (0, eval)(globalThis.WARM_SRC);
        f1(1);
        var f2 = (0, eval)(globalThis.WARM_SRC);
        f2(2);
        f1 = null;
        f2 = null;
        "#,
    )?;
    assert!(
        realm.live_bytes() > 10 * 1024 * 1024,
        "expected > 10 MiB live bytes, got {}",
        realm.live_bytes()
    );
    realm.collect_garbage();
    let _ = realm.eval(
        r#"
        var f3 = (0, eval)(globalThis.WARM_SRC);
        f3(3);
        "#,
    )?;
    let stats = realm.stats();
    assert_eq!(
        stats.script_cache_evictions, 0,
        "expected 0 script cache evictions for warm script on large heap, got {stats:?}"
    );
    assert!(
        stats.script_cache_hits >= 2,
        "expected >= 2 script cache hits, got {stats:?}"
    );
    Ok(())
}

/// 4. Plan 14 Item D: ES modules loaded with the same source under different URLs
///    (and across evictions) must reuse the cached compiled form while keeping
///    independent `import.meta.url` and mutable module bindings.
#[test]
fn module_source_is_cached_across_urls_and_evictions() -> EcmaResult<()> {
    let source = r#"
        export const url = import.meta.url;
        let count = 0;
        export function bump() { return ++count; }
        (globalThis.__mods || (globalThis.__mods = [])).push({ url, bump });
    "#;
    let url_a = "https://example.test/mod-a.js";
    let url_b = "https://example.test/mod-b.js";
    let mut realm = new_realm(VmConfig::default(), false)?;

    let _ns_a = realm.eval_module(url_a, source)?;
    let _ns_b = realm.eval_module(url_b, source)?;
    let check = realm.eval(
        r#"
        var a = globalThis.__mods[0], b = globalThis.__mods[1];
        a.url + "|" + b.url + "|" + a.bump() + "," + a.bump() + "," + b.bump()
        "#,
    )?;
    assert_eq!(
        realm.format_value(check),
        format!("{url_a}|{url_b}|1,2,1")
    );

    assert!(realm.evict_module(url_a));
    let _ns_a2 = realm.eval_module(url_a, source)?;
    let check2 = realm.eval(
        r#"
        var a2 = globalThis.__mods[2];
        a2.url + "|" + a2.bump()
        "#,
    )?;
    assert_eq!(realm.format_value(check2), format!("{url_a}|1"));

    let stats = realm.stats();
    assert!(
        stats.script_cache_hits >= 1,
        "expected >= 1 script cache hit across module loads, got {stats:?}"
    );
    Ok(())
}

/// 5. Plan 14 Item E: template objects live per evaluation, stay distinct across
///    live evaluations, and are collected when the evaluation's last closure dies.
#[test]
fn template_objects_live_per_evaluation_and_die_with_last_closure() -> EcmaResult<()> {
    let mut realm = new_realm(VmConfig::default(), false)?;
    let identity = realm.eval(
        r#"
        var T = "(function(){ function id(s){ return s; } return { a: function(){ return id`x${1}y`; } }; })()";
        globalThis.t1 = (0, eval)(T);
        var x1 = globalThis.t1.a();
        globalThis.t2 = (0, eval)(T);
        globalThis.x2 = globalThis.t2.a();
        globalThis.wr = new WeakRef(x1);
        var ok = (globalThis.t1.a() === x1) && (globalThis.t2.a() === globalThis.x2) && (x1 !== globalThis.x2);
        x1 = null;
        ok
        "#,
    )?;
    assert_eq!(realm.format_value(identity), "true");

    // Drop the last closure of evaluation 1 while keeping evaluation 2 alive.
    let _ = realm.eval("globalThis.t1 = null;");
    realm.collect_garbage();
    realm.collect_garbage();

    let after_gc = realm.eval(
        r#"
        [globalThis.wr.deref() === undefined, globalThis.t2.a() === globalThis.x2].join(",")
        "#,
    )?;
    assert_eq!(realm.format_value(after_gc), "true,true");
    Ok(())
}

/// 6. Plan 14 Item F: full-GC trigger must scale with live bytes, not `max_heap_bytes`.
#[test]
fn full_gc_trigger_scales_with_live_bytes_not_limit() -> EcmaResult<()> {
    let config = VmConfig {
        max_heap_bytes: 1024 * 1024 * 1024,
        ..VmConfig::default()
    };
    let mut realm = new_realm(config, false)?;
    let _ = realm.eval(
        r#"
        globalThis.LIVE = [];
        for (var i = 0; i < 60; i++) {
            globalThis.LIVE.push(new Uint8Array(1024 * 1024));
        }
        "#,
    )?;
    realm.collect_garbage();

    let mut peak_live_bytes = realm.live_bytes();
    for _ in 0..24 {
        let _ = realm.eval(
            r#"
            for (var i = 0; i < 10; i++) {
                new Uint8Array(1024 * 1024);
            }
            "#,
        )?;
        peak_live_bytes = peak_live_bytes.max(realm.live_bytes());
    }
    assert!(
        peak_live_bytes < 200 * 1024 * 1024,
        "expected peak live_bytes < 200 MiB with 60 MiB live and 1 GiB limit, got {} MiB",
        peak_live_bytes / (1024 * 1024)
    );
    Ok(())
}

/// 7. Plan 14 Item C: once live_bytes exceeds 7/8 of `max_heap_bytes` after a full GC,
///    all unused cached scripts are evicted to free memory before hitting OOM.
#[test]
fn high_heap_over_seven_eighths_evicts_unused_scripts() -> EcmaResult<()> {
    let max_heap_bytes = 16 * 1024 * 1024;
    let config = VmConfig {
        max_heap_bytes,
        ..VmConfig::default()
    };
    let mut realm = new_realm(config, false)?;
    let _ = realm.eval(
        r#"
        globalThis.WARM_SRC = "(function(){ function f(x){ return x + 1; } return f; })()";
        var f1 = (0, eval)(globalThis.WARM_SRC);
        f1(1);
        var f2 = (0, eval)(globalThis.WARM_SRC);
        f2(2);
        f1 = null;
        f2 = null;
        "#,
    )?;
    realm.collect_garbage();
    assert_eq!(
        realm.stats().script_cache_evictions,
        0,
        "expected 0 evictions while heap is well below 7/8 of max_heap_bytes"
    );

    // Push live_bytes above 7/8 * 16 MiB = 14 MiB.
    let _ = realm.eval(
        r#"
        globalThis.PRESSURE = [];
        for (var i = 0; i < 15; i++) {
            globalThis.PRESSURE.push(new Uint8Array(1024 * 1024));
        }
        "#,
    )?;
    assert!(
        realm.live_bytes() > max_heap_bytes * 7 / 8,
        "expected live_bytes > {} (7/8 cap), got {}",
        max_heap_bytes * 7 / 8,
        realm.live_bytes()
    );
    realm.collect_garbage();
    let stats = realm.stats();
    assert!(
        stats.script_cache_evictions >= 1,
        "expected unused warm script evicted when live_bytes > 7/8 max_heap_bytes, got {stats:?}"
    );
    Ok(())
}

/// 8. Plan 14 Item D: two live modules with identical source text and different URLs
///    share compiled code while keeping independent `import.meta.url`, independent
///    exported closure `let` state, and independent live export bindings.
#[test]
fn two_live_modules_same_source_keep_independent_meta_and_live_exports() -> EcmaResult<()> {
    let source = r#"
        export let count = 0;
        export function bump() {
            count += 1;
            return count;
        }
        export function getUrl() {
            return import.meta.url;
        }
    "#;
    let url_a = "https://example.test/live-a.js";
    let url_b = "https://example.test/live-b.js";
    let mut realm = new_realm(VmConfig::default(), false)?;

    let ns_a = realm.eval_module(url_a, source)?;
    let ns_b = realm.eval_module(url_b, source)?;
    let gt = realm.eval("globalThis")?.as_handle().unwrap();
    realm.define_property(gt, "modA", ns_a, PropertyAttributes::default())?;
    realm.define_property(gt, "modB", ns_b, PropertyAttributes::default())?;

    let check = realm.eval(
        r#"
        [
            modA.getUrl(),
            modB.getUrl(),
            modA.bump(),
            modA.bump(),
            modA.count,
            modB.count,
            modB.bump(),
            modA.count,
            modB.count,
        ].join("|")
        "#,
    )?;
    assert_eq!(
        realm.format_value(check),
        format!("{url_a}|{url_b}|1|2|2|0|1|2|1")
    );

    let stats = realm.stats();
    assert!(
        stats.script_cache_hits >= 1,
        "expected >= 1 script cache hit for second live module, got {stats:?}"
    );
    Ok(())
}

/// 9. Plan 14 Item D: 60 reloads (evict + eval) of the same module source text
///    compile only once and stay well under the JIT compile budget.
#[test]
fn module_reloaded_60_times_compiles_once() -> EcmaResult<()> {
    let source = r#"
        let sum = 0;
        export function work(n) {
            let s = 0;
            for (let i = 0; i < n; i++) s += i;
            return s;
        }
        sum = work(200);
        export const last = sum;
    "#;
    let url = "https://example.test/reload-60.js";
    let mut realm = new_realm(VmConfig::default(), true)?;

    for i in 0..60 {
        let _ = realm.eval_module(url, source)?;
        if i < 59 {
            assert!(realm.evict_module(url));
        }
    }

    let stats = realm.stats();
    let total_jit = stats.jit_baseline_compiles + stats.jit_tier1_compiles + stats.jit_tier2_compiles;
    assert!(
        stats.script_cache_misses <= 1,
        "expected <= 1 script cache miss across 60 module reloads, got {stats:?}"
    );
    assert!(
        stats.script_cache_hits >= 59,
        "expected >= 59 script cache hits across 60 module reloads, got {stats:?}"
    );
    assert!(
        total_jit <= 20,
        "expected <= 20 JIT compiles across 60 module reloads, got {total_jit} ({stats:?})"
    );
    Ok(())
}

/// 10. Plan 14 Item D: a module that throws during evaluation does not poison
///     subsequent cached loads (each load evaluates fresh).
#[test]
fn throwing_module_does_not_poison_cached_loads() -> EcmaResult<()> {
    let source = r#"
        export const url = import.meta.url;
        if (globalThis.__shouldThrow) {
            throw new Error("boom:" + import.meta.url);
        }
    "#;
    let url_a = "https://example.test/throw-a.js";
    let url_b = "https://example.test/throw-b.js";
    let mut realm = new_realm(VmConfig::default(), false)?;

    let _ = realm.eval("globalThis.__shouldThrow = true;")?;
    let err_a = realm.eval_module(url_a, source).unwrap_err();
    assert!(
        format!("{err_a}").contains(url_a),
        "expected error from {url_a}, got {err_a}"
    );

    // Same URL remains cached as failed per ECMA-262 until evicted.
    let err_a_again = realm.eval_module(url_a, source).unwrap_err();
    assert!(
        format!("{err_a_again}").contains(url_a),
        "expected cached error from {url_a}, got {err_a_again}"
    );

    // A different URL with identical source hits the script cache and runs fresh.
    let _ = realm.eval("globalThis.__shouldThrow = false;")?;
    let gt = realm.eval("globalThis")?.as_handle().unwrap();
    let ns_b = realm.eval_module(url_b, source)?;
    realm.define_property(gt, "modB", ns_b, PropertyAttributes::default())?;
    let v_b = realm.eval("modB.url")?;
    assert_eq!(realm.format_value(v_b), url_b);

    // Evicting url_a lets it re-evaluate fresh using the cached compiled code.
    assert!(realm.evict_module(url_a));
    let ns_a2 = realm.eval_module(url_a, source)?;
    realm.define_property(gt, "modA2", ns_a2, PropertyAttributes::default())?;
    let v_a2 = realm.eval("modA2.url")?;
    assert_eq!(realm.format_value(v_a2), url_a);

    let stats = realm.stats();
    assert!(
        stats.script_cache_hits >= 2,
        "expected >= 2 script cache hits across url_b and reloaded url_a, got {stats:?}"
    );
    Ok(())
}

/// 11. Plan 14 Item F: a 1 GiB realm can allocate 800 MiB of live objects
///     (TypedArray chunks + JS wrapper objects) without OOM or GC thrashing.
#[test]
fn one_gib_realm_allocates_800_mib_live_without_thrashing() -> EcmaResult<()> {
    let config = VmConfig {
        max_heap_bytes: 1024 * 1024 * 1024,
        ..VmConfig::default()
    };
    let mut realm = new_realm(config, false)?;
    let count = realm.eval(
        r#"
        globalThis.KEEP = [];
        for (var i = 0; i < 800; i++) {
            globalThis.KEEP.push({ idx: i, buf: new Uint8Array(1024 * 1024) });
        }
        globalThis.KEEP.length;
        "#,
    )?;
    assert_eq!(realm.format_value(count), "800");
    assert!(
        realm.live_bytes() >= 800 * 1024 * 1024,
        "expected live_bytes >= 800 MiB, got {} MiB",
        realm.live_bytes() / (1024 * 1024)
    );
    let stats = realm.stats();
    assert!(
        stats.gc_runs < 64,
        "expected bounded GC runs without thrashing, got {}",
        stats.gc_runs
    );
    Ok(())
}
