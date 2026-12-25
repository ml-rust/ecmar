//! Reproducer tests for stale inline-cache entries across full GC.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::*;
use std::sync::Arc;

struct DummyLoader;
impl ModuleLoader for DummyLoader {
    fn resolve(&self, s: &str, _: &str) -> EcmaResult<String> {
        Ok(s.to_owned())
    }
    fn load(&self, _: &str, _: Option<&str>) -> EcmaResult<String> {
        Err(EcmaError::TypeError("no load".into()))
    }
}

/// Reproduces Bug 1: cached top-level module enters via `push_frame` without
/// `ensure_proto_ics_fresh`, leaving stale `CallIc::HostMethod` pointing to a freed
/// native-function cell across full GC. When a different host function reuses that
/// cell, calling it invokes the OLD native function and returns the WRONG value!
#[test]
fn stale_host_call_ic_in_cached_module_across_full_gc() {
    let mut r = Realm::new().unwrap();
    r.set_module_loader(Some(Box::new(DummyLoader)));
    let page: Arc<str> = Arc::from("globalThis.got = globalThis.hostFn();");
    let make_anchors: Arc<str> = Arc::from("globalThis.keep = [];");
    r.eval_shared(make_anchors).unwrap();

    // Register 64 host functions returning "A" in one block so freeing slot 32 pins the block.
    for k in 0..64u32 {
        r.register_host_fn(
            &format!("__anchor_{k}"),
            Box::new(|_, _| Ok(JsValue::from_int(111))),
        )
        .unwrap();
    }
    r.eval("globalThis.hostFn = globalThis.__anchor_32;")
        .unwrap();
    // Run cached module m0: populates CallIc::HostMethod { native_id: 32, callee_bits: cell_32 }.
    r.eval_module_shared("m0", page.clone()).unwrap();
    let _ = r.drain_microtasks();
    let v0 = r.eval("globalThis.got").unwrap();
    assert_eq!(r.format_value(v0), "111");

    // Drop __anchor_32 and run full GC. Because m0 is uncompiled and not on the call stack,
    // lazy IC sweeping skips m0; its CallIc still holds cell_32!
    r.eval("globalThis.hostFn = null; globalThis.__anchor_32 = null;")
        .unwrap();
    r.collect_garbage();

    // Register new host functions returning 222; one reuses cell_32!
    for k in 0..64u32 {
        r.register_host_fn(
            &format!("__fresh_{k}"),
            Box::new(|_, _| Ok(JsValue::from_int(222))),
        )
        .unwrap();
        r.eval(&format!("globalThis.hostFn = globalThis.__fresh_{k};"))
            .unwrap();
        r.eval_module_shared(&format!("m_fresh_{k}"), page.clone())
            .unwrap();
        let _ = r.drain_microtasks();
        let v = r.eval("globalThis.got").unwrap();
        let got = r.format_value(v);
        assert_eq!(
            got, "222",
            "fresh host fn {k}: stale CallIc::HostMethod in cached module returned WRONG value {got} instead of 222!"
        );
    }
}

/// Reproduces Bug 1: cached top-level script/module enters via `push_frame` without
/// `ensure_proto_ics_fresh`, leaving stale `dict_read_ics` pointing to a freed GC cell
/// and freed `Box<DictProperties>` across full GC.
#[test]
fn stale_dict_read_ic_in_cached_module_across_full_gc() {
    #[allow(unused_mut)]
    let mut cfg = VmConfig::default();
    #[cfg(feature = "jit")]
    {
        cfg.sync_jit = true;
        cfg.baseline_threshold = 1000;
        cfg.hot_threshold = 2;
    }
    let mut r = Realm::with_config(cfg).unwrap();
    r.set_module_loader(Some(Box::new(DummyLoader)));
    let page: Arc<str> = Arc::from(
        "var R = globalThis.reg; var d = R.define; globalThis.got = (typeof d === 'function') ? 'ok' : ('WRONG:' + typeof d + ':' + String(d));",
    );
    r.eval("globalThis.defFn = function defFn() { return 42; };")
        .unwrap();
    let make_a: Arc<str> = Arc::from(
        "var o = { tmp: 1, define: defFn, other: '_article-header_1esiw_1' }; delete o.tmp; globalThis.reg = o;",
    );
    let make_b: Arc<str> = Arc::from(
        "var o = { tmp: 1, other: '_article-header_1esiw_1', define: defFn }; delete o.tmp; globalThis.reg = o;",
    );
    let clear: Arc<str> = Arc::from("globalThis.reg = null;");
    let read_got: Arc<str> = Arc::from("globalThis.got");
    for i in 0..50u32 {
        let maker = if i % 2 == 0 {
            make_a.clone()
        } else {
            make_b.clone()
        };
        r.eval_shared(maker).unwrap();
        r.eval_module_shared(&format!("m{i}"), page.clone())
            .unwrap();
        let _ = r.drain_microtasks();
        let got = r.eval_shared(read_got.clone()).unwrap();
        assert_eq!(
            r.format_value(got),
            "ok",
            "iteration {i}: stale dict_read_ic returned wrong value"
        );
        r.eval_shared(clear.clone()).unwrap();
        r.collect_garbage();
    }
}

/// Reproduces Bug 2: `CallIc::record_bound_fn` overwrites weak handles while returning `false`,
/// skipping `mark_proto_ic_young` so minor GC never sweeps the new young `callee_bits` / `bound_this_bits`.
#[test]
fn stale_bound_call_ic_when_record_bound_fn_skips_mark_young() {
    let mut r = Realm::new().unwrap();
    r.eval(
        "function target(a, b) { return this.tag + ':' + a + ':' + b; }
         function callAtSite(fn) { return fn(7); }
         globalThis.b1 = target.bind({ tag: 'KEEP' }, 1);
         callAtSite(globalThis.b1);",
    )
    .unwrap();
    // Promote b1 to old gen and clear ic_young_seen[callAtSite], keeping call_ic as BoundFn{target}.
    r.collect_garbage();
    // Now overwrite call_ic + bound_call_ics with a YOUNG bound fn `b2` for the SAME target.
    // `record_bound_fn` returns false -> `mark_proto_ic_young(callAtSite)` is SKIPPED!
    for i in 0..60u32 {
        let code = format!(
            "callAtSite(globalThis.b1);
             (function() {{
               var b2 = target.bind({{ tag: 'YOUNG{i}' }}, 2);
               var got = callAtSite(b2);
               if (got !== 'YOUNG{i}:2:7') throw new Error('bad b2: ' + got);
             }})();
             // Trigger minor GC so b2 and its bound_this die while callAtSite is NOT in ic_young_protos.
             // Then allocate many fresh bound functions b3 so one reuses b2's freed Handle!
             (function() {{
               for (var k = 0; k < 30000; k++) {{ var x = {{ a: k, b: 'junk' + k }}; }}
               for (var k = 0; k < 64; k++) {{
                 var b3 = target.bind({{ tag: 'FRESH' + k }}, 9);
                 var r3 = callAtSite(b3);
                 if (r3 !== 'FRESH' + k + ':9:7') throw new Error('STALE BOUND IC: expected FRESH' + k + ':9:7, got ' + r3);
               }}
             }})();"
        );
        r.eval(&code).unwrap();
    }
}

/// Reproduces Bug 3: an in-flight background Tier-2 compile snapshots a `dict_read_ic`
/// (`obj_bits` + raw `dict_ptr` + `version` + `slot`). A full GC frees the dict object
/// and sweeps `proto.dict_read_ics`, then a new dict object reuses the freed cell and
/// `Box<DictProperties>` with different property order. `poll_bg_compilations` installs
/// the stale background compile anyway, and reading `.define` returns `'_article-header_1esiw_1'`.
#[cfg(feature = "jit")]
#[test]
fn stale_bg_jit_dict_read_ic_returns_wrong_value() {
    let cfg = VmConfig {
        sync_jit: false,
        baseline_threshold: 10_000,
        hot_threshold: 2,
        ..VmConfig::default()
    };
    let mut r = Realm::with_config(cfg).unwrap();
    r.eval("globalThis.defFn = function defFn() { return 42; };")
        .unwrap();
    let make_a: Arc<str> = Arc::from(
        "globalThis.anchors = []; for (var k = 0; k < 64; k++) { var o = { tmp: 1, define: defFn, other: '_article-header_1esiw_1' }; delete o.tmp; globalThis.anchors.push(o); } globalThis.reg = globalThis.anchors[32];",
    );
    let make_b_hit: Arc<str> = Arc::from(
        "var arr = []; for (var j = 0; j < 64; j++) { arr.push({ tmp: 1, other: '_article-header_1esiw_1', define: defFn }); } globalThis.regs = arr;",
    );
    let get_reg_j: Arc<str> = Arc::from("globalThis.regs[globalThis.probeIdx]");
    let del_reg_j: Arc<str> = Arc::from("delete globalThis.regs[globalThis.probeIdx].tmp;");
    let set_idx_fn: Arc<str> = Arc::from("globalThis.probeIdx = (globalThis.probeIdx | 0) + 1;");
    let reset_idx_fn: Arc<str> = Arc::from("globalThis.probeIdx = 0;");
    // Pre-compile all helpers into script_cache so zero Box allocations occur after GC.
    r.eval_shared(make_b_hit.clone()).unwrap();
    r.eval_shared(reset_idx_fn.clone()).unwrap();
    let _ = r.eval_shared(get_reg_j.clone()).unwrap();
    let _ = r.eval_shared(del_reg_j.clone()).unwrap();
    let _ = r.eval_shared(set_idx_fn.clone()).unwrap();
    r.eval("globalThis.regs = null;").unwrap();
    r.collect_garbage();
    let clear: Arc<str> = Arc::from("globalThis.reg = null; globalThis.anchors[32] = null;");

    for iter in 0..10u32 {
        let fn_name = format!("readDef{iter}");
        let pad = "a = (a + 1) | 0; ".repeat(100);
        r.eval(&format!(
            "globalThis.{fn_name} = function {fn_name}(o) {{ var a = 0, r; for (var i = 0; i < 1; i++) {{ {pad} r = o.define; }} return r; }};"
        ))
        .unwrap();
        r.eval_shared(make_a.clone()).unwrap();
        let oa_bits = r
            .eval_shared(Arc::from("globalThis.reg"))
            .unwrap()
            .to_bits();
        let warm_i: Arc<str> = Arc::from(format!(
            "for (var w = 0; w < 40; w++) {{ var d = {fn_name}(globalThis.reg); if (typeof d !== 'function') throw new Error('warm fail'); }}"
        ));
        r.eval_shared(warm_i).unwrap();
        // Drop oA and run full GC while bg compile is in flight.
        r.eval_shared(clear.clone()).unwrap();
        r.collect_garbage();
        // Allocate dict objects B (slot 0 is '_article-header_1esiw_1') reusing oA's cell & Box<DictProperties>.
        // Convert ALL 256 objects to dict mode immediately after collect_garbage so the very first
        // Box<DictProperties> reuses oA's freed dict_ptr, and regs[15] reuses oa_bits!
        // Even better: convert regs[15] FIRST so the SAME object gets BOTH oa_bits and oA's dict_ptr!
        r.eval_shared(make_b_hit.clone()).unwrap();
        r.eval_shared(reset_idx_fn.clone()).unwrap();
        let mut hit_j = None;
        for j in 0..64 {
            let bits = r.eval_shared(get_reg_j.clone()).unwrap().to_bits();
            if bits == oa_bits {
                r.eval_shared(del_reg_j.clone()).unwrap();
                hit_j = Some(j);
                break;
            }
            r.eval_shared(set_idx_fn.clone()).unwrap();
        }
        std::thread::sleep(std::time::Duration::from_millis(60));
        if hit_j.is_some() {
            let check_all: Arc<str> = Arc::from(format!(
                "var d = {fn_name}(globalThis.regs[globalThis.probeIdx]); (typeof d === 'function') ? 'ok' : ('WRONG:' + typeof d + ':' + String(d))"
            ));
            let v = r.eval_shared(check_all).unwrap();
            assert_eq!(
                r.format_value(v),
                "ok",
                "iter {iter}: stale bg_jit dict_read_ic returned wrong value"
            );
        }
    }
    let stats = r.stats();
    assert!(
        stats.native_jit_compilations > 0 || stats.jit_bg_discarded > 0,
        "expected Tier-2 bg compilations to run or be discarded, got native={} discarded={}",
        stats.native_jit_compilations,
        stats.jit_bg_discarded
    );
}

#[test]
fn generator_resume_after_full_gc_refreshes_ics() {
    let mut r = Realm::new().unwrap();
    r.eval("globalThis.defFn = function defFn() { return 42; };")
        .unwrap();
    for k in 0..64u32 {
        r.register_host_fn(
            &format!("__gen_host_a_{k}"),
            Box::new(|_, _| Ok(JsValue::from_int(111))),
        )
        .unwrap();
    }
    r.eval(
        "globalThis.hostFn = globalThis.__gen_host_a_32;
         globalThis.anchors = [];
         for (var k = 0; k < 64; k++) {
           var o = { tmp: 1, define: defFn, other: '_wrong_' };
           delete o.tmp;
           globalThis.anchors.push(o);
         }
         globalThis.reg = globalThis.anchors[32];
         function* gen() {
           var r1 = globalThis.hostFn();
           var d1 = globalThis.reg.define;
           yield r1 + ':' + (typeof d1);
           var r2 = globalThis.hostFn();
           var d2 = globalThis.reg.define;
           return r2 + ':' + (typeof d2 === 'function' ? 'ok' : ('WRONG:' + String(d2)));
         }
         globalThis.g = gen();",
    )
    .unwrap();
    let v1 = r.eval("globalThis.g.next().value").unwrap();
    assert_eq!(r.format_value(v1), "111:function");

    // Drop the old host fn and dict object, then run full GC while `g` is suspended.
    r.eval(
        "globalThis.hostFn = null; globalThis.__gen_host_a_32 = null;
         globalThis.reg = null; globalThis.anchors[32] = null;",
    )
    .unwrap();
    r.collect_garbage();

    // Churn host functions and dict objects with swapped property order to reuse freed cells.
    for k in 0..64u32 {
        r.register_host_fn(
            &format!("__gen_host_b_{k}"),
            Box::new(|_, _| Ok(JsValue::from_int(222))),
        )
        .unwrap();
    }
    r.eval(
        "globalThis.hostFn = globalThis.__gen_host_b_32;
         globalThis.churn = [];
         for (var k = 0; k < 64; k++) {
           var o = { tmp: 1, other: '_wrong_', define: defFn };
           delete o.tmp;
           globalThis.churn.push(o);
         }
         globalThis.reg = globalThis.churn[32];",
    )
    .unwrap();
    let v2 = r.eval("globalThis.g.next().value").unwrap();
    assert_eq!(r.format_value(v2), "222:ok");
}

#[test]
fn async_resume_after_full_gc_refreshes_ics() {
    let mut r = Realm::new().unwrap();
    r.eval("globalThis.defFn = function defFn() { return 42; };")
        .unwrap();
    for k in 0..64u32 {
        r.register_host_fn(
            &format!("__async_host_a_{k}"),
            Box::new(|_, _| Ok(JsValue::from_int(111))),
        )
        .unwrap();
    }
    r.eval(
        "globalThis.hostFn = globalThis.__async_host_a_32;
         globalThis.anchors = [];
         for (var k = 0; k < 64; k++) {
           var o = { tmp: 1, define: defFn, other: '_wrong_' };
           delete o.tmp;
           globalThis.anchors.push(o);
         }
         globalThis.reg = globalThis.anchors[32];
         globalThis.out = null;
         async function run() {
           var r1 = globalThis.hostFn();
           var d1 = globalThis.reg.define;
           if (r1 !== 111 || typeof d1 !== 'function') {
             globalThis.out = 'bad1:' + r1 + ':' + typeof d1;
             return;
           }
           await Promise.resolve();
           var r2 = globalThis.hostFn();
           var d2 = globalThis.reg.define;
           globalThis.out = r2 + ':' + (typeof d2 === 'function' ? 'ok' : ('WRONG:' + String(d2)));
         }
         run();",
    )
    .unwrap();

    // Drop the old host fn and dict object, then run full GC before draining microtasks.
    r.eval(
        "globalThis.hostFn = null; globalThis.__async_host_a_32 = null;
         globalThis.reg = null; globalThis.anchors[32] = null;",
    )
    .unwrap();
    r.collect_garbage();

    // Churn host functions and dict objects with swapped property order to reuse freed cells.
    for k in 0..64u32 {
        r.register_host_fn(
            &format!("__async_host_b_{k}"),
            Box::new(|_, _| Ok(JsValue::from_int(222))),
        )
        .unwrap();
    }
    r.eval(
        "globalThis.hostFn = globalThis.__async_host_b_32;
         globalThis.churn = [];
         for (var k = 0; k < 64; k++) {
           var o = { tmp: 1, other: '_wrong_', define: defFn };
           delete o.tmp;
           globalThis.churn.push(o);
         }
         globalThis.reg = globalThis.churn[32];",
    )
    .unwrap();
    let _ = r.drain_microtasks();
    let out = r.eval("globalThis.out").unwrap();
    assert_eq!(r.format_value(out), "222:ok");
}
