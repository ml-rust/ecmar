//! Integration tests for Plan 19: asynchronous module loading.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::thread;
use std::time::Duration;

use ecmar::{
    EcmaError, EcmaResult, JsValue, ModuleLoader, ModuleSource, PropertyAttributes, Realm,
};

type RequestRecord = (String, Option<String>);

#[derive(Default)]
struct RecordingState {
    /// Every `request(resolved, import_type)` call in exact order.
    requests: Vec<RequestRecord>,
    /// Modules answered synchronously with `ModuleSource::Ready`.
    ready_sources: HashMap<RequestRecord, String>,
    /// Modules answered with `ModuleSource::Pending`.
    pending_keys: HashSet<RequestRecord>,
    /// If true, any unknown key defaults to `ModuleSource::Pending`.
    default_pending: bool,
}

impl RecordingState {
    fn clear_requests(&mut self) {
        self.requests.clear();
    }

    fn set_pending(&mut self, url: &str, import_type: Option<&str>) {
        self.pending_keys
            .insert((url.to_owned(), import_type.map(str::to_owned)));
    }

    fn set_ready(&mut self, url: &str, import_type: Option<&str>, source: impl Into<String>) {
        self.ready_sources.insert(
            (url.to_owned(), import_type.map(str::to_owned)),
            source.into(),
        );
    }
}

struct RecordingLoader {
    state: Rc<RefCell<RecordingState>>,
}

impl RecordingLoader {
    fn new(state: Rc<RefCell<RecordingState>>) -> Self {
        Self { state }
    }
}

impl ModuleLoader for RecordingLoader {
    fn resolve(&self, specifier: &str, _referrer: &str) -> EcmaResult<String> {
        Ok(specifier.to_owned())
    }

    fn load(&self, resolved: &str, import_type: Option<&str>) -> EcmaResult<String> {
        let key = (resolved.to_owned(), import_type.map(str::to_owned));
        let st = self.state.borrow();
        st.ready_sources
            .get(&key)
            .cloned()
            .ok_or_else(|| EcmaError::TypeError(format!("missing ready module '{resolved}'")))
    }

    fn request(&self, resolved: &str, import_type: Option<&str>) -> EcmaResult<ModuleSource> {
        let key = (resolved.to_owned(), import_type.map(str::to_owned));
        let mut st = self.state.borrow_mut();
        st.requests.push(key.clone());
        if st.pending_keys.contains(&key) {
            return Ok(ModuleSource::Pending);
        }
        if let Some(src) = st.ready_sources.get(&key).cloned() {
            return Ok(ModuleSource::Ready(src));
        }
        if st.default_pending {
            return Ok(ModuleSource::Pending);
        }
        Err(EcmaError::TypeError(format!("missing module '{resolved}'")))
    }
}

/// Loader that only implements `resolve` and `load`, relying on default `request`.
struct ReadyOnlyLoader {
    sources: HashMap<RequestRecord, String>,
    loads: Rc<RefCell<Vec<RequestRecord>>>,
}

impl ModuleLoader for ReadyOnlyLoader {
    fn resolve(&self, specifier: &str, _referrer: &str) -> EcmaResult<String> {
        Ok(specifier.to_owned())
    }

    fn load(&self, resolved: &str, import_type: Option<&str>) -> EcmaResult<String> {
        let key = (resolved.to_owned(), import_type.map(str::to_owned));
        self.loads.borrow_mut().push(key.clone());
        self.sources
            .get(&key)
            .cloned()
            .ok_or_else(|| EcmaError::TypeError(format!("missing module '{resolved}'")))
    }
}

fn new_realm_with_loader() -> EcmaResult<(Realm, Rc<RefCell<RecordingState>>)> {
    let mut realm = Realm::new()?;
    let state = Rc::new(RefCell::new(RecordingState::default()));
    realm.set_module_loader(Some(Box::new(RecordingLoader::new(Rc::clone(&state)))));
    Ok((realm, state))
}

fn eval_string(realm: &mut Realm, src: &str) -> EcmaResult<String> {
    let v = realm.eval(src)?;
    Ok(realm.format_value(v))
}

fn set_global(realm: &mut Realm, name: &str, value: JsValue) -> EcmaResult<()> {
    let cur = realm.current_realm();
    let Some(global) = realm.realm_global(cur).and_then(JsValue::as_handle) else {
        return Err(EcmaError::TypeError("missing realm global".to_owned()));
    };
    realm.define_property(global, name, value, PropertyAttributes::DATA_DEFAULT)
}

#[test]
fn two_imports_same_url_single_request_and_call_order() -> EcmaResult<()> {
    let (mut realm, state) = new_realm_with_loader()?;
    state.borrow_mut().set_pending("dup.js", None);

    realm.eval(
        r#"
        globalThis.order = [];
        import("dup.js").then(m => order.push("first:" + m.value));
        import("dup.js").then(m => order.push("second:" + m.value));
        "#,
    )?;

    assert_eq!(
        state.borrow().requests,
        vec![("dup.js".to_owned(), None)],
        "concurrent imports of the same URL must issue exactly one request"
    );

    realm.finish_module_load("dup.js", None, Ok("export const value = 42;".to_owned()))?;
    realm.drain_microtasks()?;

    assert_eq!(
        eval_string(&mut realm, "order.join(',')")?,
        "first:42,second:42"
    );
    Ok(())
}

#[test]
fn already_evaluated_module_no_request_settles_in_microtask() -> EcmaResult<()> {
    let (mut realm, state) = new_realm_with_loader()?;
    state.borrow_mut().set_pending("cached.js", None);

    realm.eval("globalThis.initVal = 0; import('cached.js').then(m => { initVal = m.v; });")?;
    realm.finish_module_load("cached.js", None, Ok("export const v = 99;".to_owned()))?;
    realm.drain_microtasks()?;
    assert_eq!(eval_string(&mut realm, "initVal")?, "99");

    state.borrow_mut().clear_requests();
    realm.eval(
        r#"
        globalThis.events = [];
        import("cached.js").then(m => events.push("then:" + m.v));
        events.push("sync");
        "#,
    )?;

    assert!(
        state.borrow().requests.is_empty(),
        "already-evaluated module must not issue a request"
    );
    assert_eq!(
        eval_string(&mut realm, "events.join(',')")?,
        "sync",
        "promise callback must not run synchronously before microtask drain"
    );

    realm.drain_microtasks()?;
    assert_eq!(eval_string(&mut realm, "events.join(',')")?, "sync,then:99");
    Ok(())
}

#[test]
fn load_or_parse_error_rejects_dependents_others_continue_and_not_cached() -> EcmaResult<()> {
    // Part 1: load error
    let (mut realm, state) = new_realm_with_loader()?;
    {
        let mut st = state.borrow_mut();
        st.set_pending("bad.js", None);
        st.set_pending("good.js", None);
    }

    realm.eval(
        r#"
        globalThis.out = [];
        import("bad.js").then(
            () => out.push("bad1:ok"),
            e => out.push("bad1:err:" + e.message)
        );
        import("bad.js").then(
            () => out.push("bad2:ok"),
            e => out.push("bad2:err:" + e.message)
        );
        import("good.js").then(
            m => out.push("good:ok:" + m.ok),
            e => out.push("good:err:" + e.message)
        );
        "#,
    )?;

    realm.finish_module_load(
        "bad.js",
        None,
        Err(EcmaError::TypeError("network failed".to_owned())),
    )?;
    realm.finish_module_load("good.js", None, Ok("export const ok = 7;".to_owned()))?;
    realm.drain_microtasks()?;

    assert_eq!(
        eval_string(&mut realm, "out.join('|')")?,
        "bad1:err:network failed|bad2:err:network failed|good:ok:7"
    );

    // Load error must not be cached: importing again issues a new request and can succeed.
    state.borrow_mut().clear_requests();
    realm.eval(
        r#"
        globalThis.retry = "";
        import("bad.js").then(m => { retry = "ok:" + m.recovered; }, e => { retry = "err:" + e.message; });
        "#,
    )?;
    assert_eq!(state.borrow().requests, vec![("bad.js".to_owned(), None)]);
    realm.finish_module_load(
        "bad.js",
        None,
        Ok("export const recovered = 123;".to_owned()),
    )?;
    realm.drain_microtasks()?;
    assert_eq!(eval_string(&mut realm, "retry")?, "ok:123");

    // Part 2: parse error
    {
        let mut st = state.borrow_mut();
        st.set_pending("syntax.js", None);
        st.set_pending("other.js", None);
        st.clear_requests();
    }

    realm.eval(
        r#"
        globalThis.sout = [];
        import("syntax.js").then(
            () => sout.push("s1:ok"),
            e => sout.push("s1:" + e.name)
        );
        import("syntax.js").then(
            () => sout.push("s2:ok"),
            e => sout.push("s2:" + e.name)
        );
        import("other.js").then(
            m => sout.push("other:ok:" + m.x),
            e => sout.push("other:err:" + e.name)
        );
        "#,
    )?;

    realm.finish_module_load("syntax.js", None, Ok("export const = ;".to_owned()))?;
    realm.finish_module_load("other.js", None, Ok("export const x = 5;".to_owned()))?;
    realm.drain_microtasks()?;

    assert_eq!(
        eval_string(&mut realm, "sout.join('|')")?,
        "s1:SyntaxError|s2:SyntaxError|other:ok:5"
    );

    // Parse error must not be cached: subsequent import requests again and succeeds.
    state.borrow_mut().clear_requests();
    realm.eval(
        r#"
        globalThis.sretry = "";
        import("syntax.js").then(m => { sretry = "ok:" + m.fixed; }, e => { sretry = "err:" + e.name; });
        "#,
    )?;
    assert_eq!(
        state.borrow().requests,
        vec![("syntax.js".to_owned(), None)]
    );
    realm.finish_module_load(
        "syntax.js",
        None,
        Ok("export const fixed = 456;".to_owned()),
    )?;
    realm.drain_microtasks()?;
    assert_eq!(eval_string(&mut realm, "sretry")?, "ok:456");
    Ok(())
}

#[test]
fn eval_error_is_cached_across_imports() -> EcmaResult<()> {
    let (mut realm, state) = new_realm_with_loader()?;
    state.borrow_mut().set_pending("boom.js", None);

    realm.eval(
        r#"
        globalThis.err1 = null;
        globalThis.err2 = null;
        import("boom.js").catch(e => { err1 = e; });
        "#,
    )?;
    realm.finish_module_load(
        "boom.js",
        None,
        Ok("const err = new Error('boom'); throw err;".to_owned()),
    )?;
    realm.drain_microtasks()?;

    assert_eq!(eval_string(&mut realm, "err1.message")?, "boom");

    state.borrow_mut().clear_requests();
    realm.eval("import('boom.js').catch(e => { err2 = e; });")?;
    assert!(
        state.borrow().requests.is_empty(),
        "eval-failed module must be cached and not re-requested"
    );
    realm.drain_microtasks()?;
    assert_eq!(eval_string(&mut realm, "err1 === err2")?, "true");
    Ok(())
}

#[test]
fn cycle_between_pending_modules() -> EcmaResult<()> {
    let (mut realm, state) = new_realm_with_loader()?;
    {
        let mut st = state.borrow_mut();
        st.set_pending("a.js", None);
        st.set_pending("b.js", None);
        st.set_pending("c.js", None);
    }

    realm.eval(
        r#"
        globalThis.cycleOrder = [];
        globalThis.cycleResult = "";
        import("a.js").then(m => { cycleResult = m.summary(); });
        "#,
    )?;

    assert_eq!(state.borrow().requests, vec![("a.js".to_owned(), None)]);

    realm.finish_module_load(
        "a.js",
        None,
        Ok(r#"
        import { bVal } from "b.js";
        cycleOrder.push("a");
        export const aVal = "A";
        export function summary() { return aVal + bVal(); }
        "#
        .to_owned()),
    )?;
    assert_eq!(
        state.borrow().requests,
        vec![("a.js".to_owned(), None), ("b.js".to_owned(), None)]
    );

    realm.finish_module_load(
        "b.js",
        None,
        Ok(r#"
        import { cVal } from "c.js";
        cycleOrder.push("b");
        export function bVal() { return "B" + cVal(); }
        "#
        .to_owned()),
    )?;
    assert_eq!(
        state.borrow().requests,
        vec![
            ("a.js".to_owned(), None),
            ("b.js".to_owned(), None),
            ("c.js".to_owned(), None),
        ]
    );

    realm.finish_module_load(
        "c.js",
        None,
        Ok(r#"
        import { aVal } from "a.js";
        cycleOrder.push("c");
        export function cVal() { return "C" + aVal; }
        "#
        .to_owned()),
    )?;
    realm.drain_microtasks()?;

    assert_eq!(
        state.borrow().requests.len(),
        3,
        "each module in the pending cycle must be requested exactly once"
    );
    assert_eq!(eval_string(&mut realm, "cycleOrder.join(',')")?, "c,b,a");
    assert_eq!(eval_string(&mut realm, "cycleResult")?, "ABCA");
    Ok(())
}

#[test]
fn same_url_different_import_type_distinct_requests() -> EcmaResult<()> {
    let (mut realm, state) = new_realm_with_loader()?;
    {
        let mut st = state.borrow_mut();
        st.set_pending("data", None);
        st.set_pending("data", Some("json"));
    }

    realm.eval(
        r#"
        globalThis.nsJs = null;
        globalThis.nsJson = null;
        import("data").then(m => { nsJs = m; });
        import("data", { with: { type: "json" } }).then(m => { nsJson = m; });
        "#,
    )?;

    assert_eq!(
        state.borrow().requests,
        vec![
            ("data".to_owned(), None),
            ("data".to_owned(), Some("json".to_owned())),
        ]
    );

    realm.finish_module_load("data", None, Ok("export const kind = 'js';".to_owned()))?;
    realm.finish_module_load(
        "data",
        Some("json"),
        Ok(r#"{"kind":"json","n":42}"#.to_owned()),
    )?;
    realm.drain_microtasks()?;

    assert_eq!(eval_string(&mut realm, "nsJs !== nsJson")?, "true");
    assert_eq!(eval_string(&mut realm, "nsJs.kind")?, "js");
    assert_eq!(eval_string(&mut realm, "nsJson.default.kind")?, "json");
    assert_eq!(eval_string(&mut realm, "nsJson.default.n")?, "42");
    Ok(())
}

#[test]
fn drop_realm_evict_clear_cancel_pending_and_late_finish_is_noop() -> EcmaResult<()> {
    let (mut realm, state) = new_realm_with_loader()?;
    {
        let mut st = state.borrow_mut();
        st.set_pending("evict.js", None);
        st.set_pending("clr1.js", None);
        st.set_pending("clr2.js", None);
        st.set_pending("drop.js", None);
    }

    // evict_module cancels pending request
    realm.eval("import('evict.js');")?;
    realm.evict_module("evict.js");
    let evict_res =
        realm.finish_module_load("evict.js", None, Ok("export const x = 1;".to_owned()));
    assert!(
        evict_res.is_ok(),
        "late finish after evict_module must be Ok(()): {evict_res:?}"
    );

    // clear_modules cancels pending requests
    realm.eval("import('clr1.js'); import('clr2.js');")?;
    realm.clear_modules();
    let clr1_res = realm.finish_module_load("clr1.js", None, Ok("export const x = 1;".to_owned()));
    let clr2_res = realm.finish_module_load("clr2.js", None, Ok("export const x = 2;".to_owned()));
    assert!(
        clr1_res.is_ok(),
        "late finish after clear_modules must be Ok(()): {clr1_res:?}"
    );
    assert!(
        clr2_res.is_ok(),
        "late finish after clear_modules must be Ok(()): {clr2_res:?}"
    );

    // drop_realm cancels pending request in secondary realm
    let r2 = realm.create_realm()?;
    realm.eval_in_realm(r2, "import('drop.js');")?;
    assert!(realm.drop_realm(r2));
    let drop_res = realm.finish_module_load("drop.js", None, Ok("export const x = 3;".to_owned()));
    assert!(
        drop_res.is_ok(),
        "late finish after drop_realm must be Ok(()): {drop_res:?}"
    );

    // finish_module_load for a URL that was never requested returns Err
    let never_res = realm.finish_module_load(
        "never-requested.js",
        None,
        Ok("export const x = 9;".to_owned()),
    );
    assert!(
        never_res.is_err(),
        "finish_module_load for an unknown URL must return Err"
    );
    Ok(())
}

#[test]
fn import_defer_and_source_phase_with_pending_graph() -> EcmaResult<()> {
    let (mut realm, state) = new_realm_with_loader()?;
    {
        let mut st = state.borrow_mut();
        st.set_pending("defer_entry.js", None);
        st.set_pending("sync_dep.js", None);
        st.set_pending("tla_dep.js", None);
        st.set_pending("src_entry.js", None);
        st.set_pending("src_dep.js", None);
    }

    // import.defer loads the pending graph first; TLA dep evaluates eagerly;
    // sync dep and entry body only evaluate on property access.
    realm.eval(
        r#"
        globalThis.dLog = [];
        globalThis.tlaResolve = null;
        globalThis.tlaGate = new Promise(r => { tlaResolve = r; });
        globalThis.deferredNs = null;
        import.defer("defer_entry.js").then(ns => {
            dLog.push("resolved");
            deferredNs = ns;
        });
        "#,
    )?;

    realm.finish_module_load(
        "defer_entry.js",
        None,
        Ok(r#"
        import { s } from "sync_dep.js";
        import { t } from "tla_dep.js";
        dLog.push("entry");
        export const val = s + ":" + t;
        "#
        .to_owned()),
    )?;
    realm.finish_module_load(
        "sync_dep.js",
        None,
        Ok(r#"
        dLog.push("sync");
        export const s = "S";
        "#
        .to_owned()),
    )?;
    realm.finish_module_load(
        "tla_dep.js",
        None,
        Ok(r#"
        dLog.push("tla-start");
        const v = await tlaGate;
        dLog.push("tla-end");
        export const t = v;
        "#
        .to_owned()),
    )?;

    realm.drain_microtasks()?;
    assert_eq!(eval_string(&mut realm, "dLog.join(',')")?, "tla-start");

    realm.eval("tlaResolve('T');")?;
    realm.drain_microtasks()?;
    assert_eq!(
        eval_string(&mut realm, "dLog.join(',')")?,
        "tla-start,tla-end,resolved"
    );

    // Accessing a property evaluates sync_dep and defer_entry.
    assert_eq!(eval_string(&mut realm, "deferredNs.val")?, "S:T");
    assert_eq!(
        eval_string(&mut realm, "dLog.join(',')")?,
        "tla-start,tla-end,resolved,sync,entry"
    );

    // import.source loads the pending graph first, then rejects with SyntaxError.
    realm.eval(
        r#"
        globalThis.srcErr = "";
        import.source("src_entry.js").then(
            () => { srcErr = "unexpected-ok"; },
            e => { srcErr = e.name; }
        );
        "#,
    )?;
    assert!(
        state
            .borrow()
            .requests
            .contains(&("src_entry.js".to_owned(), None))
    );
    realm.finish_module_load(
        "src_entry.js",
        None,
        Ok("import 'src_dep.js'; export const a = 1;".to_owned()),
    )?;
    assert!(
        state
            .borrow()
            .requests
            .contains(&("src_dep.js".to_owned(), None))
    );
    realm.finish_module_load("src_dep.js", None, Ok("export const b = 2;".to_owned()))?;
    realm.drain_microtasks()?;

    assert_eq!(eval_string(&mut realm, "srcErr")?, "SyntaxError");
    Ok(())
}

#[test]
fn top_level_await_in_pending_graph() -> EcmaResult<()> {
    let (mut realm, state) = new_realm_with_loader()?;
    {
        let mut st = state.borrow_mut();
        st.set_pending("tla_root.js", None);
        st.set_pending("dep_tla.js", None);
        st.set_pending("tla_fail.js", None);
    }

    realm.eval(
        r#"
        globalThis.gate1 = new Promise(r => { globalThis.res1 = r; });
        globalThis.gate2 = new Promise((_, j) => { globalThis.rej2 = j; });
        globalThis.tlaOut = "pending";
        globalThis.startOut = "pending";
        globalThis.failOut = "pending";
        import("tla_root.js").then(m => { tlaOut = "ok:" + m.v; }, e => { tlaOut = "err:" + e.message; });
        "#,
    )?;

    let start_promise = realm.start_module(
        "entry_tla.js",
        "import { v } from 'dep_tla.js'; export const got = v + 1;",
    )?;
    set_global(&mut realm, "__startPromise", start_promise)?;
    realm.eval("__startPromise.then(m => { startOut = 'ok:' + m.got; }, e => { startOut = 'err:' + e.message; });")?;

    realm.finish_module_load(
        "tla_root.js",
        None,
        Ok("import { v } from 'dep_tla.js'; export { v };".to_owned()),
    )?;
    realm.finish_module_load(
        "dep_tla.js",
        None,
        Ok("export const v = await gate1;".to_owned()),
    )?;
    realm.drain_microtasks()?;

    assert_eq!(eval_string(&mut realm, "tlaOut")?, "pending");
    assert_eq!(eval_string(&mut realm, "startOut")?, "pending");

    realm.eval("res1(41);")?;
    realm.drain_microtasks()?;

    assert_eq!(eval_string(&mut realm, "tlaOut")?, "ok:41");
    assert_eq!(eval_string(&mut realm, "startOut")?, "ok:42");

    // TLA rejection
    realm.eval(
        "import('tla_fail.js').then(() => { failOut = 'ok'; }, e => { failOut = 'err:' + e.message; });",
    )?;
    realm.finish_module_load(
        "tla_fail.js",
        None,
        Ok("await gate2; export const never = 1;".to_owned()),
    )?;
    realm.drain_microtasks()?;
    assert_eq!(eval_string(&mut realm, "failOut")?, "pending");

    realm.eval("rej2(new Error('tla boom'));")?;
    realm.drain_microtasks()?;
    assert_eq!(eval_string(&mut realm, "failOut")?, "err:tla boom");
    Ok(())
}

#[test]
fn start_module_and_eval_module_pending_error() -> EcmaResult<()> {
    let (mut realm, state) = new_realm_with_loader()?;
    {
        let mut st = state.borrow_mut();
        st.set_pending("start_dep.js", None);
        st.set_pending("sync_dep.js", None);
    }

    realm.eval("globalThis.startRes = 'pending';")?;
    let p = realm.start_module(
        "start_entry.js",
        "import { x } from 'start_dep.js'; export const y = x * 2;",
    )?;
    set_global(&mut realm, "__startP", p)?;
    realm.eval("__startP.then(m => { startRes = 'ok:' + m.y; });")?;

    realm.drain_microtasks()?;
    assert_eq!(eval_string(&mut realm, "startRes")?, "pending");

    realm.finish_module_load("start_dep.js", None, Ok("export const x = 21;".to_owned()))?;
    realm.drain_microtasks()?;
    assert_eq!(eval_string(&mut realm, "startRes")?, "ok:42");

    // eval_module returns a clear Err when a dependency returns Pending
    let err = realm.eval_module(
        "sync_entry.js",
        "import { x } from 'sync_dep.js'; export const y = x;",
    );
    let Err(err) = err else {
        return Err(EcmaError::TypeError(
            "expected eval_module to fail when dependency returns Pending".to_owned(),
        ));
    };
    let msg = err.to_string();
    assert!(
        msg.contains("Pending"),
        "expected Pending error message, got: {msg}"
    );
    Ok(())
}

fn build_thirty_module_graph() -> HashMap<String, String> {
    let mut deps: Vec<Vec<usize>> = vec![Vec::new(); 30];
    // Multiple cycles:
    // 0 -> 1 -> 2 -> 0
    deps[0].push(1);
    deps[1].push(2);
    deps[2].push(0);
    // 5 -> 6 -> 7 -> 8 -> 5
    deps[5].push(6);
    deps[6].push(7);
    deps[7].push(8);
    deps[8].push(5);
    // 12 -> 13 -> 12
    deps[12].push(13);
    deps[13].push(12);
    // 20 -> 21 -> 22 -> 23 -> 20
    deps[20].push(21);
    deps[21].push(22);
    deps[22].push(23);
    deps[23].push(20);

    // Diamonds and DAG edges connecting all 30 modules from m0.js
    deps[0].extend([3, 4, 5, 12, 20]);
    deps[3].extend([9, 10]);
    deps[4].extend([9, 11]);
    deps[9].extend([14, 15]);
    deps[10].push(14);
    deps[11].push(15);
    deps[14].push(16);
    deps[15].extend([16, 17]);
    deps[16].extend([18, 19]);
    deps[17].push(19);
    deps[18].push(24);
    deps[19].extend([24, 25]);
    deps[24].extend([26, 27]);
    deps[25].extend([27, 28]);
    deps[26].push(29);
    deps[27].push(29);
    deps[28].push(29);

    let mut sources = HashMap::new();
    for (i, mod_deps) in deps.iter().enumerate() {
        let mut src = String::new();
        for &d in mod_deps {
            src.push_str(&format!("import {{ val as d{d} }} from 'm{d}.js';\n"));
        }
        src.push_str(&format!("order.push({i});\n"));
        src.push_str(&format!("export const val = {i};\n"));
        src.push_str("export function sum() {\n");
        src.push_str(&format!("  return {i}"));
        for &d in mod_deps {
            src.push_str(&format!(" + (d{d} === undefined ? 0 : d{d})"));
        }
        src.push_str(";\n}\n");
        sources.insert(format!("m{i}.js"), src);
    }
    sources
}

struct Xorshift64(u64);

impl Xorshift64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

#[test]
fn thirty_module_cyclic_graph_fifty_random_orders() -> EcmaResult<()> {
    let sources = build_thirty_module_graph();

    // Baseline: synchronous Ready loader
    let (mut base_realm, base_state) = new_realm_with_loader()?;
    for (url, src) in &sources {
        base_state.borrow_mut().set_ready(url, None, src.clone());
    }
    base_realm.eval("globalThis.order = []; globalThis.checksum = '';")?;
    base_realm.eval(
        "import('m0.js').then(m => { checksum = String(m.val) + ':' + String(m.sum()); });",
    )?;
    base_realm.drain_microtasks()?;

    let expected_order = eval_string(&mut base_realm, "order.join(',')")?;
    let expected_checksum = eval_string(&mut base_realm, "checksum")?;
    assert_eq!(
        expected_order.split(',').count(),
        30,
        "all 30 modules must evaluate once in baseline"
    );

    // 50 deterministic shuffled completion orders
    let mut rng = Xorshift64(0x9E37_79B9_7F4A_7C15);
    for run in 0..50 {
        let (mut realm, state) = new_realm_with_loader()?;
        state.borrow_mut().default_pending = true;
        realm.eval("globalThis.order = []; globalThis.checksum = '';")?;
        realm.eval(
            "import('m0.js').then(m => { checksum = String(m.val) + ':' + String(m.sum()); });",
        )?;

        let mut completed: HashSet<String> = HashSet::new();
        loop {
            let pending: Vec<String> = state
                .borrow()
                .requests
                .iter()
                .map(|(u, _)| u.clone())
                .filter(|u| !completed.contains(u))
                .collect();
            if pending.is_empty() {
                break;
            }
            let idx = (rng.next() as usize) % pending.len();
            let chosen = pending[idx].clone();
            completed.insert(chosen.clone());
            let Some(src) = sources.get(&chosen).cloned() else {
                return Err(EcmaError::TypeError(format!(
                    "missing source for '{chosen}'"
                )));
            };
            realm.finish_module_load(&chosen, None, Ok(src))?;
        }
        realm.drain_microtasks()?;

        let order = eval_string(&mut realm, "order.join(',')")?;
        let checksum = eval_string(&mut realm, "checksum")?;
        assert_eq!(
            order, expected_order,
            "run {run}: evaluation order diverged from Ready baseline"
        );
        assert_eq!(
            checksum, expected_checksum,
            "run {run}: exported result diverged from Ready baseline"
        );
    }
    Ok(())
}

#[test]
fn full_gc_between_each_step_and_dropped_realm() -> EcmaResult<()> {
    let (mut realm, state) = new_realm_with_loader()?;
    {
        let mut st = state.borrow_mut();
        st.set_pending("gc_a.js", None);
        st.set_pending("gc_b.js", None);
        st.set_pending("gc_start_dep.js", None);
        st.set_pending("gc_drop.js", None);
    }

    realm.eval(
        r#"
        globalThis.gcResults = [];
        import("gc_a.js").then(m => gcResults.push("a:" + m.total));
        "#,
    )?;
    realm.collect_garbage();

    let p = realm.start_module(
        "gc_start.js",
        "import { n } from 'gc_start_dep.js'; export const doubled = n * 2;",
    )?;
    set_global(&mut realm, "__gcP", p)?;
    realm.collect_garbage();
    realm.eval("__gcP.then(m => gcResults.push('s:' + m.doubled));")?;
    realm.collect_garbage();

    realm.finish_module_load(
        "gc_a.js",
        None,
        Ok("import { b } from 'gc_b.js'; export const total = b + 10;".to_owned()),
    )?;
    realm.collect_garbage();

    realm.finish_module_load("gc_b.js", None, Ok("export const b = 5;".to_owned()))?;
    realm.collect_garbage();

    realm.finish_module_load(
        "gc_start_dep.js",
        None,
        Ok("export const n = 21;".to_owned()),
    )?;
    realm.collect_garbage();

    realm.drain_microtasks()?;
    realm.collect_garbage();

    assert_eq!(eval_string(&mut realm, "gcResults.join(',')")?, "a:15,s:42");

    // Drop a secondary realm while its import is pending, GC, then late finish must be a no-op.
    let r2 = realm.create_realm()?;
    realm.eval_in_realm(r2, "import('gc_drop.js');")?;
    realm.collect_garbage();
    assert!(realm.drop_realm(r2));
    realm.collect_garbage();

    let late = realm.finish_module_load("gc_drop.js", None, Ok("export const v = 99;".to_owned()));
    assert!(
        late.is_ok(),
        "late finish after drop_realm+GC must be Ok(())"
    );
    assert_eq!(eval_string(&mut realm, "100 + 23")?, "123");
    Ok(())
}

#[test]
fn endless_loop_in_late_module_stops_and_next_turn_works() -> EcmaResult<()> {
    let (mut realm, state) = new_realm_with_loader()?;
    realm.set_fuel(u64::MAX);
    state.borrow_mut().set_pending("hang.js", None);

    realm.eval("import('hang.js');")?;
    let stop = realm.stop_handle();
    let turn = realm.begin_turn();
    let handle = thread::spawn(move || {
        thread::sleep(Duration::from_millis(20));
        stop.request_stop(turn);
    });

    let res = realm.finish_module_load("hang.js", None, Ok("while (true) {}".to_owned()));
    realm.end_turn();
    let _ = handle.join();

    assert!(
        matches!(res, Err(EcmaError::Timeout)),
        "expected Timeout when stopping endless loop in late module, got: {res:?}"
    );
    assert_eq!(eval_string(&mut realm, "1 + 2")?, "3");
    Ok(())
}

#[test]
fn ready_loader_same_request_order_and_results() -> EcmaResult<()> {
    let mut sources_a = HashMap::new();
    sources_a.insert(
        ("entry.js".to_owned(), None),
        "import { x } from 'dep1.js'; import { y } from 'dep2.js'; export const sum = x + y;"
            .to_owned(),
    );
    sources_a.insert(
        ("dep1.js".to_owned(), None),
        "import { z } from 'leaf.js'; export const x = z + 1;".to_owned(),
    );
    sources_a.insert(
        ("dep2.js".to_owned(), None),
        "import { z } from 'leaf.js'; export const y = z + 2;".to_owned(),
    );
    sources_a.insert(
        ("leaf.js".to_owned(), None),
        "export const z = 10;".to_owned(),
    );
    sources_a.insert(
        ("shared.js".to_owned(), None),
        "export const tag = 'realmA';".to_owned(),
    );

    let loads_a = Rc::new(RefCell::new(Vec::new()));
    let mut realm_a = Realm::new()?;
    realm_a.set_module_loader(Some(Box::new(ReadyOnlyLoader {
        sources: sources_a,
        loads: Rc::clone(&loads_a),
    })));

    realm_a.eval(
        r#"
        globalThis.resA = "";
        import("entry.js").then(m => { resA = String(m.sum); });
        import("shared.js").then(m => { resA += ":" + m.tag; });
        "#,
    )?;
    realm_a.drain_microtasks()?;

    assert_eq!(
        *loads_a.borrow(),
        vec![
            ("entry.js".to_owned(), None),
            ("dep1.js".to_owned(), None),
            ("leaf.js".to_owned(), None),
            ("dep2.js".to_owned(), None),
            ("shared.js".to_owned(), None),
        ]
    );
    assert_eq!(eval_string(&mut realm_a, "resA")?, "23:realmA");

    // Second Realm on the same thread must not share or collide in module state.
    let mut sources_b = HashMap::new();
    sources_b.insert(
        ("shared.js".to_owned(), None),
        "export const tag = 'realmB';".to_owned(),
    );
    let loads_b = Rc::new(RefCell::new(Vec::new()));
    let mut realm_b = Realm::new()?;
    realm_b.set_module_loader(Some(Box::new(ReadyOnlyLoader {
        sources: sources_b,
        loads: Rc::clone(&loads_b),
    })));

    realm_b.eval(
        r#"
        globalThis.resB = "";
        import("shared.js").then(m => { resB = m.tag; });
        "#,
    )?;
    realm_b.drain_microtasks()?;

    assert_eq!(*loads_b.borrow(), vec![("shared.js".to_owned(), None)]);
    assert_eq!(eval_string(&mut realm_b, "resB")?, "realmB");
    assert_eq!(eval_string(&mut realm_a, "resA")?, "23:realmA");
    Ok(())
}

const G137_FILES: &[(&str, &str)] = &[
    (
        "./m0.mjs",
        "import \"./m3.mjs\";\n\
log(\"s0\");\n\
export var v=0;\n\
globalThis.tail=async()=>{try{log(\"ns \"+Object.keys(await import(\"./m3.mjs\")))}catch(e){log(\"e \"+e.message)}\n\
try{await import(\"./missing.mjs\")}catch(e){log(\"missing\")}\n\
try{await import(\"./bad.mjs\")}catch(e){log(e.name)}\n\
try{const q=await Promise.all([import(\"./late.mjs\"),import(\"./late.mjs\")]);log(q[0]===q[1],q[0].x)}catch(e){log(\"late \"+e.message)}\n\
log('tail end')}\n",
    ),
    (
        "./m1.mjs",
        "import \"./m4.mjs\";\nimport \"./m3.mjs\";\nlog(\"s1\");\nexport var v=1;\n",
    ),
    (
        "./m2.mjs",
        "import \"./m3.mjs\";\nimport \"./m4.mjs\";\nlog(\"s2\");\nexport var v=2;\n",
    ),
    (
        "./m3.mjs",
        "import * as n5 from \"./m5.mjs\";\nimport * as n4 from \"./m4.mjs\";\nlog(\"s3\");\nexport var v=3;\n",
    ),
    (
        "./m4.mjs",
        "import * as n6 from \"./m6.mjs\";\nlog(\"s4\");\nexport var v=4;\n",
    ),
    (
        "./m5.mjs",
        "import * as n6 from \"./m6.mjs\";\nimport * as n3 from \"./m3.mjs\";\nlog(\"s5\");\nawait Promise.resolve(1);log(\"a5.0\");\nexport var v=5;\n",
    ),
    ("./m6.mjs", "log(\"s6\");\nexport var v=6;\n"),
    ("./bad.mjs", "let a;let a;\n"),
    (
        "./late.mjs",
        "import {y} from \"./late2.mjs\";log(\"late\");export const x=y;\n",
    ),
    ("./late2.mjs", "export const y=7;log(\"late2\");\n"),
];

const G137_WANT: &str = "\
s6
s5
s4
a5.0
s3
s0
main ok
ns v
missing
SyntaxError
late2
late
true
tail end";

const G115_FILES: &[(&str, &str)] = &[
    (
        "./m0.mjs",
        "import {v as v3} from \"./m3.mjs\";\n\
import {v as v1} from \"./m1.mjs\";\n\
import \"./m2.mjs\";\n\
log(\"s0\");\n\
export var v=0;\n\
globalThis.tail=async()=>{try{log(\"ns \"+Object.keys(await import(\"./m3.mjs\")))}catch(e){log(\"e \"+e.message)}\n\
try{log(\"ns \"+Object.keys(await import(\"./m1.mjs\")))}catch(e){log(\"e \"+e.message)}\n\
try{log(\"ns \"+Object.keys(await import(\"./m2.mjs\")))}catch(e){log(\"e \"+e.message)}\n\
try{await import(\"./missing.mjs\")}catch(e){log(\"missing\")}\n\
try{await import(\"./bad.mjs\")}catch(e){log(e.name)}\n\
try{const q=await Promise.all([import(\"./late.mjs\"),import(\"./late.mjs\")]);log(q[0]===q[1],q[0].x)}catch(e){log(\"late \"+e.message)}\n\
log('tail end')}\n",
    ),
    (
        "./m1.mjs",
        "import * as n4 from \"./m4.mjs\";\nlog(\"s1\");\nawait null;log(\"a1.0\");\nawait 0;log(\"a1.1\");\nawait 0;log(\"a1.2\");\nexport var v=1;\n",
    ),
    (
        "./m2.mjs",
        "import * as n5 from \"./m5.mjs\";\nlog(\"s2\");\nexport var v=2;\n",
    ),
    (
        "./m3.mjs",
        "import \"./m4.mjs\";\nimport \"./m1.mjs\";\nlog(\"s3\");\nexport var v=3;\n",
    ),
    (
        "./m4.mjs",
        "import * as n6 from \"./m6.mjs\";\nlog(\"s4\");\nawait null;log(\"a4.0\");\nawait null;log(\"a4.1\");\nexport var v=4;\n",
    ),
    (
        "./m5.mjs",
        "import {v as v0} from \"./m0.mjs\";\nimport {v as v6} from \"./m6.mjs\";\nlog(\"s5\");\nawait Promise.resolve(1);log(\"a5.0\");\nawait 0;log(\"a5.1\");\nexport var v=5;\n",
    ),
    (
        "./m6.mjs",
        "log(\"s6\");\nawait null;log(\"a6.0\");\nawait null;log(\"a6.1\");\nawait null;log(\"a6.2\");\nexport var v=6;\n",
    ),
    ("./bad.mjs", "let a;let a;\n"),
    (
        "./late.mjs",
        "import {y} from \"./late2.mjs\";log(\"late\");export const x=y;\n",
    ),
    ("./late2.mjs", "export const y=7;log(\"late2\");\n"),
];

const G115_WANT: &str = "\
s6
a6.0
a6.1
a6.2
s4
s5
a4.0
a5.0
a4.1
a5.1
s1
s2
a1.0
a1.1
a1.2
s3
s0
main ok
ns v
ns v
ns v
missing
SyntaxError
late2
late
true
tail end";

const G195_FILES: &[(&str, &str)] = &[
    (
        "./m0.mjs",
        "export {v as r6} from \"./m6.mjs\";\n\
export {v as r1} from \"./m1.mjs\";\n\
export {v as r2} from \"./m2.mjs\";\n\
log(\"s0\");\n\
export var v=0;\n\
globalThis.tail=async()=>{try{log(\"ns \"+Object.keys(await import(\"./m6.mjs\")))}catch(e){log(\"e \"+e.message)}\n\
try{log(\"ns \"+Object.keys(await import(\"./m1.mjs\")))}catch(e){log(\"e \"+e.message)}\n\
try{log(\"ns \"+Object.keys(await import(\"./m2.mjs\")))}catch(e){log(\"e \"+e.message)}\n\
try{await import(\"./missing.mjs\")}catch(e){log(\"missing\")}\n\
try{await import(\"./bad.mjs\")}catch(e){log(e.name)}\n\
try{const q=await Promise.all([import(\"./late.mjs\"),import(\"./late.mjs\")]);log(q[0]===q[1],q[0].x)}catch(e){log(\"late \"+e.message)}\n\
log('tail end')}\n",
    ),
    (
        "./m1.mjs",
        "import \"./m2.mjs\";\nimport * as n3 from \"./m3.mjs\";\nlog(\"s1\");\nexport var v=1;\n",
    ),
    (
        "./m2.mjs",
        "import \"./m5.mjs\";\nlog(\"s2\");\nawait 0;log(\"a2.0\");\nexport var v=2;\n",
    ),
    (
        "./m3.mjs",
        "export {v as r5} from \"./m5.mjs\";\nlog(\"s3\");\nexport var v=3;\n",
    ),
    (
        "./m4.mjs",
        "import \"./m3.mjs\";\nimport \"./m6.mjs\";\nlog(\"s4\");\nexport var v=4;\n",
    ),
    (
        "./m5.mjs",
        "import {v as v6} from \"./m6.mjs\";\nlog(\"s5\");\nawait Promise.resolve(1);log(\"a5.0\");\nawait Promise.resolve(1);log(\"a5.1\");\nexport var v=5;\n",
    ),
    (
        "./m6.mjs",
        "export {v as r1} from \"./m1.mjs\";\nimport * as n4 from \"./m4.mjs\";\nlog(\"s6\");\nexport var v=6;\n",
    ),
    ("./bad.mjs", "let a;let a;\n"),
    (
        "./late.mjs",
        "import {y} from \"./late2.mjs\";log(\"late\");export const x=y;\n",
    ),
    ("./late2.mjs", "export const y=7;log(\"late2\");\n"),
];

const G195_WANT: &str = "\
s5
a5.0
a5.1
s2
s3
s4
a2.0
s1
s6
s0
main ok
ns r1,v
ns v
ns v
missing
SyntaxError
late2
late
true
tail end";

const G100_FILES: &[(&str, &str)] = &[
    (
        "./m0.mjs",
        "export {v as r3} from \"./m3.mjs\";\n\
log(\"s0\");\n\
export var v=0;\n\
Promise.resolve().then(()=>log(\"p0\"));\n\
globalThis.tail=async()=>{try{log(\"ns \"+Object.keys(await import(\"./m3.mjs\")))}catch(e){log(\"e \"+e.message)}\n\
try{await import(\"./missing.mjs\")}catch(e){log(\"missing\")}\n\
try{await import(\"./bad.mjs\")}catch(e){log(e.name)}\n\
try{const q=await Promise.all([import(\"./late.mjs\"),import(\"./late.mjs\")]);log(q[0]===q[1],q[0].x)}catch(e){log(\"late \"+e.message)}\n\
log('tail end')}\n",
    ),
    (
        "./m1.mjs",
        "import {v as v3} from \"./m3.mjs\";\nlog(\"s1\");\nexport var v=1;\nPromise.resolve().then(()=>log(\"p1\"));\n",
    ),
    (
        "./m2.mjs",
        "import {v as v3} from \"./m3.mjs\";\nlog(\"s2\");\nexport var v=2;\nPromise.resolve().then(()=>log(\"p2\"));\n",
    ),
    (
        "./m3.mjs",
        "import \"./m1.mjs\";\nlog(\"s3\");\nexport var v=3;\nPromise.resolve().then(()=>log(\"p3\"));\n",
    ),
    ("./bad.mjs", "let a;let a;\n"),
    (
        "./late.mjs",
        "import {y} from \"./late2.mjs\";log(\"late\");export const x=y;\n",
    ),
    ("./late2.mjs", "export const y=7;log(\"late2\");\n"),
];

const G100_WANT: &str = "\
s1
s3
s0
p1
p3
p0
main ok
ns v
missing
SyntaxError
late2
late
true
tail end";

#[derive(Clone, Copy, Debug)]
enum AnswerOrder {
    Forward,
    Reverse,
    MixedReadyPendingGc,
}

fn run_repro_graph(name: &str, files: &[(&str, &str)], want: &str) -> EcmaResult<()> {
    let sources: HashMap<String, String> = files
        .iter()
        .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
        .collect();
    let Some(entry_src) = sources.get("./m0.mjs").cloned() else {
        return Err(EcmaError::TypeError(format!("{name}: missing ./m0.mjs")));
    };

    for order in [
        AnswerOrder::Forward,
        AnswerOrder::Reverse,
        AnswerOrder::MixedReadyPendingGc,
    ] {
        let (mut realm, state) = new_realm_with_loader()?;
        {
            let mut st = state.borrow_mut();
            for (idx, (url, src)) in files.iter().enumerate() {
                if *url == "./m0.mjs" {
                    continue;
                }
                if matches!(order, AnswerOrder::MixedReadyPendingGc) && idx % 2 == 0 {
                    st.set_ready(url, None, *src);
                } else {
                    st.set_pending(url, None);
                }
            }
        }

        realm.eval(
            r#"
            globalThis.LOG = [];
            globalThis.log = (x) => { globalThis.LOG.push(String(x)); };
            "#,
        )?;

        let p = realm.start_module("./m0.mjs", &entry_src)?;
        if matches!(order, AnswerOrder::MixedReadyPendingGc) {
            realm.collect_garbage();
        }
        set_global(&mut realm, "__reproP", p)?;
        realm.eval(
            r#"
            __reproP.then(
                () => { log("main ok"); return globalThis.tail(); },
                (e) => { log("main err " + e.message); }
            );
            "#,
        )?;
        if matches!(order, AnswerOrder::MixedReadyPendingGc) {
            realm.collect_garbage();
        }

        let mut completed: HashSet<String> = HashSet::new();
        loop {
            let mut progressed = false;
            loop {
                let pending: Vec<String> = state
                    .borrow()
                    .requests
                    .iter()
                    .map(|(u, _)| u.clone())
                    .filter(|u| !completed.contains(u) && sources.contains_key(u))
                    .collect();
                let next_url = match order {
                    AnswerOrder::Forward | AnswerOrder::MixedReadyPendingGc => {
                        pending.first().cloned()
                    }
                    AnswerOrder::Reverse => pending.last().cloned(),
                };
                let Some(url) = next_url else {
                    break;
                };
                let is_pending = state.borrow().pending_keys.contains(&(url.clone(), None));
                completed.insert(url.clone());
                if !is_pending {
                    continue;
                }
                progressed = true;
                let Some(src) = sources.get(&url).cloned() else {
                    return Err(EcmaError::TypeError(format!(
                        "{name}: missing source for '{url}'"
                    )));
                };
                realm.finish_module_load(&url, None, Ok(src))?;
                if matches!(order, AnswerOrder::MixedReadyPendingGc) {
                    realm.collect_garbage();
                }
            }
            realm.drain_microtasks()?;
            if matches!(order, AnswerOrder::MixedReadyPendingGc) {
                realm.collect_garbage();
            }
            if !progressed {
                let has_new_pending = state
                    .borrow()
                    .requests
                    .iter()
                    .any(|(u, _)| !completed.contains(u) && sources.contains_key(u));
                if !has_new_pending {
                    break;
                }
            }
        }

        let got = eval_string(&mut realm, "globalThis.LOG.join('\\n')")?;
        assert_eq!(
            got, want,
            "{name} ({order:?}) diverged from Node expected output"
        );
    }
    Ok(())
}

#[test]
fn graphs_order_and_microtasks_match_node_expected() -> EcmaResult<()> {
    run_repro_graph("g137", G137_FILES, G137_WANT)?;
    run_repro_graph("g115", G115_FILES, G115_WANT)?;
    run_repro_graph("g195", G195_FILES, G195_WANT)?;
    run_repro_graph("g100", G100_FILES, G100_WANT)?;
    Ok(())
}

#[test]
fn sync_graph_runs_no_microtasks_in_start_or_finish_module_load() -> EcmaResult<()> {
    let (mut realm, state) = new_realm_with_loader()?;
    {
        let mut st = state.borrow_mut();
        st.set_pending("./m1.mjs", None);
        st.set_pending("./m3.mjs", None);
    }

    realm.eval(
        r#"
        globalThis.LOG = [];
        globalThis.log = (x) => { globalThis.LOG.push(String(x)); };
        "#,
    )?;

    let m0_src = "export {v as r3} from \"./m3.mjs\";\n\
log(\"s0\");\n\
export var v=0;\n\
Promise.resolve().then(()=>log(\"p0\"));\n";
    let m1_src = "import {v as v3} from \"./m3.mjs\";\n\
log(\"s1\");\n\
export var v=1;\n\
Promise.resolve().then(()=>log(\"p1\"));\n";
    let m3_src = "import \"./m1.mjs\";\n\
log(\"s3\");\n\
export var v=3;\n\
Promise.resolve().then(()=>log(\"p3\"));\n";

    let _p = realm.start_module("./m0.mjs", m0_src)?;
    realm.finish_module_load("./m3.mjs", None, Ok(m3_src.to_owned()))?;
    realm.finish_module_load("./m1.mjs", None, Ok(m1_src.to_owned()))?;

    assert_eq!(
        eval_string(&mut realm, "globalThis.LOG.join(',')")?,
        "s1,s3,s0",
        "no microtasks may run inside start_module or finish_module_load"
    );

    realm.drain_microtasks()?;
    assert_eq!(
        eval_string(&mut realm, "globalThis.LOG.join(',')")?,
        "s1,s3,s0,p1,p3,p0"
    );
    Ok(())
}

#[test]
fn chain_8000_modules_on_2mib_stack_no_overflow() -> EcmaResult<()> {
    let builder = thread::Builder::new().stack_size(2 * 1024 * 1024);
    let handle = builder
        .spawn(|| -> EcmaResult<()> {
            const N: usize = 8000;
            let (mut realm, state) = new_realm_with_loader()?;
            state.borrow_mut().default_pending = true;

            realm.eval("globalThis.c = 0;")?;
            let _p = realm.start_module("m0.js", "import 'm1.js'; globalThis.c += 1;")?;

            let mut next_idx = 0usize;
            loop {
                let pending: Vec<String> = {
                    let st = state.borrow();
                    if next_idx >= st.requests.len() {
                        break;
                    }
                    let slice = st.requests[next_idx..]
                        .iter()
                        .map(|(u, _)| u.clone())
                        .collect();
                    next_idx = st.requests.len();
                    slice
                };
                for url in pending {
                    let num_str = url.strip_prefix('m').and_then(|s| s.strip_suffix(".js"));
                    let Some(idx) = num_str.and_then(|s| s.parse::<usize>().ok()) else {
                        return Err(EcmaError::TypeError(format!("unexpected url '{url}'")));
                    };
                    let src = if idx + 1 < N {
                        format!("import 'm{}.js'; globalThis.c += 1;", idx + 1)
                    } else {
                        "globalThis.c += 1;".to_owned()
                    };
                    realm.finish_module_load(&url, None, Ok(src))?;
                }
            }

            realm.drain_microtasks()?;
            assert_eq!(eval_string(&mut realm, "globalThis.c")?, "8000");
            Ok(())
        })
        .map_err(|e| EcmaError::TypeError(format!("spawn failed: {e}")))?;

    let Ok(res) = handle.join() else {
        return Err(EcmaError::TypeError("worker thread panicked".to_owned()));
    };
    res
}

#[test]
fn multi_realm_finish_module_load_timeout_still_delivers_to_other_realms() -> EcmaResult<()> {
    let (mut realm, state) = new_realm_with_loader()?;
    state.borrow_mut().set_pending("shared.js", None);

    let r2 = realm.create_realm()?;
    realm.eval(
        r#"
        globalThis.shouldHang = true;
        globalThis.res = 0;
        import("shared.js").then(m => { globalThis.res = m.val; });
        "#,
    )?;
    realm.eval_in_realm(
        r2,
        r#"
        globalThis.shouldHang = false;
        globalThis.res = 0;
        import("shared.js").then(m => { globalThis.res = m.val; });
        "#,
    )?;

    let stop = realm.stop_handle();
    let turn = realm.begin_turn();
    let handle = thread::spawn(move || {
        thread::sleep(Duration::from_millis(20));
        stop.request_stop(turn);
    });

    let res = realm.finish_module_load(
        "shared.js",
        None,
        Ok("if (globalThis.shouldHang) { while (true) {} } export const val = 77;".to_owned()),
    );
    realm.end_turn();
    let _ = handle.join();

    assert!(
        matches!(res, Err(EcmaError::Timeout)),
        "expected Timeout when r1 hangs inside shared.js, got: {res:?}"
    );

    realm.drain_microtasks()?;
    let r2_res = realm.eval_in_realm(r2, "globalThis.res")?;
    assert_eq!(realm.format_value(r2_res), "77");
    assert_eq!(eval_string(&mut realm, "2 + 3")?, "5");
    Ok(())
}

#[test]
fn module_top_level_this_is_undefined() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    for (url, source) in [
        ("sync.js", "globalThis.seen = [this, (() => this)()];"),
        (
            "async.js",
            "await 0; globalThis.seen = [this, (() => this)()];",
        ),
    ] {
        realm.eval("globalThis.seen = null;")?;
        realm.eval_module(url, source)?;
        realm.drain_microtasks()?;
        let ok = realm.eval("seen !== null && seen.every(v => v === undefined)")?;
        assert_eq!(ok.as_bool(), Some(true), "{url}");
    }
    let script = realm.eval("this === globalThis && (() => this)() === globalThis")?;
    assert_eq!(script.as_bool(), Some(true));
    Ok(())
}
