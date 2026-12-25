//! Integration tests for Plan 20 Item C: shared `Arc<str>` source text.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;

use ecmar::{EcmaError, EcmaResult, ModuleLoader, ModuleSource, Realm, VmConfig};

type RequestRecord = (String, Option<String>);

#[derive(Default)]
struct SharedLoaderState {
    ready_shared: HashMap<RequestRecord, Arc<str>>,
    pending_keys: HashSet<RequestRecord>,
}

struct SharedLoader {
    state: Rc<RefCell<SharedLoaderState>>,
}

impl ModuleLoader for SharedLoader {
    fn resolve(&self, specifier: &str, _referrer: &str) -> EcmaResult<String> {
        Ok(specifier.to_owned())
    }

    fn load(&self, resolved: &str, import_type: Option<&str>) -> EcmaResult<String> {
        let key = (resolved.to_owned(), import_type.map(str::to_owned));
        let st = self.state.borrow();
        st.ready_shared
            .get(&key)
            .map(|s| s.to_string())
            .ok_or_else(|| EcmaError::TypeError(format!("missing module '{resolved}'")))
    }

    fn request(&self, resolved: &str, import_type: Option<&str>) -> EcmaResult<ModuleSource> {
        let key = (resolved.to_owned(), import_type.map(str::to_owned));
        let st = self.state.borrow();
        if st.pending_keys.contains(&key) {
            return Ok(ModuleSource::Pending);
        }
        if let Some(src) = st.ready_shared.get(&key) {
            return Ok(ModuleSource::ReadyShared(Arc::clone(src)));
        }
        Err(EcmaError::TypeError(format!("missing module '{resolved}'")))
    }
}

#[test]
fn eval_shared_retains_same_arc_and_hits_cache() -> EcmaResult<()> {
    let cfg = VmConfig {
        max_script_cache_bytes: Some(1024 * 1024),
        ..VmConfig::default()
    };
    let mut realm = Realm::with_config(cfg)?;

    let src: Arc<str> =
        Arc::from("var x = (globalThis.count || 0) + 1; globalThis.count = x; x * 2");
    assert_eq!(Arc::strong_count(&src), 1);

    let first = realm.eval_shared(Arc::clone(&src))?;
    assert_eq!(realm.format_value(first), "2");
    // ScriptCache must hold the exact same Arc<str> allocation as the host.
    assert!(
        Arc::strong_count(&src) >= 2,
        "expected ScriptCache to retain caller Arc<str>, strong_count={}",
        Arc::strong_count(&src)
    );
    let stats_after_first = realm.stats();
    assert_eq!(stats_after_first.script_cache_misses, 1);
    assert_eq!(stats_after_first.script_cache_hits, 0);

    let count_before_second = Arc::strong_count(&src);
    let second = realm.eval_shared(Arc::clone(&src))?;
    assert_eq!(realm.format_value(second), "4");
    assert_eq!(Arc::strong_count(&src), count_before_second);
    let stats_after_second = realm.stats();
    assert_eq!(stats_after_second.script_cache_hits, 1);

    let third = realm
        .eval_shared_with_phase(Arc::clone(&src))
        .map_err(|(_, e)| e)?;
    assert_eq!(realm.format_value(third), "6");
    assert_eq!(realm.stats().script_cache_hits, 2);

    Ok(())
}

#[test]
fn eval_in_realm_shared_reuses_arc_across_realms() -> EcmaResult<()> {
    let cfg = VmConfig {
        max_script_cache_bytes: Some(1024 * 1024),
        ..VmConfig::default()
    };
    let mut realm = Realm::with_config(cfg)?;
    let r2 = realm.create_realm()?;

    let src: Arc<str> = Arc::from("globalThis.v = (globalThis.v || 40) + 2; globalThis.v");
    let v1 = realm.eval_shared(Arc::clone(&src))?;
    assert_eq!(realm.format_value(v1), "42");
    assert!(Arc::strong_count(&src) >= 2);

    let v2 = realm.eval_in_realm_shared(r2, Arc::clone(&src))?;
    assert_eq!(realm.format_value(v2), "42");
    assert_eq!(realm.stats().script_cache_hits, 1);

    let v3 = realm
        .eval_in_realm_shared_with_phase(r2, Arc::clone(&src))
        .map_err(|(_, e)| e)?;
    assert_eq!(realm.format_value(v3), "44");
    assert_eq!(realm.stats().script_cache_hits, 2);

    Ok(())
}

#[test]
fn eval_module_shared_retains_same_arc() -> EcmaResult<()> {
    let cfg = VmConfig {
        max_script_cache_bytes: Some(1024 * 1024),
        ..VmConfig::default()
    };
    let mut realm = Realm::with_config(cfg)?;

    let src: Arc<str> = Arc::from("export const answer = 42;");
    assert_eq!(Arc::strong_count(&src), 1);

    let ns = realm.eval_module_shared("app:main", Arc::clone(&src))?;
    assert!(ns.as_handle().is_some());
    assert!(
        Arc::strong_count(&src) >= 2,
        "expected ScriptCache to retain caller module Arc<str>, strong_count={}",
        Arc::strong_count(&src)
    );
    Ok(())
}

#[test]
fn async_multi_module_and_multi_realm_share_arc_sources() -> EcmaResult<()> {
    let cfg = VmConfig {
        max_script_cache_bytes: Some(1024 * 1024),
        ..VmConfig::default()
    };
    let mut realm = Realm::with_config(cfg)?;
    let r2 = realm.create_realm()?;

    let entry_src: Arc<str> = Arc::from(
        "import { base } from 'dep:ready';\n\
         import { delta } from 'dep:pending';\n\
         import defer * as lazy from 'dep:deferred';\n\
         globalThis.result = base + delta;\n\
         globalThis.readLazy = () => lazy.value;\n\
         export const total = base + delta;",
    );
    let ready_src: Arc<str> = Arc::from("export const base = 30;");
    let deferred_src: Arc<str> = Arc::from("export const value = 7;");
    let pending_src: Arc<str> = Arc::from("export const delta = 12;");

    let loader_state = Rc::new(RefCell::new(SharedLoaderState::default()));
    {
        let mut st = loader_state.borrow_mut();
        st.ready_shared
            .insert(("dep:ready".to_owned(), None), Arc::clone(&ready_src));
        st.ready_shared
            .insert(("dep:deferred".to_owned(), None), Arc::clone(&deferred_src));
        st.pending_keys.insert(("dep:pending".to_owned(), None));
    }
    realm.set_module_loader(Some(Box::new(SharedLoader {
        state: Rc::clone(&loader_state),
    })));

    let p1 = realm.start_module_shared("app:entry", Arc::clone(&entry_src))?;
    assert!(p1.as_handle().is_some());
    let r1 = realm.current_realm();
    let p2 = realm.with_realm(r2, |vm| {
        vm.start_module_shared("app:entry", Arc::clone(&entry_src))
    })?;
    assert!(p2.as_handle().is_some());

    // Single shared completion answers both waiting realms without copying `pending_src`.
    realm.finish_module_load_shared("dep:pending", None, Ok(Arc::clone(&pending_src)))?;
    realm.drain_microtasks()?;
    realm.with_realm(r2, |vm| vm.drain_microtasks())?;

    // Every shared module source must be retained by the VM's ScriptCache.
    assert!(
        Arc::strong_count(&entry_src) >= 2,
        "entry_src strong_count={}",
        Arc::strong_count(&entry_src)
    );
    assert!(
        Arc::strong_count(&ready_src) >= 3, // local + loader map + script cache
        "ready_src strong_count={}",
        Arc::strong_count(&ready_src)
    );
    assert!(
        Arc::strong_count(&deferred_src) >= 3, // local + loader map + script cache
        "deferred_src strong_count={}",
        Arc::strong_count(&deferred_src)
    );
    assert!(
        Arc::strong_count(&pending_src) >= 2, // local + script cache
        "pending_src strong_count={}",
        Arc::strong_count(&pending_src)
    );

    let v1 = realm.eval_in_realm(r1, "globalThis.result")?;
    assert_eq!(realm.format_value(v1), "42");
    let v2 = realm.eval_in_realm(r1, "globalThis.readLazy()")?;
    assert_eq!(realm.format_value(v2), "7");
    let v3 = realm.eval_in_realm(r2, "globalThis.result")?;
    assert_eq!(realm.format_value(v3), "42");
    let v4 = realm.eval_in_realm(r2, "globalThis.readLazy()")?;
    assert_eq!(realm.format_value(v4), "7");

    Ok(())
}
