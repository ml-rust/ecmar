//! ES Module loader trait, cyclic module graph linking, and import/export execution.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;

use crate::ast::{ExportDecl, Program, Stmt};
use crate::compiler::Compiler;
use crate::error::{EcmaError, EcmaResult, EvalPhase};
use crate::fxhash::{FxHashMap, FxHashSet};
use crate::heap::{HeapObject, JsProxy};
use crate::parser::Parser;
use crate::property::{PropertyAttributes, PropertyDescriptor};
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::{
    Microtask, ModuleDepOrder, ModuleImportMeta, ModuleReexportMeta, ModuleStaticMeta, RealmId, Vm,
};

/// Canonical key for a module request: `(resolved_url, import_type)`.
pub(crate) type ModuleKey = (String, Option<String>);

/// Builds the realm-table cache key for `(resolved, import_type)`.
///
/// For `import_type == None` this equals `resolved` verbatim.
#[inline]
pub(crate) fn module_cache_key(resolved: &str, import_type: Option<&str>) -> String {
    match import_type {
        None => resolved.to_owned(),
        Some(ty) => format!("{resolved}\0type={ty}"),
    }
}

/// Returns `true` if a cache key belongs to `url` (across all `import_type` and suffix variants).
#[inline]
fn key_matches_url(key: &str, url: &str) -> bool {
    key.split('\0').next().unwrap_or(key) == url
}

/// Returns `true` if a cache key's base URL starts with `prefix`.
#[inline]
fn key_matches_prefix(key: &str, prefix: &str) -> bool {
    key.split('\0').next().unwrap_or(key).starts_with(prefix)
}

/// Returns `true` if `key` is a primary module cache entry (not a `\0ns`, `\0defer`, or `\0eval_err` slot).
#[inline]
fn is_module_entry_key(key: &str) -> bool {
    !key.ends_with("\0ns") && !key.ends_with("\0defer") && !key.ends_with("\0eval_err")
}

/// Outcome of an asynchronous module source request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModuleSource {
    /// Module source text is immediately available.
    Ready(String),
    /// Module source text is immediately available as a shared `Arc<str>`,
    /// avoiding a second copy inside the module loader and script cache.
    ReadyShared(Arc<str>),
    /// Module source is being fetched asynchronously; the host will later call
    /// `Vm::finish_module_load` (or `Realm::finish_module_load`).
    Pending,
}

enum PendingNodeState {
    /// Waiting for `Vm::finish_module_load` to supply source text.
    Pending,
    /// Source arrived and parsed; static dependencies are stored in `PendingNode::deps`.
    Loaded {
        source: Arc<str>,
        #[allow(dead_code)]
        meta: Option<Arc<ModuleStaticMeta>>,
    },
    /// Failed to load, resolve, or parse; propagated to all waiters whose reachable graph
    /// includes this node, and never cached across waves.
    Failed {
        err: EcmaError,
        js_val: Option<JsValue>,
    },
}

struct PendingNode {
    state: PendingNodeState,
    deps: Vec<ModuleKey>,
}

struct PendingImport {
    id: u64,
    root: ModuleKey,
    promise: Handle,
    phase: u8,
    seen_nodes: FxHashSet<ModuleKey>,
    missing_count: usize,
    failed: Option<(EcmaError, Option<JsValue>)>,
}

/// Per-realm pending asynchronous module graph loader state.
#[derive(Default)]
pub(crate) struct PendingModuleState {
    nodes: FxHashMap<ModuleKey, PendingNode>,
    waiters: Vec<PendingImport>,
    /// Monotonically increasing ID assigned to each registered `PendingImport`.
    next_waiter_id: u64,
    /// Maps each waiter ID to its current index in `waiters` for O(1) lookup.
    waiter_positions: FxHashMap<u64, usize>,
    /// Maps each currently `Pending` node to the IDs of active waiters waiting on it.
    node_waiters: FxHashMap<ModuleKey, Vec<u64>>,
    /// Pre-loaded sources preserved for deferred modules and their static dependencies
    /// so subsequent property access evaluates them without re-requesting from the loader.
    deferred_sources: FxHashMap<ModuleKey, Arc<str>>,
    /// Active top-level `await` body promises keyed by `cache_key` while still pending.
    pending_tla: FxHashMap<String, Handle>,
}

impl PendingModuleState {
    /// Returns `true` if `key` currently has an outstanding `Pending` request in this realm.
    pub(crate) fn has_pending(&self, key: &ModuleKey) -> bool {
        matches!(
            self.nodes.get(key).map(|n| &n.state),
            Some(PendingNodeState::Pending)
        )
    }

    /// Returns `true` while any `import()` waits for a module to load.
    pub(crate) fn has_waiters(&self) -> bool {
        !self.waiters.is_empty()
    }

    fn alloc_waiter_id(&mut self) -> u64 {
        let id = self.next_waiter_id;
        self.next_waiter_id = self.next_waiter_id.wrapping_add(1);
        id
    }

    fn rebuild_waiter_positions(&mut self) {
        self.waiter_positions.clear();
        for (idx, w) in self.waiters.iter().enumerate() {
            self.waiter_positions.insert(w.id, idx);
        }
    }

    /// Cancels all pending nodes and waiters whose base URL satisfies `pred`,
    /// returning the cancelled `(resolved, import_type)` request keys.
    pub(crate) fn cancel_matching(&mut self, mut pred: impl FnMut(&str) -> bool) -> Vec<ModuleKey> {
        let mut cancelled = Vec::new();
        let mut decremented_ids: FxHashMap<u64, usize> = FxHashMap::default();
        let mut removed_nodes = false;
        self.nodes.retain(|key, node| {
            if pred(&key.0) {
                removed_nodes = true;
                if matches!(node.state, PendingNodeState::Pending) {
                    cancelled.push(key.clone());
                    if let Some(ids) = self.node_waiters.get(key) {
                        for &id in ids {
                            *decremented_ids.entry(id).or_insert(0) += 1;
                        }
                    }
                }
                false
            } else {
                true
            }
        });
        let mut cancelled_waiter_ids: FxHashSet<u64> = FxHashSet::default();
        self.waiters.retain_mut(|w| {
            if pred(&w.root.0) {
                cancelled_waiter_ids.insert(w.id);
                false
            } else {
                if let Some(&dec) = decremented_ids.get(&w.id) {
                    w.missing_count = w.missing_count.saturating_sub(dec);
                }
                true
            }
        });
        if !cancelled_waiter_ids.is_empty() {
            self.rebuild_waiter_positions();
        }
        if removed_nodes || !cancelled_waiter_ids.is_empty() {
            let nodes = &self.nodes;
            self.node_waiters.retain(|key, ids| {
                if !nodes.contains_key(key) {
                    return false;
                }
                if !cancelled_waiter_ids.is_empty() {
                    ids.retain(|id| !cancelled_waiter_ids.contains(id));
                }
                !ids.is_empty()
            });
        }
        self.deferred_sources.retain(|key, _| !pred(&key.0));
        self.pending_tla
            .retain(|k, _| !pred(k.split('\0').next().unwrap_or(k)));
        cancelled
    }

    /// Cancels all pending nodes and waiters in this realm, returning the cancelled
    /// `(resolved, import_type)` request keys.
    pub(crate) fn cancel_all(&mut self) -> Vec<ModuleKey> {
        let mut cancelled = Vec::new();
        for (key, node) in self.nodes.drain() {
            if matches!(node.state, PendingNodeState::Pending) {
                cancelled.push(key);
            }
        }
        self.waiters.clear();
        self.waiter_positions.clear();
        self.node_waiters.clear();
        self.deferred_sources.clear();
        self.pending_tla.clear();
        cancelled
    }

    /// Visits every GC root owned by this pending module state.
    pub(crate) fn trace_roots(&self, f: &mut impl FnMut(&'static str, JsValue)) {
        for node in self.nodes.values() {
            if let PendingNodeState::Failed {
                js_val: Some(v), ..
            } = &node.state
                && v.as_handle().is_some()
            {
                f("pending_modules", *v);
            }
        }
        for waiter in &self.waiters {
            f("pending_modules", JsValue::from_handle(waiter.promise));
            if let Some((_, Some(v))) = &waiter.failed
                && v.as_handle().is_some()
            {
                f("pending_modules", *v);
            }
        }
        for &body_h in self.pending_tla.values() {
            f("pending_modules", JsValue::from_handle(body_h));
        }
    }
}

/// Iteratively expands `waiter`'s `seen_nodes` starting from `start_keys`, attaching
/// `waiter.id` to `node_waiters` and incrementing `waiter.missing_count` for each newly
/// discovered `Pending` node, and recording the first `Failed` node encountered.
fn expand_waiter_graph(
    waiter: &mut PendingImport,
    start_keys: impl IntoIterator<Item = ModuleKey>,
    nodes: &FxHashMap<ModuleKey, PendingNode>,
    node_waiters: &mut FxHashMap<ModuleKey, Vec<u64>>,
    modules: &FxHashMap<String, Handle>,
    module_eval_errors: &FxHashMap<String, (EcmaError, Option<JsValue>)>,
) {
    let mut stack: Vec<ModuleKey> = start_keys.into_iter().collect();
    while let Some(cur) = stack.pop() {
        if !waiter.seen_nodes.insert(cur.clone()) {
            continue;
        }
        let cache_key = module_cache_key(&cur.0, cur.1.as_deref());
        if modules.contains_key(&cache_key) || module_eval_errors.contains_key(&cache_key) {
            continue;
        }
        let Some(node) = nodes.get(&cur) else {
            continue;
        };
        match &node.state {
            PendingNodeState::Pending => {
                waiter.missing_count += 1;
                node_waiters.entry(cur).or_default().push(waiter.id);
            }
            PendingNodeState::Failed { err, js_val } => {
                if waiter.failed.is_none() {
                    waiter.failed = Some((err.clone(), *js_val));
                }
            }
            PendingNodeState::Loaded { .. } => {
                for dep in &node.deps {
                    if !waiter.seen_nodes.contains(dep) {
                        stack.push(dep.clone());
                    }
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ModuleEvalStatus {
    Unlinked,
    Linked,
    Evaluating,
    EvaluatingAsync,
    Evaluated,
}

pub(crate) struct ModuleEvalRecord {
    pub(crate) status: ModuleEvalStatus,
    pub(crate) resolved: String,
    pub(crate) entry_pid: u32,
    pub(crate) mod_ctx: Option<Handle>,
    pub(crate) has_template: bool,
    pub(crate) has_tla: bool,
    /// Direct evaluation dependencies (cache_keys in exact source order;
    /// for `import defer`, includes transitive TLA dep cache_keys).
    pub(crate) deps: Vec<String>,
    /// Namespace handles of `export *` dependencies for post-eval re-export pass.
    pub(crate) star_reexports: Vec<Handle>,
    pub(crate) ns_handle: Handle,
    pub(crate) dfs_index: u32,
    pub(crate) dfs_ancestor_index: u32,
    pub(crate) cycle_root: Option<String>,
    pub(crate) pending_async_deps: usize,
    pub(crate) async_eval_order: Option<u64>,
    pub(crate) async_parent_modules: Vec<String>,
    pub(crate) top_level_capability: Option<Handle>,
}

impl ModuleEvalRecord {
    pub(crate) fn trace_roots(&self, f: &mut impl FnMut(&'static str, JsValue)) {
        f("module_records", JsValue::from_handle(self.ns_handle));
        if let Some(ctx) = self.mod_ctx {
            f("module_records", JsValue::from_handle(ctx));
        }
        if let Some(cap) = self.top_level_capability {
            f("module_records", JsValue::from_handle(cap));
        }
        for &h in &self.star_reexports {
            f("module_records", JsValue::from_handle(h));
        }
    }
}

#[derive(Default)]
pub(crate) struct ModuleExportMeta {
    local_exports: HashMap<String, String>,
    indirect_exports: HashMap<String, (String, String)>,
    star_exports: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum ExportResolution {
    Null,
    Resolved { module: String, binding: String },
    Ambiguous,
}

type CompiledModuleResult = Result<(u32, Arc<ModuleStaticMeta>, Vec<u32>), (EvalPhase, EcmaError)>;

fn resolve_export(
    export_meta: &FxHashMap<String, ModuleExportMeta>,
    module_url: &str,
    export_name: &str,
    resolve_set: &mut Vec<(String, String)>,
    export_star_set: &mut HashSet<String>,
) -> ExportResolution {
    let mut stack: Vec<(String, String, bool)> =
        vec![(module_url.to_owned(), export_name.to_owned(), false)];
    let mut star_res = ExportResolution::Null;

    while let Some((cur_url, cur_name, is_star)) = stack.pop() {
        if resolve_set
            .iter()
            .any(|(m, e)| m == &cur_url && e == &cur_name)
        {
            continue;
        }
        resolve_set.push((cur_url.clone(), cur_name.clone()));

        let Some(meta) = export_meta.get(&cur_url) else {
            continue;
        };

        if let Some(binding) = meta.local_exports.get(&cur_name) {
            let found = ExportResolution::Resolved {
                module: cur_url,
                binding: binding.clone(),
            };
            if !is_star {
                return found;
            }
            match &star_res {
                ExportResolution::Null => star_res = found,
                ExportResolution::Resolved {
                    module: prev_mod,
                    binding: prev_bind,
                } => {
                    if let ExportResolution::Resolved { module, binding } = &found
                        && (prev_mod != module || prev_bind != binding)
                    {
                        return ExportResolution::Ambiguous;
                    }
                }
                ExportResolution::Ambiguous => return ExportResolution::Ambiguous,
            }
            continue;
        }
        if let Some((target_url, import_name)) = meta.indirect_exports.get(&cur_name) {
            if import_name == "*namespace*" {
                let found = ExportResolution::Resolved {
                    module: target_url.clone(),
                    binding: "*namespace*".to_owned(),
                };
                if !is_star {
                    return found;
                }
                match &star_res {
                    ExportResolution::Null => star_res = found,
                    ExportResolution::Resolved {
                        module: prev_mod,
                        binding: prev_bind,
                    } => {
                        if let ExportResolution::Resolved { module, binding } = &found
                            && (prev_mod != module || prev_bind != binding)
                        {
                            return ExportResolution::Ambiguous;
                        }
                    }
                    ExportResolution::Ambiguous => return ExportResolution::Ambiguous,
                }
            } else {
                stack.push((target_url.clone(), import_name.clone(), is_star));
            }
            continue;
        }
        if cur_name == "default" {
            continue;
        }
        if !export_star_set.insert(cur_url) {
            continue;
        }
        for target_url in meta.star_exports.iter().rev() {
            stack.push((target_url.clone(), cur_name.clone(), true));
        }
    }
    star_res
}

fn resolve_export_checked(
    export_meta: &FxHashMap<String, ModuleExportMeta>,
    module_url: &str,
    export_name: &str,
    specifier: &str,
) -> Result<(), (EvalPhase, EcmaError)> {
    let mut resolve_set = Vec::new();
    let mut export_star_set = HashSet::new();
    match resolve_export(
        export_meta,
        module_url,
        export_name,
        &mut resolve_set,
        &mut export_star_set,
    ) {
        ExportResolution::Resolved { .. } => Ok(()),
        ExportResolution::Null => Err((
            EvalPhase::Resolution,
            EcmaError::SyntaxError(format!(
                "The requested module '{specifier}' does not provide an export named '{export_name}'"
            )),
        )),
        ExportResolution::Ambiguous => Err((
            EvalPhase::Resolution,
            EcmaError::SyntaxError(format!(
                "The requested module '{specifier}' contains conflicting star exports for name '{export_name}'"
            )),
        )),
    }
}

fn is_export_ambiguous(
    export_meta: &FxHashMap<String, ModuleExportMeta>,
    module_url: &str,
    export_name: &str,
) -> bool {
    let mut resolve_set = Vec::new();
    let mut export_star_set = HashSet::new();
    matches!(
        resolve_export(
            export_meta,
            module_url,
            export_name,
            &mut resolve_set,
            &mut export_star_set,
        ),
        ExportResolution::Ambiguous
    )
}

fn collect_module_export_names(
    export_meta: &FxHashMap<String, ModuleExportMeta>,
    module_url: &str,
) -> Vec<String> {
    let mut names = HashSet::new();
    let mut visited = HashSet::new();
    collect_export_names_inner(export_meta, module_url, &mut visited, &mut names, false);
    names
        .into_iter()
        .filter(|name| !is_export_ambiguous(export_meta, module_url, name))
        .collect()
}

fn collect_export_names_inner(
    export_meta: &FxHashMap<String, ModuleExportMeta>,
    module_url: &str,
    visited: &mut HashSet<String>,
    out: &mut HashSet<String>,
    from_star: bool,
) {
    let mut stack: Vec<(String, bool)> = vec![(module_url.to_owned(), from_star)];
    while let Some((cur_url, cur_from_star)) = stack.pop() {
        if !visited.insert(cur_url.clone()) {
            continue;
        }
        let Some(meta) = export_meta.get(&cur_url) else {
            continue;
        };
        for k in meta.local_exports.keys() {
            if !(cur_from_star && k == "default") {
                out.insert(k.clone());
            }
        }
        for k in meta.indirect_exports.keys() {
            if !(cur_from_star && k == "default") {
                out.insert(k.clone());
            }
        }
        for star in meta.star_exports.iter().rev() {
            stack.push((star.clone(), true));
        }
    }
}

/// Host-provided ES module resolver and source loader.
pub trait ModuleLoader {
    /// Resolves a module `specifier` relative to the importing module `referrer`.
    fn resolve(&self, specifier: &str, referrer: &str) -> EcmaResult<String>;

    /// Loads source text for a resolved module identifier.
    ///
    /// `import_type` is `Some("json")` when imported with `with { type: "json" }`.
    fn load(&self, resolved: &str, import_type: Option<&str>) -> EcmaResult<String>;

    /// Requests source text for a resolved module identifier.
    ///
    /// Returning `Ok(ModuleSource::Pending)` defers parsing and evaluation until the host calls
    /// `Vm::finish_module_load(resolved, import_type, result)`.
    /// The default implementation delegates to [`ModuleLoader::load`], returning
    /// `Ok(ModuleSource::Ready(source))`.
    fn request(&self, resolved: &str, import_type: Option<&str>) -> EcmaResult<ModuleSource> {
        self.load(resolved, import_type).map(ModuleSource::Ready)
    }
}

impl Vm {
    /// Installs or clears the host [`ModuleLoader`] used for static and dynamic imports.
    pub fn set_module_loader(&mut self, loader: Option<Box<dyn ModuleLoader>>) {
        self.module_loader = loader;
    }

    /// Evicts a single cached ES module by its resolved URL so its namespace and closure
    /// graph can be reclaimed on the next major GC. Returns `true` if the URL was present.
    pub fn evict_module(&mut self, url: &str) -> bool {
        let cancelled = self.cur_realm.pending_modules.cancel_matching(|u| u == url);
        self.cancelled_module_requests.extend(cancelled);
        self.cur_realm
            .module_export_meta
            .retain(|k, _| !key_matches_url(k, url));
        self.cur_realm
            .module_evaluating
            .retain(|k| !key_matches_url(k, url));
        self.cur_realm
            .module_eval_errors
            .retain(|k, _| !key_matches_url(k, url));
        self.cur_realm
            .module_records
            .retain(|k, _| !key_matches_url(k, url));
        let before = self
            .cur_realm
            .modules
            .keys()
            .filter(|k| is_module_entry_key(k))
            .count();
        self.cur_realm
            .modules
            .retain(|k, _| !key_matches_url(k, url));
        let after = self
            .cur_realm
            .modules
            .keys()
            .filter(|k| is_module_entry_key(k))
            .count();
        before != after
    }

    /// Evicts all cached ES modules whose resolved URL starts with `prefix` (e.g. a torn-down
    /// iframe's `axp-frame://{slot}/{gen}|` prefix). Returns the number of evicted entries.
    pub fn evict_modules_with_prefix(&mut self, prefix: &str) -> usize {
        let cancelled = self
            .cur_realm
            .pending_modules
            .cancel_matching(|u| u.starts_with(prefix));
        self.cancelled_module_requests.extend(cancelled);
        self.cur_realm
            .module_export_meta
            .retain(|k, _| !key_matches_prefix(k, prefix));
        self.cur_realm
            .module_evaluating
            .retain(|k| !key_matches_prefix(k, prefix));
        self.cur_realm
            .module_eval_errors
            .retain(|k, _| !key_matches_prefix(k, prefix));
        self.cur_realm
            .module_records
            .retain(|k, _| !key_matches_prefix(k, prefix));
        let before = self
            .cur_realm
            .modules
            .keys()
            .filter(|k| is_module_entry_key(k))
            .count();
        self.cur_realm
            .modules
            .retain(|k, _| !key_matches_prefix(k, prefix));
        let after = self
            .cur_realm
            .modules
            .keys()
            .filter(|k| is_module_entry_key(k))
            .count();
        before - after
    }

    /// Clears all cached ES module namespaces from this VM. Returns the number of evicted entries.
    pub fn clear_modules(&mut self) -> usize {
        let cancelled = self.cur_realm.pending_modules.cancel_all();
        self.cancelled_module_requests.extend(cancelled);
        self.cur_realm.module_export_meta.clear();
        self.cur_realm.module_evaluating.clear();
        self.cur_realm.module_eval_errors.clear();
        self.cur_realm.module_records.clear();
        self.cur_realm.next_async_eval_order = 0;
        let count = self
            .cur_realm
            .modules
            .keys()
            .filter(|k| is_module_entry_key(k))
            .count();
        self.cur_realm.modules.clear();
        count
    }

    /// Returns the cached runtime evaluation error for `cache_key` if present in this realm.
    fn get_module_eval_error(&self, cache_key: &str) -> Option<(EcmaError, Option<JsValue>)> {
        if !self.cur_realm.modules.contains_key(cache_key) {
            return None;
        }
        self.cur_realm.module_eval_errors.get(cache_key).cloned()
    }

    /// Parses, links, and evaluates an ES module source string at `url`.
    ///
    /// Returns the module's live namespace object handle as a [`JsValue`].
    pub fn eval_module(&mut self, url: &str, source: &str) -> EcmaResult<JsValue> {
        self.eval_module_with_phase(url, source).map_err(|(_, e)| e)
    }

    /// Parses, links, and evaluates a shared ES module source at `url`, retaining its
    /// `Arc<str>` allocation in the script cache without copying.
    pub fn eval_module_shared(&mut self, url: &str, source: Arc<str>) -> EcmaResult<JsValue> {
        self.eval_module_shared_with_phase(url, source)
            .map_err(|(_, e)| e)
    }

    /// Parses, links, and evaluates an ES module source string at `url`,
    /// reporting the [`EvalPhase`] if an error occurs.
    ///
    /// Returns a clear error if the [`ModuleLoader`] returns [`ModuleSource::Pending`] for any
    /// dependency. Use [`Vm::start_module`] for asynchronous module graphs.
    ///
    /// Returns the module's live namespace object handle as a [`JsValue`].
    pub fn eval_module_with_phase(
        &mut self,
        url: &str,
        source: &str,
    ) -> Result<JsValue, (EvalPhase, EcmaError)> {
        self.eval_module_with_phase_inner(url, source, None)
    }

    /// Parses, links, and evaluates a shared ES module source at `url`, retaining its
    /// `Arc<str>` allocation in the script cache without copying, and reporting the
    /// [`EvalPhase`] if an error occurs.
    pub fn eval_module_shared_with_phase(
        &mut self,
        url: &str,
        source: Arc<str>,
    ) -> Result<JsValue, (EvalPhase, EcmaError)> {
        self.eval_module_with_phase_inner(url, &source, Some(&source))
    }

    fn eval_module_with_phase_inner(
        &mut self,
        url: &str,
        source: &str,
        shared_source: Option<&Arc<str>>,
    ) -> Result<JsValue, (EvalPhase, EcmaError)> {
        self.pending_exception = None;
        let cache_key = module_cache_key(url, None);
        if let Some((err, exc_val)) = self.get_module_eval_error(&cache_key) {
            if let Some(v) = exc_val {
                self.pending_exception = Some(v);
            }
            return Err((EvalPhase::Runtime, err));
        }
        if let Some(existing) = self.cur_realm.modules.get(&cache_key).copied() {
            return Ok(JsValue::from_handle(existing));
        }
        self.link_module_graph_inner(url, source, shared_source, None)?;
        let eval_cap = self.evaluate_module_graph(&cache_key)?;
        if let Some(cap) = eval_cap {
            let root_mark = self.save_roots();
            self.push_root(JsValue::from_handle(cap));
            let res = self
                .drain_microtasks()
                .and_then(|()| self.check_module_body(Some(cap)));
            self.restore_roots(root_mark);
            res.map_err(|e| (EvalPhase::Runtime, e))?;
        } else {
            self.drain_microtasks()
                .map_err(|e| (EvalPhase::Runtime, e))?;
        }
        if let Some((err, exc_val)) = self.get_module_eval_error(&cache_key) {
            if let Some(v) = exc_val {
                self.pending_exception = Some(v);
            }
            return Err((EvalPhase::Runtime, err));
        }
        let ns = self
            .cur_realm
            .modules
            .get(&cache_key)
            .copied()
            .ok_or_else(|| {
                (
                    EvalPhase::Runtime,
                    EcmaError::TypeError(format!("Module '{url}' failed to initialize namespace")),
                )
            })?;
        Ok(JsValue::from_handle(ns))
    }

    /// Starts loading and evaluating an ES module whose entry source is already available.
    ///
    /// Static dependencies are requested through [`ModuleLoader::request`], allowing any
    /// dependency to return [`ModuleSource::Pending`]. Returns a Promise that fulfills with
    /// the module's namespace object once the reachable static graph finishes loading and
    /// evaluating, or rejects on any load, parse, resolution, or evaluation error.
    pub fn start_module(&mut self, url: &str, source: &str) -> EcmaResult<JsValue> {
        self.start_module_inner(url, source, None)
    }

    /// Starts loading and evaluating an ES module whose shared entry source is already available,
    /// retaining its `Arc<str>` allocation without copying.
    pub fn start_module_shared(&mut self, url: &str, source: Arc<str>) -> EcmaResult<JsValue> {
        self.start_module_inner(url, &source, Some(&source))
    }

    fn start_module_inner(
        &mut self,
        url: &str,
        source: &str,
        shared_source: Option<&Arc<str>>,
    ) -> EcmaResult<JsValue> {
        self.pending_exception = None;
        if let Err(err) = self.check_stop_signal() {
            self.acknowledge_stop();
            return Err(err);
        }
        let promise = self.heap.alloc_promise()?;
        let root_mark = self.save_roots();
        self.push_root(JsValue::from_handle(promise));
        let key: ModuleKey = (url.to_owned(), None);
        let cache_key = module_cache_key(url, None);

        if let Some((err, exc_val)) = self.get_module_eval_error(&cache_key) {
            let reason = exc_val
                .or_else(|| self.error_to_js_value(&err).ok())
                .unwrap_or_else(JsValue::undefined);
            self.queue_settle_promise(promise, reason, false);
            self.restore_roots(root_mark);
            return Ok(JsValue::from_handle(promise));
        }
        if let Some(existing) = self.cur_realm.modules.get(&cache_key).copied() {
            let ns = self.get_or_alloc_module_namespace(&cache_key, existing)?;
            if let Some(eval_cap) = self.get_or_alloc_cycle_capability(&cache_key)? {
                self.attach_eval_capability_waiter(promise, ns, eval_cap)?;
            } else {
                self.queue_settle_promise(promise, JsValue::from_handle(ns), true);
            }
            self.restore_roots(root_mark);
            return Ok(JsValue::from_handle(promise));
        }

        self.cancelled_module_requests.remove(&key);
        let already_loaded = matches!(
            self.cur_realm
                .pending_modules
                .nodes
                .get(&key)
                .map(|n| &n.state),
            Some(PendingNodeState::Loaded { .. })
        );
        if !already_loaded {
            let source_arc = match shared_source {
                Some(arc) => Arc::clone(arc),
                None => Arc::from(source),
            };
            self.populate_loaded_node(&key, source_arc);
        }
        self.register_pending_waiter(key, promise, 0);
        let advance_res = self.advance_pending_modules();
        self.restore_roots(root_mark);
        if let Err(err) = advance_res {
            if matches!(err, EcmaError::Timeout) {
                self.acknowledge_stop();
            }
            return Err(err);
        }
        Ok(JsValue::from_handle(promise))
    }

    /// Completes a previously pending [`ModuleLoader::request`] for `(resolved, import_type)`.
    ///
    /// Call this outside a running turn. One `finish_module_load` call answers **all** live
    /// (non-dropped) realms waiting for `(resolved, import_type)`—a host with multiple fetches
    /// for one URL makes only **one** `finish_module_load` call.
    ///
    /// The arrived source or error is stored into every waiting realm first, and each realm is
    /// then advanced inside the current turn so the stop signal applies. If any realm returns an
    /// error (such as [`EcmaError::Timeout`]), the first error is returned after all waiting
    /// realms have been processed.
    ///
    /// Returns `Ok(())` and does nothing if the request was cancelled by `drop_realm`,
    /// `evict_module`, `evict_modules_with_prefix`, or `clear_modules`. Returns an error if no
    /// pending request exists for `(resolved, import_type)`.
    pub fn finish_module_load(
        &mut self,
        resolved: &str,
        import_type: Option<&str>,
        result: EcmaResult<String>,
    ) -> EcmaResult<()> {
        self.finish_module_load_shared(resolved, import_type, result.map(Arc::from))
    }

    /// Completes a previously pending [`ModuleLoader::request`] for `(resolved, import_type)`
    /// with a shared `Arc<str>` source, sharing the same allocation across all waiting realms
    /// and the script cache without copying.
    pub fn finish_module_load_shared(
        &mut self,
        resolved: &str,
        import_type: Option<&str>,
        result: EcmaResult<Arc<str>>,
    ) -> EcmaResult<()> {
        if let Err(err) = self.check_stop_signal() {
            self.acknowledge_stop();
            return Err(err);
        }
        let key: ModuleKey = (resolved.to_owned(), import_type.map(str::to_owned));

        let mut target_realms: Vec<RealmId> = Vec::new();
        if self.cur_realm.pending_modules.has_pending(&key) {
            target_realms.push(self.current_realm);
        }
        for (idx, slot) in self.realms.iter().enumerate() {
            if slot.dropped {
                continue;
            }
            let id = RealmId {
                index: idx as u32,
                generation: slot.generation,
            };
            if id == self.current_realm {
                continue;
            }
            if slot
                .state
                .as_ref()
                .is_some_and(|s| s.pending_modules.has_pending(&key))
            {
                target_realms.push(id);
            }
        }

        if target_realms.is_empty() {
            if self.cancelled_module_requests.remove(&key) {
                return Ok(());
            }
            return Err(EcmaError::TypeError(format!(
                "No pending module load request for '{resolved}'"
            )));
        }

        let prev_realm = self.current_realm;
        for &realm_id in &target_realms {
            if realm_id != self.current_realm {
                self.switch_realm(realm_id);
            }
            match &result {
                Ok(source) => {
                    self.populate_loaded_node(&key, Arc::clone(source));
                }
                Err(err) => {
                    let js_val = self.error_to_js_value(err).ok();
                    self.cur_realm.pending_modules.nodes.insert(
                        key.clone(),
                        PendingNode {
                            state: PendingNodeState::Failed {
                                err: err.clone(),
                                js_val,
                            },
                            deps: Vec::new(),
                        },
                    );
                    self.notify_node_transitioned(&key);
                }
            }
        }
        let mut first_err: Option<EcmaError> = None;
        for realm_id in target_realms {
            if realm_id != self.current_realm {
                self.switch_realm(realm_id);
            }
            if let Err(err) = self.advance_pending_modules() {
                if matches!(err, EcmaError::Timeout) {
                    self.acknowledge_stop();
                }
                if first_err.is_none() {
                    first_err = Some(err);
                }
            }
        }
        if self.current_realm != prev_realm {
            self.switch_realm(prev_realm);
        }
        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    /// Starts a dynamic `import()` for an already-resolved `(resolved, import_type)`.
    pub(crate) fn start_dynamic_import(
        &mut self,
        promise: Handle,
        resolved: String,
        import_type: Option<String>,
        phase: u8,
    ) -> EcmaResult<()> {
        let key: ModuleKey = (resolved.clone(), import_type.clone());
        let cache_key = module_cache_key(&resolved, import_type.as_deref());

        if phase == 0 {
            if let Some((err, exc_val)) = self.get_module_eval_error(&cache_key) {
                let reason = exc_val
                    .or_else(|| self.error_to_js_value(&err).ok())
                    .unwrap_or_else(JsValue::undefined);
                self.queue_settle_promise(promise, reason, false);
                return Ok(());
            }
            if let Some(existing) = self.cur_realm.modules.get(&cache_key).copied() {
                let ns = self.get_or_alloc_module_namespace(&cache_key, existing)?;
                if let Some(eval_cap) = self.get_or_alloc_cycle_capability(&cache_key)? {
                    self.attach_eval_capability_waiter(promise, ns, eval_cap)?;
                } else {
                    self.queue_settle_promise(promise, JsValue::from_handle(ns), true);
                }
                return Ok(());
            }
        } else if phase == 2 {
            let defer_key = format!("{cache_key}\0defer");
            if let Some(existing) = self.cur_realm.modules.get(&defer_key).copied() {
                self.queue_settle_promise(promise, JsValue::from_handle(existing), true);
                return Ok(());
            }
        }

        self.ensure_node_requested(&key);
        self.register_pending_waiter(key, promise, phase);
        self.advance_pending_modules()
    }

    /// Queues settlement of `promise` in a microtask via [`Microtask::ForwardPromise`].
    pub(crate) fn queue_settle_promise(
        &mut self,
        promise: Handle,
        value: JsValue,
        is_fulfill: bool,
    ) {
        if !is_fulfill {
            self.unhandled_rejections.retain(|(h, _)| *h != promise);
        }
        self.microtasks.push_back(Microtask::ForwardPromise {
            promise,
            value,
            is_fulfill,
        });
    }

    /// Requests source text via [`ModuleLoader::request`], returning an error if `Pending`.
    fn request_module_source_sync(
        &self,
        resolved: &str,
        import_type: Option<&str>,
    ) -> EcmaResult<Arc<str>> {
        let Some(loader) = self.module_loader.as_ref() else {
            return Err(EcmaError::TypeError(format!(
                "No ModuleLoader registered to load '{resolved}'"
            )));
        };
        match loader.request(resolved, import_type)? {
            ModuleSource::Ready(source) => Ok(Arc::from(source)),
            ModuleSource::ReadyShared(source) => Ok(source),
            ModuleSource::Pending => Err(EcmaError::TypeError(format!(
                "Module '{resolved}' returned Pending during synchronous eval_module; use start_module() or dynamic import()"
            ))),
        }
    }

    /// Looks up a loaded source from `pending_modules.nodes` or preserved `deferred_sources`.
    fn get_loaded_source(&self, resolved: &str, import_type: Option<&str>) -> Option<Arc<str>> {
        let key: ModuleKey = (resolved.to_owned(), import_type.map(str::to_owned));
        if let Some(PendingNodeState::Loaded { source, .. }) = self
            .cur_realm
            .pending_modules
            .nodes
            .get(&key)
            .map(|n| &n.state)
        {
            return Some(Arc::clone(source));
        }
        self.cur_realm
            .pending_modules
            .deferred_sources
            .get(&key)
            .cloned()
    }

    /// Preserves all reachable `Loaded` sources for `root` in `deferred_sources` so that
    /// deferred evaluation or delayed post-TLA evaluation can access them after pruning.
    fn save_deferred_sources(&mut self, root: &ModuleKey) {
        let mut visited: FxHashSet<ModuleKey> = FxHashSet::default();
        let mut stack: Vec<ModuleKey> = vec![root.clone()];
        let mut to_save: Vec<(ModuleKey, Arc<str>)> = Vec::new();
        while let Some(key) = stack.pop() {
            if !visited.insert(key.clone()) {
                continue;
            }
            if let Some(node) = self.cur_realm.pending_modules.nodes.get(&key) {
                if let PendingNodeState::Loaded { source, .. } = &node.state {
                    to_save.push((key.clone(), Arc::clone(source)));
                }
                for dep in &node.deps {
                    if !visited.contains(dep) {
                        stack.push(dep.clone());
                    }
                }
            }
        }
        for (key, source) in to_save {
            self.cur_realm
                .pending_modules
                .deferred_sources
                .insert(key, source);
        }
    }

    /// Registers a new waiter at the tail of the FIFO waiter queue and iteratively scans its
    /// currently reachable static dependency graph once.
    fn register_pending_waiter(&mut self, root: ModuleKey, promise: Handle, phase: u8) {
        let id = self.cur_realm.pending_modules.alloc_waiter_id();
        let mut waiter = PendingImport {
            id,
            root: root.clone(),
            promise,
            phase,
            seen_nodes: FxHashSet::default(),
            missing_count: 0,
            failed: None,
        };
        let pm = &mut self.cur_realm.pending_modules;
        expand_waiter_graph(
            &mut waiter,
            std::iter::once(root),
            &pm.nodes,
            &mut pm.node_waiters,
            &self.cur_realm.modules,
            &self.cur_realm.module_eval_errors,
        );
        let pos = pm.waiters.len();
        pm.waiter_positions.insert(id, pos);
        pm.waiters.push(waiter);
    }

    /// Notifies all waiters that were waiting on `key` when it transitioned from `Pending` to
    /// `Loaded` or `Failed`, decrementing `missing_count` and iteratively expanding any newly
    /// loaded dependencies into each waiter's `seen_nodes`.
    fn notify_node_transitioned(&mut self, key: &ModuleKey) {
        let Some(waiter_ids) = self.cur_realm.pending_modules.node_waiters.remove(key) else {
            return;
        };
        let pm = &mut self.cur_realm.pending_modules;
        let Some(node) = pm.nodes.get(key) else {
            for wid in waiter_ids {
                if let Some(&pos) = pm.waiter_positions.get(&wid)
                    && let Some(waiter) = pm.waiters.get_mut(pos)
                {
                    waiter.missing_count = waiter.missing_count.saturating_sub(1);
                }
            }
            return;
        };
        for wid in waiter_ids {
            let Some(&pos) = pm.waiter_positions.get(&wid) else {
                continue;
            };
            let Some(waiter) = pm.waiters.get_mut(pos) else {
                continue;
            };
            waiter.missing_count = waiter.missing_count.saturating_sub(1);
            match &node.state {
                PendingNodeState::Failed { err, js_val } => {
                    if waiter.failed.is_none() {
                        waiter.failed = Some((err.clone(), *js_val));
                    }
                }
                PendingNodeState::Loaded { .. } => {
                    expand_waiter_graph(
                        waiter,
                        node.deps.iter().cloned(),
                        &pm.nodes,
                        &mut pm.node_waiters,
                        &self.cur_realm.modules,
                        &self.cur_realm.module_eval_errors,
                    );
                }
                PendingNodeState::Pending => {}
            }
        }
    }

    /// Iteratively ensures `root` and any transitively `Ready` dependencies have been requested,
    /// preserving exact DFS source order using an explicit stack.
    fn ensure_node_requested(&mut self, root: &ModuleKey) {
        let mut stack: Vec<ModuleKey> = vec![root.clone()];
        let mut transitioned: Vec<ModuleKey> = Vec::new();
        self.drain_request_worklist(&mut stack, &mut transitioned);
        for key in transitioned {
            self.notify_node_transitioned(&key);
        }
    }

    /// Parses `source` for `key`, records its static deps in source order, iteratively requests
    /// any not-yet-requested static dependencies in exact DFS source order, and then notifies
    /// waiters attached to any node that transitioned out of `Pending`.
    fn populate_loaded_node(&mut self, key: &ModuleKey, source: Arc<str>) {
        let was_pending = self.cur_realm.pending_modules.has_pending(key);
        let mut stack: Vec<ModuleKey> = Vec::new();
        let mut transitioned: Vec<ModuleKey> = Vec::new();
        if let Some(deps) = self.insert_loaded_node(key, source) {
            for dep in deps.into_iter().rev() {
                stack.push(dep);
            }
        }
        if was_pending {
            transitioned.push(key.clone());
        }
        self.drain_request_worklist(&mut stack, &mut transitioned);
        for tkey in transitioned {
            self.notify_node_transitioned(&tkey);
        }
    }

    /// Processes an explicit DFS stack of module keys to request via `ModuleLoader::request`,
    /// keeping native stack usage O(1) for arbitrarily deep chains.
    fn drain_request_worklist(
        &mut self,
        stack: &mut Vec<ModuleKey>,
        _transitioned: &mut Vec<ModuleKey>,
    ) {
        while let Some(key) = stack.pop() {
            if self.cur_realm.pending_modules.nodes.contains_key(&key) {
                continue;
            }
            let cache_key = module_cache_key(&key.0, key.1.as_deref());
            if self.cur_realm.modules.contains_key(&cache_key)
                || self.cur_realm.module_eval_errors.contains_key(&cache_key)
            {
                continue;
            }
            let req_res = match self.module_loader.as_ref() {
                Some(loader) => loader.request(&key.0, key.1.as_deref()),
                None => Err(EcmaError::TypeError(format!(
                    "No ModuleLoader registered to load '{}'",
                    key.0
                ))),
            };
            match req_res {
                Ok(ModuleSource::Ready(source)) => {
                    self.cancelled_module_requests.remove(&key);
                    if let Some(deps) = self.insert_loaded_node(&key, Arc::from(source)) {
                        for dep in deps.into_iter().rev() {
                            stack.push(dep);
                        }
                    }
                }
                Ok(ModuleSource::ReadyShared(source)) => {
                    self.cancelled_module_requests.remove(&key);
                    if let Some(deps) = self.insert_loaded_node(&key, source) {
                        for dep in deps.into_iter().rev() {
                            stack.push(dep);
                        }
                    }
                }
                Ok(ModuleSource::Pending) => {
                    self.cancelled_module_requests.remove(&key);
                    self.cur_realm.pending_modules.nodes.insert(
                        key,
                        PendingNode {
                            state: PendingNodeState::Pending,
                            deps: Vec::new(),
                        },
                    );
                }
                Err(err) => {
                    let js_val = self.error_to_js_value(&err).ok();
                    self.cur_realm.pending_modules.nodes.insert(
                        key,
                        PendingNode {
                            state: PendingNodeState::Failed { err, js_val },
                            deps: Vec::new(),
                        },
                    );
                }
            }
        }
    }

    /// Parses `source` for `key`, inserts it as `Loaded` (or `Failed` on parse/resolve error),
    /// and returns its resolved static dependencies in source order when `Loaded`.
    fn insert_loaded_node(&mut self, key: &ModuleKey, source: Arc<str>) -> Option<Vec<ModuleKey>> {
        if key.1.as_deref() == Some("json") {
            if let Err(err) = crate::builtins::parse_json_str(self, &source) {
                let js_val = self
                    .pending_exception
                    .take()
                    .or_else(|| self.error_to_js_value(&err).ok());
                self.cur_realm.pending_modules.nodes.insert(
                    key.clone(),
                    PendingNode {
                        state: PendingNodeState::Failed { err, js_val },
                        deps: Vec::new(),
                    },
                );
                return None;
            }
            self.cur_realm.pending_modules.nodes.insert(
                key.clone(),
                PendingNode {
                    state: PendingNodeState::Loaded { source, meta: None },
                    deps: Vec::new(),
                },
            );
            return None;
        }
        if key.1.as_deref() == Some("text") {
            self.cur_realm.pending_modules.nodes.insert(
                key.clone(),
                PendingNode {
                    state: PendingNodeState::Loaded { source, meta: None },
                    deps: Vec::new(),
                },
            );
            return None;
        }
        let meta = match self.get_or_cache_module_meta_shared(&source, &key.0, key.1.as_deref()) {
            Ok(meta) => meta,
            Err((_, err)) => {
                let js_val = self
                    .pending_exception
                    .take()
                    .or_else(|| self.error_to_js_value(&err).ok());
                self.cur_realm.pending_modules.nodes.insert(
                    key.clone(),
                    PendingNode {
                        state: PendingNodeState::Failed { err, js_val },
                        deps: Vec::new(),
                    },
                );
                return None;
            }
        };

        let mut deps: Vec<ModuleKey> = Vec::new();
        for entry in &meta.dep_order {
            let (spec, imp_type): (&str, Option<&str>) = match *entry {
                ModuleDepOrder::Import(idx) => {
                    let imp = &meta.imports[idx];
                    if imp.source_phase {
                        continue;
                    }
                    (&imp.source, imp.import_type.as_deref())
                }
                ModuleDepOrder::Reexport(idx) => match &meta.reexports[idx] {
                    ModuleReexportMeta::Named {
                        source: src,
                        import_type,
                        ..
                    }
                    | ModuleReexportMeta::All {
                        source: src,
                        import_type,
                        ..
                    } => (src, import_type.as_deref()),
                },
            };
            let resolved_res = match self.module_loader.as_ref() {
                Some(loader) => loader.resolve(spec, &key.0),
                None => Err(EcmaError::TypeError(format!(
                    "No ModuleLoader registered to resolve '{spec}'"
                ))),
            };
            match resolved_res {
                Ok(child_url) => {
                    deps.push((child_url, imp_type.map(str::to_owned)));
                }
                Err(err) => {
                    let js_val = self
                        .pending_exception
                        .take()
                        .or_else(|| self.error_to_js_value(&err).ok());
                    self.cur_realm.pending_modules.nodes.insert(
                        key.clone(),
                        PendingNode {
                            state: PendingNodeState::Failed { err, js_val },
                            deps: Vec::new(),
                        },
                    );
                    return None;
                }
            }
        }

        // Insert before requesting deps so cycles terminate immediately.
        let deps_to_request = deps.clone();
        self.cur_realm.pending_modules.nodes.insert(
            key.clone(),
            PendingNode {
                state: PendingNodeState::Loaded {
                    source,
                    meta: Some(meta),
                },
                deps,
            },
        );
        Some(deps_to_request)
    }

    /// Advances all waiters in FIFO call order, settling any whose `failed` is set or whose
    /// `missing_count` has reached 0, then prunes nodes only if at least one waiter settled.
    fn advance_pending_modules(&mut self) -> EcmaResult<()> {
        let has_settled_candidate = self
            .cur_realm
            .pending_modules
            .waiters
            .iter()
            .any(|w| w.failed.is_some() || w.missing_count == 0);
        if !has_settled_candidate {
            return Ok(());
        }

        let waiters = std::mem::take(&mut self.cur_realm.pending_modules.waiters);
        let mut remaining: Vec<PendingImport> = Vec::new();
        let mut timeout_err: Option<EcmaError> = None;
        let mut settled_any = false;

        for waiter in waiters {
            if timeout_err.is_some() {
                remaining.push(waiter);
                continue;
            }
            if let Some((err, js_val)) = &waiter.failed {
                settled_any = true;
                let reason = (*js_val)
                    .or_else(|| self.error_to_js_value(err).ok())
                    .unwrap_or_else(JsValue::undefined);
                self.queue_settle_promise(waiter.promise, reason, false);
            } else if waiter.missing_count == 0 {
                settled_any = true;
                if let Err(err) = self.settle_ready_waiter(&waiter) {
                    if matches!(err, EcmaError::Timeout) {
                        timeout_err = Some(err);
                    } else {
                        let reason = self
                            .pending_exception
                            .take()
                            .or_else(|| self.error_to_js_value(&err).ok())
                            .unwrap_or_else(JsValue::undefined);
                        self.queue_settle_promise(waiter.promise, reason, false);
                    }
                }
            } else {
                remaining.push(waiter);
            }
        }

        remaining.append(&mut self.cur_realm.pending_modules.waiters);
        self.cur_realm.pending_modules.waiters = remaining;
        self.cur_realm.pending_modules.rebuild_waiter_positions();
        if settled_any {
            self.prune_pending_nodes();
        }
        if let Some(err) = timeout_err {
            return Err(err);
        }
        Ok(())
    }

    /// Drops loaded/failed nodes no longer reachable from any remaining waiter so load/parse
    /// errors are never cached. Any orphaned `Pending` node is recorded in
    /// `cancelled_module_requests` so a late `finish_module_load` returns `Ok(())`.
    fn prune_pending_nodes(&mut self) {
        if self.cur_realm.pending_modules.waiters.is_empty() {
            let mut orphaned_pending = Vec::new();
            for (key, node) in self.cur_realm.pending_modules.nodes.drain() {
                if matches!(node.state, PendingNodeState::Pending) {
                    orphaned_pending.push(key);
                }
            }
            self.cur_realm.pending_modules.node_waiters.clear();
            self.cancelled_module_requests.extend(orphaned_pending);
            return;
        }
        let mut reachable: FxHashSet<ModuleKey> = FxHashSet::default();
        let mut stack: Vec<ModuleKey> = self
            .cur_realm
            .pending_modules
            .waiters
            .iter()
            .map(|w| w.root.clone())
            .collect();
        while let Some(key) = stack.pop() {
            if !reachable.insert(key.clone()) {
                continue;
            }
            if let Some(node) = self.cur_realm.pending_modules.nodes.get(&key) {
                for dep in &node.deps {
                    if !reachable.contains(dep) {
                        stack.push(dep.clone());
                    }
                }
            }
        }
        let mut orphaned_pending = Vec::new();
        self.cur_realm.pending_modules.nodes.retain(|key, node| {
            if reachable.contains(key) {
                true
            } else {
                if matches!(node.state, PendingNodeState::Pending) {
                    orphaned_pending.push(key.clone());
                }
                false
            }
        });
        let active_ids: FxHashSet<u64> = self
            .cur_realm
            .pending_modules
            .waiters
            .iter()
            .map(|w| w.id)
            .collect();
        let nodes = &self.cur_realm.pending_modules.nodes;
        self.cur_realm
            .pending_modules
            .node_waiters
            .retain(|key, ids| {
                if !nodes.contains_key(key) {
                    return false;
                }
                ids.retain(|id| active_ids.contains(id));
                !ids.is_empty()
            });
        self.cancelled_module_requests.extend(orphaned_pending);
    }

    /// Evaluates a waiter whose reachable static graph is completely loaded.
    fn settle_ready_waiter(&mut self, waiter: &PendingImport) -> EcmaResult<()> {
        let resolved = &waiter.root.0;
        let import_type = waiter.root.1.as_deref();
        let cache_key = module_cache_key(resolved, import_type);
        let root_mark = self.save_roots();
        self.push_root(JsValue::from_handle(waiter.promise));

        let res = (|| -> EcmaResult<()> {
            if waiter.phase == 2 {
                // import.defer: preserve loaded sources for the deferred graph before pruning
                // so later property access evaluates sync dependencies without re-requesting.
                self.save_deferred_sources(&waiter.root);
                let defer_key = format!("{cache_key}\0defer");
                let proxy_h =
                    if let Some(existing) = self.cur_realm.modules.get(&defer_key).copied() {
                        existing
                    } else {
                        let source = match self.get_loaded_source(resolved, import_type) {
                            Some(s) => s,
                            None => self.request_module_source_sync(resolved, import_type)?,
                        };
                        self.register_and_alloc_deferred_module(resolved, &source, import_type)
                            .map_err(|(_, e)| e)?
                    };
                if import_type.is_none() {
                    let mut seen = HashSet::new();
                    let mut async_deps = Vec::new();
                    self.gather_async_transitive_deps_inner(
                        resolved,
                        &mut seen,
                        &mut async_deps,
                        true,
                    )?;
                    let mut eval_caps: Vec<Handle> = Vec::new();
                    for (dep_url, dep_src) in async_deps {
                        let dep_key = module_cache_key(&dep_url, None);
                        if let Some((err, exc_val)) = self.get_module_eval_error(&dep_key) {
                            if let Some(v) = exc_val {
                                self.pending_exception = Some(v);
                            }
                            return Err(err);
                        }
                        if self.cur_realm.modules.contains_key(&dep_key) {
                            if let Some(cap) = self.get_or_alloc_cycle_capability(&dep_key)? {
                                eval_caps.push(cap);
                            }
                            continue;
                        }
                        self.link_module_graph_inner(&dep_url, &dep_src, Some(&dep_src), None)
                            .map_err(|(_, e)| e)?;
                        if let Some(cap) =
                            self.evaluate_module_graph(&dep_key).map_err(|(_, e)| e)?
                        {
                            eval_caps.push(cap);
                        }
                    }
                    if !eval_caps.is_empty() {
                        self.attach_eval_capabilities_waiter(waiter.promise, proxy_h, eval_caps)?;
                        return Ok(());
                    }
                }
                self.queue_settle_promise(waiter.promise, JsValue::from_handle(proxy_h), true);
                return Ok(());
            }

            // Normal import (phase == 0) or source phase import (phase == 1).
            if waiter.phase == 1 {
                return Err(EcmaError::SyntaxError(
                    "Source phase import is not available for Source Text Modules".into(),
                ));
            }
            if let Some((err, exc_val)) = self.get_module_eval_error(&cache_key) {
                if let Some(v) = exc_val {
                    self.pending_exception = Some(v);
                }
                return Err(err);
            }
            let (raw_ns, eval_cap) =
                if let Some(existing) = self.cur_realm.modules.get(&cache_key).copied() {
                    let cap = self.get_or_alloc_cycle_capability(&cache_key)?;
                    (existing, cap)
                } else {
                    let source = match self.get_loaded_source(resolved, import_type) {
                        Some(s) => s,
                        None => self.request_module_source_sync(resolved, import_type)?,
                    };
                    self.link_module_graph_inner(resolved, &source, Some(&source), import_type)
                        .map_err(|(_, e)| e)?;
                    let cap = self.evaluate_module_graph(&cache_key).map_err(|(_, e)| e)?;
                    let ns = self
                        .cur_realm
                        .modules
                        .get(&cache_key)
                        .copied()
                        .ok_or_else(|| {
                            EcmaError::TypeError(format!(
                                "Module '{resolved}' failed to initialize namespace"
                            ))
                        })?;
                    (ns, cap)
                };

            let ns_proxy = self.get_or_alloc_module_namespace(&cache_key, raw_ns)?;
            if let Some(cap) = eval_cap {
                self.attach_eval_capability_waiter(waiter.promise, ns_proxy, cap)?;
            } else {
                self.queue_settle_promise(waiter.promise, JsValue::from_handle(ns_proxy), true);
            }
            Ok(())
        })();

        self.restore_roots(root_mark);
        res
    }

    /// Resolves, loads, and evaluates a module `specifier` relative to `referrer`.
    #[allow(dead_code)]
    pub(crate) fn eval_module_specifier(
        &mut self,
        specifier: &str,
        referrer: &str,
        import_type: Option<&str>,
    ) -> EcmaResult<Handle> {
        let resolved = {
            let Some(loader) = self.module_loader.as_ref() else {
                return Err(EcmaError::TypeError(format!(
                    "No ModuleLoader registered to resolve '{specifier}'"
                )));
            };
            loader.resolve(specifier, referrer)?
        };
        let cache_key = module_cache_key(&resolved, import_type);
        let raw_ns = if let Some(existing) = self.cur_realm.modules.get(&cache_key).copied() {
            existing
        } else {
            let source = match self.get_loaded_source(&resolved, import_type) {
                Some(s) => s,
                None => self.request_module_source_sync(&resolved, import_type)?,
            };
            self.link_module_graph_inner(&resolved, &source, Some(&source), import_type)
                .map_err(|(_, e)| e)?;
            let _ = self.evaluate_module_graph(&cache_key).map_err(|(_, e)| e)?;
            self.cur_realm
                .modules
                .get(&cache_key)
                .copied()
                .ok_or_else(|| {
                    EcmaError::TypeError(format!(
                        "Module '{resolved}' failed to initialize namespace"
                    ))
                })?
        };
        self.get_or_alloc_module_namespace(&cache_key, raw_ns)
    }

    /// Resolves and defers a module `specifier` relative to `referrer` (`import.defer`).
    ///
    /// Per ECMA-262 `ContinueDynamicImport`, any transitive dependencies that contain
    /// top-level `await` (and their synchronous dependencies) are evaluated eagerly,
    /// while the deferred module itself remains unevaluated until first access.
    #[allow(dead_code)]
    pub(crate) fn defer_module_specifier(
        &mut self,
        specifier: &str,
        referrer: &str,
        import_type: Option<&str>,
    ) -> EcmaResult<Handle> {
        let (resolved, proxy_h) = self
            .resolve_and_defer_module(specifier, referrer, import_type, false)
            .map_err(|(_, e)| e)?;
        if import_type.is_none() {
            let mut seen = HashSet::new();
            let mut async_deps = Vec::new();
            self.gather_async_transitive_deps_inner(&resolved, &mut seen, &mut async_deps, false)?;
            for (dep_url, dep_src) in async_deps {
                let dep_key = module_cache_key(&dep_url, None);
                if self.cur_realm.modules.contains_key(&dep_key) {
                    continue;
                }
                self.link_module_graph_inner(&dep_url, &dep_src, Some(&dep_src), None)
                    .map_err(|(_, e)| e)?;
                let _ = self.evaluate_module_graph(&dep_key).map_err(|(_, e)| e)?;
            }
        }
        Ok(proxy_h)
    }

    fn get_or_cache_module_meta_shared(
        &mut self,
        source: &Arc<str>,
        url: &str,
        import_type: Option<&str>,
    ) -> Result<Arc<ModuleStaticMeta>, (EvalPhase, EcmaError)> {
        if let Some(meta) = self.script_cache.get_module_meta(source, import_type) {
            return Ok(meta);
        }
        let (_, meta, _) = self.compile_and_cache_module(source, Some(source), url, import_type)?;
        Ok(meta)
    }

    fn compile_and_cache_module(
        &mut self,
        source: &str,
        shared_source: Option<&Arc<str>>,
        url: &str,
        import_type: Option<&str>,
    ) -> CompiledModuleResult {
        self.stats.script_cache_misses = self.stats.script_cache_misses.saturating_add(1);
        let program = Parser::parse_module_source(source).map_err(|e| (EvalPhase::Parse, e))?;
        let meta = Arc::new(collect_module_static_meta(&program));
        let src_arc: Arc<str> = shared_source
            .map(Arc::clone)
            .unwrap_or_else(|| Arc::from(source));
        let (mut protos, entry_id) = Compiler::compile_module(
            &program,
            meta.imported_bindings.clone(),
            meta.exported_bindings.clone(),
            Some(Arc::clone(&src_arc)),
        )
        .map_err(|e| (EvalPhase::Parse, e))?;
        crate::bytecode::FunctionProto::attach_source_arc(&mut protos, &src_arc);
        crate::bytecode::FunctionProto::attach_origin(
            &mut protos,
            &Arc::new(crate::bytecode::ScriptOrigin::new(url)),
        );
        let count = protos.len();
        let remap = self.rebase_and_load_protos_with_map(&mut protos);
        let entry_pid = remap.map(entry_id);
        let proto_ids = remap.into_proto_ids(count);
        if self.script_cache_cap() > 0 {
            if let Some(shared) = shared_source {
                self.script_cache.insert_module_shared(
                    Arc::clone(shared),
                    import_type,
                    entry_pid,
                    proto_ids.clone(),
                    Arc::clone(&meta),
                );
            } else {
                self.script_cache.insert_module(
                    source,
                    import_type,
                    entry_pid,
                    proto_ids.clone(),
                    Arc::clone(&meta),
                );
            }
            self.sync_script_cache_bytes();
            self.evict_script_cache_over_cap();
        }
        Ok((entry_pid, meta, proto_ids))
    }

    fn get_or_compile_module_cached_inner(
        &mut self,
        source: &str,
        shared_source: Option<&Arc<str>>,
        url: &str,
        import_type: Option<&str>,
    ) -> Result<(u32, Arc<ModuleStaticMeta>), (EvalPhase, EcmaError)> {
        if let Some((entry_pid, meta, _proto_ids)) =
            self.script_cache.get_and_touch_module(source, import_type)
        {
            self.stats.script_cache_hits = self.stats.script_cache_hits.saturating_add(1);
            return Ok((entry_pid, meta));
        }
        let (entry_pid, meta, _) =
            self.compile_and_cache_module(source, shared_source, url, import_type)?;
        Ok((entry_pid, meta))
    }

    fn gather_async_transitive_deps_inner(
        &mut self,
        resolved: &str,
        seen: &mut HashSet<String>,
        out: &mut Vec<(String, Arc<str>)>,
        prefer_pending: bool,
    ) -> EcmaResult<()> {
        let mut stack: Vec<String> = vec![resolved.to_owned()];
        while let Some(cur_resolved) = stack.pop() {
            if !seen.insert(cur_resolved.clone()) {
                continue;
            }
            if self.cur_realm.modules.contains_key(&cur_resolved)
                || self.cur_realm.module_evaluating.contains(&cur_resolved)
                || self
                    .cur_realm
                    .module_records
                    .get(&cur_resolved)
                    .is_some_and(|r| {
                        matches!(
                            r.status,
                            ModuleEvalStatus::Evaluating
                                | ModuleEvalStatus::EvaluatingAsync
                                | ModuleEvalStatus::Evaluated
                        )
                    })
            {
                continue;
            }
            let source = if prefer_pending {
                match self.get_loaded_source(&cur_resolved, None) {
                    Some(s) => s,
                    None => {
                        if self.module_loader.is_none() {
                            continue;
                        }
                        self.request_module_source_sync(&cur_resolved, None)?
                    }
                }
            } else {
                if self.module_loader.is_none() {
                    continue;
                }
                self.request_module_source_sync(&cur_resolved, None)?
            };
            let meta = self
                .get_or_cache_module_meta_shared(&source, &cur_resolved, None)
                .map_err(|(_, e)| e)?;
            if meta.has_top_level_await {
                out.push((cur_resolved, source));
                continue;
            }
            let mut child_specs: Vec<String> = Vec::new();
            for entry in &meta.dep_order {
                match *entry {
                    ModuleDepOrder::Import(idx) => {
                        let imp = &meta.imports[idx];
                        if !imp.deferred && !imp.source_phase {
                            child_specs.push(imp.source.clone());
                        }
                    }
                    ModuleDepOrder::Reexport(idx) => match &meta.reexports[idx] {
                        ModuleReexportMeta::Named { source, .. }
                        | ModuleReexportMeta::All { source, .. } => {
                            child_specs.push(source.clone());
                        }
                    },
                }
            }
            for spec in child_specs.into_iter().rev() {
                let child_url = {
                    let Some(loader) = self.module_loader.as_ref() else {
                        break;
                    };
                    loader.resolve(&spec, &cur_resolved)?
                };
                stack.push(child_url);
            }
        }
        Ok(())
    }

    fn get_or_alloc_module_namespace(
        &mut self,
        resolved: &str,
        raw_ns: Handle,
    ) -> EcmaResult<Handle> {
        let ns_key = format!("{resolved}\0ns");
        if let Some(existing) = self.cur_realm.modules.get(&ns_key).copied() {
            return Ok(existing);
        }
        let proxy_h = self.alloc_module_namespace(resolved, raw_ns)?;
        self.cur_realm.modules.insert(ns_key, proxy_h);
        Ok(proxy_h)
    }

    fn alloc_module_namespace(&mut self, resolved: &str, raw_ns: Handle) -> EcmaResult<Handle> {
        let target_h = self.heap.alloc_object(None)?;
        let tag_sym = symbol_to_string_tag(self);
        let tag_key = tag_sym.map(|s| self.to_property_key(s).into_owned());

        let mut export_set: HashSet<String> = self
            .own_keys(JsValue::from_handle(raw_ns))
            .into_iter()
            .filter(|k| !Vm::is_symbol_key(k) && tag_key.as_deref() != Some(k.as_str()))
            .collect();
        for name in collect_module_export_names(&self.cur_realm.module_export_meta, resolved) {
            if !Vm::is_symbol_key(&name) && tag_key.as_deref() != Some(name.as_str()) {
                export_set.insert(name);
            }
        }
        let mut export_keys: Vec<String> = export_set.iter().cloned().collect();
        export_keys.sort_by(|a, b| a.encode_utf16().cmp(b.encode_utf16()));

        for key in &export_keys {
            let val = self
                .get_property(JsValue::from_handle(raw_ns), key)
                .unwrap_or_else(|_| JsValue::undefined());
            let desc = PropertyDescriptor::data(PropertyAttributes::new(true, true, false));
            let _ = self
                .heap
                .define_property(target_h, key, val, desc, &mut self.shapes)?;
        }
        if let Some(tk) = &tag_key {
            let tag_val = self.heap.alloc_string("Module")?;
            let desc = PropertyDescriptor::data(PropertyAttributes::new(false, false, false));
            let _ = self
                .heap
                .define_property(target_h, tk, tag_val, desc, &mut self.shapes)?;
        }
        self.heap.prevent_extensions(target_h);

        let handler_h = self.heap.alloc_object(self.cur_realm.object_proto)?;
        let roots_ns = [JsValue::from_handle(target_h), JsValue::from_handle(raw_ns)];

        // get trap
        {
            let tk = tag_key.clone();
            let es = export_set.clone();
            let f = self.alloc_host_method_rooted(
                Box::new(move |vm, _this, args| {
                    let key = args.get(1).copied().unwrap_or_else(JsValue::undefined);
                    let key_str = vm.to_property_key(key).into_owned();
                    if Vm::is_symbol_key(&key_str) {
                        if tk.as_deref() == Some(key_str.as_str()) {
                            return vm.heap.alloc_string("Module");
                        }
                        return Ok(JsValue::undefined());
                    }
                    if !es.contains(&key_str) {
                        return Ok(JsValue::undefined());
                    }
                    if vm
                        .heap
                        .get_own_property(raw_ns, &key_str, &vm.shapes)
                        .is_none()
                    {
                        return Err(EcmaError::ReferenceError(format!(
                            "Cannot access '{key_str}' before initialization"
                        )));
                    }
                    vm.get_property(JsValue::from_handle(raw_ns), &key_str)
                }),
                &roots_ns,
            )?;
            let _ = self
                .heap
                .set_property(handler_h, "get", f, &mut self.shapes)?;
        }

        // has trap
        {
            let tk = tag_key.clone();
            let es = export_set.clone();
            let f = self.alloc_host_method_rooted(
                Box::new(move |vm, _this, args| {
                    let key = args.get(1).copied().unwrap_or_else(JsValue::undefined);
                    let key_str = vm.to_property_key(key).into_owned();
                    if Vm::is_symbol_key(&key_str) {
                        return Ok(JsValue::from_bool(tk.as_deref() == Some(key_str.as_str())));
                    }
                    Ok(JsValue::from_bool(es.contains(&key_str)))
                }),
                &roots_ns,
            )?;
            let _ = self
                .heap
                .set_property(handler_h, "has", f, &mut self.shapes)?;
        }

        // getOwnPropertyDescriptor trap
        {
            let tk = tag_key.clone();
            let es = export_set.clone();
            let f = self.alloc_host_method_rooted(
                Box::new(move |vm, _this, args| {
                    let key = args.get(1).copied().unwrap_or_else(JsValue::undefined);
                    let key_str = vm.to_property_key(key).into_owned();
                    if Vm::is_symbol_key(&key_str) {
                        if tk.as_deref() == Some(key_str.as_str()) {
                            let val = vm.heap.alloc_string("Module")?;
                            return make_data_desc_obj(vm, val, false, false, false);
                        }
                        return Ok(JsValue::undefined());
                    }
                    if !es.contains(&key_str) {
                        return Ok(JsValue::undefined());
                    }
                    let val = vm.get_property(JsValue::from_handle(raw_ns), &key_str)?;
                    make_data_desc_obj(vm, val, true, true, false)
                }),
                &roots_ns,
            )?;
            let _ = self.heap.set_property(
                handler_h,
                "getOwnPropertyDescriptor",
                f,
                &mut self.shapes,
            )?;
        }

        // ownKeys trap
        {
            let ek = export_keys;
            let roots: Vec<JsValue> = tag_sym.into_iter().collect();
            let f = self.alloc_host_method_rooted(
                Box::new(move |vm, _this, _args| {
                    let mut vals = Vec::with_capacity(ek.len() + 1);
                    for k in &ek {
                        vals.push(vm.heap.alloc_string(k)?);
                    }
                    if let Some(sym) = tag_sym {
                        vals.push(sym);
                    }
                    let arr = vm.heap.alloc_array(vals)?;
                    Ok(JsValue::from_handle(arr))
                }),
                &roots,
            )?;
            let _ = self
                .heap
                .set_property(handler_h, "ownKeys", f, &mut self.shapes)?;
        }

        // set trap
        {
            let f = self.alloc_host_method_rooted(
                Box::new(move |_vm, _this, _args| Ok(JsValue::from_bool(false))),
                &[],
            )?;
            let _ = self
                .heap
                .set_property(handler_h, "set", f, &mut self.shapes)?;
        }

        // defineProperty trap (ECMA-262 10.4.6.6)
        {
            let tk = tag_key.clone();
            let es = export_set.clone();
            let f = self.alloc_host_method_rooted(
                Box::new(move |vm, _this, args| {
                    let key = args.get(1).copied().unwrap_or_else(JsValue::undefined);
                    let desc = args.get(2).copied().unwrap_or_else(JsValue::undefined);
                    let key_str = vm.to_property_key(key).into_owned();
                    let is_sym = Vm::is_symbol_key(&key_str);
                    let is_tag = is_sym && tk.as_deref() == Some(key_str.as_str());
                    let is_export = !is_sym && es.contains(&key_str);
                    if !is_tag && !is_export {
                        return Ok(JsValue::from_bool(false));
                    }
                    if desc_prop_if_present(vm, desc, "get")?.is_some()
                        || desc_prop_if_present(vm, desc, "set")?.is_some()
                    {
                        return Ok(JsValue::from_bool(false));
                    }
                    if let Some(cfg) = desc_prop_if_present(vm, desc, "configurable")?
                        && vm.is_truthy(cfg)
                    {
                        return Ok(JsValue::from_bool(false));
                    }
                    if is_tag {
                        if let Some(en) = desc_prop_if_present(vm, desc, "enumerable")?
                            && vm.is_truthy(en)
                        {
                            return Ok(JsValue::from_bool(false));
                        }
                        if let Some(wr) = desc_prop_if_present(vm, desc, "writable")?
                            && vm.is_truthy(wr)
                        {
                            return Ok(JsValue::from_bool(false));
                        }
                        if let Some(val) = desc_prop_if_present(vm, desc, "value")? {
                            let cur = vm.heap.alloc_string("Module")?;
                            if !ns_same_value(vm, val, cur) {
                                return Ok(JsValue::from_bool(false));
                            }
                        }
                        return Ok(JsValue::from_bool(true));
                    }
                    if let Some(en) = desc_prop_if_present(vm, desc, "enumerable")?
                        && !vm.is_truthy(en)
                    {
                        return Ok(JsValue::from_bool(false));
                    }
                    if let Some(wr) = desc_prop_if_present(vm, desc, "writable")?
                        && !vm.is_truthy(wr)
                    {
                        return Ok(JsValue::from_bool(false));
                    }
                    if let Some(val) = desc_prop_if_present(vm, desc, "value")? {
                        let cur = vm.get_property(JsValue::from_handle(raw_ns), &key_str)?;
                        if !ns_same_value(vm, val, cur) {
                            return Ok(JsValue::from_bool(false));
                        }
                    }
                    Ok(JsValue::from_bool(true))
                }),
                &roots_ns,
            )?;
            let _ = self
                .heap
                .set_property(handler_h, "defineProperty", f, &mut self.shapes)?;
        }

        // deleteProperty trap
        {
            let tk = tag_key;
            let es = export_set;
            let f = self.alloc_host_method_rooted(
                Box::new(move |vm, _this, args| {
                    let key = args.get(1).copied().unwrap_or_else(JsValue::undefined);
                    let key_str = vm.to_property_key(key).into_owned();
                    if Vm::is_symbol_key(&key_str) {
                        return Ok(JsValue::from_bool(tk.as_deref() != Some(key_str.as_str())));
                    }
                    Ok(JsValue::from_bool(!es.contains(&key_str)))
                }),
                &[],
            )?;
            let _ = self
                .heap
                .set_property(handler_h, "deleteProperty", f, &mut self.shapes)?;
        }

        // setPrototypeOf trap
        {
            let f = self.alloc_host_method_rooted(
                Box::new(move |_vm, _this, args| {
                    let proto = args.get(1).copied().unwrap_or_else(JsValue::undefined);
                    Ok(JsValue::from_bool(proto.is_null()))
                }),
                &[],
            )?;
            let _ = self
                .heap
                .set_property(handler_h, "setPrototypeOf", f, &mut self.shapes)?;
        }

        self.heap.alloc(HeapObject::Proxy(JsProxy {
            target: JsValue::from_handle(target_h),
            handler: JsValue::from_handle(handler_h),
            revoked: false,
            callable: false,
            private_bag: None,
        }))
    }

    fn resolve_and_defer_module(
        &mut self,
        specifier: &str,
        referrer: &str,
        import_type: Option<&str>,
        _prefer_pending: bool,
    ) -> Result<(String, Handle), (EvalPhase, EcmaError)> {
        let resolved = {
            let Some(loader) = self.module_loader.as_ref() else {
                return Err((
                    EvalPhase::Resolution,
                    EcmaError::TypeError(format!(
                        "No ModuleLoader registered to resolve '{specifier}'"
                    )),
                ));
            };
            loader
                .resolve(specifier, referrer)
                .map_err(|e| (EvalPhase::Resolution, e))?
        };
        let cache_key = module_cache_key(&resolved, import_type);
        let defer_key = format!("{cache_key}\0defer");
        if let Some(existing) = self.cur_realm.modules.get(&defer_key).copied() {
            return Ok((resolved, existing));
        }
        let source = if let Some(loaded) = self.get_loaded_source(&resolved, import_type) {
            loaded
        } else {
            self.request_module_source_sync(&resolved, import_type)
                .map_err(|e| (EvalPhase::Resolution, e))?
        };
        let proxy_h = self.register_and_alloc_deferred_module(&resolved, &source, import_type)?;
        Ok((resolved, proxy_h))
    }

    fn register_and_alloc_deferred_module(
        &mut self,
        resolved: &str,
        source: &Arc<str>,
        import_type: Option<&str>,
    ) -> Result<Handle, (EvalPhase, EcmaError)> {
        let cache_key = module_cache_key(resolved, import_type);
        let defer_key = format!("{cache_key}\0defer");
        if import_type == Some("json") {
            let _ = crate::builtins::parse_json_str(self, source)
                .map_err(|e| (EvalPhase::Resolution, e))?;
            let mut meta = ModuleExportMeta::default();
            meta.local_exports
                .insert("default".into(), "default".into());
            self.cur_realm
                .module_export_meta
                .insert(cache_key.clone(), meta);
        } else if import_type == Some("text") {
            let mut meta = ModuleExportMeta::default();
            meta.local_exports
                .insert("default".into(), "default".into());
            self.cur_realm
                .module_export_meta
                .insert(cache_key.clone(), meta);
        } else {
            let meta = self
                .get_or_cache_module_meta_shared(source, resolved, import_type)
                .map_err(|(_, e)| (EvalPhase::Resolution, e))?;
            self.register_module_meta(resolved, &cache_key, &meta);
        }
        let proxy_h = self
            .alloc_deferred_namespace(
                resolved.to_owned(),
                source.as_ref().to_owned(),
                import_type.map(str::to_owned),
            )
            .map_err(|e| (EvalPhase::Runtime, e))?;
        self.cur_realm.modules.insert(defer_key, proxy_h);
        Ok(proxy_h)
    }

    /// ECMA-262 `ReadyForSyncExecution(module, seen)` for deferred module namespaces.
    fn ready_for_sync_execution(
        &self,
        resolved: &str,
        import_type: Option<&str>,
        seen: &mut HashSet<String>,
    ) -> bool {
        let mut stack: Vec<(String, Option<String>)> =
            vec![(resolved.to_owned(), import_type.map(str::to_owned))];
        while let Some((cur_resolved, cur_type)) = stack.pop() {
            let cache_key = module_cache_key(&cur_resolved, cur_type.as_deref());
            if !seen.insert(cache_key.clone()) {
                continue;
            }
            if self.cur_realm.module_evaluating.contains(&cache_key) {
                return false;
            }
            if let Some(rec) = self.cur_realm.module_records.get(&cache_key) {
                match rec.status {
                    ModuleEvalStatus::Evaluating | ModuleEvalStatus::EvaluatingAsync => {
                        return false;
                    }
                    ModuleEvalStatus::Evaluated => continue,
                    ModuleEvalStatus::Unlinked | ModuleEvalStatus::Linked => {}
                }
            } else if self.cur_realm.modules.contains_key(&cache_key) {
                continue;
            }
            if cur_type.is_some() {
                continue;
            }
            let Some(loader) = self.module_loader.as_ref() else {
                continue;
            };
            let source = if let Some(loaded) = self.get_loaded_source(&cur_resolved, None) {
                loaded
            } else {
                match loader.request(&cur_resolved, None) {
                    Ok(ModuleSource::Ready(src)) => Arc::from(src),
                    Ok(ModuleSource::ReadyShared(src)) => src,
                    _ => continue,
                }
            };
            let Ok(program) = Parser::parse_module_source(&source) else {
                continue;
            };
            if has_top_level_await(&program.body) {
                return false;
            }
            for stmt in program.body.iter().rev() {
                match stmt {
                    Stmt::Import(imp) if !imp.deferred && !imp.source_phase => {
                        if let Ok(child_url) = loader.resolve(&imp.source, &cur_resolved) {
                            stack.push((child_url, imp.import_type.clone()));
                        }
                    }
                    Stmt::Export(exp) => match exp.as_ref() {
                        ExportDecl::Named {
                            source: Some(src), ..
                        }
                        | ExportDecl::All { source: src, .. } => {
                            if let Ok(child_url) = loader.resolve(src, &cur_resolved) {
                                stack.push((child_url, None));
                            }
                        }
                        _ => {}
                    },
                    _ => {}
                }
            }
        }
        true
    }

    fn ensure_deferred_module_evaluated(
        &mut self,
        resolved: &str,
        source: &str,
        import_type: Option<&str>,
    ) -> EcmaResult<Handle> {
        let cache_key = module_cache_key(resolved, import_type);
        if let Some((err, exc_val)) = self.get_module_eval_error(&cache_key) {
            if let Some(v) = exc_val {
                self.pending_exception = Some(v);
            }
            return Err(err);
        }
        let mut seen = HashSet::new();
        if !self.ready_for_sync_execution(resolved, import_type, &mut seen) {
            return Err(EcmaError::TypeError(format!(
                "Cannot access deferred module '{resolved}' while it is evaluating"
            )));
        }
        if let Some(existing) = self.cur_realm.modules.get(&cache_key).copied() {
            return Ok(existing);
        }
        self.link_module_graph(resolved, source, import_type)
            .map_err(|(_, e)| e)?;
        let _ = self.evaluate_module_graph(&cache_key).map_err(|(_, e)| e)?;
        self.cur_realm
            .modules
            .get(&cache_key)
            .copied()
            .ok_or_else(|| {
                EcmaError::TypeError(format!(
                    "Module '{resolved}' failed to initialize namespace"
                ))
            })
    }

    fn alloc_deferred_namespace(
        &mut self,
        resolved: String,
        source: String,
        import_type: Option<String>,
    ) -> EcmaResult<Handle> {
        let target_h = self.heap.alloc_object(None)?;
        let tag_sym = symbol_to_string_tag(self);
        let tag_key = tag_sym.map(|s| self.to_property_key(s).into_owned());

        let cache_key = module_cache_key(&resolved, import_type.as_deref());
        let export_set: HashSet<String> =
            collect_module_export_names(&self.cur_realm.module_export_meta, &cache_key)
                .into_iter()
                .filter(|k| !Vm::is_symbol_key(k) && tag_key.as_deref() != Some(k.as_str()))
                .collect();
        let mut export_keys: Vec<String> = export_set.iter().cloned().collect();
        export_keys.sort_by(|a, b| a.encode_utf16().cmp(b.encode_utf16()));

        for key in &export_keys {
            // `"then"` is symbol-like on deferred namespaces, so its `getOwnPropertyDescriptor`
            // trap returns `undefined`; keep it configurable on the proxy target to preserve
            // the non-configurable property invariant.
            let desc = PropertyDescriptor::data(PropertyAttributes::new(true, true, key == "then"));
            let _ = self.heap.define_property(
                target_h,
                key,
                JsValue::undefined(),
                desc,
                &mut self.shapes,
            )?;
        }
        if let Some(tk) = &tag_key {
            let tag_val = self.heap.alloc_string("Deferred Module")?;
            let desc = PropertyDescriptor::data(PropertyAttributes::new(false, false, false));
            let _ = self
                .heap
                .define_property(target_h, tk, tag_val, desc, &mut self.shapes)?;
        }
        self.heap.prevent_extensions(target_h);

        let handler_h = self.heap.alloc_object(self.cur_realm.object_proto)?;
        let target_root = [JsValue::from_handle(target_h)];

        // get trap
        {
            let r = resolved.clone();
            let s = source.clone();
            let it = import_type.clone();
            let es = export_set.clone();
            let f = self.alloc_host_method_rooted(
                Box::new(move |vm, _this, args| {
                    let key = args.get(1).copied().unwrap_or_else(JsValue::undefined);
                    let key_str = vm.to_property_key(key).into_owned();
                    if is_symbol_like_namespace_key(vm, key) {
                        return Ok(vm
                            .heap
                            .get_own_property(target_h, &key_str, &vm.shapes)
                            .unwrap_or_else(JsValue::undefined));
                    }
                    let real_ns = vm.ensure_deferred_module_evaluated(&r, &s, it.as_deref())?;
                    if !es.contains(&key_str) {
                        return Ok(JsValue::undefined());
                    }
                    vm.get_property(JsValue::from_handle(real_ns), &key_str)
                }),
                &target_root,
            )?;
            let _ = self
                .heap
                .set_property(handler_h, "get", f, &mut self.shapes)?;
        }

        // has trap
        {
            let r = resolved.clone();
            let s = source.clone();
            let it = import_type.clone();
            let es = export_set.clone();
            let f = self.alloc_host_method_rooted(
                Box::new(move |vm, _this, args| {
                    let key = args.get(1).copied().unwrap_or_else(JsValue::undefined);
                    let key_str = vm.to_property_key(key).into_owned();
                    if is_symbol_like_namespace_key(vm, key) {
                        return Ok(JsValue::from_bool(
                            vm.heap
                                .get_own_property(target_h, &key_str, &vm.shapes)
                                .is_some(),
                        ));
                    }
                    let _ = vm.ensure_deferred_module_evaluated(&r, &s, it.as_deref())?;
                    Ok(JsValue::from_bool(es.contains(&key_str)))
                }),
                &target_root,
            )?;
            let _ = self
                .heap
                .set_property(handler_h, "has", f, &mut self.shapes)?;
        }

        // getOwnPropertyDescriptor trap
        {
            let r = resolved.clone();
            let s = source.clone();
            let it = import_type.clone();
            let tk = tag_key.clone();
            let es = export_set.clone();
            let f = self.alloc_host_method_rooted(
                Box::new(move |vm, _this, args| {
                    let key = args.get(1).copied().unwrap_or_else(JsValue::undefined);
                    let key_str = vm.to_property_key(key).into_owned();
                    if is_symbol_like_namespace_key(vm, key) {
                        if tk.as_deref() == Some(key_str.as_str()) {
                            let val = vm.heap.alloc_string("Deferred Module")?;
                            return make_data_desc_obj(vm, val, false, false, false);
                        }
                        return Ok(JsValue::undefined());
                    }
                    let real_ns = vm.ensure_deferred_module_evaluated(&r, &s, it.as_deref())?;
                    if !es.contains(&key_str) {
                        return Ok(JsValue::undefined());
                    }
                    let val = vm.get_property(JsValue::from_handle(real_ns), &key_str)?;
                    make_data_desc_obj(vm, val, true, true, false)
                }),
                &target_root,
            )?;
            let _ = self.heap.set_property(
                handler_h,
                "getOwnPropertyDescriptor",
                f,
                &mut self.shapes,
            )?;
        }

        // ownKeys trap
        {
            let r = resolved.clone();
            let s = source.clone();
            let it = import_type.clone();
            let ek = export_keys;
            let roots: Vec<JsValue> = tag_sym.into_iter().collect();
            let f = self.alloc_host_method_rooted(
                Box::new(move |vm, _this, _args| {
                    let _ = vm.ensure_deferred_module_evaluated(&r, &s, it.as_deref())?;
                    let mut vals = Vec::with_capacity(ek.len() + 1);
                    for k in &ek {
                        vals.push(vm.heap.alloc_string(k)?);
                    }
                    if let Some(sym) = tag_sym {
                        vals.push(sym);
                    }
                    let arr = vm.heap.alloc_array(vals)?;
                    Ok(JsValue::from_handle(arr))
                }),
                &roots,
            )?;
            let _ = self
                .heap
                .set_property(handler_h, "ownKeys", f, &mut self.shapes)?;
        }

        // set trap (ECMA-262 import-defer: always returns false without evaluating)
        {
            let f = self.alloc_host_method_rooted(
                Box::new(move |_vm, _this, _args| Ok(JsValue::from_bool(false))),
                &[],
            )?;
            let _ = self
                .heap
                .set_property(handler_h, "set", f, &mut self.shapes)?;
        }

        // defineProperty trap
        {
            let r = resolved.clone();
            let s = source.clone();
            let it = import_type.clone();
            let f = self.alloc_host_method_rooted(
                Box::new(move |vm, _this, args| {
                    let key = args.get(1).copied().unwrap_or_else(JsValue::undefined);
                    if !is_symbol_like_namespace_key(vm, key) {
                        let _ = vm.ensure_deferred_module_evaluated(&r, &s, it.as_deref())?;
                    }
                    Ok(JsValue::from_bool(false))
                }),
                &[],
            )?;
            let _ = self
                .heap
                .set_property(handler_h, "defineProperty", f, &mut self.shapes)?;
        }

        // deleteProperty trap
        {
            let tk = tag_key;
            let es = export_set;
            let f = self.alloc_host_method_rooted(
                Box::new(move |vm, _this, args| {
                    let key = args.get(1).copied().unwrap_or_else(JsValue::undefined);
                    let key_str = vm.to_property_key(key).into_owned();
                    if is_symbol_like_namespace_key(vm, key) {
                        return Ok(JsValue::from_bool(tk.as_deref() != Some(key_str.as_str())));
                    }
                    let _ = vm.ensure_deferred_module_evaluated(
                        &resolved,
                        &source,
                        import_type.as_deref(),
                    )?;
                    Ok(JsValue::from_bool(!es.contains(&key_str)))
                }),
                &[],
            )?;
            let _ = self
                .heap
                .set_property(handler_h, "deleteProperty", f, &mut self.shapes)?;
        }

        // setPrototypeOf trap
        {
            let f = self.alloc_host_method_rooted(
                Box::new(move |_vm, _this, args| {
                    let proto = args.get(1).copied().unwrap_or_else(JsValue::undefined);
                    Ok(JsValue::from_bool(proto.is_null()))
                }),
                &[],
            )?;
            let _ = self
                .heap
                .set_property(handler_h, "setPrototypeOf", f, &mut self.shapes)?;
        }

        let private_bag = self.heap.alloc_object(self.cur_realm.object_proto)?;
        self.heap.prevent_extensions(private_bag);
        self.heap.alloc(HeapObject::Proxy(JsProxy {
            target: JsValue::from_handle(target_h),
            handler: JsValue::from_handle(handler_h),
            revoked: false,
            callable: false,
            private_bag: Some(private_bag),
        }))
    }

    /// Throws the rejection reason of a module body that failed after a top-level `await`.
    fn check_module_body(&mut self, body: Option<Handle>) -> EcmaResult<()> {
        let Some(promise) = body else {
            return Ok(());
        };
        let Some(crate::heap::PromiseState::Rejected(reason)) =
            self.heap.promise(promise).map(|p| p.state.clone())
        else {
            return Ok(());
        };
        self.unhandled_rejections.retain(|(h, _)| *h != promise);
        self.pending_exception = Some(reason);
        Err(EcmaError::Thrown(
            crate::builtins::format_error_object(self, reason)
                .unwrap_or_else(|| self.format_value(reason)),
        ))
    }

    /// Returns the cycle root's `top_level_capability` for an `EvaluatingAsync` module,
    /// allocating one on the cycle root if it does not yet exist.
    fn get_or_alloc_cycle_capability(&mut self, cache_key: &str) -> EcmaResult<Option<Handle>> {
        let Some((status, cycle_root)) = self
            .cur_realm
            .module_records
            .get(cache_key)
            .map(|r| (r.status, r.cycle_root.clone()))
        else {
            return Ok(None);
        };
        if status != ModuleEvalStatus::EvaluatingAsync {
            return Ok(None);
        }
        let root_key = cycle_root.unwrap_or_else(|| cache_key.to_owned());
        if let Some(cap) = self
            .cur_realm
            .module_records
            .get(&root_key)
            .and_then(|r| r.top_level_capability)
        {
            return Ok(Some(cap));
        }
        let cap = self.heap.alloc_promise()?;
        if let Some(root_rec) = self.cur_realm.module_records.get_mut(&root_key) {
            root_rec.top_level_capability = Some(cap);
        }
        Ok(Some(cap))
    }

    /// Attaches a waiter promise to a single evaluation capability promise.
    fn attach_eval_capability_waiter(
        &mut self,
        waiter_promise: Handle,
        ns_proxy: Handle,
        eval_cap: Handle,
    ) -> EcmaResult<()> {
        let roots = [
            JsValue::from_handle(waiter_promise),
            JsValue::from_handle(ns_proxy),
        ];
        let on_fulfilled = self.alloc_host_method_rooted(
            Box::new(move |vm, _this, _args| {
                vm.fulfill_promise(waiter_promise, JsValue::from_handle(ns_proxy));
                Ok(JsValue::undefined())
            }),
            &roots,
        )?;
        let on_rejected = self.alloc_host_method_rooted(
            Box::new(move |vm, _this, args| {
                let reason = args.first().copied().unwrap_or_else(JsValue::undefined);
                vm.reject_promise(waiter_promise, reason);
                Ok(JsValue::undefined())
            }),
            &[JsValue::from_handle(waiter_promise)],
        )?;
        let _ = self.promise_then(eval_cap, Some(on_fulfilled), Some(on_rejected))?;
        Ok(())
    }

    /// Attaches a waiter promise to multiple evaluation capability promises (e.g. `import defer`).
    fn attach_eval_capabilities_waiter(
        &mut self,
        waiter_promise: Handle,
        ns_proxy: Handle,
        eval_caps: Vec<Handle>,
    ) -> EcmaResult<()> {
        let remaining = Rc::new(Cell::new(eval_caps.len()));
        let rejected = Rc::new(Cell::new(false));
        let roots = [
            JsValue::from_handle(waiter_promise),
            JsValue::from_handle(ns_proxy),
        ];
        for eval_cap in eval_caps {
            let rem = Rc::clone(&remaining);
            let rej = Rc::clone(&rejected);
            let on_fulfilled = self.alloc_host_method_rooted(
                Box::new(move |vm, _this, _args| {
                    if rej.get() {
                        return Ok(JsValue::undefined());
                    }
                    let left = rem.get().saturating_sub(1);
                    rem.set(left);
                    if left == 0 {
                        vm.fulfill_promise(waiter_promise, JsValue::from_handle(ns_proxy));
                    }
                    Ok(JsValue::undefined())
                }),
                &roots,
            )?;
            let rej_flag = Rc::clone(&rejected);
            let on_rejected = self.alloc_host_method_rooted(
                Box::new(move |vm, _this, args| {
                    let reason = args.first().copied().unwrap_or_else(JsValue::undefined);
                    if !rej_flag.get() {
                        rej_flag.set(true);
                        vm.reject_promise(waiter_promise, reason);
                    }
                    Ok(JsValue::undefined())
                }),
                &[JsValue::from_handle(waiter_promise)],
            )?;
            let _ = self.promise_then(eval_cap, Some(on_fulfilled), Some(on_rejected))?;
        }
        Ok(())
    }

    /// Phase A (ECMA-262 §16.2.1.5.1 `Link`): iteratively discovers, compiles, registers
    /// metadata for, validates bindings of, and allocates module contexts for all reachable
    /// unlinked modules starting from `root_resolved`. Rolls back all newly added records on
    /// any link/syntax/resolution error so no module body runs and the error is never cached.
    #[allow(dead_code)]
    fn link_module_graph(
        &mut self,
        root_resolved: &str,
        root_source: &str,
        root_import_type: Option<&str>,
    ) -> Result<(), (EvalPhase, EcmaError)> {
        self.link_module_graph_inner(root_resolved, root_source, None, root_import_type)
    }

    fn link_module_graph_inner(
        &mut self,
        root_resolved: &str,
        root_source: &str,
        root_shared_source: Option<&Arc<str>>,
        root_import_type: Option<&str>,
    ) -> Result<(), (EvalPhase, EcmaError)> {
        struct LinkedJsNode {
            cache_key: String,
            resolved: String,
            entry_pid: u32,
            has_template: bool,
            meta: Arc<ModuleStaticMeta>,
            ns_handle: Handle,
            dep_keys: Vec<Option<String>>,
            eval_deps: Vec<String>,
            deferred_proxies: Vec<(usize, Handle)>,
        }

        let root_cache_key = module_cache_key(root_resolved, root_import_type);
        let mut newly_added: Vec<String> = Vec::new();
        let mut newly_linked_js: Vec<LinkedJsNode> = Vec::new();
        let mut discovered: FxHashSet<String> = FxHashSet::default();
        let mut stack: Vec<(String, Option<String>, Option<Arc<str>>)> = vec![(
            root_resolved.to_owned(),
            root_import_type.map(str::to_owned),
            root_shared_source.map(Arc::clone),
        )];

        let link_res: Result<(), (EvalPhase, EcmaError)> = (|| {
            // Pass 1: Iterative DFS discovery, compilation, and ModuleExportMeta registration.
            while let Some((resolved, import_type, known_source)) = stack.pop() {
                let cache_key = module_cache_key(&resolved, import_type.as_deref());
                if !discovered.insert(cache_key.clone()) {
                    continue;
                }
                if self.cur_realm.module_eval_errors.contains_key(&cache_key)
                    || self.cur_realm.modules.contains_key(&cache_key)
                {
                    continue;
                }
                let is_root = cache_key == root_cache_key;

                let ns_handle = self
                    .heap
                    .alloc_object(None)
                    .map_err(|e| (EvalPhase::Runtime, e))?;
                self.cur_realm.modules.insert(cache_key.clone(), ns_handle);
                newly_added.push(cache_key.clone());

                let root_borrowed = is_root && known_source.is_none();
                let owned_source: Option<Arc<str>> = if root_borrowed {
                    None
                } else if let Some(s) = known_source {
                    Some(s)
                } else if let Some(s) = self.get_loaded_source(&resolved, import_type.as_deref()) {
                    Some(s)
                } else {
                    Some(
                        self.request_module_source_sync(&resolved, import_type.as_deref())
                            .map_err(|e| (EvalPhase::Resolution, e))?,
                    )
                };
                let source: &str = owned_source.as_deref().unwrap_or(root_source);

                if import_type.as_deref() == Some("json") {
                    let parsed = crate::builtins::parse_json_str(self, source).map_err(|e| {
                        let phase = if is_root {
                            EvalPhase::Parse
                        } else {
                            EvalPhase::Resolution
                        };
                        (phase, e)
                    })?;
                    let _ = self
                        .heap
                        .set_property(ns_handle, "default", parsed, &mut self.shapes)
                        .map_err(|e| (EvalPhase::Runtime, e))?;
                    let mut meta = ModuleExportMeta::default();
                    meta.local_exports
                        .insert("default".into(), "default".into());
                    self.cur_realm
                        .module_export_meta
                        .insert(cache_key.clone(), meta);
                    self.cur_realm.module_records.insert(
                        cache_key,
                        ModuleEvalRecord {
                            status: ModuleEvalStatus::Evaluated,
                            resolved,
                            entry_pid: 0,
                            mod_ctx: None,
                            has_template: false,
                            has_tla: false,
                            deps: Vec::new(),
                            star_reexports: Vec::new(),
                            ns_handle,
                            dfs_index: 0,
                            dfs_ancestor_index: 0,
                            cycle_root: None,
                            pending_async_deps: 0,
                            async_eval_order: None,
                            async_parent_modules: Vec::new(),
                            top_level_capability: None,
                        },
                    );
                    continue;
                }
                if import_type.as_deref() == Some("text") {
                    let text_val = self
                        .heap
                        .alloc_string(source)
                        .map_err(|e| (EvalPhase::Runtime, e))?;
                    let _ = self
                        .heap
                        .set_property(ns_handle, "default", text_val, &mut self.shapes)
                        .map_err(|e| (EvalPhase::Runtime, e))?;
                    let mut meta = ModuleExportMeta::default();
                    meta.local_exports
                        .insert("default".into(), "default".into());
                    self.cur_realm
                        .module_export_meta
                        .insert(cache_key.clone(), meta);
                    self.cur_realm.module_records.insert(
                        cache_key,
                        ModuleEvalRecord {
                            status: ModuleEvalStatus::Evaluated,
                            resolved,
                            entry_pid: 0,
                            mod_ctx: None,
                            has_template: false,
                            has_tla: false,
                            deps: Vec::new(),
                            star_reexports: Vec::new(),
                            ns_handle,
                            dfs_index: 0,
                            dfs_ancestor_index: 0,
                            cycle_root: None,
                            pending_async_deps: 0,
                            async_eval_order: None,
                            async_parent_modules: Vec::new(),
                            top_level_capability: None,
                        },
                    );
                    continue;
                }

                let (entry_pid, meta) = self
                    .get_or_compile_module_cached_inner(
                        source,
                        owned_source.as_ref(),
                        &resolved,
                        import_type.as_deref(),
                    )
                    .map_err(|(phase, e)| {
                        let phase = if !is_root && phase == EvalPhase::Parse {
                            EvalPhase::Resolution
                        } else {
                            phase
                        };
                        (phase, e)
                    })?;
                self.register_module_meta(&resolved, &cache_key, &meta);
                let has_template = source.as_bytes().contains(&b'`');
                let has_tla = meta.has_top_level_await;

                self.cur_realm.module_records.insert(
                    cache_key.clone(),
                    ModuleEvalRecord {
                        status: ModuleEvalStatus::Unlinked,
                        resolved: resolved.clone(),
                        entry_pid,
                        mod_ctx: None,
                        has_template,
                        has_tla,
                        deps: Vec::new(),
                        star_reexports: Vec::new(),
                        ns_handle,
                        dfs_index: 0,
                        dfs_ancestor_index: 0,
                        cycle_root: None,
                        pending_async_deps: 0,
                        async_eval_order: None,
                        async_parent_modules: Vec::new(),
                        top_level_capability: None,
                    },
                );

                let mut dep_keys: Vec<Option<String>> = Vec::with_capacity(meta.dep_order.len());
                let mut eval_deps: Vec<String> = Vec::new();
                let mut deferred_proxies: Vec<(usize, Handle)> = Vec::new();
                let mut child_to_push: Vec<(String, Option<String>, Option<Arc<str>>)> = Vec::new();

                for entry in &meta.dep_order {
                    match *entry {
                        ModuleDepOrder::Import(idx) => {
                            let imp = &meta.imports[idx];
                            if imp.source_phase {
                                return Err((
                                    EvalPhase::Resolution,
                                    EcmaError::SyntaxError(format!(
                                        "Source phase import is not supported for module '{}'",
                                        imp.source
                                    )),
                                ));
                            }
                            if imp.deferred {
                                let (dep_resolved, dep_ns) = self.resolve_and_defer_module(
                                    &imp.source,
                                    &resolved,
                                    imp.import_type.as_deref(),
                                    true,
                                )?;
                                deferred_proxies.push((idx, dep_ns));
                                dep_keys.push(None);
                                if imp.import_type.is_none() {
                                    let mut seen = HashSet::new();
                                    let mut async_deps = Vec::new();
                                    self.gather_async_transitive_deps_inner(
                                        &dep_resolved,
                                        &mut seen,
                                        &mut async_deps,
                                        true,
                                    )
                                    .map_err(|e| (EvalPhase::Resolution, e))?;
                                    for (tla_url, tla_src) in async_deps {
                                        let tla_key = module_cache_key(&tla_url, None);
                                        eval_deps.push(tla_key);
                                        child_to_push.push((tla_url, None, Some(tla_src)));
                                    }
                                }
                                continue;
                            }
                            let child_url = {
                                let Some(loader) = self.module_loader.as_ref() else {
                                    return Err((
                                        EvalPhase::Resolution,
                                        EcmaError::TypeError(format!(
                                            "No ModuleLoader registered to resolve '{}'",
                                            imp.source
                                        )),
                                    ));
                                };
                                loader
                                    .resolve(&imp.source, &resolved)
                                    .map_err(|e| (EvalPhase::Resolution, e))?
                            };
                            let child_key =
                                module_cache_key(&child_url, imp.import_type.as_deref());
                            dep_keys.push(Some(child_key.clone()));
                            eval_deps.push(child_key);
                            child_to_push.push((child_url, imp.import_type.clone(), None));
                        }
                        ModuleDepOrder::Reexport(idx) => {
                            let (src, imp_type): (&str, Option<&str>) = match &meta.reexports[idx] {
                                ModuleReexportMeta::Named {
                                    source,
                                    import_type,
                                    ..
                                }
                                | ModuleReexportMeta::All {
                                    source,
                                    import_type,
                                    ..
                                } => (source, import_type.as_deref()),
                            };
                            let child_url = {
                                let Some(loader) = self.module_loader.as_ref() else {
                                    return Err((
                                        EvalPhase::Resolution,
                                        EcmaError::TypeError(format!(
                                            "No ModuleLoader registered to resolve '{src}'"
                                        )),
                                    ));
                                };
                                loader
                                    .resolve(src, &resolved)
                                    .map_err(|e| (EvalPhase::Resolution, e))?
                            };
                            let child_key = module_cache_key(&child_url, imp_type);
                            dep_keys.push(Some(child_key.clone()));
                            eval_deps.push(child_key);
                            child_to_push.push((child_url, imp_type.map(str::to_owned), None));
                        }
                    }
                }

                for child in child_to_push.into_iter().rev() {
                    stack.push(child);
                }

                newly_linked_js.push(LinkedJsNode {
                    cache_key,
                    resolved,
                    entry_pid,
                    has_template,
                    meta,
                    ns_handle,
                    dep_keys,
                    eval_deps,
                    deferred_proxies,
                });
            }

            // Pass 2: Validate all imported/re-exported bindings, create namespaces,
            // define re-export getters, allocate mod_ctx, and transition to Linked.
            for node in newly_linked_js {
                let mut raw_deps: Vec<Option<Handle>> = vec![None; node.meta.imports.len()];
                let mut proxy_deps: Vec<Option<Handle>> = vec![None; node.meta.imports.len()];
                for (idx, dep_ns) in node.deferred_proxies {
                    proxy_deps[idx] = Some(dep_ns);
                }
                let mut star_reexports: Vec<Handle> = Vec::new();

                for (entry, dep_key_opt) in node.meta.dep_order.iter().zip(node.dep_keys.iter()) {
                    let Some(dep_cache_key) = dep_key_opt.as_deref() else {
                        continue;
                    };
                    let Some(dep_ns) = self.cur_realm.modules.get(dep_cache_key).copied() else {
                        continue;
                    };
                    match *entry {
                        ModuleDepOrder::Import(idx) => {
                            let imp = &node.meta.imports[idx];
                            raw_deps[idx] = Some(dep_ns);
                            if imp.default_binding.is_some() {
                                resolve_export_checked(
                                    &self.cur_realm.module_export_meta,
                                    dep_cache_key,
                                    "default",
                                    &imp.source,
                                )?;
                            }
                            if imp.namespace_binding.is_some() {
                                let dep_ns_obj = self
                                    .get_or_alloc_module_namespace(dep_cache_key, dep_ns)
                                    .map_err(|e| (EvalPhase::Resolution, e))?;
                                proxy_deps[idx] = Some(dep_ns_obj);
                            }
                            for (_, imported) in &imp.named {
                                resolve_export_checked(
                                    &self.cur_realm.module_export_meta,
                                    dep_cache_key,
                                    imported,
                                    &imp.source,
                                )?;
                            }
                        }
                        ModuleDepOrder::Reexport(idx) => match &node.meta.reexports[idx] {
                            ModuleReexportMeta::Named { source, specs, .. } => {
                                for (local, exported) in specs {
                                    resolve_export_checked(
                                        &self.cur_realm.module_export_meta,
                                        &node.cache_key,
                                        exported,
                                        source,
                                    )?;
                                    self.define_reexport_getter(
                                        node.ns_handle,
                                        dep_ns,
                                        exported,
                                        local,
                                    )
                                    .map_err(|e| (EvalPhase::Resolution, e))?;
                                }
                            }
                            ModuleReexportMeta::All { namespace, .. } => {
                                if let Some(alias) = namespace {
                                    let dep_ns_obj = self
                                        .get_or_alloc_module_namespace(dep_cache_key, dep_ns)
                                        .map_err(|e| (EvalPhase::Resolution, e))?;
                                    let _ = self
                                        .heap
                                        .set_property(
                                            node.ns_handle,
                                            alias,
                                            JsValue::from_handle(dep_ns_obj),
                                            &mut self.shapes,
                                        )
                                        .map_err(|e| (EvalPhase::Resolution, e))?;
                                } else {
                                    star_reexports.push(dep_ns);
                                    let keys = self.own_keys(JsValue::from_handle(dep_ns));
                                    for key in keys {
                                        if key != "default"
                                            && !is_export_ambiguous(
                                                &self.cur_realm.module_export_meta,
                                                &node.cache_key,
                                                &key,
                                            )
                                        {
                                            self.define_reexport_getter(
                                                node.ns_handle,
                                                dep_ns,
                                                &key,
                                                &key,
                                            )
                                            .map_err(|e| (EvalPhase::Resolution, e))?;
                                        }
                                    }
                                }
                            }
                        },
                    }
                }

                let mut dep_handles = Vec::with_capacity(node.meta.dep_slots.len());
                for &(imp_idx, is_ns) in &node.meta.dep_slots {
                    let h = if is_ns {
                        proxy_deps[imp_idx].unwrap_or(node.ns_handle)
                    } else {
                        raw_deps[imp_idx].unwrap_or(node.ns_handle)
                    };
                    dep_handles.push(h);
                }

                let url_val = self
                    .heap
                    .alloc_string(&node.resolved)
                    .map_err(|e| (EvalPhase::Runtime, e))?;
                let mod_ctx = self
                    .heap
                    .alloc_context(None, 2 + dep_handles.len())
                    .map_err(|e| (EvalPhase::Runtime, e))?;
                let _ =
                    self.heap
                        .set_context_slot(mod_ctx, 0, JsValue::from_handle(node.ns_handle));
                let _ = self.heap.set_context_slot(mod_ctx, 1, url_val);
                for (i, h) in dep_handles.into_iter().enumerate() {
                    let _ = self.heap.set_context_slot(
                        mod_ctx,
                        (2 + i) as u16,
                        JsValue::from_handle(h),
                    );
                }

                if let Some(rec) = self.cur_realm.module_records.get_mut(&node.cache_key) {
                    rec.status = ModuleEvalStatus::Linked;
                    rec.entry_pid = node.entry_pid;
                    rec.mod_ctx = Some(mod_ctx);
                    rec.has_template = node.has_template;
                    rec.deps = node.eval_deps;
                    rec.star_reexports = star_reexports;
                }
            }
            Ok(())
        })();

        if link_res.is_err() {
            for ck in newly_added {
                self.cur_realm.module_records.remove(&ck);
                self.cur_realm.module_export_meta.remove(&ck);
                self.cur_realm.modules.remove(&ck);
                self.cur_realm.modules.remove(&format!("{ck}\0ns"));
            }
        }
        link_res
    }

    /// Phase B (ECMA-262 §16.2.1.5.2 `InnerModuleEvaluation`): completely iterative evaluation
    /// using an explicit `Vec<EvalFrame>` stack and Tarjan SCC detection. Zero Rust recursion
    /// and zero `drain_microtasks()` calls.
    ///
    /// Returns `Ok(Some(cap))` if the root SCC is evaluating asynchronously, or `Ok(None)` if
    /// the entire graph evaluated synchronously.
    fn evaluate_module_graph(
        &mut self,
        root_key: &str,
    ) -> Result<Option<Handle>, (EvalPhase, EcmaError)> {
        struct EvalFrame {
            cache_key: String,
            dep_idx: usize,
            waiting_dep: Option<String>,
        }

        if let Some((err, exc_val)) = self.get_module_eval_error(root_key) {
            if let Some(v) = exc_val {
                self.pending_exception = Some(v);
            }
            return Err((EvalPhase::Runtime, err));
        }

        let Some(root_status) = self
            .cur_realm
            .module_records
            .get(root_key)
            .map(|r| r.status)
        else {
            return Ok(None);
        };
        match root_status {
            ModuleEvalStatus::Evaluated => return Ok(None),
            ModuleEvalStatus::EvaluatingAsync => {
                return self
                    .get_or_alloc_cycle_capability(root_key)
                    .map_err(|e| (EvalPhase::Runtime, e));
            }
            ModuleEvalStatus::Evaluating | ModuleEvalStatus::Unlinked => return Ok(None),
            ModuleEvalStatus::Linked => {}
        }

        let mut dfs_stack: Vec<String> = Vec::new();
        let mut dfs_index: u32 = 0;

        if let Some(rec) = self.cur_realm.module_records.get_mut(root_key) {
            rec.status = ModuleEvalStatus::Evaluating;
            rec.dfs_index = dfs_index;
            rec.dfs_ancestor_index = dfs_index;
            rec.pending_async_deps = 0;
        }
        dfs_index = dfs_index.wrapping_add(1);
        dfs_stack.push(root_key.to_owned());

        let mut frames: Vec<EvalFrame> = vec![EvalFrame {
            cache_key: root_key.to_owned(),
            dep_idx: 0,
            waiting_dep: None,
        }];

        while let Some(frame) = frames.last_mut() {
            // Handle return from a child dependency frame.
            if let Some(dep_key) = frame.waiting_dep.take() {
                let caller_key = frame.cache_key.clone();
                let caller_status = self
                    .cur_realm
                    .module_records
                    .get(&caller_key)
                    .map(|r| r.status);
                if caller_status == Some(ModuleEvalStatus::Evaluating) {
                    let (dep_ancestor, dep_cycle_root, dep_status) = self
                        .cur_realm
                        .module_records
                        .get(&dep_key)
                        .map(|r| {
                            (
                                r.dfs_ancestor_index,
                                r.cycle_root.clone().unwrap_or_else(|| dep_key.clone()),
                                r.status,
                            )
                        })
                        .unwrap_or((u32::MAX, dep_key.clone(), ModuleEvalStatus::Evaluated));

                    if let Some(caller_rec) = self.cur_realm.module_records.get_mut(&caller_key) {
                        caller_rec.dfs_ancestor_index =
                            caller_rec.dfs_ancestor_index.min(dep_ancestor);
                    }

                    let eff_key = if dep_status == ModuleEvalStatus::EvaluatingAsync {
                        dep_cycle_root
                    } else {
                        dep_key.clone()
                    };
                    let eff_is_pending_async = self
                        .cur_realm
                        .module_records
                        .get(&eff_key)
                        .is_some_and(|r| {
                            r.status != ModuleEvalStatus::Evaluated && r.async_eval_order.is_some()
                        });
                    if eff_is_pending_async {
                        let already_parent = self
                            .cur_realm
                            .module_records
                            .get(&eff_key)
                            .is_some_and(|r| r.async_parent_modules.contains(&caller_key));
                        if !already_parent {
                            if let Some(eff_rec) = self.cur_realm.module_records.get_mut(&eff_key) {
                                eff_rec.async_parent_modules.push(caller_key.clone());
                            }
                            if let Some(caller_rec) =
                                self.cur_realm.module_records.get_mut(&caller_key)
                            {
                                caller_rec.pending_async_deps += 1;
                            }
                        }
                    }
                }
            }

            let cur_key = frame.cache_key.clone();
            let next_dep = self
                .cur_realm
                .module_records
                .get(&cur_key)
                .and_then(|r| r.deps.get(frame.dep_idx).cloned());

            if let Some(dep_key) = next_dep {
                frame.dep_idx += 1;
                let dep_status = self
                    .cur_realm
                    .module_records
                    .get(&dep_key)
                    .map(|r| r.status);
                match dep_status {
                    None | Some(ModuleEvalStatus::Evaluated) => {
                        if let Some((err, exc_val)) = self.get_module_eval_error(&dep_key) {
                            if let Some(v) = exc_val {
                                self.pending_exception = Some(v);
                            }
                            self.fail_dfs_stack(&mut dfs_stack, &err, exc_val);
                            return Err((EvalPhase::Runtime, err));
                        }
                        continue;
                    }
                    Some(ModuleEvalStatus::EvaluatingAsync) => {
                        let dep_cycle_root = self
                            .cur_realm
                            .module_records
                            .get(&dep_key)
                            .and_then(|r| r.cycle_root.clone())
                            .unwrap_or_else(|| dep_key.clone());
                        let eff_is_async = self
                            .cur_realm
                            .module_records
                            .get(&dep_cycle_root)
                            .is_some_and(|r| r.status == ModuleEvalStatus::EvaluatingAsync);
                        if eff_is_async {
                            let already_parent = self
                                .cur_realm
                                .module_records
                                .get(&dep_cycle_root)
                                .is_some_and(|r| r.async_parent_modules.contains(&cur_key));
                            if !already_parent {
                                if let Some(eff_rec) =
                                    self.cur_realm.module_records.get_mut(&dep_cycle_root)
                                {
                                    eff_rec.async_parent_modules.push(cur_key.clone());
                                }
                                if let Some(caller_rec) =
                                    self.cur_realm.module_records.get_mut(&cur_key)
                                {
                                    caller_rec.pending_async_deps += 1;
                                }
                            }
                        }
                        continue;
                    }
                    Some(ModuleEvalStatus::Evaluating) => {
                        let (dep_dfs_idx, dep_is_async) = self
                            .cur_realm
                            .module_records
                            .get(&dep_key)
                            .map_or((u32::MAX, false), |r| {
                                (r.dfs_index, r.async_eval_order.is_some())
                            });
                        if let Some(caller_rec) = self.cur_realm.module_records.get_mut(&cur_key) {
                            caller_rec.dfs_ancestor_index =
                                caller_rec.dfs_ancestor_index.min(dep_dfs_idx);
                        }
                        if dep_is_async {
                            let already_parent = self
                                .cur_realm
                                .module_records
                                .get(&dep_key)
                                .is_some_and(|r| r.async_parent_modules.contains(&cur_key));
                            if !already_parent {
                                if let Some(dep_rec) =
                                    self.cur_realm.module_records.get_mut(&dep_key)
                                {
                                    dep_rec.async_parent_modules.push(cur_key.clone());
                                }
                                if let Some(caller_rec) =
                                    self.cur_realm.module_records.get_mut(&cur_key)
                                {
                                    caller_rec.pending_async_deps += 1;
                                }
                            }
                        }
                        continue;
                    }
                    Some(ModuleEvalStatus::Linked) => {
                        if let Some(dep_rec) = self.cur_realm.module_records.get_mut(&dep_key) {
                            dep_rec.status = ModuleEvalStatus::Evaluating;
                            dep_rec.dfs_index = dfs_index;
                            dep_rec.dfs_ancestor_index = dfs_index;
                            dep_rec.pending_async_deps = 0;
                        }
                        dfs_index = dfs_index.wrapping_add(1);
                        dfs_stack.push(dep_key.clone());
                        frame.waiting_dep = Some(dep_key.clone());
                        frames.push(EvalFrame {
                            cache_key: dep_key,
                            dep_idx: 0,
                            waiting_dep: None,
                        });
                        continue;
                    }
                    Some(ModuleEvalStatus::Unlinked) => continue,
                }
            }

            // All deps of cur_key visited: pop frame and execute module body.
            frames.pop();
            let Some((pending_async_deps, has_tla, cur_dfs_idx, cur_dfs_ancestor)) =
                self.cur_realm.module_records.get(&cur_key).map(|r| {
                    (
                        r.pending_async_deps,
                        r.has_tla,
                        r.dfs_index,
                        r.dfs_ancestor_index,
                    )
                })
            else {
                continue;
            };

            if pending_async_deps > 0 || has_tla {
                let order = self.cur_realm.next_async_eval_order;
                self.cur_realm.next_async_eval_order = order.wrapping_add(1);
                if let Some(rec) = self.cur_realm.module_records.get_mut(&cur_key) {
                    rec.async_eval_order = Some(order);
                }
                if pending_async_deps == 0 {
                    self.execute_async_module(&cur_key)
                        .map_err(|e| (EvalPhase::Runtime, e))?;
                }
            } else if let Err(err) = self.execute_sync_module(&cur_key) {
                if matches!(err, EcmaError::Timeout) {
                    return Err((EvalPhase::Runtime, err));
                }
                let exc_val = self.pending_exception;
                self.fail_dfs_stack(&mut dfs_stack, &err, exc_val);
                return Err((EvalPhase::Runtime, err));
            }

            // SCC root: pop all modules from dfs_stack down to and including cur_key.
            if cur_dfs_ancestor == cur_dfs_idx {
                let mut scc: Vec<String> = Vec::new();
                while let Some(cm_key) = dfs_stack.pop() {
                    let done = cm_key == cur_key;
                    scc.push(cm_key);
                    if done {
                        break;
                    }
                }
                let is_async_cycle = scc.iter().any(|k| {
                    self.cur_realm
                        .module_records
                        .get(k)
                        .is_some_and(|r| r.async_eval_order.is_some())
                });
                for cm_key in &scc {
                    if let Some(cm_rec) = self.cur_realm.module_records.get_mut(cm_key) {
                        cm_rec.cycle_root = Some(cur_key.clone());
                        if cm_rec.status != ModuleEvalStatus::Evaluated {
                            cm_rec.status = if is_async_cycle {
                                ModuleEvalStatus::EvaluatingAsync
                            } else {
                                ModuleEvalStatus::Evaluated
                            };
                        }
                    }
                }
                if is_async_cycle
                    && self
                        .cur_realm
                        .module_records
                        .get(&cur_key)
                        .is_some_and(|r| {
                            r.status == ModuleEvalStatus::EvaluatingAsync
                                && r.top_level_capability.is_none()
                        })
                {
                    let cap = self
                        .heap
                        .alloc_promise()
                        .map_err(|e| (EvalPhase::Runtime, e))?;
                    if let Some(root_rec) = self.cur_realm.module_records.get_mut(&cur_key) {
                        root_rec.top_level_capability = Some(cap);
                    }
                }
            }
        }

        let root_cycle = self
            .cur_realm
            .module_records
            .get(root_key)
            .and_then(|r| r.cycle_root.clone())
            .unwrap_or_else(|| root_key.to_owned());

        let cycle_status = self
            .cur_realm
            .module_records
            .get(&root_cycle)
            .map(|r| r.status);
        if cycle_status == Some(ModuleEvalStatus::EvaluatingAsync) {
            return self
                .get_or_alloc_cycle_capability(&root_cycle)
                .map_err(|e| (EvalPhase::Runtime, e));
        }
        if let Some((err, exc_val)) = self.get_module_eval_error(&root_cycle) {
            if let Some(v) = exc_val {
                self.pending_exception = Some(v);
            }
            return Err((EvalPhase::Runtime, err));
        }
        Ok(None)
    }

    fn fail_dfs_stack(
        &mut self,
        dfs_stack: &mut Vec<String>,
        err: &EcmaError,
        exc_val: Option<JsValue>,
    ) {
        while let Some(cm_key) = dfs_stack.pop() {
            if let Some(rec) = self.cur_realm.module_records.get_mut(&cm_key) {
                rec.status = ModuleEvalStatus::Evaluated;
            }
            if let Some(h) = exc_val.and_then(JsValue::as_handle) {
                self.cur_realm
                    .modules
                    .insert(format!("{cm_key}\0eval_err"), h);
            }
            self.cur_realm
                .module_eval_errors
                .entry(cm_key)
                .or_insert_with(|| (err.clone(), exc_val));
        }
    }

    fn run_post_eval_star_reexports(&mut self, cache_key: &str) -> EcmaResult<()> {
        let Some((ns_handle, star_reexports)) = self
            .cur_realm
            .module_records
            .get(cache_key)
            .map(|r| (r.ns_handle, r.star_reexports.clone()))
        else {
            return Ok(());
        };
        for dep_ns in star_reexports {
            let keys = self.own_keys(JsValue::from_handle(dep_ns));
            for key in keys {
                if key != "default"
                    && !is_export_ambiguous(&self.cur_realm.module_export_meta, cache_key, &key)
                    && self
                        .heap
                        .get_own_property(ns_handle, &key, &self.shapes)
                        .is_none()
                {
                    self.define_reexport_getter(ns_handle, dep_ns, &key, &key)?;
                }
            }
        }
        Ok(())
    }

    /// Executes a synchronous module's body and post-eval `export *` pass.
    /// Never calls `drain_microtasks()`.
    fn execute_sync_module(&mut self, module_key: &str) -> EcmaResult<()> {
        let Some((resolved, entry_pid, mod_ctx, has_template)) = self
            .cur_realm
            .module_records
            .get(module_key)
            .map(|r| (r.resolved.clone(), r.entry_pid, r.mod_ctx, r.has_template))
        else {
            return Ok(());
        };
        self.run_post_eval_star_reexports(module_key)?;
        let prev_url = self.cur_realm.current_module_url.replace(resolved);
        let run_res = self.run_script_with_context(entry_pid, mod_ctx, has_template);
        self.cur_realm.current_module_url = prev_url;
        self.evict_script_cache_over_cap();
        run_res?;
        self.run_post_eval_star_reexports(module_key)
    }

    /// ECMA-262 §16.2.1.5.2.1 `ExecuteAsyncModule`: executes an async module's body
    /// synchronously now and attaches fulfillment/rejection handlers without draining microtasks.
    fn execute_async_module(&mut self, module_key: &str) -> EcmaResult<()> {
        let Some((resolved, entry_pid, mod_ctx, has_template)) = self
            .cur_realm
            .module_records
            .get(module_key)
            .map(|r| (r.resolved.clone(), r.entry_pid, r.mod_ctx, r.has_template))
        else {
            return Ok(());
        };
        self.run_post_eval_star_reexports(module_key)?;
        let prev_url = self.cur_realm.current_module_url.replace(resolved);
        let run_res = self.run_script_with_context(entry_pid, mod_ctx, has_template);
        self.cur_realm.current_module_url = prev_url;
        self.evict_script_cache_over_cap();

        let completion = match run_res {
            Ok(c) => c,
            Err(err) => {
                if matches!(err, EcmaError::Timeout) {
                    return Err(err);
                }
                let exc_val = self
                    .pending_exception
                    .take()
                    .or_else(|| self.error_to_js_value(&err).ok())
                    .unwrap_or_else(JsValue::undefined);
                self.async_module_execution_rejected(module_key, err, exc_val);
                return Ok(());
            }
        };

        if let Some(body_h) = completion
            .as_handle()
            .filter(|h| h.kind() == HeapKind::Promise)
        {
            let ck_f = module_key.to_owned();
            let on_fulfilled = self.alloc_host_method_rooted(
                Box::new(move |vm, _this, _args| {
                    vm.async_module_execution_fulfilled(&ck_f)?;
                    Ok(JsValue::undefined())
                }),
                &[JsValue::from_handle(body_h)],
            )?;
            let ck_r = module_key.to_owned();
            let on_rejected = self.alloc_host_method_rooted(
                Box::new(move |vm, _this, args| {
                    let reason = args.first().copied().unwrap_or_else(JsValue::undefined);
                    let err_msg = crate::builtins::format_error_object(vm, reason)
                        .unwrap_or_else(|| vm.format_value(reason));
                    vm.async_module_execution_rejected(&ck_r, EcmaError::Thrown(err_msg), reason);
                    Ok(JsValue::undefined())
                }),
                &[JsValue::from_handle(body_h)],
            )?;
            let _ = self.promise_then(body_h, Some(on_fulfilled), Some(on_rejected))?;
        } else {
            self.async_module_execution_fulfilled(module_key)?;
        }
        Ok(())
    }

    /// ECMA-262 §16.2.1.5.2.2 `GatherAvailableAncestors` (iterative).
    fn gather_available_ancestors(&mut self, module_key: &str) -> Vec<String> {
        let mut exec_list: Vec<String> = Vec::new();
        let mut exec_set: FxHashSet<String> = FxHashSet::default();
        let mut inspect_stack: Vec<String> = vec![module_key.to_owned()];

        while let Some(cur_key) = inspect_stack.pop() {
            let parents = self
                .cur_realm
                .module_records
                .get(&cur_key)
                .map(|r| r.async_parent_modules.clone())
                .unwrap_or_default();
            for p_key in parents {
                if exec_set.contains(&p_key) {
                    continue;
                }
                let cycle_root_has_err = self
                    .cur_realm
                    .module_records
                    .get(&p_key)
                    .and_then(|r| r.cycle_root.as_deref())
                    .is_some_and(|cr| self.cur_realm.module_eval_errors.contains_key(cr));
                if cycle_root_has_err {
                    continue;
                }
                let Some(p_rec) = self.cur_realm.module_records.get_mut(&p_key) else {
                    continue;
                };
                p_rec.pending_async_deps = p_rec.pending_async_deps.saturating_sub(1);
                if p_rec.pending_async_deps == 0 {
                    let p_has_tla = p_rec.has_tla;
                    exec_set.insert(p_key.clone());
                    exec_list.push(p_key.clone());
                    if !p_has_tla {
                        inspect_stack.push(p_key);
                    }
                }
            }
        }

        exec_list.sort_by_key(|k| {
            self.cur_realm
                .module_records
                .get(k)
                .and_then(|r| r.async_eval_order)
                .unwrap_or(u64::MAX)
        });
        exec_list
    }

    /// ECMA-262 §16.2.1.5.2.3 `AsyncModuleExecutionFulfilled`.
    fn async_module_execution_fulfilled(&mut self, module_key: &str) -> EcmaResult<()> {
        let Some((status, cap)) = self
            .cur_realm
            .module_records
            .get(module_key)
            .map(|r| (r.status, r.top_level_capability))
        else {
            return Ok(());
        };
        if status == ModuleEvalStatus::Evaluated {
            return Ok(());
        }
        let _ = self.run_post_eval_star_reexports(module_key);
        if let Some(rec) = self.cur_realm.module_records.get_mut(module_key) {
            rec.status = ModuleEvalStatus::Evaluated;
        }
        if let Some(cap_h) = cap {
            self.fulfill_promise(cap_h, JsValue::undefined());
        }

        let exec_list = self.gather_available_ancestors(module_key);
        for m_key in exec_list {
            let Some((m_status, m_has_tla, m_cap)) = self
                .cur_realm
                .module_records
                .get(&m_key)
                .map(|r| (r.status, r.has_tla, r.top_level_capability))
            else {
                continue;
            };
            if m_status == ModuleEvalStatus::Evaluated {
                continue;
            }
            if m_has_tla {
                self.execute_async_module(&m_key)?;
            } else {
                match self.execute_sync_module(&m_key) {
                    Ok(()) => {
                        if let Some(rec) = self.cur_realm.module_records.get_mut(&m_key) {
                            rec.status = ModuleEvalStatus::Evaluated;
                        }
                        if let Some(cap_h) = m_cap {
                            self.fulfill_promise(cap_h, JsValue::undefined());
                        }
                    }
                    Err(err) => {
                        if matches!(err, EcmaError::Timeout) {
                            return Err(err);
                        }
                        let exc_val = self
                            .pending_exception
                            .take()
                            .or_else(|| self.error_to_js_value(&err).ok())
                            .unwrap_or_else(JsValue::undefined);
                        self.async_module_execution_rejected(&m_key, err, exc_val);
                    }
                }
            }
        }
        Ok(())
    }

    /// ECMA-262 §16.2.1.5.2.4 `AsyncModuleExecutionRejected` (iterative).
    fn async_module_execution_rejected(
        &mut self,
        module_key: &str,
        err: EcmaError,
        exc_val: JsValue,
    ) {
        let mut stack: Vec<String> = vec![module_key.to_owned()];
        while let Some(cur_key) = stack.pop() {
            let Some(rec) = self.cur_realm.module_records.get_mut(&cur_key) else {
                continue;
            };
            if rec.status == ModuleEvalStatus::Evaluated {
                continue;
            }
            rec.status = ModuleEvalStatus::Evaluated;
            let cap = rec.top_level_capability;
            let parents = std::mem::take(&mut rec.async_parent_modules);
            if let Some(h) = exc_val.as_handle() {
                self.cur_realm
                    .modules
                    .insert(format!("{cur_key}\0eval_err"), h);
            }
            self.cur_realm
                .module_eval_errors
                .entry(cur_key.clone())
                .or_insert_with(|| (err.clone(), Some(exc_val)));
            self.cur_realm.module_evaluating.remove(&cur_key);
            self.cur_realm.pending_modules.pending_tla.remove(&cur_key);
            if let Some(cap_h) = cap {
                self.reject_promise(cap_h, exc_val);
            }
            for p in parents {
                stack.push(p);
            }
        }
    }
    fn register_module_meta(
        &mut self,
        resolved: &str,
        cache_key: &str,
        static_meta: &ModuleStaticMeta,
    ) {
        let mut import_entries: HashMap<String, (String, String)> = HashMap::new();
        for imp in &static_meta.imports {
            if imp.source_phase {
                continue;
            }
            let Some(target_url) = self
                .module_loader
                .as_ref()
                .and_then(|l| l.resolve(&imp.source, resolved).ok())
            else {
                continue;
            };
            let target_key = module_cache_key(&target_url, imp.import_type.as_deref());
            if let Some(def_name) = &imp.default_binding {
                import_entries.insert(def_name.clone(), (target_key.clone(), "default".into()));
            }
            if let Some(ns_name) = &imp.namespace_binding {
                import_entries.insert(ns_name.clone(), (target_key.clone(), "*namespace*".into()));
            }
            for (local, imported) in &imp.named {
                import_entries.insert(local.clone(), (target_key.clone(), imported.clone()));
            }
        }

        let mut meta = ModuleExportMeta::default();
        for (exported, local) in &static_meta.local_exports {
            meta.local_exports.insert(exported.clone(), local.clone());
        }
        for (local, exported) in &static_meta.named_exports {
            if let Some(target) = import_entries.get(local) {
                meta.indirect_exports
                    .insert(exported.clone(), target.clone());
            } else {
                meta.local_exports.insert(exported.clone(), local.clone());
            }
        }
        for re in &static_meta.reexports {
            match re {
                ModuleReexportMeta::Named {
                    source,
                    import_type,
                    specs,
                } => {
                    if let Some(target_url) = self
                        .module_loader
                        .as_ref()
                        .and_then(|l| l.resolve(source, resolved).ok())
                    {
                        let target_key = module_cache_key(&target_url, import_type.as_deref());
                        for (local, exported) in specs {
                            meta.indirect_exports
                                .insert(exported.clone(), (target_key.clone(), local.clone()));
                        }
                    }
                }
                ModuleReexportMeta::All {
                    namespace,
                    source,
                    import_type,
                } => {
                    if let Some(alias) = namespace {
                        if let Some(target_url) = self
                            .module_loader
                            .as_ref()
                            .and_then(|l| l.resolve(source, resolved).ok())
                        {
                            let target_key = module_cache_key(&target_url, import_type.as_deref());
                            meta.indirect_exports
                                .insert(alias.clone(), (target_key, "*namespace*".into()));
                        } else {
                            meta.local_exports
                                .insert(alias.clone(), "*namespace*".into());
                        }
                    } else if let Some(target_url) = self
                        .module_loader
                        .as_ref()
                        .and_then(|l| l.resolve(source, resolved).ok())
                    {
                        let target_key = module_cache_key(&target_url, import_type.as_deref());
                        meta.star_exports.push(target_key);
                    }
                }
            }
        }
        self.cur_realm
            .module_export_meta
            .insert(cache_key.to_owned(), meta);
    }

    fn define_reexport_getter(
        &mut self,
        target_ns: Handle,
        source_ns: Handle,
        export_name: &str,
        source_key: &str,
    ) -> EcmaResult<()> {
        let key_owned = source_key.to_owned();
        let getter = self.alloc_host_method_rooted(
            Box::new(move |vm, _this, _args| {
                if vm
                    .heap
                    .get_own_property(source_ns, &key_owned, &vm.shapes)
                    .is_some()
                {
                    return vm.get_property(JsValue::from_handle(source_ns), &key_owned);
                }
                Err(EcmaError::ReferenceError(format!(
                    "Cannot access '{key_owned}' before initialization"
                )))
            }),
            &[JsValue::from_handle(source_ns)],
        )?;
        let desc = PropertyDescriptor::accessor(
            Some(getter),
            None,
            PropertyAttributes::new(false, true, true),
        );
        let _ = self.heap.define_property(
            target_ns,
            export_name,
            JsValue::undefined(),
            desc,
            &mut self.shapes,
        )?;
        Ok(())
    }
}

/// Extracts URL-free, Handle-free static metadata from a parsed ES module AST.
fn collect_module_static_meta(program: &Program) -> ModuleStaticMeta {
    let mut meta = ModuleStaticMeta {
        has_top_level_await: has_top_level_await(&program.body),
        ..ModuleStaticMeta::default()
    };
    let mut decl_exports = HashMap::new();
    for stmt in &program.body {
        match stmt {
            Stmt::Import(imp) => {
                let imp_idx = meta.imports.len();
                let mut raw_slot: Option<u16> = None;
                let mut ensure_raw_slot = |dep_slots: &mut Vec<(usize, bool)>| -> u16 {
                    if let Some(s) = raw_slot {
                        return s;
                    }
                    let slot = (2 + dep_slots.len()) as u16;
                    dep_slots.push((imp_idx, false));
                    raw_slot = Some(slot);
                    slot
                };
                if let Some(def_name) = &imp.default_binding
                    && !imp.source_phase
                    && !imp.deferred
                {
                    let slot = ensure_raw_slot(&mut meta.dep_slots);
                    meta.imported_bindings
                        .insert(def_name.clone(), (slot, "default".into()));
                }
                if let Some(ns_name) = &imp.namespace_binding
                    && !imp.source_phase
                {
                    let slot = (2 + meta.dep_slots.len()) as u16;
                    meta.dep_slots.push((imp_idx, true));
                    meta.imported_bindings
                        .insert(ns_name.clone(), (slot, String::new()));
                }
                if !imp.source_phase && !imp.deferred {
                    for spec in &imp.named {
                        let slot = ensure_raw_slot(&mut meta.dep_slots);
                        meta.imported_bindings
                            .insert(spec.local.clone(), (slot, spec.imported.clone()));
                    }
                }
                meta.dep_order.push(ModuleDepOrder::Import(imp_idx));
                meta.imports.push(ModuleImportMeta {
                    source: imp.source.clone(),
                    import_type: imp.import_type.clone(),
                    deferred: imp.deferred,
                    source_phase: imp.source_phase,
                    default_binding: imp.default_binding.clone(),
                    namespace_binding: imp.namespace_binding.clone(),
                    named: imp
                        .named
                        .iter()
                        .map(|s| (s.local.clone(), s.imported.clone()))
                        .collect(),
                });
            }
            Stmt::Export(exp) => match exp.as_ref() {
                ExportDecl::Decl(inner) => {
                    decl_exports.clear();
                    collect_decl_exports(inner, &program.names, &mut decl_exports);
                    for (local, exported) in decl_exports.drain() {
                        meta.local_exports.push((exported.clone(), local.clone()));
                        meta.exported_bindings.insert(local, exported);
                    }
                }
                ExportDecl::Default(expr) => {
                    let local = match &**expr {
                        crate::ast::Expr::Function(f) => {
                            if let Some(id) = f.name {
                                let name = program.names.resolve(id).to_owned();
                                meta.exported_bindings
                                    .insert(name.clone(), "default".into());
                                name
                            } else {
                                "*default*".into()
                            }
                        }
                        crate::ast::Expr::Class(c) => {
                            if let Some(name) = &c.name {
                                meta.exported_bindings
                                    .insert(name.clone(), "default".into());
                                name.clone()
                            } else {
                                "*default*".into()
                            }
                        }
                        _ => "*default*".into(),
                    };
                    meta.local_exports.push(("default".into(), local));
                }
                ExportDecl::Named {
                    specs,
                    source: None,
                    ..
                } => {
                    for spec in specs {
                        meta.named_exports
                            .push((spec.local.clone(), spec.exported.clone()));
                        meta.exported_bindings
                            .insert(spec.local.clone(), spec.exported.clone());
                    }
                }
                ExportDecl::Named {
                    specs,
                    source: Some(src),
                    import_type,
                } => {
                    let re_idx = meta.reexports.len();
                    meta.dep_order.push(ModuleDepOrder::Reexport(re_idx));
                    meta.reexports.push(ModuleReexportMeta::Named {
                        source: src.clone(),
                        import_type: import_type.clone(),
                        specs: specs
                            .iter()
                            .map(|s| (s.local.clone(), s.exported.clone()))
                            .collect(),
                    });
                }
                ExportDecl::All {
                    namespace,
                    source,
                    import_type,
                } => {
                    let re_idx = meta.reexports.len();
                    meta.dep_order.push(ModuleDepOrder::Reexport(re_idx));
                    meta.reexports.push(ModuleReexportMeta::All {
                        namespace: namespace.clone(),
                        source: source.clone(),
                        import_type: import_type.clone(),
                    });
                }
            },
            _ => {}
        }
    }
    meta
}

fn collect_decl_exports(
    stmt: &Stmt,
    names: &crate::name::NameTable,
    out: &mut HashMap<String, String>,
) {
    match stmt {
        Stmt::VarDecl { pattern, .. } => collect_pattern_names(pattern, names, out),
        Stmt::Block(stmts) | Stmt::VarDeclList(stmts) => {
            for s in stmts {
                collect_decl_exports(s, names, out);
            }
        }
        Stmt::Function(f) => {
            if let Some(id) = f.name {
                let name = names.resolve(id).to_owned();
                out.insert(name.clone(), name);
            }
        }
        Stmt::Class(c) => {
            if let Some(name) = &c.name {
                out.insert(name.clone(), name.clone());
            }
        }
        _ => {}
    }
}

fn is_symbol_like_namespace_key(vm: &Vm, key: JsValue) -> bool {
    if key
        .as_handle()
        .is_some_and(|h| h.kind() == HeapKind::Symbol)
    {
        return true;
    }
    vm.heap
        .as_str(key)
        .is_some_and(|s| s == "then" || Vm::is_symbol_key(&s))
}

fn symbol_to_string_tag(vm: &mut Vm) -> Option<JsValue> {
    let sym_ctor = vm.cur_realm.globals.get("Symbol").copied()?;
    let tag_sym = vm.get_property(sym_ctor, "toStringTag").ok()?;
    if tag_sym
        .as_handle()
        .is_some_and(|h| h.kind() == HeapKind::Symbol)
    {
        Some(tag_sym)
    } else {
        None
    }
}

fn ns_same_value(vm: &Vm, a: JsValue, b: JsValue) -> bool {
    if let (Some(af), Some(bf)) = (a.as_number(), b.as_number()) {
        if af.is_nan() && bf.is_nan() {
            return true;
        }
        return af.to_bits() == bf.to_bits();
    }
    vm.strict_eq(a, b)
}

fn desc_prop_if_present(vm: &mut Vm, desc: JsValue, name: &str) -> EcmaResult<Option<JsValue>> {
    if desc.as_handle().is_some() && vm.has_property_str(desc, name) {
        Ok(Some(vm.get_property(desc, name)?))
    } else {
        Ok(None)
    }
}

fn make_data_desc_obj(
    vm: &mut Vm,
    value: JsValue,
    writable: bool,
    enumerable: bool,
    configurable: bool,
) -> EcmaResult<JsValue> {
    let obj = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
    let _ = vm.heap.set_property(obj, "value", value, &mut vm.shapes)?;
    let _ = vm.heap.set_property(
        obj,
        "writable",
        JsValue::from_bool(writable),
        &mut vm.shapes,
    )?;
    let _ = vm.heap.set_property(
        obj,
        "enumerable",
        JsValue::from_bool(enumerable),
        &mut vm.shapes,
    )?;
    let _ = vm.heap.set_property(
        obj,
        "configurable",
        JsValue::from_bool(configurable),
        &mut vm.shapes,
    )?;
    Ok(JsValue::from_handle(obj))
}

fn collect_pattern_names(
    pattern: &crate::ast::Pattern,
    names: &crate::name::NameTable,
    out: &mut HashMap<String, String>,
) {
    match pattern {
        crate::ast::Pattern::Ident(id) => {
            let name = names.resolve(*id).to_owned();
            out.insert(name.clone(), name);
        }
        crate::ast::Pattern::Array(elems) => {
            for elem in elems {
                if let Some(pat) = &elem.pattern {
                    collect_pattern_names(pat, names, out);
                }
            }
        }
        crate::ast::Pattern::Object(props) => {
            for prop in props {
                match prop {
                    crate::ast::ObjectPatProp::Key { pattern, .. } => {
                        collect_pattern_names(pattern, names, out);
                    }
                    crate::ast::ObjectPatProp::Rest(id) => {
                        let name = names.resolve(*id).to_owned();
                        out.insert(name.clone(), name);
                    }
                }
            }
        }
    }
}

fn has_top_level_await(stmts: &[Stmt]) -> bool {
    stmts.iter().any(stmt_has_await)
}

fn stmt_has_await(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Empty | Stmt::Break(_) | Stmt::Continue(_) | Stmt::Import(_) => false,
        Stmt::Function(_) | Stmt::Class(_) => false,
        Stmt::Expr(e, _) | Stmt::Throw(e) => expr_has_await(e),
        Stmt::Return(opt, _) => opt.as_ref().is_some_and(expr_has_await),
        Stmt::Block(ss) | Stmt::VarDeclList(ss) => has_top_level_await(ss),
        Stmt::VarDecl { init, .. } => init.as_deref().is_some_and(expr_has_await),
        Stmt::Labeled { body, .. } => stmt_has_await(body),
        Stmt::Switch(sw) => {
            expr_has_await(&sw.discr)
                || sw.cases.iter().any(|c| {
                    c.test.as_ref().is_some_and(expr_has_await) || has_top_level_await(&c.body)
                })
        }
        Stmt::If {
            cond,
            then_branch,
            else_branch,
        } => {
            expr_has_await(cond)
                || stmt_has_await(then_branch)
                || else_branch.as_deref().is_some_and(stmt_has_await)
        }
        Stmt::While { cond, body } | Stmt::DoWhile { body, cond } => {
            expr_has_await(cond) || stmt_has_await(body)
        }
        Stmt::For(f) => {
            let init_has = match &f.init {
                Some(crate::ast::ForInit::Vars(_, decls)) => decls
                    .iter()
                    .any(|(_, e)| e.as_ref().is_some_and(expr_has_await)),
                Some(crate::ast::ForInit::Expr(e)) => expr_has_await(e),
                None => false,
            };
            init_has
                || f.cond.as_ref().is_some_and(expr_has_await)
                || f.update.as_ref().is_some_and(expr_has_await)
                || stmt_has_await(&f.body)
        }
        Stmt::ForOf(fo) => fo.is_await || expr_has_await(&fo.iterable) || stmt_has_await(&fo.body),
        Stmt::ForIn(fi) => expr_has_await(&fi.object) || stmt_has_await(&fi.body),
        Stmt::Try(t) => {
            has_top_level_await(&t.block)
                || t.catch_body.as_deref().is_some_and(has_top_level_await)
                || t.finally_body.as_deref().is_some_and(has_top_level_await)
        }
        Stmt::With { object, body } => expr_has_await(object) || stmt_has_await(body),
        Stmt::Export(ex) => match ex.as_ref() {
            ExportDecl::Default(e) => expr_has_await(e),
            ExportDecl::Decl(s) => stmt_has_await(s),
            ExportDecl::Named { .. } | ExportDecl::All { .. } => false,
        },
    }
}

fn expr_has_await(expr: &crate::ast::Expr) -> bool {
    expr.any_along_spine(node_has_await)
}

fn node_has_await(expr: &crate::ast::Expr) -> bool {
    use crate::ast::{ArrayElem, CallArg, Expr, ObjectProp};
    match expr {
        Expr::Await { .. } => true,
        Expr::Function(_) | Expr::Class(_) => false,
        Expr::Number(_)
        | Expr::BigInt(_)
        | Expr::String(_)
        | Expr::RegExp(_)
        | Expr::Bool(_)
        | Expr::Null
        | Expr::This
        | Expr::NewTarget
        | Expr::Super
        | Expr::Ident(_)
        | Expr::TemplateObject(_)
        | Expr::ImportMeta => false,
        Expr::Array(elems) => elems.iter().any(|e| match e {
            ArrayElem::Value(x) | ArrayElem::Spread(x, _) => expr_has_await(x),
            ArrayElem::Hole => false,
        }),
        Expr::Object(props) => props.iter().any(|p| match p {
            ObjectProp::KeyValue { key, value, .. } => expr_has_await(key) || expr_has_await(value),
            ObjectProp::Accessor { key, computed, .. } => *computed && expr_has_await(key),
            ObjectProp::Spread(x) => expr_has_await(x),
        }),
        Expr::Template(tpl) => tpl.exprs.iter().any(expr_has_await),
        Expr::Sequence(exprs) => exprs.iter().any(expr_has_await),
        Expr::Unary { arg, .. } => expr_has_await(arg),
        Expr::Update { target, .. } => expr_has_await(target),
        Expr::Binary { right, .. } => expr_has_await(right),
        Expr::HasPrivate { object, .. } => expr_has_await(object),
        Expr::Conditional {
            cond,
            then_expr,
            else_expr,
        } => expr_has_await(cond) || expr_has_await(then_expr) || expr_has_await(else_expr),
        Expr::Assign { target, value, .. } => expr_has_await(target) || expr_has_await(value),
        Expr::OptionalChain(_) | Expr::Member { .. } => false,
        Expr::Index { index, .. } => expr_has_await(index),
        Expr::Call { args, .. } | Expr::New { args, .. } => args.iter().any(|a| match a {
            CallArg::Value(x) | CallArg::Spread(x) => expr_has_await(x),
        }),
        Expr::Yield { arg, .. } => arg.as_deref().is_some_and(expr_has_await),
        Expr::DynamicImport {
            spec: e, options, ..
        } => expr_has_await(e) || options.as_deref().is_some_and(expr_has_await),
    }
}
