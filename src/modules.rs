//! ES Module loader trait, cyclic module graph linking, and import/export execution.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::ast::{ExportDecl, Program, Stmt};
use crate::compiler::Compiler;
use crate::error::{EcmaError, EcmaResult, EvalPhase};
use crate::heap::{HeapObject, JsProxy};
use crate::parser::Parser;
use crate::property::{PropertyAttributes, PropertyDescriptor};
use crate::value::HeapKind;
use crate::value::{Handle, JsValue};
use crate::vm::{ModuleDepOrder, ModuleImportMeta, ModuleReexportMeta, ModuleStaticMeta, Vm};

#[derive(Default)]
struct ModuleExportMeta {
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

type ModuleEvalErrorMap = HashMap<(usize, String), (EcmaError, Option<JsValue>)>;
type CompiledModuleResult = Result<(u32, Arc<ModuleStaticMeta>, Vec<u32>), (EvalPhase, EcmaError)>;

thread_local! {
    static MODULE_EXPORT_META: RefCell<HashMap<(usize, String), ModuleExportMeta>> =
        RefCell::new(HashMap::new());
    static MODULE_EVALUATING: RefCell<HashSet<(usize, String)>> =
        RefCell::new(HashSet::new());
    static MODULE_EVAL_ERRORS: RefCell<ModuleEvalErrorMap> =
        RefCell::new(HashMap::new());
}

fn resolve_export(
    vm_id: usize,
    module_url: &str,
    export_name: &str,
    resolve_set: &mut Vec<(String, String)>,
    export_star_set: &mut HashSet<String>,
) -> ExportResolution {
    if resolve_set
        .iter()
        .any(|(m, e)| m == module_url && e == export_name)
    {
        return ExportResolution::Null;
    }
    resolve_set.push((module_url.to_owned(), export_name.to_owned()));

    let (local, indirect, star_exports) = MODULE_EXPORT_META.with(|map| {
        let map = map.borrow();
        let Some(meta) = map.get(&(vm_id, module_url.to_owned())) else {
            return (None, None, Vec::new());
        };
        let local = meta.local_exports.get(export_name).cloned();
        let indirect = meta.indirect_exports.get(export_name).cloned();
        let stars = if local.is_none() && indirect.is_none() && export_name != "default" {
            meta.star_exports.clone()
        } else {
            Vec::new()
        };
        (local, indirect, stars)
    });

    if let Some(binding) = local {
        return ExportResolution::Resolved {
            module: module_url.to_owned(),
            binding,
        };
    }
    if let Some((target_url, import_name)) = indirect {
        if import_name == "*namespace*" {
            return ExportResolution::Resolved {
                module: target_url,
                binding: "*namespace*".to_owned(),
            };
        }
        return resolve_export(
            vm_id,
            &target_url,
            &import_name,
            resolve_set,
            export_star_set,
        );
    }
    if export_name == "default" {
        return ExportResolution::Null;
    }
    if !export_star_set.insert(module_url.to_owned()) {
        return ExportResolution::Null;
    }

    let mut star_res = ExportResolution::Null;
    for target_url in star_exports {
        let res = resolve_export(
            vm_id,
            &target_url,
            export_name,
            resolve_set,
            export_star_set,
        );
        match res {
            ExportResolution::Ambiguous => return ExportResolution::Ambiguous,
            ExportResolution::Resolved { module, binding } => match &star_res {
                ExportResolution::Null => {
                    star_res = ExportResolution::Resolved { module, binding };
                }
                ExportResolution::Resolved {
                    module: prev_mod,
                    binding: prev_bind,
                } if prev_mod != &module || prev_bind != &binding => {
                    return ExportResolution::Ambiguous;
                }
                _ => {}
            },
            ExportResolution::Null => {}
        }
    }
    star_res
}

fn resolve_export_checked(
    vm_id: usize,
    module_url: &str,
    export_name: &str,
    specifier: &str,
) -> Result<(), (EvalPhase, EcmaError)> {
    let mut resolve_set = Vec::new();
    let mut export_star_set = HashSet::new();
    match resolve_export(
        vm_id,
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

fn is_export_ambiguous(vm_id: usize, module_url: &str, export_name: &str) -> bool {
    let mut resolve_set = Vec::new();
    let mut export_star_set = HashSet::new();
    matches!(
        resolve_export(
            vm_id,
            module_url,
            export_name,
            &mut resolve_set,
            &mut export_star_set,
        ),
        ExportResolution::Ambiguous
    )
}

fn collect_module_export_names(vm_id: usize, module_url: &str) -> Vec<String> {
    let mut names = HashSet::new();
    let mut visited = HashSet::new();
    collect_export_names_inner(vm_id, module_url, &mut visited, &mut names, false);
    names
        .into_iter()
        .filter(|name| !is_export_ambiguous(vm_id, module_url, name))
        .collect()
}

fn collect_export_names_inner(
    vm_id: usize,
    module_url: &str,
    visited: &mut HashSet<String>,
    out: &mut HashSet<String>,
    from_star: bool,
) {
    if !visited.insert(module_url.to_owned()) {
        return;
    }
    let (local_keys, indirect_keys, star_exports) = MODULE_EXPORT_META.with(|map| {
        let map = map.borrow();
        let Some(meta) = map.get(&(vm_id, module_url.to_owned())) else {
            return (Vec::new(), Vec::new(), Vec::new());
        };
        (
            meta.local_exports.keys().cloned().collect(),
            meta.indirect_exports.keys().cloned().collect(),
            meta.star_exports.clone(),
        )
    });
    for k in local_keys {
        if !(from_star && k == "default") {
            out.insert(k);
        }
    }
    for k in indirect_keys {
        if !(from_star && k == "default") {
            out.insert(k);
        }
    }
    for star in star_exports {
        collect_export_names_inner(vm_id, &star, visited, out, true);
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
}

impl Vm {
    /// Installs or clears the host [`ModuleLoader`] used for static and dynamic imports.
    pub fn set_module_loader(&mut self, loader: Option<Box<dyn ModuleLoader>>) {
        self.module_loader = loader;
    }

    /// Evicts a single cached ES module by its resolved URL so its namespace and closure
    /// graph can be reclaimed on the next major GC. Returns `true` if the URL was present.
    pub fn evict_module(&mut self, url: &str) -> bool {
        let vm_id = std::ptr::from_ref(self) as usize;
        MODULE_EXPORT_META.with(|map| {
            map.borrow_mut().remove(&(vm_id, url.to_owned()));
        });
        MODULE_EVALUATING.with(|set| {
            set.borrow_mut().remove(&(vm_id, url.to_owned()));
        });
        MODULE_EVAL_ERRORS.with(|map| {
            map.borrow_mut().remove(&(vm_id, url.to_owned()));
        });
        self.cur_realm.modules.remove(&format!("{url}\0defer"));
        self.cur_realm.modules.remove(&format!("{url}\0ns"));
        self.cur_realm.modules.remove(&format!("{url}\0eval_err"));
        self.cur_realm.modules.remove(url).is_some()
    }

    /// Evicts all cached ES modules whose resolved URL starts with `prefix` (e.g. a torn-down
    /// iframe's `axp-frame://{slot}/{gen}|` prefix). Returns the number of evicted entries.
    pub fn evict_modules_with_prefix(&mut self, prefix: &str) -> usize {
        let vm_id = std::ptr::from_ref(self) as usize;
        MODULE_EXPORT_META.with(|map| {
            map.borrow_mut()
                .retain(|(id, url), _| *id != vm_id || !url.starts_with(prefix));
        });
        MODULE_EVALUATING.with(|set| {
            set.borrow_mut()
                .retain(|(id, url)| *id != vm_id || !url.starts_with(prefix));
        });
        MODULE_EVAL_ERRORS.with(|map| {
            map.borrow_mut()
                .retain(|(id, url), _| *id != vm_id || !url.starts_with(prefix));
        });
        let before = self
            .cur_realm
            .modules
            .keys()
            .filter(|url| !url.contains('\0'))
            .count();
        self.cur_realm
            .modules
            .retain(|url, _| !url.starts_with(prefix));
        let after = self
            .cur_realm
            .modules
            .keys()
            .filter(|url| !url.contains('\0'))
            .count();
        before - after
    }

    /// Clears all cached ES module namespaces from this VM. Returns the number of evicted entries.
    pub fn clear_modules(&mut self) -> usize {
        let vm_id = std::ptr::from_ref(self) as usize;
        MODULE_EXPORT_META.with(|map| {
            map.borrow_mut().retain(|(id, _), _| *id != vm_id);
        });
        MODULE_EVALUATING.with(|set| {
            set.borrow_mut().retain(|(id, _)| *id != vm_id);
        });
        MODULE_EVAL_ERRORS.with(|map| {
            map.borrow_mut().retain(|(id, _), _| *id != vm_id);
        });
        let count = self
            .cur_realm
            .modules
            .keys()
            .filter(|url| !url.contains('\0'))
            .count();
        self.cur_realm.modules.clear();
        count
    }

    /// Purges thread-local module metadata left over when a previous `Vm` at the same
    /// address was dropped without clearing `self.modules`.
    fn purge_stale_module_tls(&self) {
        if self.cur_realm.modules.is_empty() {
            let vm_id = std::ptr::from_ref(self) as usize;
            MODULE_EXPORT_META.with(|map| {
                map.borrow_mut().retain(|(id, _), _| *id != vm_id);
            });
            MODULE_EVALUATING.with(|set| {
                set.borrow_mut().retain(|(id, _)| *id != vm_id);
            });
            MODULE_EVAL_ERRORS.with(|map| {
                map.borrow_mut().retain(|(id, _), _| *id != vm_id);
            });
        }
    }

    /// Returns the cached runtime evaluation error for `resolved` only if this VM
    /// actually holds an entry for `resolved`, preventing cross-VM address-reuse collisions.
    fn get_module_eval_error(&mut self, resolved: &str) -> Option<(EcmaError, Option<JsValue>)> {
        self.purge_stale_module_tls();
        if !self.cur_realm.modules.contains_key(resolved) {
            return None;
        }
        let vm_id = std::ptr::from_ref(self) as usize;
        MODULE_EVAL_ERRORS.with(|map| map.borrow().get(&(vm_id, resolved.to_owned())).cloned())
    }

    /// Parses, links, and evaluates an ES module source string at `url`.
    ///
    /// Returns the module's live namespace object handle as a [`JsValue`].
    pub fn eval_module(&mut self, url: &str, source: &str) -> EcmaResult<JsValue> {
        self.eval_module_with_phase(url, source).map_err(|(_, e)| e)
    }

    /// Parses, links, and evaluates an ES module source string at `url`,
    /// reporting the [`EvalPhase`] if an error occurs.
    ///
    /// Returns the module's live namespace object handle as a [`JsValue`].
    pub fn eval_module_with_phase(
        &mut self,
        url: &str,
        source: &str,
    ) -> Result<JsValue, (EvalPhase, EcmaError)> {
        self.pending_exception = None;
        let ns = self.load_and_eval_module(url, source, None)?;
        Ok(JsValue::from_handle(ns))
    }

    /// Resolves, loads, and evaluates a module `specifier` relative to `referrer`.
    pub(crate) fn eval_module_specifier(
        &mut self,
        specifier: &str,
        referrer: &str,
        import_type: Option<&str>,
    ) -> EcmaResult<Handle> {
        let (resolved, raw_ns) = self
            .resolve_and_eval_module(specifier, referrer, import_type)
            .map_err(|(_, e)| e)?;
        self.get_or_alloc_module_namespace(&resolved, raw_ns)
    }

    /// Resolves and defers a module `specifier` relative to `referrer` (`import.defer`).
    ///
    /// Per ECMA-262 `ContinueDynamicImport`, any transitive dependencies that contain
    /// top-level `await` (and their synchronous dependencies) are evaluated eagerly,
    /// while the deferred module itself remains unevaluated until first access.
    pub(crate) fn defer_module_specifier(
        &mut self,
        specifier: &str,
        referrer: &str,
        import_type: Option<&str>,
    ) -> EcmaResult<Handle> {
        let (resolved, proxy_h) = self
            .resolve_and_defer_module(specifier, referrer, import_type)
            .map_err(|(_, e)| e)?;
        if import_type.is_none() {
            let mut seen = HashSet::new();
            let mut async_deps = Vec::new();
            self.gather_async_transitive_deps(&resolved, &mut seen, &mut async_deps)?;
            for (dep_url, dep_src) in async_deps {
                self.load_and_eval_module(&dep_url, &dep_src, None)
                    .map_err(|(_, e)| e)?;
            }
        }
        Ok(proxy_h)
    }

    fn get_or_cache_module_meta(
        &mut self,
        source: &str,
        import_type: Option<&str>,
    ) -> Result<Arc<ModuleStaticMeta>, (EvalPhase, EcmaError)> {
        if let Some(meta) = self.script_cache.get_module_meta(source, import_type) {
            return Ok(meta);
        }
        let (_, meta, _) = self.compile_and_cache_module(source, import_type)?;
        Ok(meta)
    }

    fn compile_and_cache_module(
        &mut self,
        source: &str,
        import_type: Option<&str>,
    ) -> CompiledModuleResult {
        self.stats.script_cache_misses = self.stats.script_cache_misses.saturating_add(1);
        let program = Parser::parse_module_source(source).map_err(|e| (EvalPhase::Parse, e))?;
        let meta = Arc::new(collect_module_static_meta(&program));
        let (mut protos, entry_id) = Compiler::compile_module(
            &program,
            meta.imported_bindings.clone(),
            meta.exported_bindings.clone(),
        )
        .map_err(|e| (EvalPhase::Parse, e))?;
        let count = protos.len();
        let remap = self.rebase_and_load_protos_with_map(&mut protos);
        let entry_pid = remap.map(entry_id);
        let proto_ids = remap.into_proto_ids(count);
        if self.script_cache_cap() > 0 {
            self.script_cache.insert_module(
                source,
                import_type,
                entry_pid,
                proto_ids.clone(),
                Arc::clone(&meta),
            );
            self.sync_script_cache_bytes();
            self.evict_script_cache_over_cap();
        }
        Ok((entry_pid, meta, proto_ids))
    }

    fn get_or_compile_module_cached(
        &mut self,
        source: &str,
        import_type: Option<&str>,
    ) -> Result<(u32, Arc<ModuleStaticMeta>), (EvalPhase, EcmaError)> {
        if let Some((entry_pid, meta, _proto_ids)) =
            self.script_cache.get_and_touch_module(source, import_type)
        {
            self.stats.script_cache_hits = self.stats.script_cache_hits.saturating_add(1);
            return Ok((entry_pid, meta));
        }
        let (entry_pid, meta, _) = self.compile_and_cache_module(source, import_type)?;
        Ok((entry_pid, meta))
    }

    fn gather_async_transitive_deps(
        &mut self,
        resolved: &str,
        seen: &mut HashSet<String>,
        out: &mut Vec<(String, String)>,
    ) -> EcmaResult<()> {
        if !seen.insert(resolved.to_owned()) {
            return Ok(());
        }
        let vm_id = std::ptr::from_ref(self) as usize;
        if self.cur_realm.modules.contains_key(resolved)
            || MODULE_EVALUATING.with(|set| set.borrow().contains(&(vm_id, resolved.to_owned())))
        {
            return Ok(());
        }
        let source = {
            let Some(loader) = self.module_loader.as_ref() else {
                return Ok(());
            };
            loader.load(resolved, None)?
        };
        let meta = self
            .get_or_cache_module_meta(&source, None)
            .map_err(|(_, e)| e)?;
        if meta.has_top_level_await {
            out.push((resolved.to_owned(), source));
            return Ok(());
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
        for spec in child_specs {
            let child_url = {
                let Some(loader) = self.module_loader.as_ref() else {
                    return Ok(());
                };
                loader.resolve(&spec, resolved)?
            };
            self.gather_async_transitive_deps(&child_url, seen, out)?;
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

        let vm_id = std::ptr::from_ref(self) as usize;
        let mut export_set: HashSet<String> = self
            .own_keys(JsValue::from_handle(raw_ns))
            .into_iter()
            .filter(|k| !Vm::is_symbol_key(k) && tag_key.as_deref() != Some(k.as_str()))
            .collect();
        for name in collect_module_export_names(vm_id, resolved) {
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
        }))
    }

    fn resolve_and_eval_module(
        &mut self,
        specifier: &str,
        referrer: &str,
        import_type: Option<&str>,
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
        if let Some((err, exc_val)) = self.get_module_eval_error(&resolved) {
            if let Some(v) = exc_val {
                self.pending_exception = Some(v);
            }
            return Err((EvalPhase::Runtime, err));
        }
        if let Some(existing) = self.cur_realm.modules.get(&resolved).copied() {
            return Ok((resolved, existing));
        }
        let source = {
            let Some(loader) = self.module_loader.as_ref() else {
                return Err((
                    EvalPhase::Resolution,
                    EcmaError::TypeError(format!(
                        "No ModuleLoader registered to resolve '{specifier}'"
                    )),
                ));
            };
            loader
                .load(&resolved, import_type)
                .map_err(|e| (EvalPhase::Resolution, e))?
        };
        let handle = self
            .load_and_eval_module(&resolved, &source, import_type)
            .map_err(|(phase, e)| {
                let phase = if phase == EvalPhase::Parse {
                    EvalPhase::Resolution
                } else {
                    phase
                };
                (phase, e)
            })?;
        Ok((resolved, handle))
    }

    fn resolve_and_defer_module(
        &mut self,
        specifier: &str,
        referrer: &str,
        import_type: Option<&str>,
    ) -> Result<(String, Handle), (EvalPhase, EcmaError)> {
        let Some(loader) = self.module_loader.as_ref() else {
            return Err((
                EvalPhase::Resolution,
                EcmaError::TypeError(format!(
                    "No ModuleLoader registered to resolve '{specifier}'"
                )),
            ));
        };
        let resolved = loader
            .resolve(specifier, referrer)
            .map_err(|e| (EvalPhase::Resolution, e))?;
        self.purge_stale_module_tls();
        let defer_key = format!("{resolved}\0defer");
        if let Some(existing) = self.cur_realm.modules.get(&defer_key).copied() {
            return Ok((resolved, existing));
        }
        let source = loader
            .load(&resolved, import_type)
            .map_err(|e| (EvalPhase::Resolution, e))?;
        let vm_id = std::ptr::from_ref(self) as usize;
        if import_type == Some("json") {
            let _ = crate::builtins::parse_json_str(self, &source)
                .map_err(|e| (EvalPhase::Resolution, e))?;
            let mut meta = ModuleExportMeta::default();
            meta.local_exports
                .insert("default".into(), "default".into());
            MODULE_EXPORT_META.with(|map| {
                map.borrow_mut().insert((vm_id, resolved.clone()), meta);
            });
        } else if import_type == Some("text") {
            let mut meta = ModuleExportMeta::default();
            meta.local_exports
                .insert("default".into(), "default".into());
            MODULE_EXPORT_META.with(|map| {
                map.borrow_mut().insert((vm_id, resolved.clone()), meta);
            });
        } else {
            let meta = self
                .get_or_cache_module_meta(&source, import_type)
                .map_err(|(_, e)| (EvalPhase::Resolution, e))?;
            self.register_module_meta(vm_id, &resolved, &meta);
        }
        let proxy_h = self
            .alloc_deferred_namespace(resolved.clone(), source, import_type.map(str::to_owned))
            .map_err(|e| (EvalPhase::Runtime, e))?;
        self.cur_realm.modules.insert(defer_key, proxy_h);
        Ok((resolved, proxy_h))
    }

    /// ECMA-262 `ReadyForSyncExecution(module, seen)` for deferred module namespaces.
    fn ready_for_sync_execution(
        &self,
        resolved: &str,
        import_type: Option<&str>,
        seen: &mut HashSet<String>,
    ) -> bool {
        if !seen.insert(resolved.to_owned()) {
            return true;
        }
        let vm_id = std::ptr::from_ref(self) as usize;
        if MODULE_EVALUATING.with(|set| set.borrow().contains(&(vm_id, resolved.to_owned()))) {
            return false;
        }
        if self.cur_realm.modules.contains_key(resolved) {
            return true;
        }
        if import_type.is_some() {
            return true;
        }
        let Some(loader) = self.module_loader.as_ref() else {
            return true;
        };
        let Ok(source) = loader.load(resolved, None) else {
            return true;
        };
        let Ok(program) = Parser::parse_module_source(&source) else {
            return true;
        };
        if has_top_level_await(&program.body) {
            return false;
        }
        for stmt in &program.body {
            match stmt {
                Stmt::Import(imp) if !imp.deferred && !imp.source_phase => {
                    if let Ok(child_url) = loader.resolve(&imp.source, resolved)
                        && !self.ready_for_sync_execution(
                            &child_url,
                            imp.import_type.as_deref(),
                            seen,
                        )
                    {
                        return false;
                    }
                }
                Stmt::Export(ExportDecl::Named {
                    source: Some(src), ..
                })
                | Stmt::Export(ExportDecl::All { source: src, .. }) => {
                    if let Ok(child_url) = loader.resolve(src, resolved)
                        && !self.ready_for_sync_execution(&child_url, None, seen)
                    {
                        return false;
                    }
                }
                _ => {}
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
        if let Some((err, exc_val)) = self.get_module_eval_error(resolved) {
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
        self.load_and_eval_module(resolved, source, import_type)
            .map_err(|(_, e)| e)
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

        let vm_id = std::ptr::from_ref(self) as usize;
        let export_set: HashSet<String> = collect_module_export_names(vm_id, &resolved)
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

        self.heap.alloc(HeapObject::Proxy(JsProxy {
            target: JsValue::from_handle(target_h),
            handler: JsValue::from_handle(handler_h),
            revoked: false,
            callable: false,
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

    fn load_and_eval_module(
        &mut self,
        resolved: &str,
        source: &str,
        import_type: Option<&str>,
    ) -> Result<Handle, (EvalPhase, EcmaError)> {
        let vm_id = std::ptr::from_ref(self) as usize;
        if let Some((err, exc_val)) = self.get_module_eval_error(resolved) {
            if let Some(v) = exc_val {
                self.pending_exception = Some(v);
            }
            return Err((EvalPhase::Runtime, err));
        }
        if let Some(existing) = self.cur_realm.modules.get(resolved).copied() {
            return Ok(existing);
        }
        MODULE_EVAL_ERRORS.with(|map| {
            map.borrow_mut().remove(&(vm_id, resolved.to_owned()));
        });

        // Pre-allocate and register the namespace object before evaluating body
        // so cyclic imports share the exact same live namespace object.
        let ns_handle = self
            .heap
            .alloc_object(self.cur_realm.object_proto)
            .map_err(|e| (EvalPhase::Runtime, e))?;
        self.cur_realm
            .modules
            .insert(resolved.to_owned(), ns_handle);

        MODULE_EVALUATING.with(|set| {
            set.borrow_mut().insert((vm_id, resolved.to_owned()));
        });
        let res = (|| {
            if import_type == Some("json") {
                let parsed = crate::builtins::parse_json_str(self, source)
                    .map_err(|e| (EvalPhase::Parse, e))?;
                let _ = self
                    .heap
                    .set_property(ns_handle, "default", parsed, &mut self.shapes)
                    .map_err(|e| (EvalPhase::Runtime, e))?;
                let mut meta = ModuleExportMeta::default();
                meta.local_exports
                    .insert("default".into(), "default".into());
                MODULE_EXPORT_META.with(|map| {
                    map.borrow_mut().insert((vm_id, resolved.to_owned()), meta);
                });
                return Ok(ns_handle);
            }
            if import_type == Some("text") {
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
                MODULE_EXPORT_META.with(|map| {
                    map.borrow_mut().insert((vm_id, resolved.to_owned()), meta);
                });
                return Ok(ns_handle);
            }

            let (entry_pid, meta) = self.get_or_compile_module_cached(source, import_type)?;
            self.register_module_meta(vm_id, resolved, &meta);

            let (dep_handles, star_reexports) =
                self.link_module_deps(vm_id, resolved, ns_handle, &meta)?;

            let url_val = self
                .heap
                .alloc_string(resolved)
                .map_err(|e| (EvalPhase::Runtime, e))?;
            let mod_ctx = self
                .heap
                .alloc_context(None, 2 + dep_handles.len())
                .map_err(|e| (EvalPhase::Runtime, e))?;
            let _ = self
                .heap
                .set_context_slot(mod_ctx, 0, JsValue::from_handle(ns_handle));
            let _ = self.heap.set_context_slot(mod_ctx, 1, url_val);
            for (i, h) in dep_handles.into_iter().enumerate() {
                let _ =
                    self.heap
                        .set_context_slot(mod_ctx, (2 + i) as u16, JsValue::from_handle(h));
            }

            let prev_url = self
                .cur_realm
                .current_module_url
                .replace(resolved.to_owned());
            let is_async = self
                .protos
                .get(entry_pid as usize)
                .is_some_and(|p| p.is_async);
            let run_res = self.run_script_with_context(
                entry_pid,
                Some(mod_ctx),
                source.as_bytes().contains(&b'`'),
            );
            let drain_res = match &run_res {
                Ok(completion) => {
                    // A top-level `await` leaves the body's promise as the completion.
                    let body = completion
                        .as_handle()
                        .filter(|h| is_async && h.kind() == crate::value::HeapKind::Promise);
                    let root_mark = self.save_roots();
                    self.push_root(*completion);
                    let drained = self
                        .drain_microtasks()
                        .and_then(|()| self.check_module_body(body));
                    self.restore_roots(root_mark);
                    drained
                }
                Err(_) => Ok(()),
            };
            self.cur_realm.current_module_url = prev_url;
            run_res.map_err(|e| (EvalPhase::Runtime, e))?;
            drain_res.map_err(|e| (EvalPhase::Runtime, e))?;
            self.evict_script_cache_over_cap();

            // Post-eval pass for cyclic `export *` re-exports whose dependencies
            // populated additional keys after linking began.
            for dep_ns in star_reexports {
                let keys = self.own_keys(JsValue::from_handle(dep_ns));
                for key in keys {
                    if key != "default"
                        && !is_export_ambiguous(vm_id, resolved, &key)
                        && self
                            .heap
                            .get_own_property(ns_handle, &key, &self.shapes)
                            .is_none()
                    {
                        self.define_reexport_getter(ns_handle, dep_ns, &key, &key)
                            .map_err(|e| (EvalPhase::Runtime, e))?;
                    }
                }
            }

            Ok(ns_handle)
        })();
        MODULE_EVALUATING.with(|set| {
            set.borrow_mut().remove(&(vm_id, resolved.to_owned()));
        });
        if let Err((phase, ref err)) = res {
            if phase == EvalPhase::Runtime {
                let exc_val = self.pending_exception;
                if let Some(h) = exc_val.and_then(JsValue::as_handle) {
                    self.cur_realm
                        .modules
                        .insert(format!("{resolved}\0eval_err"), h);
                }
                MODULE_EVAL_ERRORS.with(|map| {
                    map.borrow_mut()
                        .insert((vm_id, resolved.to_owned()), (err.clone(), exc_val));
                });
            } else {
                MODULE_EXPORT_META.with(|map| {
                    map.borrow_mut().remove(&(vm_id, resolved.to_owned()));
                });
                self.cur_realm.modules.remove(resolved);
            }
        }
        res
    }

    fn register_module_meta(&self, vm_id: usize, resolved: &str, static_meta: &ModuleStaticMeta) {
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
            if let Some(def_name) = &imp.default_binding {
                import_entries.insert(def_name.clone(), (target_url.clone(), "default".into()));
            }
            if let Some(ns_name) = &imp.namespace_binding {
                import_entries.insert(ns_name.clone(), (target_url.clone(), "*namespace*".into()));
            }
            for (local, imported) in &imp.named {
                import_entries.insert(local.clone(), (target_url.clone(), imported.clone()));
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
                ModuleReexportMeta::Named { source, specs, .. } => {
                    if let Some(target_url) = self
                        .module_loader
                        .as_ref()
                        .and_then(|l| l.resolve(source, resolved).ok())
                    {
                        for (local, exported) in specs {
                            meta.indirect_exports
                                .insert(exported.clone(), (target_url.clone(), local.clone()));
                        }
                    }
                }
                ModuleReexportMeta::All {
                    namespace, source, ..
                } => {
                    if let Some(alias) = namespace {
                        if let Some(target_url) = self
                            .module_loader
                            .as_ref()
                            .and_then(|l| l.resolve(source, resolved).ok())
                        {
                            meta.indirect_exports
                                .insert(alias.clone(), (target_url, "*namespace*".into()));
                        } else {
                            meta.local_exports
                                .insert(alias.clone(), "*namespace*".into());
                        }
                    } else if let Some(target_url) = self
                        .module_loader
                        .as_ref()
                        .and_then(|l| l.resolve(source, resolved).ok())
                    {
                        meta.star_exports.push(target_url);
                    }
                }
            }
        }
        MODULE_EXPORT_META.with(|map| {
            map.borrow_mut().insert((vm_id, resolved.to_owned()), meta);
        });
    }

    fn link_module_deps(
        &mut self,
        vm_id: usize,
        referrer: &str,
        ns_handle: Handle,
        static_meta: &ModuleStaticMeta,
    ) -> Result<(Vec<Handle>, Vec<Handle>), (EvalPhase, EcmaError)> {
        let mut raw_deps: Vec<Option<Handle>> = vec![None; static_meta.imports.len()];
        let mut proxy_deps: Vec<Option<Handle>> = vec![None; static_meta.imports.len()];
        let mut star_reexports = Vec::new();

        for entry in &static_meta.dep_order {
            match *entry {
                ModuleDepOrder::Import(idx) => {
                    let imp = &static_meta.imports[idx];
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
                            referrer,
                            imp.import_type.as_deref(),
                        )?;
                        if imp.import_type.is_none() {
                            let mut seen = HashSet::new();
                            let mut async_deps = Vec::new();
                            self.gather_async_transitive_deps(
                                &dep_resolved,
                                &mut seen,
                                &mut async_deps,
                            )
                            .map_err(|e| (EvalPhase::Resolution, e))?;
                            for (dep_url, dep_src) in async_deps {
                                self.load_and_eval_module(&dep_url, &dep_src, None)?;
                            }
                        }
                        proxy_deps[idx] = Some(dep_ns);
                        continue;
                    }
                    let (dep_resolved, dep_ns) = self.resolve_and_eval_module(
                        &imp.source,
                        referrer,
                        imp.import_type.as_deref(),
                    )?;
                    raw_deps[idx] = Some(dep_ns);

                    if imp.default_binding.is_some() {
                        resolve_export_checked(vm_id, &dep_resolved, "default", &imp.source)?;
                    }
                    if imp.namespace_binding.is_some() {
                        let dep_ns_obj = self
                            .get_or_alloc_module_namespace(&dep_resolved, dep_ns)
                            .map_err(|e| (EvalPhase::Resolution, e))?;
                        proxy_deps[idx] = Some(dep_ns_obj);
                    }
                    for (_, imported) in &imp.named {
                        resolve_export_checked(vm_id, &dep_resolved, imported, &imp.source)?;
                    }
                }
                ModuleDepOrder::Reexport(idx) => match &static_meta.reexports[idx] {
                    ModuleReexportMeta::Named {
                        source,
                        import_type,
                        specs,
                    } => {
                        let (_, dep_ns) =
                            self.resolve_and_eval_module(source, referrer, import_type.as_deref())?;
                        for (local, exported) in specs {
                            resolve_export_checked(vm_id, referrer, exported, source)?;
                            self.define_reexport_getter(ns_handle, dep_ns, exported, local)
                                .map_err(|e| (EvalPhase::Resolution, e))?;
                        }
                    }
                    ModuleReexportMeta::All {
                        namespace,
                        source,
                        import_type,
                    } => {
                        let (dep_resolved, dep_ns) =
                            self.resolve_and_eval_module(source, referrer, import_type.as_deref())?;
                        if let Some(alias) = namespace {
                            let dep_ns_obj = self
                                .get_or_alloc_module_namespace(&dep_resolved, dep_ns)
                                .map_err(|e| (EvalPhase::Resolution, e))?;
                            let _ = self
                                .heap
                                .set_property(
                                    ns_handle,
                                    alias,
                                    JsValue::from_handle(dep_ns_obj),
                                    &mut self.shapes,
                                )
                                .map_err(|e| (EvalPhase::Resolution, e))?;
                        } else {
                            star_reexports.push(dep_ns);
                            let keys = self.own_keys(JsValue::from_handle(dep_ns));
                            for key in keys {
                                if key != "default" && !is_export_ambiguous(vm_id, referrer, &key) {
                                    self.define_reexport_getter(ns_handle, dep_ns, &key, &key)
                                        .map_err(|e| (EvalPhase::Resolution, e))?;
                                }
                            }
                        }
                    }
                },
            }
        }

        let mut dep_handles = Vec::with_capacity(static_meta.dep_slots.len());
        for &(imp_idx, is_ns) in &static_meta.dep_slots {
            let h = if is_ns {
                proxy_deps[imp_idx].unwrap_or(ns_handle)
            } else {
                raw_deps[imp_idx].unwrap_or(ns_handle)
            };
            dep_handles.push(h);
        }
        Ok((dep_handles, star_reexports))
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
                Ok(JsValue::undefined())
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
            Stmt::Export(exp) => match exp {
                ExportDecl::Decl(inner) => {
                    decl_exports.clear();
                    collect_decl_exports(inner, &mut decl_exports);
                    for (local, exported) in decl_exports.drain() {
                        meta.local_exports.push((exported.clone(), local.clone()));
                        meta.exported_bindings.insert(local, exported);
                    }
                }
                ExportDecl::Default(expr) => {
                    let local = match &**expr {
                        crate::ast::Expr::Function(f) => {
                            if let Some(name) = &f.name {
                                meta.exported_bindings
                                    .insert(name.clone(), "default".into());
                                name.clone()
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

fn collect_decl_exports(stmt: &Stmt, out: &mut HashMap<String, String>) {
    match stmt {
        Stmt::VarDecl { pattern, .. } => collect_pattern_names(pattern, out),
        Stmt::Block(stmts) | Stmt::VarDeclList(stmts) => {
            for s in stmts {
                collect_decl_exports(s, out);
            }
        }
        Stmt::Function(f) => {
            if let Some(name) = &f.name {
                out.insert(name.clone(), name.clone());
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

fn collect_pattern_names(pattern: &crate::ast::Pattern, out: &mut HashMap<String, String>) {
    match pattern {
        crate::ast::Pattern::Ident(name) => {
            out.insert(name.clone(), name.clone());
        }
        crate::ast::Pattern::Array(elems) => {
            for elem in elems {
                if let Some(pat) = &elem.pattern {
                    collect_pattern_names(pat, out);
                }
            }
        }
        crate::ast::Pattern::Object(props) => {
            for prop in props {
                match prop {
                    crate::ast::ObjectPatProp::Key { pattern, .. } => {
                        collect_pattern_names(pattern, out);
                    }
                    crate::ast::ObjectPatProp::Rest(name) => {
                        out.insert(name.clone(), name.clone());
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
        Stmt::Expr(e) | Stmt::Throw(e) => expr_has_await(e),
        Stmt::Return(opt) => opt.as_ref().is_some_and(expr_has_await),
        Stmt::Block(ss) | Stmt::VarDeclList(ss) => has_top_level_await(ss),
        Stmt::VarDecl { init, .. } => init.as_ref().is_some_and(expr_has_await),
        Stmt::Labeled { body, .. } => stmt_has_await(body),
        Stmt::Switch { discr, cases } => {
            expr_has_await(discr)
                || cases.iter().any(|c| {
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
        Stmt::For {
            init,
            cond,
            update,
            body,
        } => {
            let init_has = match init {
                Some(crate::ast::ForInit::Vars(_, decls)) => decls
                    .iter()
                    .any(|(_, e)| e.as_ref().is_some_and(expr_has_await)),
                Some(crate::ast::ForInit::Expr(e)) => expr_has_await(e),
                None => false,
            };
            init_has
                || cond.as_ref().is_some_and(expr_has_await)
                || update.as_ref().is_some_and(expr_has_await)
                || stmt_has_await(body)
        }
        Stmt::ForOf {
            iterable,
            body,
            is_await,
            ..
        } => *is_await || expr_has_await(iterable) || stmt_has_await(body),
        Stmt::ForIn { object, body, .. } => expr_has_await(object) || stmt_has_await(body),
        Stmt::Try(t) => {
            has_top_level_await(&t.block)
                || t.catch_body.as_deref().is_some_and(has_top_level_await)
                || t.finally_body.as_deref().is_some_and(has_top_level_await)
        }
        Stmt::With { object, body } => expr_has_await(object) || stmt_has_await(body),
        Stmt::Export(ex) => match ex {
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
        Expr::Await(_) => true,
        Expr::Function(_) | Expr::Class(_) => false,
        Expr::Number(_)
        | Expr::BigInt(_)
        | Expr::String(_)
        | Expr::RegExp { .. }
        | Expr::Bool(_)
        | Expr::Null
        | Expr::This
        | Expr::NewTarget
        | Expr::Super
        | Expr::Ident(_)
        | Expr::TemplateObject { .. }
        | Expr::ImportMeta => false,
        Expr::Array(elems) => elems.iter().any(|e| match e {
            ArrayElem::Value(x) | ArrayElem::Spread(x) => expr_has_await(x),
            ArrayElem::Hole => false,
        }),
        Expr::Object(props) => props.iter().any(|p| match p {
            ObjectProp::KeyValue { key, value, .. } => expr_has_await(key) || expr_has_await(value),
            ObjectProp::Accessor { key, computed, .. } => *computed && expr_has_await(key),
            ObjectProp::Spread(x) => expr_has_await(x),
        }),
        Expr::Template { exprs, .. } | Expr::Sequence(exprs) => exprs.iter().any(expr_has_await),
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
