//! Per-`Vm` cache of compiled script, indirect-`eval`, and `new Function` prototypes.
//!
//! Entries hold zero GC `Handle` or `JsValue` references so cached scripts never retain
//! page objects across reloads.

use std::hash::{Hash, Hasher};
use std::sync::Arc;

use crate::fxhash::{FxHashMap, FxHasher};

/// Maximum default byte budget for cached scripts (64 MiB).
pub(crate) const MAX_SCRIPT_CACHE_BYTES: usize = 64 * 1024 * 1024;

/// Compilation entry kind distinguishing cache keys that share identical source text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ScriptCacheKind {
    /// Classic script evaluated via `Realm::eval` / `Vm::eval_source`.
    Script,
    /// ES module evaluated via `Vm::load_and_eval_module`.
    Module,
    /// Indirect `eval(src)` call (never direct `eval`).
    IndirectEval,
    /// Dynamic function compiled via `Function(...)` / `new Function(...)` and variants.
    NewFunction,
}

/// Static AST metadata for a single `import` declaration inside an ES module.
#[derive(Debug, Clone)]
pub(crate) struct ModuleImportMeta {
    pub(crate) source: String,
    pub(crate) import_type: Option<String>,
    pub(crate) deferred: bool,
    pub(crate) source_phase: bool,
    pub(crate) default_binding: Option<String>,
    pub(crate) namespace_binding: Option<String>,
    pub(crate) named: Vec<(String, String)>,
}

/// Static AST metadata for a single `export ... from` declaration inside an ES module.
#[derive(Debug, Clone)]
pub(crate) enum ModuleReexportMeta {
    Named {
        source: String,
        import_type: Option<String>,
        specs: Vec<(String, String)>,
    },
    All {
        namespace: Option<String>,
        source: String,
        import_type: Option<String>,
    },
}

/// Source-order entry referencing an item in [`ModuleStaticMeta::imports`] or
/// [`ModuleStaticMeta::reexports`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ModuleDepOrder {
    Import(usize),
    Reexport(usize),
}

/// URL-free, Handle-free static metadata extracted from a parsed ES module.
///
/// Stored inside [`CachedScript`] so cache hits can run export linking,
/// namespace setup, and `gather_async_transitive_deps` without re-parsing.
#[derive(Debug, Clone, Default)]
pub(crate) struct ModuleStaticMeta {
    pub(crate) has_top_level_await: bool,
    /// Ordered dependency slots placed at `mod_ctx` slots `2 + idx`.
    /// Each entry is `(imports_idx, is_namespace_proxy)`.
    pub(crate) dep_slots: Vec<(usize, bool)>,
    /// Source-statement order of `import`, `export ... from`, and `export * from`.
    pub(crate) dep_order: Vec<ModuleDepOrder>,
    pub(crate) imports: Vec<ModuleImportMeta>,
    pub(crate) reexports: Vec<ModuleReexportMeta>,
    /// Local exports: `(exported_name, local_name)`.
    pub(crate) local_exports: Vec<(String, String)>,
    /// Local named exports (`export { local as exported }` without `from`).
    pub(crate) named_exports: Vec<(String, String)>,
    /// Maps local imported identifier -> `(mod_ctx_slot, exported_name)`.
    /// Empty `exported_name` means the slot holds the namespace object itself.
    pub(crate) imported_bindings: std::collections::HashMap<String, (u16, String)>,
    /// Maps local exported identifier -> exported property name on `mod_ctx[0]`.
    pub(crate) exported_bindings: std::collections::HashMap<String, String>,
}

impl ModuleStaticMeta {
    /// Approximate heap bytes owned by this module metadata.
    pub(crate) fn heap_bytes(&self) -> usize {
        fn opt_str_bytes(s: &Option<String>) -> usize {
            s.as_ref().map_or(0, String::capacity)
        }
        fn pair_vec_bytes(v: &[(String, String)]) -> usize {
            v.len()
                .saturating_mul(std::mem::size_of::<(String, String)>())
                .saturating_add(
                    v.iter()
                        .map(|(a, b)| a.capacity().saturating_add(b.capacity()))
                        .sum::<usize>(),
                )
        }
        let mut bytes = self
            .dep_slots
            .capacity()
            .saturating_mul(std::mem::size_of::<(usize, bool)>())
            .saturating_add(
                self.dep_order
                    .capacity()
                    .saturating_mul(std::mem::size_of::<ModuleDepOrder>()),
            )
            .saturating_add(pair_vec_bytes(&self.local_exports))
            .saturating_add(pair_vec_bytes(&self.named_exports));
        for imp in &self.imports {
            bytes = bytes
                .saturating_add(std::mem::size_of::<ModuleImportMeta>())
                .saturating_add(imp.source.capacity())
                .saturating_add(opt_str_bytes(&imp.import_type))
                .saturating_add(opt_str_bytes(&imp.default_binding))
                .saturating_add(opt_str_bytes(&imp.namespace_binding))
                .saturating_add(pair_vec_bytes(&imp.named));
        }
        for re in &self.reexports {
            bytes = bytes.saturating_add(std::mem::size_of::<ModuleReexportMeta>());
            match re {
                ModuleReexportMeta::Named {
                    source,
                    import_type,
                    specs,
                } => {
                    bytes = bytes
                        .saturating_add(source.capacity())
                        .saturating_add(opt_str_bytes(import_type))
                        .saturating_add(pair_vec_bytes(specs));
                }
                ModuleReexportMeta::All {
                    namespace,
                    source,
                    import_type,
                } => {
                    bytes = bytes
                        .saturating_add(opt_str_bytes(namespace))
                        .saturating_add(source.capacity())
                        .saturating_add(opt_str_bytes(import_type));
                }
            }
        }
        bytes = bytes.saturating_add(
            self.imported_bindings
                .capacity()
                .saturating_mul(std::mem::size_of::<(String, (u16, String))>())
                .saturating_add(
                    self.imported_bindings
                        .iter()
                        .map(|(k, (_, v))| k.capacity().saturating_add(v.capacity()))
                        .sum::<usize>(),
                ),
        );
        bytes = bytes.saturating_add(
            self.exported_bindings
                .capacity()
                .saturating_mul(std::mem::size_of::<(String, String)>())
                .saturating_add(
                    self.exported_bindings
                        .iter()
                        .map(|(k, v)| k.capacity().saturating_add(v.capacity()))
                        .sum::<usize>(),
                ),
        );
        bytes
    }
}

/// Pre-extracted top-level declaration metadata used to replay `predeclare_script_vars`
/// on a script cache hit without re-parsing or re-compiling.
#[derive(Debug, Clone, Default)]
pub(crate) struct ScriptDeclMeta {
    pub(crate) is_module: bool,
    pub(crate) is_strict: bool,
    pub(crate) is_strict_eval: bool,
    pub(crate) lex_names: Vec<String>,
    pub(crate) fn_names: Vec<String>,
    pub(crate) var_names: Vec<String>,
    pub(crate) annex_b_fn_names: Vec<String>,
    pub(crate) const_names: Vec<String>,
}

impl ScriptDeclMeta {
    /// Approximate heap bytes owned by this declaration metadata.
    pub(crate) fn heap_bytes(&self) -> usize {
        fn vec_strings_bytes(v: &Vec<String>) -> usize {
            v.capacity()
                .saturating_mul(std::mem::size_of::<String>())
                .saturating_add(v.iter().map(String::capacity).sum::<usize>())
        }
        vec_strings_bytes(&self.lex_names)
            .saturating_add(vec_strings_bytes(&self.fn_names))
            .saturating_add(vec_strings_bytes(&self.var_names))
            .saturating_add(vec_strings_bytes(&self.annex_b_fn_names))
            .saturating_add(vec_strings_bytes(&self.const_names))
    }
}

/// One cached compiled script entry. Holds no `Handle` or `JsValue` references.
#[derive(Debug, Clone)]
pub(crate) struct CachedScript {
    pub(crate) kind: ScriptCacheKind,
    pub(crate) strict: bool,
    pub(crate) import_type: Option<Arc<str>>,
    pub(crate) origin_key: Option<(Arc<str>, u32, u32)>,
    pub(crate) hash: u64,
    pub(crate) source: Arc<str>,
    pub(crate) entry_id: u32,
    pub(crate) proto_ids: Vec<u32>,
    pub(crate) decls: ScriptDeclMeta,
    pub(crate) module_meta: Option<Arc<ModuleStaticMeta>>,
    pub(crate) use_count: u32,
    pub(crate) last_used: u64,
    /// Bytes owned directly by this entry (`source` + `decls` + `module_meta` + `proto_ids`).
    /// Does not include `proto_external_bytes` or native JIT code bytes.
    pub(crate) metadata_bytes: usize,
}

impl CachedScript {
    /// Computes heap bytes owned by the entry itself (excluding protos and JIT code).
    fn compute_metadata_bytes(
        source: &Arc<str>,
        import_type: &Option<Arc<str>>,
        origin_key: &Option<(Arc<str>, u32, u32)>,
        proto_ids: &[u32],
        decls: &ScriptDeclMeta,
        module_meta: &Option<Arc<ModuleStaticMeta>>,
    ) -> usize {
        source
            .len()
            .saturating_add(import_type.as_ref().map_or(0, |s| s.len()))
            .saturating_add(origin_key.as_ref().map_or(0, |(u, _, _)| u.len()))
            .saturating_add(proto_ids.len().saturating_mul(std::mem::size_of::<u32>()))
            .saturating_add(decls.heap_bytes())
            .saturating_add(module_meta.as_ref().map_or(0, |m| m.heap_bytes()))
    }
}

/// Per-`Vm` script cache keyed by `(hash(kind, strict, source), source.len())` with
/// exact string comparison on lookup.
#[derive(Debug, Default)]
pub(crate) struct ScriptCache {
    buckets: FxHashMap<(u64, usize), Vec<u64>>,
    entries: FxHashMap<u64, CachedScript>,
    pinned_protos: FxHashMap<u32, u64>,
    next_id: u64,
    clock: u64,
    metadata_bytes: usize,
}

impl ScriptCache {
    #[inline]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub(crate) fn metadata_bytes(&self) -> usize {
        self.metadata_bytes
    }

    #[inline]
    pub(crate) fn pinned_proto_ids(&self) -> impl Iterator<Item = u32> + '_ {
        self.pinned_protos.keys().copied()
    }

    #[inline]
    fn hash_key(
        kind: ScriptCacheKind,
        strict: bool,
        import_type: Option<&str>,
        origin_key: Option<(&str, u32, u32)>,
        source: &str,
    ) -> u64 {
        let mut hasher = FxHasher::default();
        kind.hash(&mut hasher);
        strict.hash(&mut hasher);
        import_type.hash(&mut hasher);
        origin_key.hash(&mut hasher);
        source.hash(&mut hasher);
        hasher.finish()
    }

    #[inline]
    fn find_entry_id(
        &self,
        kind: ScriptCacheKind,
        strict: bool,
        import_type: Option<&str>,
        origin_key: Option<(&str, u32, u32)>,
        source: &str,
    ) -> Option<(u64, u64)> {
        if self.entries.is_empty() {
            return None;
        }
        let hash = Self::hash_key(kind, strict, import_type, origin_key, source);
        let bucket = self.buckets.get(&(hash, source.len()))?;
        for &id in bucket {
            if let Some(entry) = self.entries.get(&id)
                && entry.kind == kind
                && entry.strict == strict
                && entry.import_type.as_deref() == import_type
                && entry
                    .origin_key
                    .as_ref()
                    .map(|(u, l, c)| (u.as_ref(), *l, *c))
                    == origin_key
                && entry.source.as_ref() == source
            {
                return Some((id, hash));
            }
        }
        None
    }

    /// Looks up a cached script without allocating, comparing `(kind, strict, origin_key, source)` exactly.
    /// On hit, updates `use_count` and `last_used` and returns `(entry_id, decls_snapshot, proto_ids)`.
    pub(crate) fn get_and_touch(
        &mut self,
        kind: ScriptCacheKind,
        strict: bool,
        origin_key: Option<(&str, u32, u32)>,
        source: &str,
    ) -> Option<(u32, ScriptDeclMeta, Vec<u32>)> {
        let (id, _) = self.find_entry_id(kind, strict, None, origin_key, source)?;
        self.clock = self.clock.wrapping_add(1);
        let clock = self.clock;
        let entry = self.entries.get_mut(&id)?;
        entry.use_count = entry.use_count.saturating_add(1);
        entry.last_used = clock;
        Some((entry.entry_id, entry.decls.clone(), entry.proto_ids.clone()))
    }

    /// Looks up a cached ES module by `(Module, true, import_type, source)`.
    /// On hit, updates `use_count` and `last_used` and returns `(entry_id, module_meta, proto_ids)`.
    pub(crate) fn get_and_touch_module(
        &mut self,
        source: &str,
        import_type: Option<&str>,
    ) -> Option<(u32, Arc<ModuleStaticMeta>, Vec<u32>)> {
        let (id, _) =
            self.find_entry_id(ScriptCacheKind::Module, true, import_type, None, source)?;
        self.clock = self.clock.wrapping_add(1);
        let clock = self.clock;
        let entry = self.entries.get_mut(&id)?;
        let meta = entry.module_meta.clone()?;
        entry.use_count = entry.use_count.saturating_add(1);
        entry.last_used = clock;
        Some((entry.entry_id, meta, entry.proto_ids.clone()))
    }

    /// Looks up a cached ES module's static metadata without incrementing `use_count`.
    pub(crate) fn get_module_meta(
        &self,
        source: &str,
        import_type: Option<&str>,
    ) -> Option<Arc<ModuleStaticMeta>> {
        let (id, _) =
            self.find_entry_id(ScriptCacheKind::Module, true, import_type, None, source)?;
        self.entries.get(&id)?.module_meta.clone()
    }

    /// Inserts a newly compiled script into the cache.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn insert(
        &mut self,
        kind: ScriptCacheKind,
        strict: bool,
        origin_key: Option<(Arc<str>, u32, u32)>,
        source: &str,
        entry_id: u32,
        proto_ids: Vec<u32>,
        decls: ScriptDeclMeta,
    ) {
        let key_ref = origin_key.as_ref().map(|(u, l, c)| (u.as_ref(), *l, *c));
        if self
            .find_entry_id(kind, strict, None, key_ref, source)
            .is_some()
        {
            return;
        }
        self.insert_inner(
            kind,
            strict,
            None,
            origin_key,
            Arc::from(source),
            entry_id,
            proto_ids,
            decls,
            None,
        );
    }

    /// Inserts a newly compiled script into the cache, retaining the caller's `Arc<str>`
    /// allocation without copying the source text.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn insert_shared(
        &mut self,
        kind: ScriptCacheKind,
        strict: bool,
        origin_key: Option<(Arc<str>, u32, u32)>,
        source: Arc<str>,
        entry_id: u32,
        proto_ids: Vec<u32>,
        decls: ScriptDeclMeta,
    ) {
        self.insert_inner(
            kind, strict, None, origin_key, source, entry_id, proto_ids, decls, None,
        );
    }

    /// Inserts a newly compiled ES module into the cache.
    pub(crate) fn insert_module(
        &mut self,
        source: &str,
        import_type: Option<&str>,
        entry_id: u32,
        proto_ids: Vec<u32>,
        module_meta: Arc<ModuleStaticMeta>,
    ) {
        if self
            .find_entry_id(ScriptCacheKind::Module, true, import_type, None, source)
            .is_some()
        {
            return;
        }
        let decls = ScriptDeclMeta {
            is_module: true,
            is_strict: true,
            ..ScriptDeclMeta::default()
        };
        self.insert_inner(
            ScriptCacheKind::Module,
            true,
            import_type,
            None,
            Arc::from(source),
            entry_id,
            proto_ids,
            decls,
            Some(module_meta),
        );
    }

    /// Inserts a newly compiled ES module into the cache, retaining the caller's `Arc<str>`
    /// allocation without copying the source text.
    pub(crate) fn insert_module_shared(
        &mut self,
        source: Arc<str>,
        import_type: Option<&str>,
        entry_id: u32,
        proto_ids: Vec<u32>,
        module_meta: Arc<ModuleStaticMeta>,
    ) {
        let decls = ScriptDeclMeta {
            is_module: true,
            is_strict: true,
            ..ScriptDeclMeta::default()
        };
        self.insert_inner(
            ScriptCacheKind::Module,
            true,
            import_type,
            None,
            source,
            entry_id,
            proto_ids,
            decls,
            Some(module_meta),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_inner(
        &mut self,
        kind: ScriptCacheKind,
        strict: bool,
        import_type: Option<&str>,
        origin_key: Option<(Arc<str>, u32, u32)>,
        source: Arc<str>,
        entry_id: u32,
        proto_ids: Vec<u32>,
        decls: ScriptDeclMeta,
        module_meta: Option<Arc<ModuleStaticMeta>>,
    ) {
        let key_ref = origin_key.as_ref().map(|(u, l, c)| (u.as_ref(), *l, *c));
        if self
            .find_entry_id(kind, strict, import_type, key_ref, &source)
            .is_some()
        {
            return;
        }
        let hash = Self::hash_key(kind, strict, import_type, key_ref, &source);
        let len = source.len();
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        self.clock = self.clock.wrapping_add(1);
        let import_type_arc: Option<Arc<str>> = import_type.map(Arc::from);
        let metadata_bytes = CachedScript::compute_metadata_bytes(
            &source,
            &import_type_arc,
            &origin_key,
            &proto_ids,
            &decls,
            &module_meta,
        );
        for &pid in &proto_ids {
            self.pinned_protos.insert(pid, id);
        }
        let entry = CachedScript {
            kind,
            strict,
            import_type: import_type_arc,
            origin_key,
            hash,
            source,
            entry_id,
            proto_ids,
            decls,
            module_meta,
            use_count: 1,
            last_used: self.clock,
            metadata_bytes,
        };
        self.metadata_bytes = self.metadata_bytes.saturating_add(metadata_bytes);
        self.entries.insert(id, entry);
        self.buckets.entry((hash, len)).or_default().push(id);
    }

    /// Returns eviction candidates sorted one-shot (`use_count == 1`) first, then oldest `last_used`.
    /// Entries with any `proto_id` rejected by `is_live` are skipped.
    pub(crate) fn eviction_candidates<F>(&self, is_live: F) -> Vec<(u64, Vec<u32>, usize)>
    where
        F: Fn(u32) -> bool,
    {
        let mut cands: Vec<(bool, u64, u64)> = Vec::new();
        for (&id, entry) in &self.entries {
            if entry.proto_ids.iter().any(|&pid| is_live(pid)) {
                continue;
            }
            cands.push((entry.use_count != 1, entry.last_used, id));
        }
        cands.sort_unstable();
        cands
            .into_iter()
            .filter_map(|(_, _, id)| {
                let entry = self.entries.get(&id)?;
                Some((id, entry.proto_ids.clone(), entry.metadata_bytes))
            })
            .collect()
    }

    /// Removes a single cached entry by ID and returns its metadata bytes freed, if present.
    pub(crate) fn remove(&mut self, id: u64) -> usize {
        let Some(entry) = self.entries.remove(&id) else {
            return 0;
        };
        for &pid in &entry.proto_ids {
            if self.pinned_protos.get(&pid).copied() == Some(id) {
                self.pinned_protos.remove(&pid);
            }
        }
        let key = (entry.hash, entry.source.len());
        if let Some(bucket) = self.buckets.get_mut(&key) {
            bucket.retain(|&eid| eid != id);
            if bucket.is_empty() {
                self.buckets.remove(&key);
            }
        }
        self.metadata_bytes = self.metadata_bytes.saturating_sub(entry.metadata_bytes);
        entry.metadata_bytes
    }

    /// Computes the byte cap for a given `max_heap_bytes` (`0` means unbounded -> 64 MiB).
    #[inline]
    pub(crate) fn cap_for_heap(max_heap_bytes: usize) -> usize {
        if max_heap_bytes == 0 {
            MAX_SCRIPT_CACHE_BYTES
        } else {
            MAX_SCRIPT_CACHE_BYTES.min(max_heap_bytes / 8)
        }
    }
}
