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
    /// Classic script or module evaluated via `Realm::eval` / `Vm::eval_source`.
    Script,
    /// Indirect `eval(src)` call (never direct `eval`).
    IndirectEval,
    /// Dynamic function compiled via `Function(...)` / `new Function(...)` and variants.
    NewFunction,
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
    pub(crate) hash: u64,
    pub(crate) source: Arc<str>,
    pub(crate) entry_id: u32,
    pub(crate) proto_ids: Vec<u32>,
    pub(crate) decls: ScriptDeclMeta,
    pub(crate) use_count: u32,
    pub(crate) last_used: u64,
    /// Bytes owned directly by this entry (`source` + `decls` + `proto_ids`).
    /// Does not include `proto_external_bytes` or native JIT code bytes.
    pub(crate) metadata_bytes: usize,
}

impl CachedScript {
    /// Computes heap bytes owned by the entry itself (excluding protos and JIT code).
    fn compute_metadata_bytes(
        source: &Arc<str>,
        proto_ids: &[u32],
        decls: &ScriptDeclMeta,
    ) -> usize {
        source
            .len()
            .saturating_add(proto_ids.len().saturating_mul(std::mem::size_of::<u32>()))
            .saturating_add(decls.heap_bytes())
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
    fn hash_key(kind: ScriptCacheKind, strict: bool, source: &str) -> u64 {
        let mut hasher = FxHasher::default();
        kind.hash(&mut hasher);
        strict.hash(&mut hasher);
        source.hash(&mut hasher);
        hasher.finish()
    }

    /// Looks up a cached script without allocating, comparing `(kind, strict, source)` exactly.
    /// On hit, updates `use_count` and `last_used` and returns `(entry_id, decls_snapshot)`.
    pub(crate) fn get_and_touch(
        &mut self,
        kind: ScriptCacheKind,
        strict: bool,
        source: &str,
    ) -> Option<(u32, ScriptDeclMeta, Vec<u32>)> {
        if self.entries.is_empty() {
            return None;
        }
        let hash = Self::hash_key(kind, strict, source);
        let bucket = self.buckets.get(&(hash, source.len()))?;
        let mut matched_id = None;
        for &id in bucket {
            if let Some(entry) = self.entries.get(&id)
                && entry.kind == kind
                && entry.strict == strict
                && entry.source.as_ref() == source
            {
                matched_id = Some(id);
                break;
            }
        }
        let id = matched_id?;
        self.clock = self.clock.wrapping_add(1);
        let clock = self.clock;
        let entry = self.entries.get_mut(&id)?;
        entry.use_count = entry.use_count.saturating_add(1);
        entry.last_used = clock;
        Some((entry.entry_id, entry.decls.clone(), entry.proto_ids.clone()))
    }

    /// Inserts a newly compiled script into the cache.
    pub(crate) fn insert(
        &mut self,
        kind: ScriptCacheKind,
        strict: bool,
        source: &str,
        entry_id: u32,
        proto_ids: Vec<u32>,
        decls: ScriptDeclMeta,
    ) {
        let hash = Self::hash_key(kind, strict, source);
        let len = source.len();
        // Avoid duplicate insertion for the exact same key.
        if let Some(bucket) = self.buckets.get(&(hash, len)) {
            for &id in bucket {
                if let Some(entry) = self.entries.get(&id)
                    && entry.kind == kind
                    && entry.strict == strict
                    && entry.source.as_ref() == source
                {
                    return;
                }
            }
        }
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        self.clock = self.clock.wrapping_add(1);
        let source_arc: Arc<str> = Arc::from(source);
        let metadata_bytes = CachedScript::compute_metadata_bytes(&source_arc, &proto_ids, &decls);
        for &pid in &proto_ids {
            self.pinned_protos.insert(pid, id);
        }
        let entry = CachedScript {
            kind,
            strict,
            hash,
            source: source_arc,
            entry_id,
            proto_ids,
            decls,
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
