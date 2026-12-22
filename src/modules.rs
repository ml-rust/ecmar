//! ES Module loader trait, cyclic module graph linking, and import/export execution.

use std::collections::HashMap;

use crate::ast::{ExportDecl, Program, Stmt};
use crate::compiler::Compiler;
use crate::error::{EcmaError, EcmaResult, EvalPhase};
use crate::parser::Parser;
use crate::property::{PropertyAttributes, PropertyDescriptor};
use crate::value::{Handle, JsValue};
use crate::vm::Vm;

type LinkedModuleBindings = (
    HashMap<String, (String, String)>,
    HashMap<String, String>,
    Vec<Handle>,
);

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
        self.modules.remove(url).is_some()
    }

    /// Evicts all cached ES modules whose resolved URL starts with `prefix` (e.g. a torn-down
    /// iframe's `axp-frame://{slot}/{gen}|` prefix). Returns the number of evicted entries.
    pub fn evict_modules_with_prefix(&mut self, prefix: &str) -> usize {
        let before = self.modules.len();
        self.modules.retain(|url, _| !url.starts_with(prefix));
        before - self.modules.len()
    }

    /// Clears all cached ES module namespaces from this VM. Returns the number of evicted entries.
    pub fn clear_modules(&mut self) -> usize {
        let count = self.modules.len();
        self.modules.clear();
        count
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
        let (_, handle) = self
            .resolve_and_eval_module(specifier, referrer, import_type)
            .map_err(|(_, e)| e)?;
        Ok(handle)
    }

    fn resolve_and_eval_module(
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
        if let Some(existing) = self.modules.get(&resolved).copied() {
            return Ok((resolved, existing));
        }
        let source = loader
            .load(&resolved, import_type)
            .map_err(|e| (EvalPhase::Resolution, e))?;
        let handle = self.load_and_eval_module(&resolved, &source, import_type)?;
        Ok((resolved, handle))
    }

    fn load_and_eval_module(
        &mut self,
        resolved: &str,
        source: &str,
        import_type: Option<&str>,
    ) -> Result<Handle, (EvalPhase, EcmaError)> {
        if let Some(existing) = self.modules.get(resolved).copied() {
            return Ok(existing);
        }

        // Pre-allocate and register the namespace object before evaluating body
        // so cyclic imports share the exact same live namespace object.
        let ns_handle = self
            .heap
            .alloc_object(self.object_proto)
            .map_err(|e| (EvalPhase::Runtime, e))?;
        self.modules.insert(resolved.to_owned(), ns_handle);

        let res = (|| {
            if import_type == Some("json") {
                let parsed = crate::builtins::parse_json_str(self, source)
                    .map_err(|e| (EvalPhase::Parse, e))?;
                let _ = self
                    .heap
                    .set_property(ns_handle, "default", parsed, &mut self.shapes)
                    .map_err(|e| (EvalPhase::Runtime, e))?;
                return Ok(ns_handle);
            }

            let program = Parser::parse_module_source(source).map_err(|e| (EvalPhase::Parse, e))?;
            let ns_global = format!("__ecmar_mod_ns_{resolved}");

            let (imported_bindings, exported_bindings, star_reexports) =
                self.link_module_deps(resolved, ns_handle, &program)?;

            let (mut protos, entry_id) =
                Compiler::compile_module(&program, ns_global, imported_bindings, exported_bindings)
                    .map_err(|e| (EvalPhase::Parse, e))?;
            let base_id = self.rebase_and_load_protos(&mut protos);

            let prev_url = self.current_module_url.replace(resolved.to_owned());
            let run_res = self.run_script(base_id + entry_id);
            let drain_res = if run_res.is_ok() {
                self.drain_microtasks()
            } else {
                Ok(())
            };
            self.current_module_url = prev_url;
            run_res.map_err(|e| (EvalPhase::Runtime, e))?;
            drain_res.map_err(|e| (EvalPhase::Runtime, e))?;

            // Post-eval pass for cyclic `export *` re-exports whose dependencies
            // populated additional keys after linking began.
            for dep_ns in star_reexports {
                let keys = self.own_keys(JsValue::from_handle(dep_ns));
                for key in keys {
                    if key != "default"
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
        if res.is_err() {
            self.modules.remove(resolved);
        }
        res
    }

    fn link_module_deps(
        &mut self,
        referrer: &str,
        ns_handle: Handle,
        program: &Program,
    ) -> Result<LinkedModuleBindings, (EvalPhase, EcmaError)> {
        let mut imported_bindings = HashMap::new();
        let mut exported_bindings = HashMap::new();
        let mut star_reexports = Vec::new();

        for stmt in &program.body {
            match stmt {
                Stmt::Import(imp) => {
                    let (dep_resolved, dep_ns) = self.resolve_and_eval_module(
                        &imp.source,
                        referrer,
                        imp.import_type.as_deref(),
                    )?;
                    let dep_global = format!("__ecmar_mod_ns_{dep_resolved}");

                    if let Some(def_name) = &imp.default_binding {
                        imported_bindings
                            .insert(def_name.clone(), (dep_global.clone(), "default".into()));
                    }
                    if let Some(ns_name) = &imp.namespace_binding {
                        self.globals
                            .insert(ns_name.clone(), JsValue::from_handle(dep_ns));
                        self.bump_global_epoch();
                    }
                    for spec in &imp.named {
                        imported_bindings.insert(
                            spec.local.clone(),
                            (dep_global.clone(), spec.imported.clone()),
                        );
                    }
                }
                Stmt::Export(exp) => match exp {
                    ExportDecl::Decl(inner) => collect_decl_exports(inner, &mut exported_bindings),
                    ExportDecl::Named {
                        specs,
                        source: None,
                        ..
                    } => {
                        for spec in specs {
                            exported_bindings.insert(spec.local.clone(), spec.exported.clone());
                        }
                    }
                    ExportDecl::Named {
                        specs,
                        source: Some(src),
                        import_type,
                    } => {
                        let (_, dep_ns) =
                            self.resolve_and_eval_module(src, referrer, import_type.as_deref())?;
                        for spec in specs {
                            self.define_reexport_getter(
                                ns_handle,
                                dep_ns,
                                &spec.exported,
                                &spec.local,
                            )
                            .map_err(|e| (EvalPhase::Resolution, e))?;
                        }
                    }
                    ExportDecl::All {
                        namespace,
                        source,
                        import_type,
                    } => {
                        let (_, dep_ns) =
                            self.resolve_and_eval_module(source, referrer, import_type.as_deref())?;
                        if let Some(alias) = namespace {
                            let _ = self
                                .heap
                                .set_property(
                                    ns_handle,
                                    alias,
                                    JsValue::from_handle(dep_ns),
                                    &mut self.shapes,
                                )
                                .map_err(|e| (EvalPhase::Resolution, e))?;
                        } else {
                            star_reexports.push(dep_ns);
                            let keys = self.own_keys(JsValue::from_handle(dep_ns));
                            for key in keys {
                                if key != "default" {
                                    self.define_reexport_getter(ns_handle, dep_ns, &key, &key)
                                        .map_err(|e| (EvalPhase::Resolution, e))?;
                                }
                            }
                        }
                    }
                    ExportDecl::Default(_) => {}
                },
                _ => {}
            }
        }
        Ok((imported_bindings, exported_bindings, star_reexports))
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
                let val = vm
                    .heap
                    .get_own_property(source_ns, &key_owned, &vm.shapes)
                    .unwrap_or_else(JsValue::undefined);
                Ok(val)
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
