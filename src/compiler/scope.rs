//! Compiler state, register allocation, lexical scopes, and upvalue resolution.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_SUPER_ID: AtomicU64 = AtomicU64::new(0);

pub(super) fn next_super_name() -> String {
    let id = NEXT_SUPER_ID.fetch_add(1, Ordering::Relaxed);
    format!("__ecmar_super_{id}")
}

use crate::ast::{ClassField, ClassMethod, Expr, Program, Stmt};
use crate::bytecode::{Constant, FunctionProto, OpCode, TemplateSite, Tier, UpvalueDesc};
use crate::error::{EcmaError, EcmaResult};
use crate::ic::PropertyIc;

/// Tracks a local binding inside the current function frame.
#[derive(Debug, Clone)]
pub(super) struct Local {
    pub(super) name: String,
    pub(super) depth: u32,
    pub(super) reg: u16,
    pub(super) is_const: bool,
    pub(super) is_captured: bool,
    pub(super) is_boxed: bool,
    pub(super) is_tdz: bool,
    /// Immutable binding whose reassignment throws only in strict mode (e.g. named function expression).
    pub(super) is_strict_only_const: bool,
}

/// Active loop or switch patch lists for `break` and `continue`.
#[derive(Debug, Clone)]
pub(super) struct LoopCtx {
    pub(super) labels: Vec<String>,
    pub(super) is_switch: bool,
    pub(super) break_jumps: Vec<usize>,
    pub(super) continue_jumps: Vec<usize>,
    pub(super) scope_depth: u32,
}

/// Active `try` block, `with` scope, or `for-of` iterator-close context for abrupt exits
/// (`return`, `break`, `continue`).
#[derive(Debug, Clone)]
pub(super) struct TryCtx {
    /// Optional `finally` body to inline on abrupt exit.
    pub(super) finally_body: Option<Vec<Stmt>>,
    /// Optional `for-of` iterator to close on abrupt exit `(iter_reg, done_reg, step_reg, ret_name)`.
    pub(super) iter_close: Option<(u16, u16, u16, u16)>,
    /// Number of enclosing loops active when this `try` or `with` was entered.
    pub(super) loop_depth: usize,
    /// `true` for a `with` scope (unwound via `PopWith`), `false` for a `try` block (`PopTry`).
    pub(super) is_with: bool,
}

/// Per-function compilation state.
#[derive(Debug)]
pub(super) struct FuncState {
    pub(super) name: Option<String>,
    pub(super) param_count: u16,
    pub(super) has_rest: bool,
    pub(super) is_script: bool,
    pub(super) is_async: bool,
    pub(super) is_generator: bool,
    pub(super) is_arrow: bool,
    pub(super) is_strict: bool,
    pub(super) arguments_reg: Option<u16>,
    pub(super) code: Vec<OpCode>,
    pub(super) constants: Vec<Constant>,
    pub(super) ics: Vec<PropertyIc>,
    pub(super) call_ics: Vec<crate::ic::CallIc>,
    pub(super) template_sites: Vec<TemplateSite>,
    pub(super) locals: Vec<Local>,
    pub(super) upvalues: Vec<UpvalueDesc>,
    /// Pre-assigned outer binding names when materializing a lazy function prototype.
    pub(super) prebound_upvalues: Vec<String>,
    pub(super) scope_depth: u32,
    pub(super) with_depth: u32,
    /// `with_depth` inherited from the enclosing function frame; when
    /// `with_depth > outer_with_depth`, a `with` block is active inside the current frame.
    pub(super) outer_with_depth: u32,
    pub(super) closure_loop_depth: u32,
    pub(super) next_reg: u16,
    pub(super) max_reg: u16,
    pub(super) boxed_reg_watermark: u16,
    pub(super) loops: Vec<LoopCtx>,
    pub(super) try_stack: Vec<TryCtx>,
    pub(super) pending_labels: Vec<String>,
    /// Active superclass binding `(binding_name, is_static)` for `super` expressions.
    pub(super) super_ctx: Option<(String, bool)>,
    /// True while compiling a derived class constructor body.
    pub(super) is_derived_ctor: bool,
    /// True when this function (a derived class constructor or an arrow nested inside one)
    /// tracks `this` initialization via `__ecmar_super_init` / `__ecmar_derived_this` locals.
    pub(super) uses_derived_this_box: bool,
    /// Whether direct `eval` inside this function allows `super.prop` / `super[key]`.
    pub(super) eval_allow_super_property: bool,
    /// Whether direct `eval` inside this function allows `super(...)`.
    pub(super) eval_allow_super_call: bool,
    /// Whether direct `eval` inside this function allows `new.target`.
    pub(super) eval_allow_new_target: bool,
    /// Whether direct `eval` inside this function runs inside a class field initializer.
    pub(super) eval_in_class_field_init: bool,
    /// True while compiling a class `<static_init>` body executed synchronously during class definition.
    pub(super) is_static_init: bool,
    /// Non-simple parameter names declared by this function for direct-eval conflict checks.
    pub(super) eval_param_names: Vec<String>,
    /// Pending instance field and private method initializers for derived constructors,
    /// emitted immediately after `super(...)` returns.
    pub(super) pending_instance_inits: Option<(Vec<ClassField>, Vec<ClassMethod>)>,
    /// Top-level lexical names still in TDZ while compiling a script body.
    pub(super) script_tdz: HashSet<String>,
    /// Frame-0 boolean registers tracking whether each top-level script lexical binding
    /// has been initialized (`false` while in TDZ, `true` after declaration executes).
    pub(super) script_tdz_flags: HashMap<String, u16>,
    /// Top-level script-declared bindings (`var`, `function`, `let`, `const`, `class`)
    /// that cannot be deleted by `delete ident`.
    pub(super) script_non_deletable: HashSet<String>,
    /// Pointers (`*const FuncDecl as usize`) to block-level `FunctionDeclaration` AST nodes
    /// eligible for Annex B.3.3 hoisting in this sloppy-mode frame.
    pub(super) annex_b_fn_ptrs: HashSet<usize>,
    /// Unique function names eligible for Annex B.3.3 hoisting in this sloppy-mode frame.
    pub(super) annex_b_hoisted_names: Vec<String>,
}

impl FuncState {
    pub(super) fn new(
        name: Option<String>,
        is_script: bool,
        is_async: bool,
        is_generator: bool,
        is_arrow: bool,
        is_strict: bool,
    ) -> Self {
        Self {
            name,
            param_count: 0,
            has_rest: false,
            is_script,
            is_async,
            is_generator,
            is_arrow,
            is_strict,
            arguments_reg: None,
            code: Vec::new(),
            constants: Vec::new(),
            ics: Vec::new(),
            call_ics: Vec::new(),
            template_sites: Vec::new(),
            locals: Vec::new(),
            upvalues: Vec::new(),
            prebound_upvalues: Vec::new(),
            scope_depth: 0,
            with_depth: 0,
            outer_with_depth: 0,
            closure_loop_depth: 0,
            next_reg: 0,
            max_reg: 0,
            boxed_reg_watermark: 0,
            loops: Vec::new(),
            try_stack: Vec::new(),
            pending_labels: Vec::new(),
            super_ctx: None,
            is_derived_ctor: false,
            uses_derived_this_box: false,
            eval_allow_super_property: false,
            eval_allow_super_call: false,
            eval_allow_new_target: false,
            eval_in_class_field_init: false,
            is_static_init: false,
            eval_param_names: Vec::new(),
            pending_instance_inits: None,
            script_tdz: HashSet::new(),
            script_tdz_flags: HashMap::new(),
            script_non_deletable: HashSet::new(),
            annex_b_fn_ptrs: HashSet::new(),
            annex_b_hoisted_names: Vec::new(),
        }
    }

    pub(super) fn alloc_reg(&mut self) -> EcmaResult<u16> {
        let reg = self.next_reg;
        if reg == u16::MAX {
            return Err(EcmaError::RangeError("Register frame overflow".into()));
        }
        self.next_reg += 1;
        if self.next_reg > self.max_reg {
            self.max_reg = self.next_reg;
        }
        Ok(reg)
    }

    pub(super) fn mark_boxed_reg(&mut self, reg: u16) {
        self.boxed_reg_watermark = self.boxed_reg_watermark.max(reg.saturating_add(1));
    }

    pub(super) fn restore_regs(&mut self, saved: u16) {
        let local_watermark = self
            .locals
            .iter()
            .map(|l| l.reg.saturating_add(1))
            .max()
            .unwrap_or(0);
        self.next_reg = saved.max(self.boxed_reg_watermark).max(local_watermark);
    }

    pub(super) fn add_const(&mut self, c: Constant) -> EcmaResult<u16> {
        if let Some(idx) = self.constants.iter().position(|existing| existing == &c) {
            return Ok(idx as u16);
        }
        let idx = u16::try_from(self.constants.len())
            .map_err(|_| EcmaError::RangeError("Constant pool overflow".into()))?;
        self.constants.push(c);
        Ok(idx)
    }

    pub(super) fn add_string_const(&mut self, s: &str) -> EcmaResult<u16> {
        self.add_const(Constant::String(std::sync::Arc::from(s)))
    }

    pub(super) fn add_ic(&mut self) -> EcmaResult<u16> {
        let Ok(idx) = u16::try_from(self.ics.len()) else {
            return Ok(u16::MAX);
        };
        if idx == u16::MAX {
            return Ok(u16::MAX);
        }
        self.ics.push(PropertyIc::new());
        Ok(idx)
    }

    pub(super) fn alloc_call_ic(&mut self) -> u16 {
        let Ok(idx) = u16::try_from(self.call_ics.len()) else {
            return u16::MAX;
        };
        if idx == u16::MAX {
            return u16::MAX;
        }
        self.call_ics.push(crate::ic::CallIc::default());
        idx
    }

    pub(super) fn add_template_site(&mut self, site: TemplateSite) -> EcmaResult<u16> {
        if let Some(idx) = self
            .template_sites
            .iter()
            .position(|existing| existing.site_id == site.site_id)
        {
            return Ok(idx as u16);
        }
        let idx = u16::try_from(self.template_sites.len())
            .map_err(|_| EcmaError::RangeError("Template site table overflow".into()))?;
        self.template_sites.push(site);
        Ok(idx)
    }

    pub(super) fn emit(&mut self, op: OpCode) -> usize {
        let idx = self.code.len();
        self.code.push(op);
        idx
    }

    pub(super) fn patch_jump(&mut self, jump_idx: usize, target: u32) {
        let Some(op) = self.code.get_mut(jump_idx) else {
            return;
        };
        match op {
            OpCode::Jump { target: t }
            | OpCode::LoopBack { target: t }
            | OpCode::JumpIfFalse { target: t, .. }
            | OpCode::JumpIfTrue { target: t, .. }
            | OpCode::JumpIfNullish { target: t, .. }
            | OpCode::JumpIfUndef { target: t, .. } => *t = target,
            _ => {}
        }
    }

    pub(super) fn finish(self) -> FunctionProto {
        let has_loop = self
            .code
            .iter()
            .any(|op| matches!(op, crate::bytecode::OpCode::LoopBack { .. }));
        FunctionProto {
            name: self.name,
            param_count: self.param_count,
            has_rest: self.has_rest,
            reg_count: self.max_reg.max(1),
            is_async: self.is_async,
            is_generator: self.is_generator,
            is_arrow: self.is_arrow,
            is_strict: self.is_strict,
            is_class_ctor: false,
            arguments_reg: self.arguments_reg,
            code: std::sync::Arc::new(self.code),
            constants: std::sync::Arc::new(self.constants),
            upvalues: self.upvalues,
            live_proto_ics: if self.ics.is_empty() {
                Box::new([])
            } else {
                vec![crate::ic::LiveProtoIc::EMPTY; self.ics.len()].into_boxed_slice()
            },
            ics: self.ics,
            call_ics: self.call_ics,
            template_sites: self.template_sites,
            tier: Tier::Tier0,
            hotness: 0,
            ic_epoch: 0,
            index_feedback: Vec::new(),
            has_loop,
            lazy_body: None,
            eval_allow_super_property: self.eval_allow_super_property,
            eval_allow_super_call: self.eval_allow_super_call,
            eval_allow_new_target: self.eval_allow_new_target,
            eval_in_class_field_init: self.eval_in_class_field_init,
            eval_param_names: self.eval_param_names,
        }
    }
}

pub(super) struct PrivateNameInfo {
    /// Mangled key unique to the declaring class AST site (prevents nested-class shadowing).
    pub(super) mangled: String,
    /// Lexical binding holding this class evaluation's unique brand token object.
    pub(super) brand_binding: Option<String>,
    /// Private slot holding the brand token on instances (`\0brand_i_{id}`) or
    /// the constructor (`\0brand_s_{id}`).
    pub(super) brand_slot: String,
}

pub(super) struct PrivateScope {
    pub(super) names: HashMap<String, PrivateNameInfo>,
    /// `(brand_binding, brand_slot)` to install on new instances, if any.
    pub(super) inst_brand_init: Option<(String, String)>,
    /// `(brand_binding, brand_slot)` to install on the class constructor, if any.
    pub(super) static_brand_init: Option<(String, String)>,
}

/// Compiles parsed ECMAScript AST programs into bytecode prototypes.
pub struct Compiler {
    pub(super) funcs: Vec<FuncState>,
    pub(super) finished: Vec<FunctionProto>,
    /// Whether compiling an ES module (disables Annex B quirks).
    pub(super) is_module: bool,
    /// Global variable holding the current module's namespace object.
    pub(super) module_ns_global: Option<String>,
    /// Maps local imported identifier -> `(ns_global_name, exported_name)`.
    pub(super) imported_bindings: HashMap<String, (String, String)>,
    /// Maps exported local identifier -> exported property name on `module_ns_global`.
    pub(super) exported_bindings: HashMap<String, String>,
    /// Stack of lexical private-name environments for enclosing classes.
    pub(super) private_scopes: Vec<PrivateScope>,
}

impl Compiler {
    /// Compiles a [`Program`] into a vector of [`FunctionProto`]s.
    ///
    /// The returned `entry_id` indexes the top-level script prototype.
    pub fn compile(program: &Program) -> EcmaResult<(Vec<FunctionProto>, u32)> {
        Self::compile_with_module_env(program, None, HashMap::new(), HashMap::new())
    }

    /// Compiles an ES module [`Program`] with pre-linked import namespace globals.
    pub fn compile_module(
        program: &Program,
        module_ns_global: String,
        imported_bindings: HashMap<String, (String, String)>,
        exported_bindings: HashMap<String, String>,
    ) -> EcmaResult<(Vec<FunctionProto>, u32)> {
        Self::compile_with_module_env(
            program,
            Some(module_ns_global),
            imported_bindings,
            exported_bindings,
        )
    }

    fn compile_with_module_env(
        program: &Program,
        module_ns_global: Option<String>,
        imported_bindings: HashMap<String, (String, String)>,
        exported_bindings: HashMap<String, String>,
    ) -> EcmaResult<(Vec<FunctionProto>, u32)> {
        let is_async = program.is_module && has_top_level_await(&program.body);
        let is_strict = program.is_module || has_use_strict_directive(&program.body);
        let mut compiler = Self {
            funcs: vec![FuncState::new(
                Some(if program.is_module {
                    "<module>".into()
                } else {
                    "<script>".into()
                }),
                !program.is_module,
                is_async,
                false,
                false,
                is_strict,
            )],
            finished: Vec::new(),
            is_module: program.is_module,
            module_ns_global,
            imported_bindings,
            exported_bindings,
            private_scopes: Vec::new(),
        };

        let result_reg = compiler.cur_mut()?.alloc_reg()?;
        compiler
            .cur_mut()?
            .emit(OpCode::LoadUndef { dst: result_reg });

        let desugared_module = if program.is_module {
            super::stmt::desugar_using_stmts(&program.body)
        } else {
            None
        };
        let prog_body: &[Stmt] = desugared_module.as_deref().unwrap_or(&program.body);
        if program.is_module {
            compiler.predeclare_hoisted_vars(prog_body)?;
            compiler.predeclare_bindings(prog_body)?;
        } else {
            compiler.predeclare_script_tdz(prog_body);
            compiler.predeclare_script_non_deletable(prog_body);
            compiler.init_script_tdz_flags()?;
            if !is_strict {
                let empty_params = HashSet::new();
                let (ptrs, names) = collect_annex_b_hoisted_fns(prog_body, &empty_params);
                if let Some(state) = compiler.funcs.last_mut() {
                    state.annex_b_fn_ptrs = ptrs;
                    state.annex_b_hoisted_names = names;
                }
            }
        }

        let len = prog_body.len();
        for stmt in prog_body {
            match stmt {
                Stmt::Function(f) => compiler.compile_func_stmt(f)?,
                Stmt::Export(crate::ast::ExportDecl::Decl(inner)) => {
                    if let Stmt::Function(f) = inner.as_ref() {
                        compiler.compile_func_stmt(f)?;
                    }
                }
                _ => {}
            }
        }
        if !program.is_module && !is_strict {
            let annex_b_names = compiler
                .funcs
                .last()
                .map(|s| s.annex_b_hoisted_names.clone())
                .unwrap_or_default();
            for name in annex_b_names {
                compiler.with_saved_regs(|c| {
                    let name_idx = c.cur_mut()?.add_string_const(&name)?;
                    let name_str_reg = c.alloc_temp()?;
                    c.cur_mut()?.emit(OpCode::LoadConst {
                        dst: name_str_reg,
                        idx: name_idx,
                    });
                    let gt_reg = c.alloc_temp()?;
                    let gt_idx = c.cur_mut()?.add_string_const("globalThis")?;
                    c.cur_mut()?.emit(OpCode::GetGlobal {
                        dst: gt_reg,
                        name_idx: gt_idx,
                    });
                    let has_reg = c.alloc_temp()?;
                    c.cur_mut()?.emit(OpCode::In {
                        dst: has_reg,
                        a: name_str_reg,
                        b: gt_reg,
                    });
                    let j_skip = c.cur_mut()?.emit(OpCode::JumpIfTrue {
                        cond: has_reg,
                        target: 0,
                    });
                    let undef_reg = c.alloc_temp()?;
                    c.cur_mut()?.emit(OpCode::LoadUndef { dst: undef_reg });
                    c.cur_mut()?.emit(OpCode::SetGlobal {
                        name_idx,
                        src: undef_reg,
                    });
                    let ic_idx = c.cur_mut()?.add_ic()?;
                    c.cur_mut()?.emit(OpCode::SetPropIc {
                        obj: gt_reg,
                        name_idx,
                        val: undef_reg,
                        ic_idx,
                    });
                    let after = c.cur()?.code.len() as u32;
                    c.cur_mut()?.patch_jump(j_skip, after);
                    Ok(())
                })?;
            }
        }
        for (i, stmt) in prog_body.iter().enumerate() {
            match stmt {
                Stmt::Function(_) => continue,
                Stmt::Export(crate::ast::ExportDecl::Decl(inner))
                    if matches!(inner.as_ref(), Stmt::Function(_)) =>
                {
                    continue;
                }
                _ => {}
            }
            if !program.is_module {
                compiler.compile_script_stmt(stmt, result_reg)?;
            } else if i + 1 == len
                && let Stmt::Expr(expr) = stmt
            {
                compiler.compile_expr(expr, result_reg)?;
            } else {
                compiler.compile_stmt(stmt)?;
            }
        }

        compiler.cur_mut()?.emit(OpCode::Return { src: result_reg });
        let entry_state = compiler
            .funcs
            .pop()
            .ok_or_else(|| EcmaError::SyntaxError("Missing script compiler frame".into()))?;
        let entry_id = compiler.finished.len() as u32;
        compiler.finished.push(entry_state.finish());
        Ok((compiler.finished, entry_id))
    }

    pub(super) fn compile_script_stmt(&mut self, stmt: &Stmt, result_reg: u16) -> EcmaResult<()> {
        match stmt {
            Stmt::Expr(expr) => self.compile_expr(expr, result_reg),
            Stmt::If {
                cond,
                then_branch,
                else_branch,
            } => self.compile_if_with_result(
                cond,
                then_branch,
                else_branch.as_deref(),
                Some(result_reg),
            ),
            Stmt::Switch { discr, cases } => {
                self.compile_switch_with_result(discr, cases, Some(result_reg))
            }
            Stmt::Labeled { label, body } => {
                self.compile_labeled_with_result(label, body, Some(result_reg))
            }
            Stmt::While { cond, body } => {
                self.compile_while_with_result(cond, body, Some(result_reg))
            }
            Stmt::DoWhile { body, cond } => {
                self.compile_do_while_with_result(body, cond, Some(result_reg))
            }
            Stmt::For {
                init,
                cond,
                update,
                body,
            } => self.compile_for_with_result(
                init.as_ref(),
                cond.as_ref(),
                update.as_ref(),
                body,
                Some(result_reg),
            ),
            Stmt::ForOf {
                kind,
                pattern,
                iterable,
                body,
                is_await,
            } => self.compile_for_of_with_result(
                *kind,
                pattern,
                iterable,
                body,
                *is_await,
                Some(result_reg),
            ),
            Stmt::ForIn {
                kind,
                pattern,
                object,
                body,
            } => self.compile_for_in_with_result(*kind, pattern, object, body, Some(result_reg)),
            Stmt::Try(try_stmt) => self.compile_try_with_result(try_stmt, Some(result_reg)),
            Stmt::Block(stmts) => {
                if let Some(desugared) = super::stmt::desugar_using_stmts(stmts) {
                    if !stmts.iter().all(stmt_has_empty_completion) {
                        self.cur_mut()?.emit(OpCode::LoadUndef { dst: result_reg });
                    }
                    self.push_scope()?;
                    for s in &desugared {
                        self.compile_stmt(s)?;
                    }
                    self.pop_scope()
                } else {
                    self.push_scope()?;
                    self.predeclare_bindings(stmts)?;
                    self.preinit_block_functions(stmts)?;
                    for s in stmts {
                        self.compile_script_stmt(s, result_reg)?;
                    }
                    self.pop_scope()
                }
            }
            other if stmt_has_empty_completion(other) => self.compile_stmt(other),
            other => {
                self.cur_mut()?.emit(OpCode::LoadUndef { dst: result_reg });
                self.compile_stmt(other)
            }
        }
    }

    /// Returns true if an identifier lookup/write in the current function must check
    /// the dynamic `with` object chain before resolving lexically.
    pub(super) fn should_check_with(&self, name: &str) -> bool {
        let Some(cur) = self.funcs.last() else {
            return false;
        };
        if cur.with_depth == 0 {
            return false;
        }
        if cur.with_depth > cur.outer_with_depth {
            return true;
        }
        let frame_idx = self.funcs.len() - 1;
        self.resolve_local_at(frame_idx, name).is_none()
    }

    pub(super) fn cur(&self) -> EcmaResult<&FuncState> {
        self.funcs
            .last()
            .ok_or_else(|| EcmaError::SyntaxError("Compiler frame stack empty".into()))
    }

    pub(super) fn cur_mut(&mut self) -> EcmaResult<&mut FuncState> {
        self.funcs
            .last_mut()
            .ok_or_else(|| EcmaError::SyntaxError("Compiler frame stack empty".into()))
    }

    pub(super) fn push_scope(&mut self) -> EcmaResult<()> {
        self.cur_mut()?.scope_depth += 1;
        Ok(())
    }

    pub(super) fn pop_scope(&mut self) -> EcmaResult<()> {
        let state = self.cur_mut()?;
        let depth = state.scope_depth;
        while state.locals.last().is_some_and(|l| l.depth == depth) {
            if let Some(local) = state.locals.pop()
                && (local.is_boxed || local.is_captured)
            {
                state.emit(OpCode::CloseLocal { reg: local.reg });
            }
        }
        state.scope_depth = depth.saturating_sub(1);
        Ok(())
    }

    pub(super) fn emit_close_locals_above(&mut self, target_depth: u32) -> EcmaResult<()> {
        let regs: Vec<u16> = self
            .cur()?
            .locals
            .iter()
            .rev()
            .take_while(|l| l.depth > target_depth)
            .filter(|l| l.is_boxed || l.is_captured)
            .map(|l| l.reg)
            .collect();
        let state = self.cur_mut()?;
        for reg in regs {
            state.emit(OpCode::CloseLocal { reg });
        }
        Ok(())
    }

    pub(super) fn declare_local(&mut self, name: &str, is_const: bool) -> EcmaResult<u16> {
        let state = self.cur_mut()?;
        let reg = state.alloc_reg()?;
        let depth = state.scope_depth;
        state.locals.push(Local {
            name: name.to_owned(),
            depth,
            reg,
            is_const,
            is_captured: false,
            is_boxed: false,
            is_tdz: false,
            is_strict_only_const: false,
        });
        Ok(reg)
    }

    pub(super) fn set_local_tdz(&mut self, reg: u16, is_tdz: bool) {
        if let Some(state) = self.funcs.last_mut() {
            for local in state.locals.iter_mut().rev() {
                if local.reg == reg {
                    local.is_tdz = is_tdz;
                    break;
                }
            }
        }
    }

    pub(super) fn set_local_strict_only_const(&mut self, reg: u16, value: bool) {
        if let Some(state) = self.funcs.last_mut() {
            for local in state.locals.iter_mut().rev() {
                if local.reg == reg {
                    local.is_strict_only_const = value;
                    break;
                }
            }
        }
    }

    pub(super) fn is_local_strict_only_const(&self, frame_idx: usize, reg: u16) -> bool {
        self.funcs
            .get(frame_idx)
            .and_then(|state| state.locals.iter().rev().find(|l| l.reg == reg))
            .is_some_and(|l| l.is_strict_only_const)
    }

    pub(super) fn resolve_private_name(&self, name: &str) -> String {
        for scope in self.private_scopes.iter().rev() {
            if let Some(info) = scope.names.get(name) {
                return info.mangled.clone();
            }
        }
        name.to_owned()
    }

    pub(super) fn lookup_private_name(
        &self,
        name: &str,
    ) -> Option<(String, Option<(String, String)>)> {
        for scope in self.private_scopes.iter().rev() {
            if let Some(info) = scope.names.get(name) {
                let brand = info
                    .brand_binding
                    .as_ref()
                    .map(|b| (b.clone(), info.brand_slot.clone()));
                return Some((info.mangled.clone(), brand));
            }
        }
        None
    }

    pub(super) fn cur_private_brand_init(&self, is_static: bool) -> Option<(String, String)> {
        let scope = self.private_scopes.last()?;
        if is_static {
            scope.static_brand_init.clone()
        } else {
            scope.inst_brand_init.clone()
        }
    }

    fn emit_check_private_brand(
        &mut self,
        obj: u16,
        brand_binding: &str,
        brand_slot: &str,
        display_name: &str,
    ) -> EcmaResult<()> {
        self.with_saved_regs(|c| {
            let obj_brand = c.alloc_temp()?;
            let slot_idx = c.cur_mut()?.add_string_const(brand_slot)?;
            c.cur_mut()?.emit(OpCode::GetPrivate {
                dst: obj_brand,
                obj,
                name_idx: slot_idx,
            });
            let cur_brand = c.alloc_temp()?;
            c.emit_read_ident(brand_binding, cur_brand)?;
            let eq_reg = c.alloc_temp()?;
            c.cur_mut()?.emit(OpCode::StrictEq {
                dst: eq_reg,
                a: obj_brand,
                b: cur_brand,
            });
            let j_ok = c.cur_mut()?.emit(OpCode::JumpIfTrue {
                cond: eq_reg,
                target: 0,
            });
            let msg_idx = c.cur_mut()?.add_string_const(&format!(
                "Cannot access private member '{display_name}' on an object whose class did not declare it"
            ))?;
            c.cur_mut()?.emit(OpCode::ThrowTypeError { msg_idx });
            let ok_pc = c.cur()?.code.len() as u32;
            c.cur_mut()?.patch_jump(j_ok, ok_pc);
            Ok(())
        })
    }

    pub(super) fn emit_get_private(&mut self, dst: u16, obj: u16, name: &str) -> EcmaResult<()> {
        if let Some((mangled, brand_info)) = self.lookup_private_name(name) {
            if let Some((brand_binding, brand_slot)) = brand_info {
                self.emit_check_private_brand(obj, &brand_binding, &brand_slot, name)?;
            }
            let name_idx = self.cur_mut()?.add_string_const(&mangled)?;
            self.cur_mut()?
                .emit(OpCode::GetPrivate { dst, obj, name_idx });
        } else {
            let name_idx = self.cur_mut()?.add_string_const(name)?;
            self.cur_mut()?
                .emit(OpCode::GetPrivate { dst, obj, name_idx });
        }
        Ok(())
    }

    pub(super) fn emit_set_private(&mut self, obj: u16, name: &str, val: u16) -> EcmaResult<()> {
        if let Some((mangled, brand_info)) = self.lookup_private_name(name) {
            if let Some((brand_binding, brand_slot)) = brand_info {
                self.emit_check_private_brand(obj, &brand_binding, &brand_slot, name)?;
            }
            let name_idx = self.cur_mut()?.add_string_const(&mangled)?;
            self.cur_mut()?
                .emit(OpCode::SetPrivate { obj, name_idx, val });
        } else {
            let name_idx = self.cur_mut()?.add_string_const(name)?;
            self.cur_mut()?
                .emit(OpCode::SetPrivate { obj, name_idx, val });
        }
        Ok(())
    }

    pub(super) fn emit_has_private(&mut self, dst: u16, obj: u16, name: &str) -> EcmaResult<()> {
        if let Some((mangled, brand_info)) = self.lookup_private_name(name) {
            if let Some((brand_binding, brand_slot)) = brand_info {
                self.with_saved_regs(|c| {
                    let slot_idx = c.cur_mut()?.add_string_const(&brand_slot)?;
                    c.cur_mut()?.emit(OpCode::HasPrivate {
                        dst,
                        obj,
                        name_idx: slot_idx,
                    });
                    let j_false = c.cur_mut()?.emit(OpCode::JumpIfFalse {
                        cond: dst,
                        target: 0,
                    });
                    let obj_brand = c.alloc_temp()?;
                    c.cur_mut()?.emit(OpCode::GetPrivate {
                        dst: obj_brand,
                        obj,
                        name_idx: slot_idx,
                    });
                    let cur_brand = c.alloc_temp()?;
                    c.emit_read_ident(&brand_binding, cur_brand)?;
                    c.cur_mut()?.emit(OpCode::StrictEq {
                        dst,
                        a: obj_brand,
                        b: cur_brand,
                    });
                    let j_false2 = c.cur_mut()?.emit(OpCode::JumpIfFalse {
                        cond: dst,
                        target: 0,
                    });
                    let name_idx = c.cur_mut()?.add_string_const(&mangled)?;
                    c.cur_mut()?.emit(OpCode::HasPrivate { dst, obj, name_idx });
                    let end_pc = c.cur()?.code.len() as u32;
                    c.cur_mut()?.patch_jump(j_false, end_pc);
                    c.cur_mut()?.patch_jump(j_false2, end_pc);
                    Ok(())
                })?;
            } else {
                let name_idx = self.cur_mut()?.add_string_const(&mangled)?;
                self.cur_mut()?
                    .emit(OpCode::HasPrivate { dst, obj, name_idx });
            }
        } else {
            let name_idx = self.cur_mut()?.add_string_const(name)?;
            self.cur_mut()?
                .emit(OpCode::HasPrivate { dst, obj, name_idx });
        }
        Ok(())
    }

    pub(super) fn is_local_tdz(&self, frame_idx: usize, reg: u16) -> bool {
        self.funcs
            .get(frame_idx)
            .and_then(|state| state.locals.iter().rev().find(|l| l.reg == reg))
            .is_some_and(|l| l.is_tdz)
    }

    pub(super) fn is_script_tdz(&self, name: &str) -> bool {
        self.funcs
            .last()
            .is_some_and(|state| state.is_script && state.script_tdz.contains(name))
    }

    pub(super) fn is_script_non_deletable(&self, name: &str) -> bool {
        self.funcs
            .first()
            .is_some_and(|state| state.is_script && state.script_non_deletable.contains(name))
    }

    pub(super) fn predeclare_script_non_deletable(&mut self, stmts: &[Stmt]) {
        for stmt in stmts {
            self.collect_script_non_deletable(stmt, true);
        }
    }

    fn collect_script_non_deletable(&mut self, stmt: &Stmt, top_level: bool) {
        match stmt {
            Stmt::VarDecl { kind, pattern, .. } => {
                let is_var = matches!(*kind, crate::ast::VarKind::Var);
                if is_var || top_level {
                    self.add_pattern_to_script_non_deletable(pattern);
                }
            }
            Stmt::VarDeclList(decls) => {
                for d in decls {
                    self.collect_script_non_deletable(d, top_level);
                }
            }
            Stmt::Function(f) if top_level => {
                if let Some(name) = f.name.as_deref().filter(|n| !n.is_empty())
                    && let Some(state) = self.funcs.last_mut()
                {
                    state.script_non_deletable.insert(name.to_owned());
                }
            }
            Stmt::Class(c) if top_level => {
                if let Some(name) = c.name.as_deref().filter(|n| !n.is_empty())
                    && let Some(state) = self.funcs.last_mut()
                {
                    state.script_non_deletable.insert(name.to_owned());
                }
            }
            Stmt::Block(body) => {
                for s in body {
                    self.collect_script_non_deletable(s, false);
                }
            }
            Stmt::If {
                then_branch,
                else_branch,
                ..
            } => {
                self.collect_script_non_deletable(then_branch, false);
                if let Some(alt) = else_branch {
                    self.collect_script_non_deletable(alt, false);
                }
            }
            Stmt::While { body, .. }
            | Stmt::DoWhile { body, .. }
            | Stmt::Labeled { body, .. }
            | Stmt::With { body, .. } => {
                self.collect_script_non_deletable(body, false);
            }
            Stmt::For { init, body, .. } => {
                if let Some(crate::ast::ForInit::Vars(crate::ast::VarKind::Var, decls)) = init {
                    for (pat, _) in decls {
                        self.add_pattern_to_script_non_deletable(pat);
                    }
                }
                self.collect_script_non_deletable(body, false);
            }
            Stmt::ForIn {
                kind,
                pattern,
                body,
                ..
            }
            | Stmt::ForOf {
                kind,
                pattern,
                body,
                ..
            } => {
                if matches!(kind, Some(crate::ast::VarKind::Var)) {
                    self.add_pattern_to_script_non_deletable(pattern);
                }
                self.collect_script_non_deletable(body, false);
            }
            Stmt::Switch { cases, .. } => {
                for case in cases {
                    for s in &case.body {
                        self.collect_script_non_deletable(s, false);
                    }
                }
            }
            Stmt::Try(t) => {
                for s in &t.block {
                    self.collect_script_non_deletable(s, false);
                }
                if let Some(c) = &t.catch_body {
                    for s in c {
                        self.collect_script_non_deletable(s, false);
                    }
                }
                if let Some(f) = &t.finally_body {
                    for s in f {
                        self.collect_script_non_deletable(s, false);
                    }
                }
            }
            _ => {}
        }
    }

    fn add_pattern_to_script_non_deletable(&mut self, pattern: &crate::ast::Pattern) {
        match pattern {
            crate::ast::Pattern::Ident(name) => {
                if let Some(state) = self.funcs.last_mut() {
                    state.script_non_deletable.insert(name.clone());
                }
            }
            crate::ast::Pattern::Array(elems) => {
                for elem in elems {
                    if let Some(pat) = &elem.pattern {
                        self.add_pattern_to_script_non_deletable(pat);
                    }
                }
            }
            crate::ast::Pattern::Object(props) => {
                for prop in props {
                    match prop {
                        crate::ast::ObjectPatProp::Key { pattern, .. } => {
                            self.add_pattern_to_script_non_deletable(pattern);
                        }
                        crate::ast::ObjectPatProp::Rest(name) => {
                            if let Some(state) = self.funcs.last_mut() {
                                state.script_non_deletable.insert(name.clone());
                            }
                        }
                    }
                }
            }
        }
    }

    pub(super) fn init_script_tdz_flags(&mut self) -> EcmaResult<()> {
        let names: Vec<String> = match self.funcs.last() {
            Some(state) if state.is_script && !state.script_tdz.is_empty() => {
                state.script_tdz.iter().cloned().collect()
            }
            _ => return Ok(()),
        };
        for name in names {
            let state = self.cur_mut()?;
            let flag_reg = state.alloc_reg()?;
            state.emit(OpCode::LoadBool {
                dst: flag_reg,
                val: false,
            });
            state.script_tdz_flags.insert(name, flag_reg);
        }
        Ok(())
    }

    pub(super) fn clear_script_tdz(&mut self, name: &str) {
        if let Some(state) = self.funcs.last_mut() {
            state.script_tdz.remove(name);
            if state.is_script
                && let Some(&flag_reg) = state.script_tdz_flags.get(name)
            {
                state.emit(OpCode::LoadBool {
                    dst: flag_reg,
                    val: true,
                });
            }
        }
    }

    pub(super) fn is_enclosing_script_tdz(&self, name: &str) -> bool {
        if self.funcs.len() <= 1 || self.funcs.iter().any(|s| s.with_depth > 0) {
            return false;
        }
        let Some(root) = self.funcs.first() else {
            return false;
        };
        if !root.is_script
            || !root.script_tdz.contains(name)
            || !root.script_tdz_flags.contains_key(name)
        {
            return false;
        }
        for idx in 0..self.funcs.len() {
            if self.resolve_local_at(idx, name).is_some() {
                return false;
            }
        }
        true
    }

    pub(super) fn resolve_script_tdz_flag_upvalue(&mut self, name: &str) -> Option<u16> {
        if self.funcs.len() <= 1 {
            return None;
        }
        let flag_reg = self.funcs.first()?.script_tdz_flags.get(name).copied()?;
        let mut prev_uv = self.add_upvalue(1, UpvalueDesc::Local(flag_reg))?;
        for idx in 2..self.funcs.len() {
            prev_uv = self.add_upvalue(idx, UpvalueDesc::Upvalue(prev_uv))?;
        }
        Some(prev_uv)
    }

    pub(super) fn predeclare_script_tdz(&mut self, stmts: &[Stmt]) {
        for stmt in stmts {
            match stmt {
                Stmt::VarDecl { kind, pattern, .. }
                    if matches!(
                        *kind,
                        crate::ast::VarKind::Let
                            | crate::ast::VarKind::Const
                            | crate::ast::VarKind::Using
                            | crate::ast::VarKind::AwaitUsing
                    ) =>
                {
                    self.add_pattern_to_script_tdz(pattern);
                }
                Stmt::VarDeclList(decls) => {
                    self.predeclare_script_tdz(decls);
                }
                Stmt::Class(class) => {
                    if let Some(name) = class.name.as_deref().filter(|n| !n.is_empty())
                        && let Some(state) = self.funcs.last_mut()
                    {
                        state.script_tdz.insert(name.to_owned());
                    }
                }
                Stmt::Export(crate::ast::ExportDecl::Decl(inner)) => {
                    self.predeclare_script_tdz(std::slice::from_ref(inner.as_ref()));
                }
                _ => {}
            }
        }
    }

    fn add_pattern_to_script_tdz(&mut self, pattern: &crate::ast::Pattern) {
        match pattern {
            crate::ast::Pattern::Ident(name) => {
                if let Some(state) = self.funcs.last_mut() {
                    state.script_tdz.insert(name.clone());
                }
            }
            crate::ast::Pattern::Array(elems) => {
                for elem in elems {
                    if let Some(pat) = &elem.pattern {
                        self.add_pattern_to_script_tdz(pat);
                    }
                }
            }
            crate::ast::Pattern::Object(props) => {
                for prop in props {
                    match prop {
                        crate::ast::ObjectPatProp::Key { pattern, .. } => {
                            self.add_pattern_to_script_tdz(pattern);
                        }
                        crate::ast::ObjectPatProp::Rest(name) => {
                            if let Some(state) = self.funcs.last_mut() {
                                state.script_tdz.insert(name.clone());
                            }
                        }
                    }
                }
            }
        }
    }

    pub(super) fn clear_pattern_tdz(&mut self, pattern: &crate::ast::Pattern) {
        match pattern {
            crate::ast::Pattern::Ident(name) => {
                if self.funcs.last().is_some_and(|s| s.is_script) {
                    self.clear_script_tdz(name);
                } else if let Some((reg, _)) = self.lookup_local_in_scope(name) {
                    self.set_local_tdz(reg, false);
                }
            }
            crate::ast::Pattern::Array(elems) => {
                for elem in elems {
                    if let Some(pat) = &elem.pattern {
                        self.clear_pattern_tdz(pat);
                    }
                }
            }
            crate::ast::Pattern::Object(props) => {
                for prop in props {
                    match prop {
                        crate::ast::ObjectPatProp::Key { pattern, .. } => {
                            self.clear_pattern_tdz(pattern);
                        }
                        crate::ast::ObjectPatProp::Rest(name) => {
                            if self.funcs.last().is_some_and(|s| s.is_script) {
                                self.clear_script_tdz(name);
                            } else if let Some((reg, _)) = self.lookup_local_in_scope(name) {
                                self.set_local_tdz(reg, false);
                            }
                        }
                    }
                }
            }
        }
    }

    pub(super) fn emit_throw_ref_error(&mut self, msg: &str) -> EcmaResult<()> {
        self.with_saved_regs(|c| {
            let ctor_reg = c.alloc_temp()?;
            let ref_err_idx = c.cur_mut()?.add_string_const("ReferenceError")?;
            c.cur_mut()?.emit(OpCode::GetGlobal {
                dst: ctor_reg,
                name_idx: ref_err_idx,
            });
            let msg_reg = c.alloc_temp()?;
            let msg_idx = c.cur_mut()?.add_string_const(msg)?;
            c.cur_mut()?.emit(OpCode::LoadConst {
                dst: msg_reg,
                idx: msg_idx,
            });
            let err_reg = c.alloc_temp()?;
            c.cur_mut()?.emit(OpCode::New {
                dst: err_reg,
                callee: ctor_reg,
                base: msg_reg,
                argc: 1,
            });
            c.cur_mut()?.emit(OpCode::Throw { src: err_reg });
            Ok(())
        })
    }

    pub(super) fn emit_throw_tdz(&mut self, name: &str) -> EcmaResult<()> {
        self.emit_throw_ref_error(&format!("Cannot access '{name}' before initialization"))
    }

    pub(super) fn emit_read_derived_slot(&mut self, name: &str, dst: u16) -> EcmaResult<()> {
        let frame_idx = self.funcs.len() - 1;
        if let Some((reg, _)) = self.resolve_local_at(frame_idx, name) {
            if reg != dst {
                self.cur_mut()?.emit(OpCode::Move { dst, src: reg });
            }
            return Ok(());
        }
        if let Some(uv_idx) = self.resolve_upvalue_at(frame_idx, name) {
            self.cur_mut()?
                .emit(OpCode::GetUpvalue { dst, idx: uv_idx });
            return Ok(());
        }
        self.emit_throw_ref_error(
            "Must call super constructor in derived class before accessing 'this' or returning from derived constructor",
        )
    }

    pub(super) fn emit_write_derived_slot(&mut self, name: &str, src: u16) -> EcmaResult<()> {
        let frame_idx = self.funcs.len() - 1;
        if let Some((reg, _)) = self.resolve_local_at(frame_idx, name) {
            if reg != src {
                self.cur_mut()?.emit(OpCode::Move { dst: reg, src });
            }
            return Ok(());
        }
        if let Some(uv_idx) = self.resolve_upvalue_at(frame_idx, name) {
            self.cur_mut()?
                .emit(OpCode::SetUpvalue { idx: uv_idx, src });
            return Ok(());
        }
        Ok(())
    }

    pub(super) fn emit_load_this(&mut self, dst: u16) -> EcmaResult<()> {
        if !self.cur()?.uses_derived_this_box {
            self.cur_mut()?.emit(OpCode::LoadThis { dst });
            return Ok(());
        }
        self.with_saved_regs(|c| {
            let flag_reg = c.alloc_temp()?;
            c.emit_read_derived_slot("__ecmar_super_init", flag_reg)?;
            let j_ok = c.cur_mut()?.emit(OpCode::JumpIfTrue {
                cond: flag_reg,
                target: 0,
            });
            c.emit_throw_ref_error(
                "Must call super constructor in derived class before accessing 'this' or returning from derived constructor",
            )?;
            let ok_pc = c.cur()?.code.len() as u32;
            c.cur_mut()?.patch_jump(j_ok, ok_pc);
            Ok(())
        })?;
        self.emit_read_derived_slot("__ecmar_derived_this", dst)
    }

    pub(super) fn emit_store_super_this(&mut self, val_reg: u16) -> EcmaResult<()> {
        if !self.cur()?.uses_derived_this_box {
            self.cur_mut()?.emit(OpCode::BindSuperThis { src: val_reg });
            return Ok(());
        }
        let is_arrow = self.cur()?.is_arrow;
        self.with_saved_regs(|c| {
            let flag_reg = c.alloc_temp()?;
            c.emit_read_derived_slot("__ecmar_super_init", flag_reg)?;
            let j_ok = c.cur_mut()?.emit(OpCode::JumpIfFalse {
                cond: flag_reg,
                target: 0,
            });
            c.emit_throw_ref_error("Super constructor may only be called once")?;
            let ok_pc = c.cur()?.code.len() as u32;
            c.cur_mut()?.patch_jump(j_ok, ok_pc);
            c.emit_write_derived_slot("__ecmar_derived_this", val_reg)?;
            c.cur_mut()?.emit(OpCode::LoadBool {
                dst: flag_reg,
                val: true,
            });
            c.emit_write_derived_slot("__ecmar_super_init", flag_reg)?;
            Ok(())
        })?;
        if !is_arrow {
            self.cur_mut()?.emit(OpCode::BindSuperThis { src: val_reg });
        }
        Ok(())
    }

    pub(super) fn lookup_local_in_scope(&self, name: &str) -> Option<(u16, bool)> {
        let state = self.funcs.last()?;
        if state.is_script {
            return None;
        }
        let depth = state.scope_depth;
        for local in state.locals.iter().rev() {
            if local.depth != depth {
                break;
            }
            if local.name == name {
                return Some((local.reg, local.is_const));
            }
        }
        None
    }

    pub(super) fn resolve_local_at(&self, frame_idx: usize, name: &str) -> Option<(u16, bool)> {
        let state = self.funcs.get(frame_idx)?;
        for local in state.locals.iter().rev() {
            if state.is_script && local.depth == 0 {
                continue;
            }
            if local.name == name {
                return Some((local.reg, local.is_const));
            }
        }
        None
    }

    pub(super) fn resolve_upvalue_at(&mut self, frame_idx: usize, name: &str) -> Option<u16> {
        if frame_idx == 0 {
            return self
                .funcs
                .first()
                .and_then(|s| s.prebound_upvalues.iter().position(|n| n == name))
                .and_then(|pos| u16::try_from(pos).ok());
        }
        let parent_idx = frame_idx - 1;
        if let Some((reg, _)) = self.resolve_local_at(parent_idx, name) {
            if let Some(parent) = self.funcs.get_mut(parent_idx) {
                for local in parent.locals.iter_mut().rev() {
                    if local.reg == reg {
                        local.is_captured = true;
                        break;
                    }
                }
            }
            return self.add_upvalue(frame_idx, UpvalueDesc::Local(reg));
        }

        let parent_uv = self.resolve_upvalue_at(parent_idx, name)?;
        self.add_upvalue(frame_idx, UpvalueDesc::Upvalue(parent_uv))
    }

    fn add_upvalue(&mut self, frame_idx: usize, desc: UpvalueDesc) -> Option<u16> {
        let state = self.funcs.get_mut(frame_idx)?;
        if let Some(pos) = state.upvalues.iter().position(|d| *d == desc) {
            return Some(pos as u16);
        }
        let idx = u16::try_from(state.upvalues.len()).ok()?;
        state.upvalues.push(desc);
        Some(idx)
    }

    pub(super) fn alloc_temp(&mut self) -> EcmaResult<u16> {
        self.cur_mut()?.alloc_reg()
    }

    pub(super) fn emit_box_local(&mut self, reg: u16) -> EcmaResult<()> {
        let state = self.cur_mut()?;
        for local in state.locals.iter_mut().rev() {
            if local.reg == reg {
                local.is_boxed = true;
                break;
            }
        }
        state.mark_boxed_reg(reg);
        state.emit(OpCode::BoxLocal { reg });
        Ok(())
    }

    pub(super) fn with_saved_regs<F, T>(&mut self, f: F) -> EcmaResult<T>
    where
        F: FnOnce(&mut Self) -> EcmaResult<T>,
    {
        let saved = self.cur()?.next_reg;
        let out = f(self)?;
        self.cur_mut()?.restore_regs(saved);
        Ok(out)
    }
}

/// Returns `true` if `stmts` starts with a `"use strict"` directive prologue.
pub(super) fn has_use_strict_directive(stmts: &[Stmt]) -> bool {
    for stmt in stmts {
        match stmt {
            Stmt::Expr(Expr::String(s)) => {
                if s == "use strict" {
                    return true;
                }
            }
            _ => break,
        }
    }
    false
}
fn has_top_level_await(stmts: &[Stmt]) -> bool {
    for stmt in stmts {
        if stmt_has_await(stmt) {
            return true;
        }
    }
    false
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
            crate::ast::ExportDecl::Default(e) => expr_has_await(e),
            crate::ast::ExportDecl::Decl(s) => stmt_has_await(s),
            crate::ast::ExportDecl::Named { .. } | crate::ast::ExportDecl::All { .. } => false,
        },
    }
}

fn expr_has_await(expr: &Expr) -> bool {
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
            crate::ast::ArrayElem::Value(x) | crate::ast::ArrayElem::Spread(x) => expr_has_await(x),
            crate::ast::ArrayElem::Hole => false,
        }),
        Expr::Object(props) => props.iter().any(|p| match p {
            crate::ast::ObjectProp::KeyValue { key, value, .. } => {
                expr_has_await(key) || expr_has_await(value)
            }
            crate::ast::ObjectProp::Accessor { key, computed, .. } => {
                *computed && expr_has_await(key)
            }
            crate::ast::ObjectProp::Spread(x) => expr_has_await(x),
        }),
        Expr::Template { exprs, .. } | Expr::Sequence(exprs) => exprs.iter().any(expr_has_await),
        Expr::Unary { arg, .. } => expr_has_await(arg),
        Expr::Update { target, .. } => expr_has_await(target),
        Expr::Binary { left, right, .. } => expr_has_await(left) || expr_has_await(right),
        Expr::HasPrivate { object, .. } => expr_has_await(object),
        Expr::Conditional {
            cond,
            then_expr,
            else_expr,
        } => expr_has_await(cond) || expr_has_await(then_expr) || expr_has_await(else_expr),
        Expr::Assign { target, value, .. } => expr_has_await(target) || expr_has_await(value),
        Expr::Member { object, .. } => expr_has_await(object),
        Expr::Index { object, index, .. } => expr_has_await(object) || expr_has_await(index),
        Expr::Call { callee, args, .. } | Expr::New { callee, args } => {
            expr_has_await(callee)
                || args.iter().any(|a| match a {
                    crate::ast::CallArg::Value(x) | crate::ast::CallArg::Spread(x) => {
                        expr_has_await(x)
                    }
                })
        }
        Expr::Yield { arg, .. } => arg.as_deref().is_some_and(expr_has_await),
        Expr::DynamicImport {
            spec: e, options, ..
        } => expr_has_await(e) || options.as_deref().is_some_and(expr_has_await),
    }
}

pub(super) fn pattern_binds_name(pattern: &crate::ast::Pattern, name: &str) -> bool {
    match pattern {
        crate::ast::Pattern::Ident(n) => n == name,
        crate::ast::Pattern::Array(elems) => elems.iter().any(|e| {
            e.pattern
                .as_ref()
                .is_some_and(|p| pattern_binds_name(p, name))
        }),
        crate::ast::Pattern::Object(props) => props.iter().any(|p| match p {
            crate::ast::ObjectPatProp::Key { pattern, .. } => pattern_binds_name(pattern, name),
            crate::ast::ObjectPatProp::Rest(n) => n == name,
        }),
    }
}

pub(super) fn stmts_mention_ident(stmts: &[Stmt], name: &str) -> bool {
    stmts.iter().any(|s| stmt_mentions_ident(s, name))
}

pub(super) fn params_mention_ident(params: &[crate::ast::Param], name: &str) -> bool {
    params.iter().any(|p| {
        p.default
            .as_ref()
            .is_some_and(|e| expr_mentions_ident(e, name))
            || pattern_mentions_ident(&p.pattern, name)
    })
}

fn pattern_mentions_ident(pattern: &crate::ast::Pattern, name: &str) -> bool {
    match pattern {
        crate::ast::Pattern::Ident(_) => false,
        crate::ast::Pattern::Array(elems) => elems.iter().any(|e| {
            e.default
                .as_ref()
                .is_some_and(|expr| expr_mentions_ident(expr, name))
                || e.pattern
                    .as_ref()
                    .is_some_and(|p| pattern_mentions_ident(p, name))
        }),
        crate::ast::Pattern::Object(props) => props.iter().any(|p| match p {
            crate::ast::ObjectPatProp::Key {
                key,
                computed,
                pattern,
                default,
            } => {
                (*computed && expr_mentions_ident(key, name))
                    || default
                        .as_ref()
                        .is_some_and(|expr| expr_mentions_ident(expr, name))
                    || pattern_mentions_ident(pattern, name)
            }
            crate::ast::ObjectPatProp::Rest(_) => false,
        }),
    }
}

fn stmt_mentions_ident(stmt: &Stmt, name: &str) -> bool {
    match stmt {
        Stmt::Empty | Stmt::Break(_) | Stmt::Continue(_) | Stmt::Import(_) => false,
        Stmt::Function(_) | Stmt::Class(_) => false,
        Stmt::Expr(e) | Stmt::Throw(e) => expr_mentions_ident(e, name),
        Stmt::Return(opt) => opt.as_ref().is_some_and(|e| expr_mentions_ident(e, name)),
        Stmt::Block(ss) | Stmt::VarDeclList(ss) => stmts_mention_ident(ss, name),
        Stmt::VarDecl { init, .. } => init.as_ref().is_some_and(|e| expr_mentions_ident(e, name)),
        Stmt::Labeled { body, .. } => stmt_mentions_ident(body, name),
        Stmt::Switch { discr, cases } => {
            expr_mentions_ident(discr, name)
                || cases.iter().any(|c| {
                    c.test
                        .as_ref()
                        .is_some_and(|e| expr_mentions_ident(e, name))
                        || stmts_mention_ident(&c.body, name)
                })
        }
        Stmt::If {
            cond,
            then_branch,
            else_branch,
        } => {
            expr_mentions_ident(cond, name)
                || stmt_mentions_ident(then_branch, name)
                || else_branch
                    .as_deref()
                    .is_some_and(|s| stmt_mentions_ident(s, name))
        }
        Stmt::While { cond, body } | Stmt::DoWhile { body, cond } => {
            expr_mentions_ident(cond, name) || stmt_mentions_ident(body, name)
        }
        Stmt::For {
            init,
            cond,
            update,
            body,
        } => {
            let init_mentions = match init {
                Some(crate::ast::ForInit::Vars(_, decls)) => decls.iter().any(|(_, e)| {
                    e.as_ref()
                        .is_some_and(|expr| expr_mentions_ident(expr, name))
                }),
                Some(crate::ast::ForInit::Expr(e)) => expr_mentions_ident(e, name),
                None => false,
            };
            init_mentions
                || cond.as_ref().is_some_and(|e| expr_mentions_ident(e, name))
                || update
                    .as_ref()
                    .is_some_and(|e| expr_mentions_ident(e, name))
                || stmt_mentions_ident(body, name)
        }
        Stmt::ForOf { iterable, body, .. } => {
            expr_mentions_ident(iterable, name) || stmt_mentions_ident(body, name)
        }
        Stmt::ForIn { object, body, .. } => {
            expr_mentions_ident(object, name) || stmt_mentions_ident(body, name)
        }
        Stmt::Try(t) => {
            stmts_mention_ident(&t.block, name)
                || t.catch_body
                    .as_deref()
                    .is_some_and(|ss| stmts_mention_ident(ss, name))
                || t.finally_body
                    .as_deref()
                    .is_some_and(|ss| stmts_mention_ident(ss, name))
        }
        Stmt::With { object, body } => {
            expr_mentions_ident(object, name) || stmt_mentions_ident(body, name)
        }
        Stmt::Export(ex) => match ex {
            crate::ast::ExportDecl::Default(e) => expr_mentions_ident(e, name),
            crate::ast::ExportDecl::Decl(s) => stmt_mentions_ident(s, name),
            crate::ast::ExportDecl::Named { .. } | crate::ast::ExportDecl::All { .. } => false,
        },
    }
}

fn expr_mentions_ident(expr: &Expr, name: &str) -> bool {
    match expr {
        Expr::Ident(n) => n == name,
        Expr::Function(f) => {
            f.is_arrow
                && (params_mention_ident(&f.params, name) || stmts_mention_ident(&f.body, name))
        }
        Expr::Class(c) => c
            .super_class
            .as_deref()
            .is_some_and(|e| expr_mentions_ident(e, name)),
        Expr::Number(_)
        | Expr::BigInt(_)
        | Expr::String(_)
        | Expr::RegExp { .. }
        | Expr::Bool(_)
        | Expr::Null
        | Expr::This
        | Expr::NewTarget
        | Expr::Super
        | Expr::TemplateObject { .. }
        | Expr::ImportMeta => false,
        Expr::Array(elems) => elems.iter().any(|e| match e {
            crate::ast::ArrayElem::Value(x) | crate::ast::ArrayElem::Spread(x) => {
                expr_mentions_ident(x, name)
            }
            crate::ast::ArrayElem::Hole => false,
        }),
        Expr::Object(props) => props.iter().any(|p| match p {
            crate::ast::ObjectProp::KeyValue { key, value, .. } => {
                expr_mentions_ident(key, name) || expr_mentions_ident(value, name)
            }
            crate::ast::ObjectProp::Accessor { key, computed, .. } => {
                *computed && expr_mentions_ident(key, name)
            }
            crate::ast::ObjectProp::Spread(x) => expr_mentions_ident(x, name),
        }),
        Expr::Template { exprs, .. } | Expr::Sequence(exprs) => {
            exprs.iter().any(|e| expr_mentions_ident(e, name))
        }
        Expr::Unary { arg, .. } => expr_mentions_ident(arg, name),
        Expr::Update { target, .. } => expr_mentions_ident(target, name),
        Expr::Binary { left, right, .. } => {
            expr_mentions_ident(left, name) || expr_mentions_ident(right, name)
        }
        Expr::HasPrivate { object, .. } => expr_mentions_ident(object, name),
        Expr::Conditional {
            cond,
            then_expr,
            else_expr,
        } => {
            expr_mentions_ident(cond, name)
                || expr_mentions_ident(then_expr, name)
                || expr_mentions_ident(else_expr, name)
        }
        Expr::Assign { target, value, .. } => {
            expr_mentions_ident(target, name) || expr_mentions_ident(value, name)
        }
        Expr::Member { object, .. } => expr_mentions_ident(object, name),
        Expr::Index { object, index, .. } => {
            expr_mentions_ident(object, name) || expr_mentions_ident(index, name)
        }
        Expr::Call { callee, args, .. } | Expr::New { callee, args } => {
            expr_mentions_ident(callee, name)
                || args.iter().any(|a| match a {
                    crate::ast::CallArg::Value(x) | crate::ast::CallArg::Spread(x) => {
                        expr_mentions_ident(x, name)
                    }
                })
        }
        Expr::Yield { arg, .. } => arg.as_deref().is_some_and(|e| expr_mentions_ident(e, name)),
        Expr::Await(e) => expr_mentions_ident(e, name),
        Expr::DynamicImport {
            spec: e, options, ..
        } => {
            expr_mentions_ident(e, name)
                || options
                    .as_deref()
                    .is_some_and(|o| expr_mentions_ident(o, name))
        }
    }
}

pub(super) fn stmt_has_closure(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Function(_) | Stmt::Class(_) => true,
        Stmt::Empty | Stmt::Break(_) | Stmt::Continue(_) | Stmt::Import(_) => false,
        Stmt::Expr(e) | Stmt::Throw(e) => expr_has_closure(e),
        Stmt::Return(opt) => opt.as_ref().is_some_and(expr_has_closure),
        Stmt::Block(ss) | Stmt::VarDeclList(ss) => ss.iter().any(stmt_has_closure),
        Stmt::VarDecl { pattern, init, .. } => {
            pattern_has_closure(pattern) || init.as_ref().is_some_and(expr_has_closure)
        }
        Stmt::Labeled { body, .. } => stmt_has_closure(body),
        Stmt::Switch { discr, cases } => {
            expr_has_closure(discr)
                || cases.iter().any(|c| {
                    c.test.as_ref().is_some_and(expr_has_closure)
                        || c.body.iter().any(stmt_has_closure)
                })
        }
        Stmt::If {
            cond,
            then_branch,
            else_branch,
        } => {
            expr_has_closure(cond)
                || stmt_has_closure(then_branch)
                || else_branch.as_deref().is_some_and(stmt_has_closure)
        }
        Stmt::While { cond, body } | Stmt::DoWhile { body, cond } => {
            expr_has_closure(cond) || stmt_has_closure(body)
        }
        Stmt::For {
            init,
            cond,
            update,
            body,
        } => {
            let init_has = match init {
                Some(crate::ast::ForInit::Vars(_, decls)) => decls.iter().any(|(pat, e)| {
                    pattern_has_closure(pat) || e.as_ref().is_some_and(expr_has_closure)
                }),
                Some(crate::ast::ForInit::Expr(e)) => expr_has_closure(e),
                None => false,
            };
            init_has
                || cond.as_ref().is_some_and(expr_has_closure)
                || update.as_ref().is_some_and(expr_has_closure)
                || stmt_has_closure(body)
        }
        Stmt::ForOf {
            pattern,
            iterable,
            body,
            ..
        } => pattern_has_closure(pattern) || expr_has_closure(iterable) || stmt_has_closure(body),
        Stmt::ForIn {
            pattern,
            object,
            body,
            ..
        } => pattern_has_closure(pattern) || expr_has_closure(object) || stmt_has_closure(body),
        Stmt::Try(t) => {
            t.block.iter().any(stmt_has_closure)
                || t.catch_body
                    .as_deref()
                    .is_some_and(|ss| ss.iter().any(stmt_has_closure))
                || t.finally_body
                    .as_deref()
                    .is_some_and(|ss| ss.iter().any(stmt_has_closure))
        }
        Stmt::With { object, body } => expr_has_closure(object) || stmt_has_closure(body),
        Stmt::Export(ex) => match ex {
            crate::ast::ExportDecl::Default(e) => expr_has_closure(e),
            crate::ast::ExportDecl::Decl(s) => stmt_has_closure(s),
            crate::ast::ExportDecl::Named { .. } | crate::ast::ExportDecl::All { .. } => false,
        },
    }
}

pub(super) fn expr_has_closure(expr: &Expr) -> bool {
    match expr {
        Expr::Function(_) | Expr::Class(_) => true,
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
            crate::ast::ArrayElem::Value(x) | crate::ast::ArrayElem::Spread(x) => {
                expr_has_closure(x)
            }
            crate::ast::ArrayElem::Hole => false,
        }),
        Expr::Object(props) => props.iter().any(|p| match p {
            crate::ast::ObjectProp::Accessor { .. } => true,
            crate::ast::ObjectProp::KeyValue { key, value, .. } => {
                expr_has_closure(key) || expr_has_closure(value)
            }
            crate::ast::ObjectProp::Spread(x) => expr_has_closure(x),
        }),
        Expr::Template { exprs, .. } | Expr::Sequence(exprs) => exprs.iter().any(expr_has_closure),
        Expr::Unary { arg, .. } => expr_has_closure(arg),
        Expr::Update { target, .. } => expr_has_closure(target),
        Expr::Binary { left, right, .. } => expr_has_closure(left) || expr_has_closure(right),
        Expr::HasPrivate { object, .. } => expr_has_closure(object),
        Expr::Conditional {
            cond,
            then_expr,
            else_expr,
        } => expr_has_closure(cond) || expr_has_closure(then_expr) || expr_has_closure(else_expr),
        Expr::Assign { target, value, .. } => expr_has_closure(target) || expr_has_closure(value),
        Expr::Member { object, .. } => expr_has_closure(object),
        Expr::Index { object, index, .. } => expr_has_closure(object) || expr_has_closure(index),
        Expr::Call { callee, args, .. } | Expr::New { callee, args } => {
            expr_has_closure(callee)
                || args.iter().any(|a| match a {
                    crate::ast::CallArg::Value(x) | crate::ast::CallArg::Spread(x) => {
                        expr_has_closure(x)
                    }
                })
        }
        Expr::Yield { arg, .. } => arg.as_deref().is_some_and(expr_has_closure),
        Expr::Await(e) => expr_has_closure(e),
        Expr::DynamicImport {
            spec: e, options, ..
        } => expr_has_closure(e) || options.as_deref().is_some_and(expr_has_closure),
    }
}

/// Collects all candidate free identifier names referenced inside a function's
/// parameters and body (including nested functions).
///
/// Returns `None` if the function contains syntax that prevents safe lazy
/// compilation (`eval`, `with`, `super`, `new.target`, classes, or module
/// import/export syntax).
pub(super) fn collect_free_identifiers<'a>(
    params: &'a [crate::ast::Param],
    body: &'a [Stmt],
) -> Option<Vec<&'a str>> {
    let mut out = Vec::new();
    let mut seen = crate::fxhash::FxHashSet::default();
    let mut bound = crate::fxhash::FxHashSet::default();
    let mut added = Vec::new();
    for param in params {
        if !collect_pattern_free_idents(&param.pattern, &mut bound, &mut seen, &mut out) {
            return None;
        }
        if let Some(default_expr) = &param.default
            && !collect_expr_free_idents(default_expr, &mut bound, &mut seen, &mut out)
        {
            return None;
        }
        bind_pattern_names(&param.pattern, &mut bound, &mut added);
    }
    bind_hoisted_vars_in_stmts(body, &mut bound, &mut added);
    bind_lexical_decls_in_stmts(body, &mut bound, &mut added);
    if !collect_stmts_free_idents(body, &mut bound, &mut seen, &mut out) {
        return None;
    }
    unbind_names(&mut bound, added);
    Some(out)
}

fn bind_name<'a>(
    name: &'a str,
    bound: &mut crate::fxhash::FxHashSet<&'a str>,
    added: &mut Vec<&'a str>,
) {
    if bound.insert(name) {
        added.push(name);
    }
}

fn unbind_names<'a>(bound: &mut crate::fxhash::FxHashSet<&'a str>, added: Vec<&'a str>) {
    for name in added {
        bound.remove(name);
    }
}

fn bind_pattern_names<'a>(
    pattern: &'a crate::ast::Pattern,
    bound: &mut crate::fxhash::FxHashSet<&'a str>,
    added: &mut Vec<&'a str>,
) {
    match pattern {
        crate::ast::Pattern::Ident(name) => bind_name(name, bound, added),
        crate::ast::Pattern::Array(elems) => {
            for e in elems {
                if let Some(p) = &e.pattern {
                    bind_pattern_names(p, bound, added);
                }
            }
        }
        crate::ast::Pattern::Object(props) => {
            for p in props {
                match p {
                    crate::ast::ObjectPatProp::Key { pattern, .. } => {
                        bind_pattern_names(pattern, bound, added);
                    }
                    crate::ast::ObjectPatProp::Rest(name) => {
                        bind_name(name, bound, added);
                    }
                }
            }
        }
    }
}

fn bind_hoisted_vars_in_stmts<'a>(
    stmts: &'a [Stmt],
    bound: &mut crate::fxhash::FxHashSet<&'a str>,
    added: &mut Vec<&'a str>,
) {
    for stmt in stmts {
        bind_hoisted_vars_in_stmt(stmt, bound, added);
    }
}

fn bind_hoisted_vars_in_stmt<'a>(
    stmt: &'a Stmt,
    bound: &mut crate::fxhash::FxHashSet<&'a str>,
    added: &mut Vec<&'a str>,
) {
    match stmt {
        Stmt::VarDecl {
            kind: crate::ast::VarKind::Var,
            pattern,
            ..
        } => bind_pattern_names(pattern, bound, added),
        Stmt::Block(ss) | Stmt::VarDeclList(ss) => bind_hoisted_vars_in_stmts(ss, bound, added),
        Stmt::Labeled { body, .. } => bind_hoisted_vars_in_stmt(body, bound, added),
        Stmt::Switch { cases, .. } => {
            for c in cases {
                bind_hoisted_vars_in_stmts(&c.body, bound, added);
            }
        }
        Stmt::If {
            then_branch,
            else_branch,
            ..
        } => {
            bind_hoisted_vars_in_stmt(then_branch, bound, added);
            if let Some(eb) = else_branch.as_deref() {
                bind_hoisted_vars_in_stmt(eb, bound, added);
            }
        }
        Stmt::While { body, .. } | Stmt::DoWhile { body, .. } => {
            bind_hoisted_vars_in_stmt(body, bound, added);
        }
        Stmt::For { init, body, .. } => {
            if let Some(crate::ast::ForInit::Vars(crate::ast::VarKind::Var, decls)) = init {
                for (pat, _) in decls {
                    bind_pattern_names(pat, bound, added);
                }
            }
            bind_hoisted_vars_in_stmt(body, bound, added);
        }
        Stmt::ForOf {
            kind,
            pattern,
            body,
            ..
        }
        | Stmt::ForIn {
            kind,
            pattern,
            body,
            ..
        } => {
            if *kind == Some(crate::ast::VarKind::Var) {
                bind_pattern_names(pattern, bound, added);
            }
            bind_hoisted_vars_in_stmt(body, bound, added);
        }
        Stmt::Try(t) => {
            bind_hoisted_vars_in_stmts(&t.block, bound, added);
            if let Some(cb) = t.catch_body.as_deref() {
                bind_hoisted_vars_in_stmts(cb, bound, added);
            }
            if let Some(fb) = t.finally_body.as_deref() {
                bind_hoisted_vars_in_stmts(fb, bound, added);
            }
        }
        // Do not cross into nested function bodies.
        Stmt::Function(_)
        | Stmt::VarDecl { .. }
        | Stmt::Empty
        | Stmt::Expr(_)
        | Stmt::Class(_)
        | Stmt::Return(_)
        | Stmt::Throw(_)
        | Stmt::Break(_)
        | Stmt::Continue(_)
        | Stmt::With { .. }
        | Stmt::Import(_)
        | Stmt::Export(_) => {}
    }
}

fn bind_lexical_decls_in_stmts<'a>(
    stmts: &'a [Stmt],
    bound: &mut crate::fxhash::FxHashSet<&'a str>,
    added: &mut Vec<&'a str>,
) {
    for stmt in stmts {
        match stmt {
            Stmt::VarDecl {
                kind:
                    crate::ast::VarKind::Let
                    | crate::ast::VarKind::Const
                    | crate::ast::VarKind::Using
                    | crate::ast::VarKind::AwaitUsing,
                pattern,
                ..
            } => bind_pattern_names(pattern, bound, added),
            Stmt::VarDeclList(ss) => bind_lexical_decls_in_stmts(ss, bound, added),
            Stmt::Function(f) => {
                if let Some(name) = f.name.as_deref() {
                    bind_name(name, bound, added);
                }
            }
            _ => {}
        }
    }
}

fn push_free_ident<'a>(
    name: &'a str,
    bound: &crate::fxhash::FxHashSet<&'a str>,
    seen: &mut crate::fxhash::FxHashSet<&'a str>,
    out: &mut Vec<&'a str>,
) {
    if !bound.contains(name) && seen.insert(name) {
        out.push(name);
    }
}

fn collect_stmts_free_idents<'a>(
    stmts: &'a [Stmt],
    bound: &mut crate::fxhash::FxHashSet<&'a str>,
    seen: &mut crate::fxhash::FxHashSet<&'a str>,
    out: &mut Vec<&'a str>,
) -> bool {
    stmts
        .iter()
        .all(|s| collect_stmt_free_idents(s, bound, seen, out))
}

fn collect_scoped_stmts_free_idents<'a>(
    stmts: &'a [Stmt],
    extra_binding: Option<&'a str>,
    bound: &mut crate::fxhash::FxHashSet<&'a str>,
    seen: &mut crate::fxhash::FxHashSet<&'a str>,
    out: &mut Vec<&'a str>,
) -> bool {
    let mut added = Vec::new();
    if let Some(name) = extra_binding {
        bind_name(name, bound, &mut added);
    }
    bind_lexical_decls_in_stmts(stmts, bound, &mut added);
    let ok = collect_stmts_free_idents(stmts, bound, seen, out);
    unbind_names(bound, added);
    ok
}

fn collect_stmt_free_idents<'a>(
    stmt: &'a Stmt,
    bound: &mut crate::fxhash::FxHashSet<&'a str>,
    seen: &mut crate::fxhash::FxHashSet<&'a str>,
    out: &mut Vec<&'a str>,
) -> bool {
    match stmt {
        Stmt::Empty | Stmt::Break(_) | Stmt::Continue(_) => true,
        Stmt::With { .. } | Stmt::Class(_) | Stmt::Import(_) | Stmt::Export(_) => false,
        Stmt::Function(f) => collect_func_free_idents(f, bound, seen, out),
        Stmt::Expr(e) | Stmt::Throw(e) => collect_expr_free_idents(e, bound, seen, out),
        Stmt::Return(opt) => opt
            .as_ref()
            .is_none_or(|e| collect_expr_free_idents(e, bound, seen, out)),
        Stmt::Block(ss) => collect_scoped_stmts_free_idents(ss, None, bound, seen, out),
        Stmt::VarDeclList(ss) => collect_stmts_free_idents(ss, bound, seen, out),
        Stmt::VarDecl { pattern, init, .. } => {
            collect_pattern_free_idents(pattern, bound, seen, out)
                && init
                    .as_ref()
                    .is_none_or(|e| collect_expr_free_idents(e, bound, seen, out))
        }
        Stmt::Labeled { body, .. } => collect_stmt_free_idents(body, bound, seen, out),
        Stmt::Switch { discr, cases } => {
            if !collect_expr_free_idents(discr, bound, seen, out) {
                return false;
            }
            let mut added = Vec::new();
            for c in cases {
                bind_lexical_decls_in_stmts(&c.body, bound, &mut added);
            }
            let ok = cases.iter().all(|c| {
                c.test
                    .as_ref()
                    .is_none_or(|e| collect_expr_free_idents(e, bound, seen, out))
                    && collect_stmts_free_idents(&c.body, bound, seen, out)
            });
            unbind_names(bound, added);
            ok
        }
        Stmt::If {
            cond,
            then_branch,
            else_branch,
        } => {
            collect_expr_free_idents(cond, bound, seen, out)
                && collect_stmt_free_idents(then_branch, bound, seen, out)
                && else_branch
                    .as_deref()
                    .is_none_or(|s| collect_stmt_free_idents(s, bound, seen, out))
        }
        Stmt::While { cond, body } | Stmt::DoWhile { body, cond } => {
            collect_expr_free_idents(cond, bound, seen, out)
                && collect_stmt_free_idents(body, bound, seen, out)
        }
        Stmt::For {
            init,
            cond,
            update,
            body,
        } => {
            let mut added = Vec::new();
            if let Some(crate::ast::ForInit::Vars(
                crate::ast::VarKind::Let
                | crate::ast::VarKind::Const
                | crate::ast::VarKind::Using
                | crate::ast::VarKind::AwaitUsing,
                decls,
            )) = init
            {
                for (pat, _) in decls {
                    bind_pattern_names(pat, bound, &mut added);
                }
            }
            let init_ok = match init {
                Some(crate::ast::ForInit::Vars(_, decls)) => decls.iter().all(|(pat, e)| {
                    collect_pattern_free_idents(pat, bound, seen, out)
                        && e.as_ref()
                            .is_none_or(|expr| collect_expr_free_idents(expr, bound, seen, out))
                }),
                Some(crate::ast::ForInit::Expr(e)) => collect_expr_free_idents(e, bound, seen, out),
                None => true,
            };
            let ok = init_ok
                && cond
                    .as_ref()
                    .is_none_or(|e| collect_expr_free_idents(e, bound, seen, out))
                && update
                    .as_ref()
                    .is_none_or(|e| collect_expr_free_idents(e, bound, seen, out))
                && collect_stmt_free_idents(body, bound, seen, out);
            unbind_names(bound, added);
            ok
        }
        Stmt::ForOf {
            kind,
            pattern,
            iterable,
            body,
            ..
        } => {
            let mut added = Vec::new();
            if matches!(
                kind,
                Some(
                    crate::ast::VarKind::Let
                        | crate::ast::VarKind::Const
                        | crate::ast::VarKind::Using
                        | crate::ast::VarKind::AwaitUsing
                )
            ) {
                bind_pattern_names(pattern, bound, &mut added);
            }
            let ok = collect_pattern_free_idents(pattern, bound, seen, out)
                && collect_expr_free_idents(iterable, bound, seen, out)
                && collect_stmt_free_idents(body, bound, seen, out);
            unbind_names(bound, added);
            ok
        }
        Stmt::ForIn {
            kind,
            pattern,
            object,
            body,
            ..
        } => {
            let mut added = Vec::new();
            if matches!(
                kind,
                Some(
                    crate::ast::VarKind::Let
                        | crate::ast::VarKind::Const
                        | crate::ast::VarKind::Using
                        | crate::ast::VarKind::AwaitUsing
                )
            ) {
                bind_pattern_names(pattern, bound, &mut added);
            }
            let ok = collect_pattern_free_idents(pattern, bound, seen, out)
                && collect_expr_free_idents(object, bound, seen, out)
                && collect_stmt_free_idents(body, bound, seen, out);
            unbind_names(bound, added);
            ok
        }
        Stmt::Try(t) => {
            collect_scoped_stmts_free_idents(&t.block, None, bound, seen, out)
                && t.catch_body.as_deref().is_none_or(|ss| {
                    collect_scoped_stmts_free_idents(ss, t.catch_param.as_deref(), bound, seen, out)
                })
                && t.finally_body
                    .as_deref()
                    .is_none_or(|ss| collect_scoped_stmts_free_idents(ss, None, bound, seen, out))
        }
    }
}

fn collect_func_free_idents<'a>(
    func: &'a crate::ast::FuncDecl,
    bound: &mut crate::fxhash::FxHashSet<&'a str>,
    seen: &mut crate::fxhash::FxHashSet<&'a str>,
    out: &mut Vec<&'a str>,
) -> bool {
    let mut added = Vec::new();
    let mut ok = true;
    for param in &func.params {
        if !collect_pattern_free_idents(&param.pattern, bound, seen, out) {
            ok = false;
            break;
        }
        if let Some(default_expr) = &param.default
            && !collect_expr_free_idents(default_expr, bound, seen, out)
        {
            ok = false;
            break;
        }
        bind_pattern_names(&param.pattern, bound, &mut added);
    }
    if ok {
        bind_hoisted_vars_in_stmts(&func.body, bound, &mut added);
        bind_lexical_decls_in_stmts(&func.body, bound, &mut added);
        ok = collect_stmts_free_idents(&func.body, bound, seen, out);
    }
    unbind_names(bound, added);
    ok
}

fn collect_expr_free_idents<'a>(
    expr: &'a Expr,
    bound: &mut crate::fxhash::FxHashSet<&'a str>,
    seen: &mut crate::fxhash::FxHashSet<&'a str>,
    out: &mut Vec<&'a str>,
) -> bool {
    match expr {
        Expr::Ident(name) => {
            if name == "eval" {
                return false;
            }
            push_free_ident(name, bound, seen, out);
            true
        }
        Expr::NewTarget | Expr::Super | Expr::Class(_) | Expr::DynamicImport { .. } => false,
        Expr::Number(_)
        | Expr::BigInt(_)
        | Expr::String(_)
        | Expr::RegExp { .. }
        | Expr::Bool(_)
        | Expr::Null
        | Expr::This
        | Expr::TemplateObject { .. }
        | Expr::ImportMeta => true,
        Expr::Function(f) => collect_func_free_idents(f, bound, seen, out),
        Expr::Array(elems) => elems.iter().all(|e| match e {
            crate::ast::ArrayElem::Value(x) | crate::ast::ArrayElem::Spread(x) => {
                collect_expr_free_idents(x, bound, seen, out)
            }
            crate::ast::ArrayElem::Hole => true,
        }),
        Expr::Object(props) => props.iter().all(|p| match p {
            crate::ast::ObjectProp::KeyValue {
                key,
                computed,
                value,
                ..
            } => {
                (!*computed || collect_expr_free_idents(key, bound, seen, out))
                    && collect_expr_free_idents(value, bound, seen, out)
            }
            crate::ast::ObjectProp::Accessor {
                key,
                computed,
                func,
                ..
            } => {
                (!*computed || collect_expr_free_idents(key, bound, seen, out))
                    && collect_func_free_idents(func, bound, seen, out)
            }
            crate::ast::ObjectProp::Spread(x) => collect_expr_free_idents(x, bound, seen, out),
        }),
        Expr::Template { exprs, .. } | Expr::Sequence(exprs) => exprs
            .iter()
            .all(|e| collect_expr_free_idents(e, bound, seen, out)),
        Expr::Unary { arg, .. } => collect_expr_free_idents(arg, bound, seen, out),
        Expr::Update { target, .. } => collect_expr_free_idents(target, bound, seen, out),
        Expr::Binary { left, right, .. } => {
            collect_expr_free_idents(left, bound, seen, out)
                && collect_expr_free_idents(right, bound, seen, out)
        }
        Expr::HasPrivate { object, .. } => collect_expr_free_idents(object, bound, seen, out),
        Expr::Conditional {
            cond,
            then_expr,
            else_expr,
        } => {
            collect_expr_free_idents(cond, bound, seen, out)
                && collect_expr_free_idents(then_expr, bound, seen, out)
                && collect_expr_free_idents(else_expr, bound, seen, out)
        }
        Expr::Assign { target, value, .. } => {
            collect_expr_free_idents(target, bound, seen, out)
                && collect_expr_free_idents(value, bound, seen, out)
        }
        Expr::Member { object, .. } => collect_expr_free_idents(object, bound, seen, out),
        Expr::Index { object, index, .. } => {
            collect_expr_free_idents(object, bound, seen, out)
                && collect_expr_free_idents(index, bound, seen, out)
        }
        Expr::Call { callee, args, .. } | Expr::New { callee, args } => {
            collect_expr_free_idents(callee, bound, seen, out)
                && args.iter().all(|a| match a {
                    crate::ast::CallArg::Value(x) | crate::ast::CallArg::Spread(x) => {
                        collect_expr_free_idents(x, bound, seen, out)
                    }
                })
        }
        Expr::Yield { arg, .. } => arg
            .as_deref()
            .is_none_or(|e| collect_expr_free_idents(e, bound, seen, out)),
        Expr::Await(e) => collect_expr_free_idents(e, bound, seen, out),
    }
}

fn collect_pattern_free_idents<'a>(
    pattern: &'a crate::ast::Pattern,
    bound: &mut crate::fxhash::FxHashSet<&'a str>,
    seen: &mut crate::fxhash::FxHashSet<&'a str>,
    out: &mut Vec<&'a str>,
) -> bool {
    match pattern {
        crate::ast::Pattern::Ident(_) => true,
        crate::ast::Pattern::Array(elems) => elems.iter().all(|e| {
            e.pattern
                .as_ref()
                .is_none_or(|p| collect_pattern_free_idents(p, bound, seen, out))
                && e.default
                    .as_ref()
                    .is_none_or(|d| collect_expr_free_idents(d, bound, seen, out))
        }),
        crate::ast::Pattern::Object(props) => props.iter().all(|p| match p {
            crate::ast::ObjectPatProp::Key {
                key,
                computed,
                pattern,
                default,
            } => {
                (!*computed || collect_expr_free_idents(key, bound, seen, out))
                    && collect_pattern_free_idents(pattern, bound, seen, out)
                    && default
                        .as_ref()
                        .is_none_or(|d| collect_expr_free_idents(d, bound, seen, out))
            }
            crate::ast::ObjectPatProp::Rest(_) => true,
        }),
    }
}

fn pattern_has_closure(pattern: &crate::ast::Pattern) -> bool {
    match pattern {
        crate::ast::Pattern::Ident(_) => false,
        crate::ast::Pattern::Array(elems) => elems.iter().any(|e| {
            e.pattern.as_ref().is_some_and(pattern_has_closure)
                || e.default.as_ref().is_some_and(expr_has_closure)
        }),
        crate::ast::Pattern::Object(props) => props.iter().any(|p| match p {
            crate::ast::ObjectPatProp::Key {
                key,
                computed,
                pattern,
                default,
            } => {
                (*computed && expr_has_closure(key))
                    || pattern_has_closure(pattern)
                    || default.as_ref().is_some_and(expr_has_closure)
            }
            crate::ast::ObjectPatProp::Rest(_) => false,
        }),
    }
}

fn stmt_has_empty_completion(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Empty
        | Stmt::VarDecl { .. }
        | Stmt::VarDeclList(_)
        | Stmt::Function(_)
        | Stmt::Class(_)
        | Stmt::Break(_)
        | Stmt::Continue(_) => true,
        Stmt::Block(stmts) => stmts.iter().all(stmt_has_empty_completion),
        _ => false,
    }
}

fn is_lexical_var_kind(kind: crate::ast::VarKind) -> bool {
    matches!(
        kind,
        crate::ast::VarKind::Let
            | crate::ast::VarKind::Const
            | crate::ast::VarKind::Using
            | crate::ast::VarKind::AwaitUsing
    )
}

/// Collects all identifier names bound by `pattern` into `out`.
pub(super) fn collect_pattern_bound_names_ref<'a>(
    pattern: &'a crate::ast::Pattern,
    out: &mut HashSet<&'a str>,
) {
    match pattern {
        crate::ast::Pattern::Ident(name) => {
            out.insert(name.as_str());
        }
        crate::ast::Pattern::Array(elems) => {
            for elem in elems {
                if let Some(pat) = &elem.pattern {
                    collect_pattern_bound_names_ref(pat, out);
                }
            }
        }
        crate::ast::Pattern::Object(props) => {
            for prop in props {
                match prop {
                    crate::ast::ObjectPatProp::Key { pattern, .. } => {
                        collect_pattern_bound_names_ref(pattern, out);
                    }
                    crate::ast::ObjectPatProp::Rest(name) => {
                        out.insert(name.as_str());
                    }
                }
            }
        }
    }
}

fn collect_stmt_lex_names<'a>(stmt: &'a Stmt, include_funcs: bool, out: &mut HashSet<&'a str>) {
    match stmt {
        Stmt::VarDecl { kind, pattern, .. } if is_lexical_var_kind(*kind) => {
            collect_pattern_bound_names_ref(pattern, out);
        }
        Stmt::VarDeclList(decls) => {
            for d in decls {
                collect_stmt_lex_names(d, include_funcs, out);
            }
        }
        Stmt::Class(class) => {
            if let Some(name) = class.name.as_deref().filter(|n| !n.is_empty()) {
                out.insert(name);
            }
        }
        Stmt::Function(func) if include_funcs => {
            if let Some(name) = func.name.as_deref().filter(|n| !n.is_empty()) {
                out.insert(name);
            }
        }
        Stmt::Export(crate::ast::ExportDecl::Decl(inner)) => {
            collect_stmt_lex_names(inner, include_funcs, out);
        }
        _ => {}
    }
}

fn record_annex_b_fn(
    func: &crate::ast::FuncDecl,
    param_names: &HashSet<&str>,
    outer_lex: &HashSet<&str>,
    ptrs: &mut HashSet<usize>,
    names: &mut Vec<String>,
) {
    if func.is_async || func.is_generator {
        return;
    }
    let Some(name) = func.name.as_deref().filter(|n| !n.is_empty()) else {
        return;
    };
    if param_names.contains(name) || outer_lex.contains(name) {
        return;
    }
    ptrs.insert(func as *const crate::ast::FuncDecl as usize);
    if !names.iter().any(|n| n == name) {
        names.push(name.to_owned());
    }
}

fn walk_annex_b_stmts<'a>(
    stmts: &'a [Stmt],
    is_block: bool,
    param_names: &HashSet<&str>,
    outer_lex: &HashSet<&'a str>,
    ptrs: &mut HashSet<usize>,
    names: &mut Vec<String>,
) {
    let mut inner_lex = outer_lex.clone();
    for s in stmts {
        collect_stmt_lex_names(s, is_block, &mut inner_lex);
    }
    for s in stmts {
        if is_block && let Stmt::Function(func) = s {
            record_annex_b_fn(func, param_names, outer_lex, ptrs, names);
            continue;
        }
        walk_annex_b_stmt(s, param_names, &inner_lex, ptrs, names);
    }
}

fn walk_annex_b_stmt<'a>(
    stmt: &'a Stmt,
    param_names: &HashSet<&str>,
    outer_lex: &HashSet<&'a str>,
    ptrs: &mut HashSet<usize>,
    names: &mut Vec<String>,
) {
    match stmt {
        Stmt::Block(stmts) => {
            walk_annex_b_stmts(stmts, true, param_names, outer_lex, ptrs, names);
        }
        Stmt::If {
            then_branch,
            else_branch,
            ..
        } => {
            match then_branch.as_ref() {
                Stmt::Function(func) => {
                    record_annex_b_fn(func, param_names, outer_lex, ptrs, names);
                }
                other => walk_annex_b_stmt(other, param_names, outer_lex, ptrs, names),
            }
            if let Some(els) = else_branch {
                match els.as_ref() {
                    Stmt::Function(func) => {
                        record_annex_b_fn(func, param_names, outer_lex, ptrs, names);
                    }
                    other => walk_annex_b_stmt(other, param_names, outer_lex, ptrs, names),
                }
            }
        }
        Stmt::Switch { cases, .. } => {
            let mut switch_lex = outer_lex.clone();
            for case in cases {
                for s in &case.body {
                    collect_stmt_lex_names(s, true, &mut switch_lex);
                }
            }
            for case in cases {
                for s in &case.body {
                    if let Stmt::Function(func) = s {
                        record_annex_b_fn(func, param_names, outer_lex, ptrs, names);
                    } else {
                        walk_annex_b_stmt(s, param_names, &switch_lex, ptrs, names);
                    }
                }
            }
        }
        Stmt::For { init, body, .. } => {
            if let Some(crate::ast::ForInit::Vars(kind, decls)) = init
                && is_lexical_var_kind(*kind)
            {
                let mut child_lex = outer_lex.clone();
                for (pat, _) in decls {
                    collect_pattern_bound_names_ref(pat, &mut child_lex);
                }
                walk_annex_b_stmt(body, param_names, &child_lex, ptrs, names);
            } else {
                walk_annex_b_stmt(body, param_names, outer_lex, ptrs, names);
            }
        }
        Stmt::ForIn {
            kind,
            pattern,
            body,
            ..
        }
        | Stmt::ForOf {
            kind,
            pattern,
            body,
            ..
        } => {
            if kind.is_some_and(is_lexical_var_kind) {
                let mut child_lex = outer_lex.clone();
                collect_pattern_bound_names_ref(pattern, &mut child_lex);
                walk_annex_b_stmt(body, param_names, &child_lex, ptrs, names);
            } else {
                walk_annex_b_stmt(body, param_names, outer_lex, ptrs, names);
            }
        }
        Stmt::While { body, .. } | Stmt::DoWhile { body, .. } | Stmt::With { body, .. } => {
            walk_annex_b_stmt(body, param_names, outer_lex, ptrs, names);
        }
        Stmt::Labeled { body, .. } => match body.as_ref() {
            Stmt::Function(func) => {
                record_annex_b_fn(func, param_names, outer_lex, ptrs, names);
            }
            other => walk_annex_b_stmt(other, param_names, outer_lex, ptrs, names),
        },
        Stmt::Try(try_stmt) => {
            walk_annex_b_stmts(&try_stmt.block, true, param_names, outer_lex, ptrs, names);
            if let Some(catch_body) = &try_stmt.catch_body {
                // Annex B.3.5: simple `catch (f)` does NOT block hoisting of `function f() {}`
                // inside the catch block. Destructured catch params are desugared by the parser
                // into a leading `let` statement inside `catch_body`, so `walk_annex_b_stmts`
                // automatically adds them to `inner_lex`.
                walk_annex_b_stmts(catch_body, true, param_names, outer_lex, ptrs, names);
            }
            if let Some(finally_body) = &try_stmt.finally_body {
                walk_annex_b_stmts(finally_body, true, param_names, outer_lex, ptrs, names);
            }
        }
        _ => {}
    }
}

/// Computes block-level `FunctionDeclaration` nodes eligible for Annex B.3.3 hoisting
/// in a sloppy-mode script, eval, or function body.
pub(super) fn collect_annex_b_hoisted_fns(
    stmts: &[Stmt],
    param_names: &HashSet<&str>,
) -> (HashSet<usize>, Vec<String>) {
    let outer_lex = HashSet::new();
    let mut ptrs = HashSet::new();
    let mut names = Vec::new();
    walk_annex_b_stmts(stmts, false, param_names, &outer_lex, &mut ptrs, &mut names);
    (ptrs, names)
}
