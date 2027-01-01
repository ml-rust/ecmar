//! Compiler state, register allocation, lexical scopes, and captured-variable contexts.
//!
//! # Captured variables
//!
//! A binding that an inner function references lives in a heap context, not a register.
//! Each scope with at least one captured binding owns one context (`PushContext` at scope
//! entry, `PopContext` at exit). Closures capture the frame's current context, and code
//! reaches a binding with `LoadCtx`/`StoreCtx` by walking `depth` parent links.
//!
//! The compiler is single-pass, so it learns that a binding is captured only when an inner
//! function resolves it. Each function therefore compiles under a [`CapturePlan`]. When an
//! inner function captures a register binding, the owning function records it and recompiles
//! with the grown plan. Declaration and scope ordinals are stable across passes, so the plan
//! keys on them. Plans are cached per function AST node so nested functions converge in one
//! extra pass.
//!
//! # Direct `eval`
//!
//! The code of a direct `eval` can use every binding visible at the call, so all of them are
//! captured and listed in an [`EvalEnv`]. The variables that sloppy evaluated code declares are
//! not known at compile time. A function with such a call reserves a context slot for an object
//! that holds them. The object exists once there is such a variable, and names that resolve
//! outside the function look there first.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use std::cell::Cell;

use crate::fxhash::{FxHashMap, FxHashSet, fx_map_with_capacity};
use crate::name::{NameId, NameTable};

/// Number of locals in a single scope above which a hash map replaces linear lookup.
const SCOPE_MAP_THRESHOLD: usize = 8;

/// Hashable deduplication key for [`Constant`] pool entries.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum ConstKey {
    /// IEEE-754 bit pattern with `-0.0` distinct from `+0.0` and canonical `NaN`.
    Number(u64),
    BigInt(crate::bigint::JsBigInt),
    String(Arc<str>),
    Utf16String(Box<[u16]>),
}

impl ConstKey {
    fn from_constant(c: &Constant) -> Self {
        match c {
            Constant::Number(n) => {
                let bits = if n.is_nan() {
                    f64::NAN.to_bits()
                } else {
                    n.to_bits()
                };
                Self::Number(bits)
            }
            Constant::BigInt(b) => Self::BigInt(b.clone()),
            Constant::String(s) => Self::String(Arc::clone(s)),
            Constant::Utf16String(u) => Self::Utf16String(u.clone()),
        }
    }
}

static NEXT_SUPER_ID: AtomicU64 = AtomicU64::new(0);

pub(super) fn next_super_name() -> String {
    let id = NEXT_SUPER_ID.fetch_add(1, Ordering::Relaxed);
    format!("__ecmar_super_{id}")
}

use crate::ast::{ClassField, ClassMethod, Expr, Pattern, Program, Stmt, VarKind};
use crate::bytecode::{
    Constant, DERIVED_BRAND_PREFIX, EvalEnv, EvalPrivateName, EvalScope, FunctionProto,
    LazyCapture, OpCode, PRIVATE_REQUIRE_PREFIX, PRIVATE_SELECT_PREFIX, TemplateSite,
    wrong_private_receiver,
};
use crate::error::{EcmaError, EcmaResult};
use crate::ic::IcSlot;

/// Tracks a local binding inside the current function frame.
#[derive(Debug, Clone)]
pub(super) struct Local {
    pub(super) name: NameId,
    pub(super) depth: u32,
    pub(super) reg: u16,
    pub(super) is_const: bool,
    pub(super) is_tdz: bool,
    /// Immutable binding whose reassignment throws only in strict mode (e.g. named function expression).
    pub(super) is_strict_only_const: bool,
    /// Declaration ordinal inside the function, stable across compile passes.
    pub(super) decl_id: u32,
    /// Context slot when an inner function captures this binding.
    pub(super) ctx_slot: Option<u16>,
    /// The binding started in TDZ (`let`/`const`/`class`), so closure accesses check the hole.
    pub(super) lexical: bool,
    /// Binding can be skipped at runtime (e.g. declared inside a `switch` case),
    /// so reads and writes must emit a runtime TDZ check even after declaration order.
    pub(super) runtime_tdz: bool,
    /// Register holding the runtime TDZ initialization flag (`false` = TDZ, `true` = initialized)
    /// when `runtime_tdz` is set on an uncaptured local.
    pub(super) tdz_flag: Option<u16>,
    /// `with_depth()` of the function at the declaration.
    with_level: u32,
    /// Previous local index sharing the same `reg`, or `u32::MAX` if none.
    pub(super) prev_for_reg: u32,
}

/// One active lexical scope of a function.
#[derive(Debug, Clone)]
pub(super) struct ScopeFrame {
    /// Scope ordinal inside the function, stable across compile passes (root is 0).
    pub(super) id: u32,
    /// PC of this scope's `PushContext` when the scope owns a context.
    pub(super) ctx_push_pc: Option<usize>,
    /// Context slots handed out so far.
    pub(super) ctx_slots: u16,
    /// Starting index of this scope's locals in `FuncState::locals`.
    pub(super) local_start: usize,
    /// Highest `reg + 1` among locals visible at or below this scope.
    pub(super) local_watermark: u16,
    /// Per-scope name-to-local-index map, allocated once the scope exceeds [`SCOPE_MAP_THRESHOLD`] locals.
    pub(super) local_map: Option<FxHashMap<NameId, usize>>,
}

/// Capture decisions one compile pass of a function follows.
#[derive(Debug, Clone, Default)]
pub(super) struct CapturePlan {
    /// Declaration ids stored in contexts.
    pub(super) decls: HashSet<u32>,
    /// Scope ids that own a context.
    pub(super) scopes: HashSet<u32>,
    /// A sloppy direct `eval` in the parameter list may declare variables.
    pub(super) eval_params: bool,
    /// A sloppy direct `eval` in the body may declare variables.
    pub(super) eval_body: bool,
}

/// Object whose properties are variables of the code inside.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ObjectScope {
    /// Object of a `with` statement, on the frame's `with` scope stack.
    With,
    /// Variables that direct `eval` declares in a function, in the local [`eval_scope_name`].
    EvalVars,
}

/// Returns the hidden local that holds the [`ObjectScope::EvalVars`] with index `level`.
fn eval_scope_name(level: usize) -> String {
    format!("__ecmar_eval_vars_{level}")
}

/// Context location of a binding owned by an enclosing function (or a lazy capture).
#[derive(Debug, Clone, Copy)]
pub(super) struct CtxRef {
    /// Parent links from the current context.
    pub(super) depth: u16,
    /// Slot inside the target context.
    pub(super) slot: u16,
    /// Binding is `const`.
    pub(super) is_const: bool,
    /// Accesses must check for the TDZ hole.
    pub(super) tdz: bool,
    /// Assignment throws only in strict mode.
    pub(super) strict_only_const: bool,
    /// Object scopes outside the binding's scope.
    with_level: u32,
}

/// Maximum compile passes per function before capture analysis reports an internal error.
pub(super) const MAX_CAPTURE_PASSES: u32 = 32;

/// Result of [`Compiler::capture_visible_bindings`].
type VisibleBindings = (Vec<LazyCapture>, Vec<String>, Vec<String>, bool);

/// Name prefix of the script frame's hidden TDZ flag locals.
const SCRIPT_TDZ_FLAG_PREFIX: &str = "\0tdz:";

/// Returns the hidden local name of the script TDZ flag for top-level lexical `name`.
pub(super) fn script_tdz_flag_name(name: &str) -> String {
    format!("{SCRIPT_TDZ_FLAG_PREFIX}{name}")
}

impl CtxRef {
    /// Turns the location of `name` into an entry of a capture list.
    pub(super) fn into_capture(self, name: &str) -> LazyCapture {
        LazyCapture {
            name: name.to_owned(),
            depth: self.depth,
            slot: self.slot,
            is_const: self.is_const,
            tdz: self.tdz,
            strict_only_const: self.strict_only_const,
            with_level: self.with_level,
        }
    }
}

/// Converts a number of parent links to the width used by context opcodes.
fn ctx_depth(depth: u32) -> EcmaResult<u16> {
    u16::try_from(depth).map_err(|_| EcmaError::RangeError("Context nesting too deep".into()))
}

/// Returns `true` for the names of compiler-made locals, which source code cannot use.
fn is_internal_binding(name: &str) -> bool {
    name.starts_with('\0') || name.starts_with("__ecmar_") || name.starts_with("__param_")
}

/// Active loop or switch patch lists for `break` and `continue`.
#[derive(Debug, Clone)]
pub(super) struct LoopCtx {
    pub(super) labels: Vec<NameId>,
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
    pub(super) finally_body: Option<std::rc::Rc<Vec<Stmt>>>,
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
    pub(super) unescaped_arguments: bool,
    pub(super) rest_forward_param: Option<String>,
    pub(super) code: Vec<OpCode>,
    pub(super) constants: Vec<Constant>,
    const_map: FxHashMap<ConstKey, u16>,
    pub(super) ics: Vec<IcSlot>,
    pub(super) call_ics: Vec<crate::ic::CallIc>,
    pub(super) template_sites: Vec<TemplateSite>,
    /// Current source byte offset being compiled (`u32::MAX` if unknown/synthetic).
    pub(super) cur_byte_offset: u32,
    /// Sorted `(pc, byte_offset)` pairs mapping bytecode positions to source byte offsets.
    pub(super) pc_offsets: Vec<(u32, u32)>,
    pub(super) field_init_pc_ranges: Vec<(u32, u32, u32)>,
    pub(super) locals: Vec<Local>,
    /// Latest local index in `locals` for each register, or `u32::MAX` if none.
    reg_to_local: Vec<u32>,
    /// Outer bindings reachable through the closure context when materializing a lazy prototype.
    pub(super) prebound: Vec<LazyCapture>,
    pub(super) scope_depth: u32,
    /// Active scopes; index equals scope depth, index 0 is the function root.
    pub(super) scopes: Vec<ScopeFrame>,
    pub(super) next_scope_id: u32,
    pub(super) next_decl_id: u32,
    /// Capture decisions this pass follows.
    pub(super) capture_plan: CapturePlan,
    /// Scope id of every declaration made in this pass, indexed by declaration id.
    pub(super) decl_scopes: Vec<u32>,
    /// Register declarations that inner functions captured during this pass.
    pub(super) discovered_captures: HashSet<u32>,
    /// Object scopes around the current position, outermost first, including those of the
    /// enclosing functions.
    pub(super) object_scopes: Vec<ObjectScope>,
    /// Number of `object_scopes` around the function's own scope: those of the enclosing
    /// functions and its own `EvalVars`. When `with_depth() > outer_with_depth`, a `with` block
    /// is active inside the current frame.
    pub(super) outer_with_depth: u32,
    /// Index in `object_scopes` of the variables that `eval` declares in this function.
    pub(super) eval_scope: Option<usize>,
    /// Index in `object_scopes` of the body's `EvalVars` scope (distinct from parameter `eval`).
    pub(super) body_eval_scope: Option<usize>,
    /// True while compiling the parameter list.
    pub(super) in_params: bool,
    /// Direct `eval` calls found in this pass that need an `EvalVars` the plan lacks.
    found_eval_params: bool,
    found_eval_body: bool,
    pub(super) next_reg: u16,
    pub(super) max_reg: u16,
    pub(super) loops: Vec<LoopCtx>,
    pub(super) try_stack: Vec<TryCtx>,
    pub(super) pending_labels: Vec<NameId>,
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
    /// Whether direct `eval` inside this function runs inside a class field initializer or `static` block.
    pub(super) eval_in_class_field_init: bool,
    /// True while compiling a class `<static_init>` body executed synchronously during class definition.
    pub(super) is_static_init: bool,
    /// Whether the parameter list contains expressions (defaults or computed keys).
    pub(super) has_param_exprs: bool,
    /// Names bound by the parameters, if the parameter list is not simple.
    pub(super) eval_param_names: Vec<String>,
    /// Environment of each direct `eval` call emitted so far, as `(pc, env)`.
    pub(super) eval_envs: Vec<(u32, std::sync::Arc<EvalEnv>)>,
    /// `(scope id, local count, with depth)` where the last entry of `eval_envs` was recorded.
    eval_env_key: Option<(u32, usize, u32)>,
    /// Entry frame of sloppy direct `eval`: captured names that `var` and `function`
    /// declarations refer to.
    pub(super) eval_var_names: FxHashSet<NameId>,
    /// Entry frame of sloppy direct `eval`: names that `var` declarations of nested
    /// evaluated code must not repeat either.
    eval_conflict_names: Vec<String>,
    /// Pending instance field and private method initializers for derived constructors,
    /// emitted immediately after `super(...)` returns.
    pub(super) pending_instance_inits: Option<(Vec<ClassField>, Vec<ClassMethod>)>,
    /// Top-level lexical names still in TDZ while compiling a script body.
    pub(super) script_tdz: FxHashSet<NameId>,
    /// Frame-0 boolean registers tracking whether each top-level script lexical binding
    /// has been initialized (`false` while in TDZ, `true` after declaration executes).
    pub(super) script_tdz_flags: FxHashMap<NameId, u16>,
    /// Top-level script-declared bindings (`var`, `function`, `let`, `const`, `class`)
    /// that cannot be deleted by `delete ident`.
    pub(super) script_non_deletable: FxHashSet<NameId>,
    /// Pointers (`*const FuncDecl as usize`) to block-level `FunctionDeclaration` AST nodes
    /// eligible for Annex B.3.3 hoisting in this sloppy-mode frame.
    pub(super) annex_b_fn_ptrs: HashSet<usize>,
    /// Unique function names eligible for Annex B.3.3 hoisting in this sloppy-mode frame.
    pub(super) annex_b_hoisted_names: Vec<NameId>,
    /// Iterator registers of the enclosing `for await` loops.
    pub(super) for_await_iters: Vec<u16>,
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
            unescaped_arguments: false,
            rest_forward_param: None,
            code: Vec::new(),
            constants: Vec::new(),
            const_map: FxHashMap::default(),
            ics: Vec::new(),
            call_ics: Vec::new(),
            template_sites: Vec::new(),
            cur_byte_offset: u32::MAX,
            pc_offsets: Vec::new(),
            field_init_pc_ranges: Vec::new(),
            locals: Vec::new(),
            reg_to_local: Vec::new(),
            prebound: Vec::new(),
            scope_depth: 0,
            scopes: vec![ScopeFrame {
                id: 0,
                ctx_push_pc: None,
                ctx_slots: 0,
                local_start: 0,
                local_watermark: 0,
                local_map: None,
            }],
            next_scope_id: 1,
            next_decl_id: 0,
            capture_plan: CapturePlan::default(),
            decl_scopes: Vec::new(),
            discovered_captures: HashSet::new(),
            object_scopes: Vec::new(),
            outer_with_depth: 0,
            eval_scope: None,
            body_eval_scope: None,
            in_params: false,
            found_eval_params: false,
            found_eval_body: false,
            next_reg: 0,
            max_reg: 0,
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
            has_param_exprs: false,
            eval_param_names: Vec::new(),
            eval_envs: Vec::new(),
            eval_env_key: None,
            eval_var_names: FxHashSet::default(),
            eval_conflict_names: Vec::new(),
            pending_instance_inits: None,
            script_tdz: FxHashSet::default(),
            script_tdz_flags: FxHashMap::default(),
            script_non_deletable: FxHashSet::default(),
            annex_b_fn_ptrs: HashSet::new(),
            annex_b_hoisted_names: Vec::new(),
            for_await_iters: Vec::new(),
        }
    }

    #[inline]
    pub(super) fn local_for_reg(&self, reg: u16) -> Option<&Local> {
        let &idx = self.reg_to_local.get(reg as usize)?;
        if idx == u32::MAX {
            None
        } else {
            self.locals.get(idx as usize)
        }
    }

    #[inline]
    pub(super) fn local_for_reg_mut(&mut self, reg: u16) -> Option<&mut Local> {
        let &idx = self.reg_to_local.get(reg as usize)?;
        if idx == u32::MAX {
            None
        } else {
            self.locals.get_mut(idx as usize)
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

    /// Allocates a register that will not be recycled by `restore_regs` in the current scope
    /// (while frame size stays small), keeping fast-iterator registers dedicated.
    pub(super) fn alloc_pinned_reg(&mut self) -> EcmaResult<u16> {
        let reg = self.max_reg.max(self.next_reg);
        if reg == u16::MAX {
            return Err(EcmaError::RangeError("Register frame overflow".into()));
        }
        let after = reg + 1;
        self.max_reg = after;
        self.next_reg = after;
        if after < 256 {
            for scope in &mut self.scopes {
                scope.local_watermark = scope.local_watermark.max(after);
            }
        }
        Ok(reg)
    }

    pub(super) fn restore_regs(&mut self, saved: u16) {
        let local_watermark = self.scopes.last().map_or(0, |s| s.local_watermark);
        self.next_reg = saved.max(local_watermark);
    }

    /// Emits the root `PushContext` when the capture plan gives the function root a context.
    ///
    /// Must run before any other instruction of the function.
    pub(super) fn open_root_context(&mut self) {
        if self.capture_plan.scopes.contains(&0)
            && let Some(root) = self.scopes.first_mut()
            && root.ctx_push_pc.is_none()
        {
            let pc = self.code.len();
            self.code.push(OpCode::PushContext { slots: 0 });
            root.ctx_push_pc = Some(pc);
        }
    }

    /// Drops captures that a declaration of the evaluated code replaces.
    ///
    /// The declared name is then a script global, unless it is a `var` or `function`
    /// declaration of a name in `eval_var_names`.
    fn hide_redeclared_captures(&mut self, names: &NameTable) {
        let Self {
            prebound,
            script_non_deletable,
            annex_b_hoisted_names,
            eval_var_names,
            script_tdz,
            eval_scope,
            is_strict,
            ..
        } = self;
        prebound.retain(|c| {
            let Some(id) = names.lookup(&c.name) else {
                return true;
            };
            if script_tdz.contains(&id) {
                return false;
            }
            if eval_scope.is_some() && !*is_strict {
                // The declarations are in an object scope instead.
                return true;
            }
            eval_var_names.contains(&id)
                || !(script_non_deletable.contains(&id) || annex_b_hoisted_names.contains(&id))
        });
    }

    /// Whether this is the entry frame of evaluated code that declares its variables in the
    /// calling function.
    fn declares_in_eval_scope(&self) -> bool {
        self.is_script && !self.is_strict && self.eval_scope.is_some()
    }

    /// Returns the number of object scopes around the current position.
    pub(super) fn with_depth(&self) -> u32 {
        self.object_scopes.len() as u32
    }

    /// Returns the number of object scopes outside the scope of `local`.
    fn local_with_level(&self, local: &Local, names: &NameTable) -> u32 {
        // When the parameter list contains expressions, parameters live outside the
        // body's `EvalVars` scope (but inside any parameter-list `EvalVars` scope), so
        // only body `eval` declarations shadow them.
        if local.depth == 0 {
            if self.has_param_exprs
                && self
                    .eval_param_names
                    .iter()
                    .any(|p| p == names.resolve(local.name))
                && let Some(lvl) = self.body_eval_scope
                && local.with_level as usize <= lvl
            {
                lvl as u32
            } else {
                self.outer_with_depth
            }
        } else {
            local.with_level
        }
    }

    /// Counts contexts owned by scopes deeper than `depth`.
    pub(super) fn ctx_scopes_above(&self, depth: u32) -> u32 {
        self.scopes
            .iter()
            .skip(depth as usize + 1)
            .filter(|s| s.ctx_push_pc.is_some())
            .count() as u32
    }

    /// Returns `true` when the innermost scope owns a context.
    pub(super) fn current_scope_has_context(&self) -> bool {
        self.scopes.last().is_some_and(|s| s.ctx_push_pc.is_some())
    }

    /// Counts all contexts the active scopes own.
    pub(super) fn active_ctx_count(&self) -> u32 {
        self.scopes
            .iter()
            .filter(|s| s.ctx_push_pc.is_some())
            .count() as u32
    }

    /// Writes the final slot count into a scope's `PushContext`.
    fn patch_ctx_slots(&mut self, scope: &ScopeFrame) {
        if let Some(pc) = scope.ctx_push_pc
            && let Some(OpCode::PushContext { slots }) = self.code.get_mut(pc)
        {
            *slots = scope.ctx_slots;
        }
    }

    /// Returns the plan for the next pass when inner functions captured register bindings.
    pub(super) fn next_capture_plan(&self) -> Option<CapturePlan> {
        if self.discovered_captures.is_empty() && !self.found_eval_params && !self.found_eval_body {
            return None;
        }
        let mut plan = self.capture_plan.clone();
        // An added `EvalVars` shifts the declaration ids of the locals after it.
        if self.found_eval_params || self.found_eval_body {
            plan.eval_params |= self.found_eval_params;
            plan.eval_body |= self.found_eval_body;
            plan.decls.clear();
            plan.scopes.clear();
            return Some(plan);
        }
        plan.decls.extend(self.discovered_captures.iter().copied());
        plan.scopes = plan
            .decls
            .iter()
            .filter_map(|d| self.decl_scopes.get(*d as usize).copied())
            .collect();
        Some(plan)
    }

    /// Returns the capture plan this pass followed (for reuse as a hint).
    pub(super) fn final_capture_plan(&self) -> CapturePlan {
        self.capture_plan.clone()
    }

    pub(super) fn add_const(&mut self, c: Constant) -> EcmaResult<u16> {
        let key = ConstKey::from_constant(&c);
        if let Some(&idx) = self.const_map.get(&key) {
            return Ok(idx);
        }
        let idx = u16::try_from(self.constants.len())
            .map_err(|_| EcmaError::RangeError("Constant pool overflow".into()))?;
        self.constants.push(c);
        self.const_map.insert(key, idx);
        Ok(idx)
    }

    pub(super) fn add_string_const(&mut self, s: &str) -> EcmaResult<u16> {
        if let Some(units) = crate::heap::decode_utf16_key(s) {
            self.add_const(Constant::Utf16String(units.into_boxed_slice()))
        } else {
            self.add_const(Constant::String(std::sync::Arc::from(s)))
        }
    }

    pub(super) fn add_ic(&mut self) -> EcmaResult<u16> {
        let Ok(idx) = u16::try_from(self.ics.len()) else {
            return Ok(u16::MAX);
        };
        if idx == u16::MAX {
            return Ok(u16::MAX);
        }
        self.ics.push(IcSlot::Empty);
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

    /// Records `offset` (source byte offset) at the current bytecode PC.
    #[inline]
    pub(super) fn record_offset(&mut self, offset: u32) {
        if offset == u32::MAX {
            return;
        }
        self.cur_byte_offset = offset;
        let pc = self.code.len() as u32;
        if let Some(last) = self.pc_offsets.last_mut() {
            if last.0 == pc {
                last.1 = offset;
                return;
            }
            if last.1 == offset {
                return;
            }
        }
        self.pc_offsets.push((pc, offset));
    }

    /// Resets this `FuncState` for reuse when compiling a lazy function body,
    /// preserving allocated scratch buffers while clearing every field.
    pub(super) fn reset_for_lazy(
        &mut self,
        name: &Option<String>,
        is_arrow: bool,
        is_strict: bool,
    ) {
        self.name.clone_from(name);
        self.param_count = 0;
        self.has_rest = false;
        self.is_script = false;
        self.is_async = false;
        self.is_generator = false;
        self.is_arrow = is_arrow;
        self.is_strict = is_strict;
        self.arguments_reg = None;
        self.unescaped_arguments = false;
        self.rest_forward_param = None;
        self.code.clear();
        self.constants.clear();
        self.const_map.clear();
        self.ics.clear();
        self.call_ics.clear();
        self.template_sites.clear();
        self.cur_byte_offset = u32::MAX;
        self.pc_offsets.clear();
        self.field_init_pc_ranges.clear();
        self.locals.clear();
        self.reg_to_local.clear();
        self.prebound.clear();
        self.scope_depth = 0;
        if let Some(root) = self.scopes.first_mut() {
            root.id = 0;
            root.ctx_push_pc = None;
            root.ctx_slots = 0;
            root.local_start = 0;
            root.local_watermark = 0;
            if let Some(map) = root.local_map.as_mut() {
                map.clear();
            }
            self.scopes.truncate(1);
        } else {
            self.scopes.push(ScopeFrame {
                id: 0,
                ctx_push_pc: None,
                ctx_slots: 0,
                local_start: 0,
                local_watermark: 0,
                local_map: None,
            });
        }
        self.next_scope_id = 1;
        self.next_decl_id = 0;
        self.capture_plan.decls.clear();
        self.capture_plan.scopes.clear();
        self.capture_plan.eval_params = false;
        self.capture_plan.eval_body = false;
        self.decl_scopes.clear();
        self.discovered_captures.clear();
        self.object_scopes.clear();
        self.outer_with_depth = 0;
        self.eval_scope = None;
        self.body_eval_scope = None;
        self.in_params = false;
        self.found_eval_params = false;
        self.found_eval_body = false;
        self.next_reg = 0;
        self.max_reg = 0;
        self.loops.clear();
        self.try_stack.clear();
        self.pending_labels.clear();
        self.super_ctx = None;
        self.is_derived_ctor = false;
        self.uses_derived_this_box = false;
        self.eval_allow_super_property = false;
        self.eval_allow_super_call = false;
        self.eval_allow_new_target = false;
        self.eval_in_class_field_init = false;
        self.is_static_init = false;
        self.has_param_exprs = false;
        self.eval_param_names.clear();
        self.eval_envs.clear();
        self.eval_env_key = None;
        self.eval_var_names.clear();
        self.eval_conflict_names.clear();
        self.pending_instance_inits = None;
        self.script_tdz.clear();
        self.script_tdz_flags.clear();
        self.script_non_deletable.clear();
        self.annex_b_fn_ptrs.clear();
        self.annex_b_hoisted_names.clear();
        self.for_await_iters.clear();
    }

    pub(super) fn finish_taking(&mut self, finished: &[FunctionProto]) -> FunctionProto {
        for i in 0..self.scopes.len() {
            if let Some(pc) = self.scopes[i].ctx_push_pc
                && let Some(OpCode::PushContext { slots }) = self.code.get_mut(pc)
            {
                *slots = self.scopes[i].ctx_slots;
            }
        }
        let has_loop = self
            .code
            .iter()
            .any(|op| matches!(op, crate::bytecode::OpCode::LoopBack { .. }));
        let observes_lexical_this = FunctionProto::code_observes_lexical_this(&self.code);
        let mut code_flags = FunctionProto::compute_code_call_flags(
            &self.code,
            self.is_derived_ctor,
            self.eval_allow_super_call,
            |child_id| {
                finished.get(child_id as usize).is_some_and(|child| {
                    child.is_arrow
                        && (child.call_flags
                            & (crate::bytecode::CALL_FLAG_USES_NEW_TARGET
                                | crate::bytecode::CALL_FLAG_USES_SUPER_CALL))
                            != 0
                })
            },
        );
        if self.unescaped_arguments {
            code_flags |= crate::bytecode::CALL_FLAG_UNESCAPED_ARGS;
        }
        let mut code = std::mem::take(&mut self.code);
        let mut constants = std::mem::take(&mut self.constants);
        let mut ics = std::mem::take(&mut self.ics);
        let mut call_ics = std::mem::take(&mut self.call_ics);
        let mut template_sites = std::mem::take(&mut self.template_sites);
        let pc_offsets = if self.pc_offsets.is_empty() {
            Box::new([]) as Box<[(u32, u32)]>
        } else {
            std::mem::take(&mut self.pc_offsets).into_boxed_slice()
        };
        let field_init_pc_ranges = if self.field_init_pc_ranges.is_empty() {
            Box::new([]) as Box<[(u32, u32, u32)]>
        } else {
            std::mem::take(&mut self.field_init_pc_ranges).into_boxed_slice()
        };
        code.shrink_to_fit();
        constants.shrink_to_fit();
        ics.shrink_to_fit();
        call_ics.shrink_to_fit();
        template_sites.shrink_to_fit();
        let mut proto = FunctionProto::default();
        proto.observes_lexical_this = observes_lexical_this;
        proto.name = self.name.take();
        proto.param_count = self.param_count;
        proto.has_rest = self.has_rest;
        proto.reg_count = self.max_reg.max(1);
        proto.is_async = self.is_async;
        proto.is_generator = self.is_generator;
        proto.is_arrow = self.is_arrow;
        proto.is_strict = self.is_strict;
        proto.arguments_reg = self.arguments_reg;
        proto.code = std::sync::Arc::new(code);
        proto.constants = std::sync::Arc::new(constants);
        proto.call_ics = call_ics;
        proto.template_sites = template_sites;
        proto.pc_offsets = pc_offsets;
        proto.field_init_pc_ranges = field_init_pc_ranges;
        proto.has_loop = has_loop;
        proto.eval_allow_super_property = self.eval_allow_super_property;
        proto.eval_allow_super_call = self.eval_allow_super_call;
        proto.eval_allow_new_target = self.eval_allow_new_target;
        proto.eval_in_class_field_init = self.eval_in_class_field_init;
        proto.eval_envs = std::mem::take(&mut self.eval_envs);
        proto.call_flags = code_flags;
        proto.set_ics(ics);
        proto.sync_call_flags();
        proto
    }

    pub(super) fn finish(mut self, finished: &[FunctionProto]) -> FunctionProto {
        self.finish_taking(finished)
    }
}

pub(super) struct PrivateNameInfo {
    /// Mangled key unique to the declaring class AST site (prevents nested-class shadowing).
    pub(super) mangled: String,
    /// Lexical binding holding this class evaluation's unique brand token object.
    pub(super) brand_binding: Option<String>,
    /// Private slot holding the brand token on instances (`\0brand_i_{id}`, or
    /// `\0brand_d_{id}` for a derived class) or the constructor (`\0brand_s_{id}`).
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
    /// Maps local imported identifier -> `(mod_ctx_slot, exported_name)`.
    /// Empty `exported_name` means the slot holds the namespace object itself.
    pub(super) imported_bindings: HashMap<String, (u16, String)>,
    /// Maps exported local identifier -> exported property name on `mod_ctx[0]`.
    pub(super) exported_bindings: HashMap<String, String>,
    /// Stack of lexical private-name environments for enclosing classes.
    pub(super) private_scopes: Vec<PrivateScope>,
    /// Stack of inner class name bindings for enclosing classes.
    pub(super) class_inner_names: Vec<String>,
    /// Final capture plans of compiled functions, keyed by [`capture_hint_key`].
    pub(super) capture_hints: HashMap<(usize, usize, usize, usize), CapturePlan>,
    /// Address of a chain node already compiled into a register, and that register.
    pub(super) precompiled: Option<(usize, u16)>,
    /// Source text for re-parsing non-deferrable preparsed function bodies.
    pub(super) source: Option<std::sync::Arc<str>>,
    /// Contiguous UTF-8 arena interner backing all `NameId`s in this compilation.
    pub(crate) names: NameTable,
    /// Cached `Arc<NameTable>` snapshot shared across lazy stubs created at the same table length.
    pub(super) lazy_names_arc: Option<(usize, Arc<NameTable>)>,
    /// Deterministic compilation work-step counter for scaling tests.
    pub(super) work_steps: Cell<usize>,
}

/// Builds the capture-hint cache key for a function AST node.
///
/// A wrong hit only costs speed: the fixed-point loop still adds missing captures.
pub(super) fn capture_hint_key(func: &crate::ast::FuncDecl) -> (usize, usize, usize, usize) {
    (
        std::ptr::from_ref(func) as usize,
        func.body.as_ptr() as usize,
        func.body.len(),
        func.params.len(),
    )
}

/// What code of an `eval` call takes over from the calling function.
#[derive(Clone, Copy, Default)]
pub(crate) struct EvalCaller<'a> {
    /// Bindings visible at the call, if there are any besides globals.
    pub(crate) env: Option<&'a EvalEnv>,
    /// Whether the evaluated code may use `new.target`.
    pub(crate) allow_new_target: bool,
    /// Whether the call is in a class field initializer, where `arguments` is an early error.
    pub(crate) in_class_field_init: bool,
}

impl Compiler {
    /// Compiles a [`Program`] into a vector of [`FunctionProto`]s.
    ///
    /// The returned `entry_id` indexes the top-level script prototype.
    pub fn compile(program: &Program) -> EcmaResult<(Vec<FunctionProto>, u32)> {
        Self::compile_with_module_env(program, HashMap::new(), HashMap::new(), None, None)
    }

    /// Compiles a [`Program`] with retained source text so non-deferrable preparsed bodies
    /// can be re-parsed on demand during compilation.
    pub(crate) fn compile_with_source(
        program: &Program,
        source: std::sync::Arc<str>,
    ) -> EcmaResult<(Vec<FunctionProto>, u32)> {
        Self::compile_with_module_env(program, HashMap::new(), HashMap::new(), None, Some(source))
    }

    /// Compiles JavaScript source and returns the deterministic compiler work-step count.
    #[doc(hidden)]
    pub fn compile_source_step_count_for_test(source: &str) -> EcmaResult<usize> {
        let program = crate::parser::Parser::parse_source(source)?;
        let src_arc: std::sync::Arc<str> = std::sync::Arc::from(source);
        let (_, _, steps) = Self::compile_with_module_env_counted(
            &program,
            HashMap::new(),
            HashMap::new(),
            None,
            Some(src_arc),
        )?;
        Ok(steps)
    }

    /// Compiles a direct `eval` [`Program`] inside the caller's environment.
    ///
    /// The entry frame must start in the calling frame's current lexical context.
    pub(crate) fn compile_direct_eval(
        program: &Program,
        caller: EvalCaller<'_>,
        source: Option<std::sync::Arc<str>>,
    ) -> EcmaResult<(Vec<FunctionProto>, u32)> {
        Self::compile_with_module_env(
            program,
            HashMap::new(),
            HashMap::new(),
            Some(caller),
            source,
        )
    }

    /// Compiles an ES module [`Program`] using URL-free `mod_ctx` slot indices.
    ///
    /// `mod_ctx[0]` holds this module instance's namespace object, `mod_ctx[1]` holds
    /// its resolved URL string, and `mod_ctx[2 + i]` holds linked dependency namespaces.
    pub fn compile_module(
        program: &Program,
        imported_bindings: HashMap<String, (u16, String)>,
        exported_bindings: HashMap<String, String>,
        source: Option<std::sync::Arc<str>>,
    ) -> EcmaResult<(Vec<FunctionProto>, u32)> {
        Self::compile_with_module_env(program, imported_bindings, exported_bindings, None, source)
    }

    /// Returns the context depth from the current instruction's active context
    /// up to the enclosing module's instance context (`mod_ctx`).
    pub(super) fn module_ctx_depth(&self) -> EcmaResult<u16> {
        let depth: u32 = self.funcs.iter().map(FuncState::active_ctx_count).sum();
        u16::try_from(depth)
            .map_err(|_| EcmaError::RangeError("Module context nesting too deep".into()))
    }

    fn compile_with_module_env(
        program: &Program,
        imported_bindings: HashMap<String, (u16, String)>,
        exported_bindings: HashMap<String, String>,
        eval_caller: Option<EvalCaller<'_>>,
        source: Option<std::sync::Arc<str>>,
    ) -> EcmaResult<(Vec<FunctionProto>, u32)> {
        let (protos, entry_id, _) = Self::compile_with_module_env_counted(
            program,
            imported_bindings,
            exported_bindings,
            eval_caller,
            source,
        )?;
        Ok((protos, entry_id))
    }

    fn compile_with_module_env_counted(
        program: &Program,
        imported_bindings: HashMap<String, (u16, String)>,
        exported_bindings: HashMap<String, String>,
        eval_caller: Option<EvalCaller<'_>>,
        source: Option<std::sync::Arc<str>>,
    ) -> EcmaResult<(Vec<FunctionProto>, u32, usize)> {
        let is_async = program.is_module && has_top_level_await(&program.body);
        let is_strict = program.is_module || has_use_strict_directive(&program.body);
        let mut compiler = Self {
            funcs: Vec::new(),
            finished: Vec::new(),
            is_module: program.is_module,
            imported_bindings,
            exported_bindings,
            private_scopes: Vec::new(),
            class_inner_names: Vec::new(),
            capture_hints: HashMap::new(),
            precompiled: None,
            source,
            names: program.names.clone(),
            lazy_names_arc: None,
            work_steps: Cell::new(0),
        };
        let mut plan = CapturePlan::default();
        for _ in 0..MAX_CAPTURE_PASSES {
            compiler.funcs.clear();
            compiler.finished.clear();
            compiler.private_scopes.clear();
            compiler.class_inner_names.clear();
            let mut state = FuncState::new(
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
            );
            state.capture_plan = plan;
            state.open_root_context();
            compiler.funcs.push(state);
            if let Some(caller) = eval_caller {
                let state = compiler.cur_mut()?;
                state.eval_allow_new_target = caller.allow_new_target;
                state.eval_in_class_field_init = caller.in_class_field_init;
                if let Some(env) = caller.env {
                    compiler.enter_eval_env(env)?;
                }
            }
            let entry_state =
                compiler.compile_program_pass(program, is_strict, eval_caller.is_some())?;
            if let Some(next) = entry_state.next_capture_plan() {
                plan = next;
                continue;
            }
            let entry_id = compiler.finished.len() as u32;
            compiler
                .finished
                .push(entry_state.finish(&compiler.finished));
            if program.is_module {
                for proto in &mut compiler.finished {
                    proto.call_flags |= crate::bytecode::CALL_FLAG_MODULE;
                }
            }
            return Ok((compiler.finished, entry_id, compiler.work_steps.get()));
        }
        Err(EcmaError::SyntaxError(
            "Internal compiler error: captured-variable analysis did not converge".into(),
        ))
    }

    #[inline]
    pub(super) fn add_string_const_id(&mut self, id: NameId) -> EcmaResult<u16> {
        let s = self.names.resolve(id);
        let state = self
            .funcs
            .last_mut()
            .ok_or_else(|| EcmaError::SyntaxError("Compiler frame stack empty".into()))?;
        state.add_string_const(s)
    }

    /// Returns a shared `Arc<NameTable>` snapshot matching the current table length.
    #[inline]
    pub(super) fn lazy_names_arc(&mut self) -> Arc<NameTable> {
        let cur_len = self.names.len();
        if let Some((len, arc)) = &self.lazy_names_arc
            && *len == cur_len
        {
            return Arc::clone(arc);
        }
        let arc = Arc::new(self.names.clone());
        self.lazy_names_arc = Some((cur_len, Arc::clone(&arc)));
        arc
    }

    /// Zero-allocation fast path for reading an identifier by `NameId`.
    #[inline]
    pub(super) fn emit_read_ident_id(&mut self, id: NameId, dst: u16) -> EcmaResult<()> {
        let frame_idx = self.funcs.len().saturating_sub(1);
        if self
            .funcs
            .get(frame_idx)
            .is_some_and(|s| s.with_depth() == 0)
            && let Some((reg, _)) = self.resolve_local_at_id(frame_idx, id)
            && !self.is_local_tdz(frame_idx, reg)
            && !self.is_local_runtime_tdz(frame_idx, reg)
        {
            if let Some((depth, slot)) = self.local_ctx_loc(reg) {
                self.cur_mut()?.emit(OpCode::LoadCtx { dst, depth, slot });
            } else if reg != dst {
                self.cur_mut()?.emit(OpCode::Move { dst, src: reg });
            }
            return Ok(());
        }
        let name = self.names.resolve(id).to_owned();
        self.emit_read_ident(&name, dst)
    }

    /// Zero-allocation fast path for assigning an identifier by `NameId`.
    #[inline]
    pub(super) fn emit_write_ident_id(&mut self, id: NameId, src: u16) -> EcmaResult<()> {
        let frame_idx = self.funcs.len().saturating_sub(1);
        if self
            .funcs
            .get(frame_idx)
            .is_some_and(|s| s.with_depth() == 0)
            && let Some((reg, is_const)) = self.resolve_local_at_id(frame_idx, id)
            && !is_const
            && !self.is_local_tdz(frame_idx, reg)
            && !self.is_local_runtime_tdz(frame_idx, reg)
            && !(frame_idx == 0 && self.is_module)
        {
            if let Some((depth, slot)) = self.local_ctx_loc(reg) {
                self.cur_mut()?.emit(OpCode::StoreCtx { depth, slot, src });
            } else if reg != src {
                self.cur_mut()?.emit(OpCode::Move { dst: reg, src });
            }
            return Ok(());
        }
        let name = self.names.resolve(id).to_owned();
        self.emit_assign_ident(&name, src)
    }

    #[inline]
    pub(super) fn bump_steps(&self, n: usize) {
        self.work_steps.set(self.work_steps.get().saturating_add(n));
    }

    /// Compiles one pass of a script or module body into the pushed root frame.
    ///
    /// Returns the popped root frame state.
    fn compile_program_pass(
        &mut self,
        program: &Program,
        is_strict: bool,
        is_eval: bool,
    ) -> EcmaResult<FuncState> {
        let compiler = self;
        let result_reg = compiler.cur_mut()?.alloc_reg()?;
        compiler
            .cur_mut()?
            .emit(OpCode::LoadUndef { dst: result_reg });

        let desugared_module = if program.is_module {
            super::stmt::desugar_using_stmts(&program.body, &mut compiler.names)
        } else {
            None
        };
        let prog_body: &[Stmt] = desugared_module.as_deref().unwrap_or(&program.body);
        if program.is_module {
            compiler.predeclare_hoisted_vars(prog_body)?;
            compiler.predeclare_bindings(prog_body)?;
            compiler.sync_exported_hoisted_vars(prog_body)?;
        } else {
            compiler.predeclare_script_tdz(prog_body);
            compiler.predeclare_script_non_deletable(prog_body);
            compiler.init_script_tdz_flags()?;
            if !is_strict {
                let blocked: HashSet<&str> = compiler
                    .funcs
                    .last()
                    .filter(|_| is_eval)
                    .map(|s| s.eval_conflict_names.iter().map(String::as_str).collect())
                    .unwrap_or_default();
                let (ptrs, names) =
                    collect_annex_b_hoisted_fns(prog_body, &blocked, &compiler.names);
                let name_ids: Vec<NameId> = names
                    .into_iter()
                    .map(|n| compiler.names.intern(&n))
                    .collect();
                if let Some(state) = compiler.funcs.last_mut() {
                    if !is_eval {
                        state.script_non_deletable.extend(name_ids.iter().copied());
                    }
                    state.annex_b_fn_ptrs = ptrs;
                    state.annex_b_hoisted_names = name_ids;
                }
            }
            if is_eval {
                let names_ref = &compiler.names;
                if let Some(state) = compiler.funcs.last_mut() {
                    state.hide_redeclared_captures(names_ref);
                    if state.declares_in_eval_scope() {
                        compiler.emit_create_eval_vars()?;
                    }
                }
            }
        }

        let len = prog_body.len();
        for stmt in prog_body {
            match stmt {
                Stmt::Function(f) => compiler.compile_func_stmt(f)?,
                Stmt::Export(exp) => {
                    if let crate::ast::ExportDecl::Decl(inner) = exp.as_ref()
                        && let Stmt::Function(f) = inner.as_ref()
                    {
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
            for name_id in annex_b_names {
                if compiler.cur()?.declares_in_eval_scope()
                    || compiler.cur()?.eval_var_names.contains(&name_id)
                {
                    continue;
                }
                let name = compiler.names.resolve(name_id).to_owned();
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
                    c.emit_define_data_prop(gt_reg, &name, undef_reg, true, true, is_eval)?;
                    let after = c.cur()?.code.len() as u32;
                    c.cur_mut()?.patch_jump(j_skip, after);
                    Ok(())
                })?;
            }
        }
        for (i, stmt) in prog_body.iter().enumerate() {
            match stmt {
                Stmt::Function(_) => continue,
                Stmt::Export(exp)
                    if matches!(
                        exp.as_ref(),
                        crate::ast::ExportDecl::Decl(inner) if matches!(inner.as_ref(), Stmt::Function(_))
                    ) =>
                {
                    continue;
                }
                _ => {}
            }
            if !program.is_module {
                compiler.compile_script_stmt(stmt, result_reg)?;
            } else if !compiler.cur()?.is_async
                && i + 1 == len
                && let Stmt::Expr(expr, offset) = stmt
            {
                if *offset != u32::MAX && matches!(expr, Expr::Ident(_)) {
                    compiler.cur_mut()?.record_offset(*offset);
                }
                compiler.compile_expr(expr, result_reg)?;
            } else {
                compiler.compile_stmt(stmt)?;
            }
        }

        compiler.cur_mut()?.emit(OpCode::Return { src: result_reg });
        compiler
            .funcs
            .pop()
            .ok_or_else(|| EcmaError::SyntaxError("Missing script compiler frame".into()))
    }

    pub(super) fn compile_script_stmt(&mut self, stmt: &Stmt, result_reg: u16) -> EcmaResult<()> {
        match stmt {
            Stmt::Expr(expr, offset) => {
                if *offset != u32::MAX && matches!(expr, Expr::Ident(_)) {
                    self.cur_mut()?.record_offset(*offset);
                }
                self.compile_expr(expr, result_reg)
            }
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
            Stmt::Switch(sw) => {
                self.compile_switch_with_result(&sw.discr, &sw.cases, Some(result_reg))
            }
            Stmt::Labeled { label, body } => {
                self.compile_labeled_with_result(*label, body, Some(result_reg))
            }
            Stmt::While { cond, body } => {
                self.compile_while_with_result(cond, body, Some(result_reg))
            }
            Stmt::DoWhile { body, cond } => {
                self.compile_do_while_with_result(body, cond, Some(result_reg))
            }
            Stmt::For(f) => self.compile_for_with_result(
                f.init.as_ref(),
                f.cond.as_ref(),
                f.update.as_ref(),
                &f.body,
                Some(result_reg),
            ),
            Stmt::ForOf(fo) => self.compile_for_of_with_result(
                fo.kind,
                &fo.pattern,
                &fo.iterable,
                &fo.body,
                fo.is_await,
                fo.iterable_offset,
                fo.binding_offset,
                Some(result_reg),
            ),
            Stmt::ForIn(fi) => self.compile_for_in_with_result(
                fi.kind,
                &fi.pattern,
                &fi.object,
                &fi.body,
                Some(result_reg),
            ),
            Stmt::Try(try_stmt) => self.compile_try_with_result(try_stmt, Some(result_reg)),
            Stmt::With { object, body } => {
                self.compile_with_with_result(object, body, Some(result_reg))
            }
            Stmt::Block(stmts) => {
                if let Some(desugared) = super::stmt::desugar_using_stmts(stmts, &mut self.names) {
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

    /// Returns how many innermost object scopes to search for `name` before resolving it
    /// lexically, or `None` if none can hide the binding.
    pub(super) fn with_check_depth(&self, name: &str) -> Option<u16> {
        let depth = self.funcs.last()?.with_depth();
        let inside = depth.saturating_sub(self.binding_with_level(name));
        (inside > 0).then(|| u16::try_from(inside).unwrap_or(u16::MAX))
    }

    /// Returns true if an identifier lookup/write in the current function must check
    /// the dynamic `with` object chain before resolving lexically.
    pub(super) fn should_check_with(&self, name: &str) -> bool {
        self.with_check_depth(name).is_some()
    }

    /// Returns how many object scopes are outside the scope that declares `name`.
    /// Their objects do not hide the binding.
    fn binding_with_level(&self, name: &str) -> u32 {
        for (idx, state) in self.funcs.iter().enumerate().rev() {
            if state.object_scopes.is_empty() {
                return 0;
            }
            if let Some(local) = self
                .find_local_pos(idx, name)
                .and_then(|pos| state.locals.get(pos))
            {
                return state.local_with_level(local, &self.names);
            }
        }
        self.funcs
            .first()
            .and_then(|root| root.prebound.iter().find(|c| c.name == name))
            .map_or(0, |c| c.with_level)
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

    /// Opens a nested scope; emits `PushContext` when the capture plan gives it a context.
    pub(super) fn push_scope(&mut self) -> EcmaResult<()> {
        let state = self.cur_mut()?;
        state.scope_depth += 1;
        let id = state.next_scope_id;
        state.next_scope_id += 1;
        let ctx_push_pc = state
            .capture_plan
            .scopes
            .contains(&id)
            .then(|| state.emit(OpCode::PushContext { slots: 0 }));
        let local_start = state.locals.len();
        let local_watermark = state.scopes.last().map_or(0, |s| s.local_watermark);
        state.scopes.push(ScopeFrame {
            id,
            ctx_push_pc,
            ctx_slots: 0,
            local_start,
            local_watermark,
            local_map: None,
        });
        Ok(())
    }

    /// Closes the innermost scope; emits `PopContext` when the scope owns a context.
    pub(super) fn pop_scope(&mut self) -> EcmaResult<()> {
        let state = self.cur_mut()?;
        let depth = state.scope_depth;
        while let Some(local) = state.locals.last() {
            if local.depth != depth {
                break;
            }
            if let Some(slot) = state.reg_to_local.get_mut(local.reg as usize) {
                *slot = local.prev_for_reg;
            }
            state.locals.pop();
        }
        if depth > 0
            && let Some(scope) = state.scopes.pop()
        {
            state.patch_ctx_slots(&scope);
            if scope.ctx_push_pc.is_some() {
                state.emit(OpCode::PopContext);
            }
        }
        state.scope_depth = depth.saturating_sub(1);
        Ok(())
    }

    /// Emits a `PopContext` for every context owned by scopes deeper than `target_depth`.
    ///
    /// Used before `break`/`continue` jumps that leave those scopes.
    pub(super) fn emit_pop_contexts_above(&mut self, target_depth: u32) -> EcmaResult<()> {
        let state = self.cur_mut()?;
        for _ in 0..state.ctx_scopes_above(target_depth) {
            state.emit(OpCode::PopContext);
        }
        Ok(())
    }

    #[inline]
    pub(super) fn declare_local(&mut self, name: &str, is_const: bool) -> EcmaResult<u16> {
        let id = self.names.intern(name);
        self.declare_local_id(id, is_const)
    }

    pub(super) fn declare_local_id(&mut self, id: NameId, is_const: bool) -> EcmaResult<u16> {
        let state = self.cur_mut()?;
        let reg = state.alloc_reg()?;
        let depth = state.scope_depth;
        let with_level = state.with_depth();
        let decl_id = state.next_decl_id;
        state.next_decl_id += 1;
        let scope_idx = state.scopes.len().saturating_sub(1);
        let scope_id = state.scopes.get(scope_idx).map_or(0, |s| s.id);
        state.decl_scopes.push(scope_id);
        let ctx_slot = if state.capture_plan.decls.contains(&decl_id) {
            match state.scopes.get_mut(scope_idx) {
                Some(scope) if scope.ctx_push_pc.is_some() => {
                    let slot = scope.ctx_slots;
                    scope.ctx_slots = slot
                        .checked_add(1)
                        .ok_or_else(|| EcmaError::RangeError("Context slot overflow".into()))?;
                    Some(slot)
                }
                _ => None,
            }
        } else {
            None
        };
        let pos = state.locals.len();
        let reg_idx = reg as usize;
        if state.reg_to_local.len() <= reg_idx {
            state.reg_to_local.resize(reg_idx + 1, u32::MAX);
        }
        let prev_for_reg = state.reg_to_local[reg_idx];
        state.reg_to_local[reg_idx] = pos as u32;
        state.locals.push(Local {
            name: id,
            depth,
            reg,
            is_const,
            is_tdz: false,
            is_strict_only_const: false,
            decl_id,
            ctx_slot,
            lexical: false,
            runtime_tdz: false,
            tdz_flag: None,
            with_level,
            prev_for_reg,
        });
        let mut steps = 1usize;
        if let Some(scope) = state.scopes.get_mut(scope_idx) {
            let wm = reg.saturating_add(1);
            if wm > scope.local_watermark {
                scope.local_watermark = wm;
            }
            if let Some(map) = &mut scope.local_map {
                map.insert(id, pos);
            } else {
                let count = pos + 1 - scope.local_start;
                if count > SCOPE_MAP_THRESHOLD {
                    let mut map = fx_map_with_capacity(count + 4);
                    for (i, local) in state.locals.iter().enumerate().skip(scope.local_start) {
                        map.insert(local.name, i);
                        steps += 1;
                    }
                    scope.local_map = Some(map);
                }
            }
        }
        self.bump_steps(steps);
        Ok(reg)
    }

    pub(super) fn mark_local_lexical(&mut self, reg: u16) {
        if let Some(state) = self.funcs.last_mut()
            && let Some(local) = state.local_for_reg_mut(reg)
        {
            local.lexical = true;
        }
    }

    pub(super) fn set_local_tdz(&mut self, reg: u16, is_tdz: bool) {
        self.bump_steps(1);
        if let Some(state) = self.funcs.last_mut() {
            let tdz_flag = if let Some(local) = state.local_for_reg_mut(reg) {
                local.is_tdz = is_tdz;
                if is_tdz {
                    local.lexical = true;
                }
                if !is_tdz { local.tdz_flag } else { None }
            } else {
                None
            };
            if let Some(flag_reg) = tdz_flag {
                state.emit(OpCode::LoadBool {
                    dst: flag_reg,
                    val: true,
                });
            }
        }
    }

    pub(super) fn enable_scope_runtime_tdz(&mut self, local_start: usize) -> EcmaResult<()> {
        let len = self.cur()?.locals.len();
        for i in local_start..len {
            let (is_tdz, has_ctx) = {
                let state = self.cur()?;
                let local = &state.locals[i];
                (local.is_tdz, local.ctx_slot.is_some())
            };
            if !is_tdz {
                continue;
            }
            let flag_reg = if has_ctx {
                None
            } else {
                let r = self.alloc_temp()?;
                self.cur_mut()?
                    .emit(OpCode::LoadBool { dst: r, val: false });
                Some(r)
            };
            let state = self.cur_mut()?;
            if let Some(local) = state.locals.get_mut(i) {
                local.runtime_tdz = true;
                local.tdz_flag = flag_reg;
            }
        }
        Ok(())
    }

    pub(super) fn is_local_runtime_tdz(&self, frame_idx: usize, reg: u16) -> bool {
        self.bump_steps(1);
        self.funcs
            .get(frame_idx)
            .and_then(|state| state.local_for_reg(reg))
            .is_some_and(|l| l.runtime_tdz)
    }

    pub(super) fn local_tdz_flag(&self, frame_idx: usize, reg: u16) -> Option<u16> {
        self.bump_steps(1);
        self.funcs
            .get(frame_idx)
            .and_then(|state| state.local_for_reg(reg))
            .and_then(|l| l.tdz_flag)
    }

    pub(super) fn emit_local_runtime_tdz_check(
        &mut self,
        frame_idx: usize,
        reg: u16,
        name: &str,
    ) -> EcmaResult<()> {
        if let Some((depth, slot)) = self.local_ctx_loc(reg) {
            self.with_saved_regs(|c| {
                let tmp = c.alloc_temp()?;
                let name_idx = c.cur_mut()?.add_string_const(name)?;
                c.cur_mut()?.emit(OpCode::LoadCtxChecked {
                    dst: tmp,
                    depth,
                    slot,
                    name_idx,
                });
                Ok(())
            })?;
        } else if let Some(flag_reg) = self.local_tdz_flag(frame_idx, reg) {
            let j_ok = self.cur_mut()?.emit(OpCode::JumpIfTrue {
                cond: flag_reg,
                target: 0,
            });
            self.emit_throw_tdz(name)?;
            let ok_pc = self.cur()?.code.len() as u32;
            self.cur_mut()?.patch_jump(j_ok, ok_pc);
        }
        Ok(())
    }

    /// Returns the `(depth, slot)` context location of the current-frame local in `reg`.
    pub(super) fn local_ctx_loc(&self, reg: u16) -> Option<(u16, u16)> {
        self.bump_steps(1);
        let state = self.funcs.last()?;
        let local = state.local_for_reg(reg)?;
        let slot = local.ctx_slot?;
        let depth = u16::try_from(state.ctx_scopes_above(local.depth)).ok()?;
        Some((depth, slot))
    }

    /// Copies a local's register into its context slot when the binding is captured.
    ///
    /// Call after every direct register write that initializes or updates a binding.
    pub(super) fn emit_sync_local(&mut self, reg: u16) -> EcmaResult<()> {
        if let Some((depth, slot)) = self.local_ctx_loc(reg) {
            self.cur_mut()?.emit(OpCode::StoreCtx {
                depth,
                slot,
                src: reg,
            });
        }
        Ok(())
    }

    /// Reloads a captured local's register from its context slot before a direct register read.
    pub(super) fn emit_load_local(&mut self, reg: u16) -> EcmaResult<()> {
        if let Some((depth, slot)) = self.local_ctx_loc(reg) {
            self.cur_mut()?.emit(OpCode::LoadCtx {
                dst: reg,
                depth,
                slot,
            });
        }
        Ok(())
    }

    /// Emits a read of an enclosing-function binding into `dst`.
    pub(super) fn emit_load_ctx_ref(&mut self, b: CtxRef, dst: u16, name: &str) -> EcmaResult<()> {
        if b.tdz {
            let name_idx = self.cur_mut()?.add_string_const(name)?;
            self.cur_mut()?.emit(OpCode::LoadCtxChecked {
                dst,
                depth: b.depth,
                slot: b.slot,
                name_idx,
            });
        } else {
            self.cur_mut()?.emit(OpCode::LoadCtx {
                dst,
                depth: b.depth,
                slot: b.slot,
            });
        }
        Ok(())
    }

    /// Emits a write of `src` into an enclosing-function binding.
    pub(super) fn emit_store_ctx_ref(&mut self, b: CtxRef, src: u16, name: &str) -> EcmaResult<()> {
        if b.tdz {
            let name_idx = self.cur_mut()?.add_string_const(name)?;
            self.cur_mut()?.emit(OpCode::StoreCtxChecked {
                depth: b.depth,
                slot: b.slot,
                src,
                name_idx,
            });
        } else {
            self.cur_mut()?.emit(OpCode::StoreCtx {
                depth: b.depth,
                slot: b.slot,
                src,
            });
        }
        Ok(())
    }

    /// Emits the write of a `var` or `function` declaration in script code.
    ///
    /// In sloppy direct `eval` the name may belong to the calling function.
    pub(super) fn emit_set_script_var(&mut self, name: &str, src: u16) -> EcmaResult<()> {
        let id = self.names.lookup(name);
        if id.is_some_and(|id| {
            self.funcs
                .last()
                .is_some_and(|s| s.eval_var_names.contains(&id))
        }) && let Some(b) = self.resolve_outer_binding(self.funcs.len() - 1, name)
        {
            return self.emit_store_ctx_ref(b, src, name);
        }
        if self.cur()?.declares_in_eval_scope() {
            return self.emit_assign_ident(name, src);
        }
        let name_idx = self.cur_mut()?.add_string_const(name)?;
        self.cur_mut()?.emit(OpCode::SetGlobal { name_idx, src });
        Ok(())
    }

    /// Emits the write of a hoisted function in script code.
    ///
    /// Unlike the initializer of a `var`, it always writes to the variable scope.
    pub(super) fn emit_set_script_func(&mut self, name: &str, src: u16) -> EcmaResult<()> {
        let in_eval_vars = self.names.lookup(name).is_some_and(|id| {
            self.funcs
                .last()
                .is_some_and(|s| s.eval_var_names.contains(&id))
        });
        if !self.cur()?.declares_in_eval_scope() || in_eval_vars {
            return self.emit_set_script_var(name, src);
        }
        self.with_saved_regs(|c| {
            let obj_reg = c.alloc_temp()?;
            if let Some(level) = c.cur()?.eval_scope {
                c.emit_load_eval_scope(level, obj_reg)?;
            }
            let name_idx = c.cur_mut()?.add_string_const(name)?;
            let ic_idx = c.cur_mut()?.add_ic()?;
            c.cur_mut()?.emit(OpCode::SetPropIc {
                obj: obj_reg,
                name_idx,
                val: src,
                ic_idx,
            });
            Ok(())
        })
    }

    /// Loads the object of the `EvalVars` scope with index `level`, or `undefined`.
    pub(super) fn emit_load_eval_scope(&mut self, level: usize, dst: u16) -> EcmaResult<()> {
        let name = eval_scope_name(level);
        let frame_idx = self.funcs.len() - 1;
        if let Some((reg, _)) = self.resolve_local_at(frame_idx, &name) {
            if let Some((depth, slot)) = self.local_ctx_loc(reg) {
                self.cur_mut()?.emit(OpCode::LoadCtx { dst, depth, slot });
            } else {
                self.cur_mut()?.emit(OpCode::Move { dst, src: reg });
            }
            return Ok(());
        }
        let Some(b) = self.resolve_outer_binding(frame_idx, &name) else {
            return Err(EcmaError::SyntaxError(
                "Internal compiler error: missing eval variable scope".into(),
            ));
        };
        self.emit_load_ctx_ref(b, dst, &name)
    }

    /// Opens the scope for variables that direct `eval` declares in this function, which
    /// lasts for the rest of the function.
    pub(super) fn emit_push_eval_scope(&mut self) -> EcmaResult<()> {
        let level = self.cur()?.object_scopes.len();
        let reg = self.declare_local(&eval_scope_name(level), false)?;
        self.cur_mut()?.emit(OpCode::LoadUndef { dst: reg });
        self.emit_sync_local(reg)?;
        let state = self.cur_mut()?;
        state.object_scopes.push(ObjectScope::EvalVars);
        state.outer_with_depth += 1;
        state.eval_scope = Some(level);
        Ok(())
    }

    /// Creates the variables that evaluated code declares, unless they exist already.
    ///
    /// ECMA-262 §19.2.1.3 (`EvalDeclarationInstantiation`), step 17.
    fn emit_create_eval_vars(&mut self) -> EcmaResult<()> {
        let state = self.cur()?;
        let mut names: Vec<String> = state
            .script_non_deletable
            .iter()
            .chain(&state.annex_b_hoisted_names)
            .filter(|id| !state.eval_var_names.contains(*id))
            .map(|&id| self.names.resolve(id).to_owned())
            .collect();
        if names.is_empty() {
            return Ok(());
        }
        let Some(level) = state.eval_scope else {
            return Ok(());
        };
        names.sort_unstable();
        names.dedup();
        self.with_saved_regs(|c| {
            let obj_reg = c.alloc_temp()?;
            let tmp = c.alloc_temp()?;
            c.emit_load_eval_scope(level, obj_reg)?;
            let j_create = c.cur_mut()?.emit(OpCode::JumpIfNullish {
                val: obj_reg,
                target: 0,
            });
            let j_exists = c.cur_mut()?.emit(OpCode::Jump { target: 0 });
            let create_pc = c.cur()?.code.len() as u32;
            c.cur_mut()?.patch_jump(j_create, create_pc);
            c.cur_mut()?.emit(OpCode::NewObject { dst: obj_reg });
            c.cur_mut()?.emit(OpCode::LoadNull { dst: tmp });
            c.cur_mut()?.emit(OpCode::DefineObjectProto {
                obj: obj_reg,
                proto: tmp,
            });
            let scope_name = eval_scope_name(level);
            if let Some(b) = c.resolve_outer_binding(c.funcs.len() - 1, &scope_name) {
                c.emit_store_ctx_ref(b, obj_reg, &scope_name)?;
            }
            let exists_pc = c.cur()?.code.len() as u32;
            c.cur_mut()?.patch_jump(j_exists, exists_pc);
            for name in names {
                let name_idx = c.cur_mut()?.add_string_const(&name)?;
                c.cur_mut()?.emit(OpCode::LoadConst {
                    dst: tmp,
                    idx: name_idx,
                });
                c.cur_mut()?.emit(OpCode::In {
                    dst: tmp,
                    a: tmp,
                    b: obj_reg,
                });
                let j_skip = c.cur_mut()?.emit(OpCode::JumpIfTrue {
                    cond: tmp,
                    target: 0,
                });
                c.cur_mut()?.emit(OpCode::LoadUndef { dst: tmp });
                let ic_idx = c.cur_mut()?.add_ic()?;
                c.cur_mut()?.emit(OpCode::DefineOwnPropIc {
                    obj: obj_reg,
                    name_idx,
                    val: tmp,
                    ic_idx,
                });
                let after = c.cur()?.code.len() as u32;
                c.cur_mut()?.patch_jump(j_skip, after);
            }
            Ok(())
        })
    }

    pub(super) fn set_local_strict_only_const(&mut self, reg: u16, value: bool) {
        self.bump_steps(1);
        if let Some(state) = self.funcs.last_mut()
            && let Some(local) = state.local_for_reg_mut(reg)
        {
            local.is_strict_only_const = value;
        }
    }

    pub(super) fn is_local_strict_only_const(&self, frame_idx: usize, reg: u16) -> bool {
        self.bump_steps(1);
        self.funcs
            .get(frame_idx)
            .and_then(|state| state.local_for_reg(reg))
            .is_some_and(|l| l.is_strict_only_const)
    }

    /// Returns `true` if an inner function uses the local in `reg` of the current function.
    pub(super) fn is_local_captured(&self, reg: u16) -> bool {
        self.funcs.last().is_some_and(|state| {
            state.local_for_reg(reg).is_some_and(|l| {
                l.ctx_slot.is_some() || state.discovered_captures.contains(&l.decl_id)
            })
        })
    }

    /// Installs the caller's environment on the entry frame of a direct `eval`.
    fn enter_eval_env(&mut self, env: &EvalEnv) -> EcmaResult<()> {
        let state = self.cur_mut()?;
        state.super_ctx = env.super_ctx.clone();
        state.eval_allow_super_property = env.super_ctx.is_some();
        state.prebound = env.captures.clone();
        if !state.is_strict {
            let var_ids: FxHashSet<NameId> =
                env.var_names.iter().map(|n| self.names.intern(n)).collect();
            if let Some(state) = self.funcs.last_mut() {
                state.eval_var_names = var_ids;
                state.eval_conflict_names = env.conflict_names.clone();
            }
        }
        let state = self.cur_mut()?;
        if let Some(slots) = env.derived_this {
            state.uses_derived_this_box = true;
            state.eval_allow_super_call = true;
            for (name, (depth, slot)) in ["__ecmar_super_init", "__ecmar_derived_this"]
                .into_iter()
                .zip(slots)
            {
                state.prebound.push(LazyCapture {
                    name: name.to_owned(),
                    depth,
                    slot,
                    is_const: false,
                    tdz: false,
                    strict_only_const: false,
                    with_level: 0,
                });
            }
        }
        // The object scopes of the caller are outside every binding of the evaluated code.
        state.outer_with_depth = env.scopes.len() as u32;
        state.eval_scope = env.var_scope.map(|level| level as usize);
        for (level, scope) in env.scopes.iter().enumerate() {
            let EvalScope::Vars { depth, slot } = *scope else {
                state.object_scopes.push(ObjectScope::With);
                continue;
            };
            state.object_scopes.push(ObjectScope::EvalVars);
            state.prebound.push(LazyCapture {
                name: eval_scope_name(level),
                depth,
                slot,
                is_const: false,
                tdz: false,
                strict_only_const: false,
                with_level: 0,
            });
        }
        if !env.private_names.is_empty() {
            let names = env
                .private_names
                .iter()
                .map(|p| {
                    (
                        p.name.clone(),
                        PrivateNameInfo {
                            mangled: p.mangled.clone(),
                            brand_binding: p.brand_binding.clone(),
                            brand_slot: p.brand_slot.clone(),
                        },
                    )
                })
                .collect();
            self.private_scopes.push(PrivateScope {
                names,
                inst_brand_init: None,
                static_brand_init: None,
            });
        }
        Ok(())
    }

    /// Records the environment of the direct `eval` call at `pc`, and captures every
    /// binding visible there, because the evaluated code may use any of them.
    pub(super) fn record_eval_env(&mut self, pc: usize) -> EcmaResult<()> {
        let pc = u32::try_from(pc)
            .map_err(|_| EcmaError::RangeError("Function code too large".into()))?;
        let state = self.cur()?;
        let key = (
            state.scopes.last().map_or(0, |s| s.id),
            state.locals.len(),
            state.with_depth(),
        );
        if state.eval_env_key == Some(key)
            && let Some((_, env)) = state.eval_envs.last()
        {
            let env = std::sync::Arc::clone(env);
            self.cur_mut()?.eval_envs.push((pc, env));
            return Ok(());
        }
        if !state.is_script && !state.is_strict && !self.is_module {
            let state = self.cur_mut()?;
            if state.in_params {
                state.found_eval_params |= !state.capture_plan.eval_params;
            } else {
                state.found_eval_body |= !state.capture_plan.eval_body;
            }
        }
        let state = self.cur()?;
        let var_scope = state.eval_scope.filter(|_| !state.is_strict);
        let object_scopes = state.object_scopes.clone();
        let super_ctx = state.super_ctx.clone();
        let allow_super_call = state.eval_allow_super_call && state.uses_derived_this_box;
        let mut private_names: Vec<EvalPrivateName> = Vec::new();
        let mut seen = HashSet::new();
        for scope in self.private_scopes.iter().rev() {
            for (name, info) in &scope.names {
                if seen.insert(name.as_str()) {
                    private_names.push(EvalPrivateName {
                        name: name.clone(),
                        mangled: info.mangled.clone(),
                        brand_binding: info.brand_binding.clone(),
                        brand_slot: info.brand_slot.clone(),
                    });
                }
            }
        }
        let (mut captures, var_names, conflict_names, complete) =
            self.capture_visible_bindings()?;
        let frame_idx = self.funcs.len() - 1;
        let instance_init = super_ctx
            .as_ref()
            .filter(|_| allow_super_call)
            .map(|(home, _)| super::stmt::instance_init_name(home));
        let internal = super_ctx
            .iter()
            .map(|(name, _)| name)
            .chain(&instance_init)
            .chain(
                private_names
                    .iter()
                    .filter_map(|p| p.brand_binding.as_ref()),
            );
        for name in internal {
            if captures.iter().any(|c| c.name == *name) {
                continue;
            }
            if let Some(b) = self.resolve_closure_capture(frame_idx, name) {
                captures.push(b.into_capture(name));
            }
        }
        let mut scopes = Vec::with_capacity(object_scopes.len());
        for (level, scope) in object_scopes.into_iter().enumerate() {
            scopes.push(match scope {
                ObjectScope::With => EvalScope::With,
                ObjectScope::EvalVars => {
                    let b = self
                        .resolve_closure_capture(frame_idx, &eval_scope_name(level))
                        .ok_or_else(|| {
                            EcmaError::SyntaxError(
                                "Internal compiler error: missing eval variable scope".into(),
                            )
                        })?;
                    EvalScope::Vars {
                        depth: b.depth,
                        slot: b.slot,
                    }
                }
            });
        }
        let derived_this = if allow_super_call {
            let init = self.resolve_closure_capture(frame_idx, "__ecmar_super_init");
            let this = self.resolve_closure_capture(frame_idx, "__ecmar_derived_this");
            init.zip(this)
                .map(|(i, t)| [(i.depth, i.slot), (t.depth, t.slot)])
        } else {
            None
        };
        if super_ctx.is_none()
            && private_names.is_empty()
            && captures.is_empty()
            && derived_this.is_none()
            && scopes.is_empty()
            && conflict_names.is_empty()
        {
            return Ok(());
        }
        let env = std::sync::Arc::new(EvalEnv {
            super_ctx,
            private_names,
            captures,
            var_names,
            derived_this,
            scopes,
            var_scope: var_scope.map(|level| level as u32),
            conflict_names,
        });
        let state = self.cur_mut()?;
        state.eval_envs.push((pc, env));
        // A left-out parameter may be initialized by the next call.
        state.eval_env_key = complete.then_some(key);
        Ok(())
    }

    /// Captures all source-level bindings visible from the current scope.
    ///
    /// Returns them relative to the current context, the names of those that `var`
    /// declarations of sloppy evaluated code refer to, the names that such declarations must
    /// not repeat, and whether no binding was left out.
    fn capture_visible_bindings(&mut self) -> EcmaResult<VisibleBindings> {
        let mut complete = true;
        let mut conflict_names: Vec<String> = Vec::new();
        let mut captures: Vec<LazyCapture> = Vec::new();
        let mut var_names: Vec<String> = Vec::new();
        let mut seen: FxHashSet<String> = FxHashSet::default();
        let mut depth = 0u32;
        let mut steps = 0usize;
        let caller_idx = self.funcs.len() - 1;
        if let Some(caller) = self.funcs.last() {
            conflict_names.extend_from_slice(&caller.eval_conflict_names);
            if caller.in_params {
                conflict_names.extend_from_slice(&caller.eval_param_names);
            }
        }
        let names = &self.names;
        for (frame_idx, state) in self.funcs.iter_mut().enumerate().rev() {
            for pos in (0..state.locals.len()).rev() {
                steps += 1;
                let local = &state.locals[pos];
                let local_name = names.resolve(local.name);
                let is_param = frame_idx == caller_idx
                    && local.depth == 0
                    && state.eval_param_names.iter().any(|p| p == local_name)
                    && (state.in_params
                        || state
                            .eval_scope
                            .is_none_or(|lvl| local.with_level as usize <= lvl));
                // Variables declared in the parameter list are outside the scope of the
                // parameters and of `arguments`.
                if frame_idx == caller_idx
                    && !(state.is_script && local.depth == 0)
                    && !is_param
                    && (local.lexical || (state.in_params && local.name == NameId::ARGUMENTS))
                {
                    conflict_names.push(local_name.to_owned());
                }
                // Top-level script bindings are globals.
                if (state.is_script && local.depth == 0)
                    || is_internal_binding(local_name)
                    || !seen.insert(local_name.to_owned())
                {
                    continue;
                }
                if frame_idx == caller_idx && local.depth == 0 {
                    if local.is_tdz && is_param {
                        // A parameter that is not initialized yet has no hole in its slot.
                        // Leaving it out makes the evaluated code throw a ReferenceError.
                        complete = false;
                        continue;
                    }
                    if !state.in_params
                        && !(is_param && state.has_param_exprs)
                        && !local.lexical
                        && !local.is_const
                    {
                        var_names.push(local_name.to_owned());
                    }
                }
                if local.ctx_slot.is_none() {
                    state.discovered_captures.insert(local.decl_id);
                }
                captures.push(LazyCapture {
                    name: local_name.to_owned(),
                    depth: ctx_depth(depth + state.ctx_scopes_above(local.depth))?,
                    // Without a slot this pass is discarded, so the location does not matter.
                    slot: local.ctx_slot.unwrap_or(0),
                    is_const: local.is_const,
                    tdz: local.lexical,
                    strict_only_const: local.is_strict_only_const,
                    with_level: state.local_with_level(local, names),
                });
            }
            depth += state.active_ctx_count();
        }
        if let Some(root) = self.funcs.first() {
            for cap in &root.prebound {
                steps += 1;
                if !seen.insert(cap.name.clone()) {
                    continue;
                }
                if caller_idx == 0
                    && names
                        .lookup(&cap.name)
                        .is_some_and(|id| root.eval_var_names.contains(&id))
                {
                    var_names.push(cap.name.clone());
                }
                captures.push(LazyCapture {
                    depth: ctx_depth(depth + u32::from(cap.depth))?,
                    ..cap.clone()
                });
            }
        }
        self.bump_steps(steps);
        Ok((captures, var_names, conflict_names, complete))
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
            let ic_idx = c.cur_mut()?.add_ic()?;
            c.cur_mut()?.emit(OpCode::GetPrivate {
                dst: obj_brand,
                obj,
                name_idx: slot_idx,
                ic_idx,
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
            if brand_slot.starts_with(DERIVED_BRAND_PREFIX) {
                let name = format!("{PRIVATE_REQUIRE_PREFIX}{brand_slot}\0{display_name}");
                let name_idx = c.cur_mut()?.add_string_const(&name)?;
                c.cur_mut()?.emit(OpCode::InitPrivate {
                    obj,
                    name_idx,
                    val: cur_brand,
                });
            } else {
                let msg_idx = c
                    .cur_mut()?
                    .add_string_const(&wrong_private_receiver(display_name))?;
                c.cur_mut()?.emit(OpCode::ThrowTypeError { msg_idx });
            }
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
            let ic_idx = self.cur_mut()?.add_ic()?;
            self.cur_mut()?.emit(OpCode::GetPrivate {
                dst,
                obj,
                name_idx,
                ic_idx,
            });
        } else {
            let name_idx = self.cur_mut()?.add_string_const(name)?;
            let ic_idx = self.cur_mut()?.add_ic()?;
            self.cur_mut()?.emit(OpCode::GetPrivate {
                dst,
                obj,
                name_idx,
                ic_idx,
            });
        }
        Ok(())
    }

    pub(super) fn emit_set_private(&mut self, obj: u16, name: &str, val: u16) -> EcmaResult<()> {
        if let Some((mangled, brand_info)) = self.lookup_private_name(name) {
            if let Some((brand_binding, brand_slot)) = brand_info {
                self.emit_check_private_brand(obj, &brand_binding, &brand_slot, name)?;
            }
            let name_idx = self.cur_mut()?.add_string_const(&mangled)?;
            let ic_idx = self.cur_mut()?.add_ic()?;
            self.cur_mut()?.emit(OpCode::SetPrivate {
                obj,
                name_idx,
                val,
                ic_idx,
            });
        } else {
            let name_idx = self.cur_mut()?.add_string_const(name)?;
            let ic_idx = self.cur_mut()?.add_ic()?;
            self.cur_mut()?.emit(OpCode::SetPrivate {
                obj,
                name_idx,
                val,
                ic_idx,
            });
        }
        Ok(())
    }

    pub(super) fn emit_has_private(&mut self, dst: u16, obj: u16, name: &str) -> EcmaResult<()> {
        if let Some((mangled, brand_info)) = self.lookup_private_name(name) {
            if let Some((brand_binding, brand_slot)) = brand_info {
                self.with_saved_regs(|c| {
                    let slot_idx = c.cur_mut()?.add_string_const(&brand_slot)?;
                    let ic_idx = c.cur_mut()?.add_ic()?;
                    c.cur_mut()?.emit(OpCode::HasPrivate {
                        dst,
                        obj,
                        name_idx: slot_idx,
                        ic_idx,
                    });
                    let j_false = c.cur_mut()?.emit(OpCode::JumpIfFalse {
                        cond: dst,
                        target: 0,
                    });
                    let obj_brand = c.alloc_temp()?;
                    let ic_idx = c.cur_mut()?.add_ic()?;
                    c.cur_mut()?.emit(OpCode::GetPrivate {
                        dst: obj_brand,
                        obj,
                        name_idx: slot_idx,
                        ic_idx,
                    });
                    let cur_brand = c.alloc_temp()?;
                    c.emit_read_ident(&brand_binding, cur_brand)?;
                    c.cur_mut()?.emit(OpCode::StrictEq {
                        dst,
                        a: obj_brand,
                        b: cur_brand,
                    });
                    if brand_slot.starts_with(DERIVED_BRAND_PREFIX) {
                        let j_ok = c.cur_mut()?.emit(OpCode::JumpIfTrue {
                            cond: dst,
                            target: 0,
                        });
                        let name = format!("{PRIVATE_SELECT_PREFIX}{brand_slot}");
                        let name_idx = c.cur_mut()?.add_string_const(&name)?;
                        c.cur_mut()?.emit(OpCode::InitPrivate {
                            obj,
                            name_idx,
                            val: cur_brand,
                        });
                        c.cur_mut()?.emit(OpCode::GetPrivate {
                            dst: obj_brand,
                            obj,
                            name_idx: slot_idx,
                            ic_idx,
                        });
                        c.cur_mut()?.emit(OpCode::StrictEq {
                            dst,
                            a: obj_brand,
                            b: cur_brand,
                        });
                        let ok_pc = c.cur()?.code.len() as u32;
                        c.cur_mut()?.patch_jump(j_ok, ok_pc);
                    }
                    let j_false2 = c.cur_mut()?.emit(OpCode::JumpIfFalse {
                        cond: dst,
                        target: 0,
                    });
                    let name_idx = c.cur_mut()?.add_string_const(&mangled)?;
                    let ic_idx = c.cur_mut()?.add_ic()?;
                    c.cur_mut()?.emit(OpCode::HasPrivate {
                        dst,
                        obj,
                        name_idx,
                        ic_idx,
                    });
                    let end_pc = c.cur()?.code.len() as u32;
                    c.cur_mut()?.patch_jump(j_false, end_pc);
                    c.cur_mut()?.patch_jump(j_false2, end_pc);
                    Ok(())
                })?;
            } else {
                let name_idx = self.cur_mut()?.add_string_const(&mangled)?;
                let ic_idx = self.cur_mut()?.add_ic()?;
                self.cur_mut()?.emit(OpCode::HasPrivate {
                    dst,
                    obj,
                    name_idx,
                    ic_idx,
                });
            }
        } else {
            let name_idx = self.cur_mut()?.add_string_const(name)?;
            let ic_idx = self.cur_mut()?.add_ic()?;
            self.cur_mut()?.emit(OpCode::HasPrivate {
                dst,
                obj,
                name_idx,
                ic_idx,
            });
        }
        Ok(())
    }

    pub(super) fn is_local_tdz(&self, frame_idx: usize, reg: u16) -> bool {
        self.bump_steps(1);
        self.funcs
            .get(frame_idx)
            .and_then(|state| state.local_for_reg(reg))
            .is_some_and(|l| l.is_tdz)
    }

    #[inline]
    pub(super) fn is_script_tdz(&self, name: &str) -> bool {
        let Some(id) = self.names.lookup(name) else {
            return false;
        };
        self.is_script_tdz_id(id)
    }

    #[inline]
    pub(super) fn is_script_tdz_id(&self, id: NameId) -> bool {
        self.funcs
            .last()
            .is_some_and(|state| state.is_script && state.script_tdz.contains(&id))
    }

    #[inline]
    pub(super) fn is_script_non_deletable(&self, name: &str) -> bool {
        let Some(id) = self.names.lookup(name) else {
            return false;
        };
        self.funcs
            .first()
            .is_some_and(|state| state.is_script && state.script_non_deletable.contains(&id))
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
                if let Some(id) = f.name.filter(|&id| id != NameId::EMPTY)
                    && let Some(state) = self.funcs.last_mut()
                {
                    state.script_non_deletable.insert(id);
                }
            }
            Stmt::Class(c) if top_level => {
                if let Some(name) = c.name.as_deref().filter(|n| !n.is_empty()) {
                    let id = self.names.intern(name);
                    if let Some(state) = self.funcs.last_mut() {
                        state.script_non_deletable.insert(id);
                    }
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
            Stmt::For(f) => {
                if let Some(crate::ast::ForInit::Vars(crate::ast::VarKind::Var, decls)) = &f.init {
                    for (pat, _) in decls {
                        self.add_pattern_to_script_non_deletable(pat);
                    }
                }
                self.collect_script_non_deletable(&f.body, false);
            }
            Stmt::ForIn(fi) => {
                if matches!(fi.kind, Some(crate::ast::VarKind::Var)) {
                    self.add_pattern_to_script_non_deletable(&fi.pattern);
                }
                self.collect_script_non_deletable(&fi.body, false);
            }
            Stmt::ForOf(fo) => {
                if matches!(fo.kind, Some(crate::ast::VarKind::Var)) {
                    self.add_pattern_to_script_non_deletable(&fo.pattern);
                }
                self.collect_script_non_deletable(&fo.body, false);
            }
            Stmt::Switch(sw) => {
                for case in &sw.cases {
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
            crate::ast::Pattern::Ident(id) => {
                if let Some(state) = self.funcs.last_mut() {
                    state.script_non_deletable.insert(*id);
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
                        crate::ast::ObjectPatProp::Rest(id) => {
                            if let Some(state) = self.funcs.last_mut() {
                                state.script_non_deletable.insert(*id);
                            }
                        }
                    }
                }
            }
        }
    }

    pub(super) fn init_script_tdz_flags(&mut self) -> EcmaResult<()> {
        let ids: Vec<NameId> = match self.funcs.last() {
            Some(state) if state.is_script && !state.script_tdz.is_empty() => {
                state.script_tdz.iter().copied().collect()
            }
            _ => return Ok(()),
        };
        for id in ids {
            let flag_name = script_tdz_flag_name(self.names.resolve(id));
            let flag_reg = self.declare_local(&flag_name, false)?;
            let state = self.cur_mut()?;
            state.emit(OpCode::LoadBool {
                dst: flag_reg,
                val: false,
            });
            state.script_tdz_flags.insert(id, flag_reg);
        }
        Ok(())
    }

    pub(super) fn clear_script_tdz(&mut self, name: &str) {
        if let Some(id) = self.names.lookup(name) {
            self.clear_script_tdz_id(id);
        }
    }

    pub(super) fn clear_script_tdz_id(&mut self, id: NameId) {
        let flag_reg = if let Some(state) = self.funcs.last_mut() {
            state.script_tdz.remove(&id);
            if state.is_script
                && let Some(&flag_reg) = state.script_tdz_flags.get(&id)
            {
                state.emit(OpCode::LoadBool {
                    dst: flag_reg,
                    val: true,
                });
                Some(flag_reg)
            } else {
                None
            }
        } else {
            None
        };
        if let Some(reg) = flag_reg {
            let _ = self.emit_sync_local(reg);
        }
    }

    pub(super) fn is_enclosing_script_tdz(&self, name: &str) -> bool {
        if self.funcs.len() <= 1 {
            let Some(cur) = self.funcs.first() else {
                return false;
            };
            if cur.is_script || cur.prebound.is_empty() {
                return false;
            }
            let tdz_name = script_tdz_flag_name(name);
            return cur.prebound.iter().any(|c| c.name == tdz_name)
                && self.resolve_local_at(0, name).is_none();
        }
        let Some(id) = self.names.lookup(name) else {
            return false;
        };
        let Some(root) = self.funcs.first() else {
            return false;
        };
        if !root.is_script
            || !root.script_tdz.contains(&id)
            || !root.script_tdz_flags.contains_key(&id)
        {
            return false;
        }
        for idx in 0..self.funcs.len() {
            if self.resolve_local_at_id(idx, id).is_some() {
                return false;
            }
        }
        true
    }

    /// Resolves the script frame's TDZ flag for top-level lexical `name` from an inner function.
    pub(super) fn resolve_script_tdz_flag(&mut self, name: &str) -> Option<CtxRef> {
        if self.funcs.len() <= 1 {
            let cur = self.funcs.first()?;
            if cur.is_script || cur.prebound.is_empty() {
                return None;
            }
            let tdz_name = script_tdz_flag_name(name);
            if !cur.prebound.iter().any(|c| c.name == tdz_name) {
                return None;
            }
            return self.resolve_outer_binding(0, &tdz_name);
        }
        let id = self.names.lookup(name)?;
        self.funcs.first()?.script_tdz_flags.get(&id)?;
        let frame_idx = self.funcs.len() - 1;
        self.resolve_outer_binding(frame_idx, &script_tdz_flag_name(name))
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
                    if let Some(name) = class.name.as_deref().filter(|n| !n.is_empty()) {
                        let id = self.names.intern(name);
                        if let Some(state) = self.funcs.last_mut() {
                            state.script_tdz.insert(id);
                        }
                    }
                }
                Stmt::Export(exp) => {
                    if let crate::ast::ExportDecl::Decl(inner) = exp.as_ref() {
                        self.predeclare_script_tdz(std::slice::from_ref(inner.as_ref()));
                    }
                }
                _ => {}
            }
        }
    }

    fn add_pattern_to_script_tdz(&mut self, pattern: &crate::ast::Pattern) {
        match pattern {
            crate::ast::Pattern::Ident(id) => {
                if let Some(state) = self.funcs.last_mut() {
                    state.script_tdz.insert(*id);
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
                        crate::ast::ObjectPatProp::Rest(id) => {
                            if let Some(state) = self.funcs.last_mut() {
                                state.script_tdz.insert(*id);
                            }
                        }
                    }
                }
            }
        }
    }

    pub(super) fn clear_pattern_tdz(&mut self, pattern: &crate::ast::Pattern) {
        match pattern {
            crate::ast::Pattern::Ident(id) => {
                if self.funcs.last().is_some_and(|s| s.is_script) {
                    self.clear_script_tdz_id(*id);
                } else if let Some((reg, _)) = self.lookup_local_in_scope_id(*id) {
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
                        crate::ast::ObjectPatProp::Rest(id) => {
                            if self.funcs.last().is_some_and(|s| s.is_script) {
                                self.clear_script_tdz_id(*id);
                            } else if let Some((reg, _)) = self.lookup_local_in_scope_id(*id) {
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
            if let Some((depth, slot)) = self.local_ctx_loc(reg) {
                self.cur_mut()?.emit(OpCode::LoadCtx { dst, depth, slot });
            } else if reg != dst {
                self.cur_mut()?.emit(OpCode::Move { dst, src: reg });
            }
            return Ok(());
        }
        if let Some(b) = self.resolve_outer_binding(frame_idx, name) {
            return self.emit_load_ctx_ref(b, dst, name);
        }
        self.emit_throw_ref_error(
            "Must call super constructor in derived class before accessing 'this' or returning from derived constructor",
        )
    }

    pub(super) fn emit_write_derived_slot(&mut self, name: &str, src: u16) -> EcmaResult<()> {
        let frame_idx = self.funcs.len() - 1;
        if let Some((reg, _)) = self.resolve_local_at(frame_idx, name) {
            if let Some((depth, slot)) = self.local_ctx_loc(reg) {
                self.cur_mut()?.emit(OpCode::StoreCtx { depth, slot, src });
            } else if reg != src {
                self.cur_mut()?.emit(OpCode::Move { dst: reg, src });
            }
            return Ok(());
        }
        if let Some(b) = self.resolve_outer_binding(frame_idx, name) {
            return self.emit_store_ctx_ref(b, src, name);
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

    #[inline]
    pub(super) fn lookup_local_in_scope(&self, name: &str) -> Option<(u16, bool)> {
        let id = self.names.lookup(name)?;
        self.lookup_local_in_scope_id(id)
    }

    pub(super) fn lookup_local_in_scope_id(&self, id: NameId) -> Option<(u16, bool)> {
        let state = self.funcs.last()?;
        let depth = state.scope_depth;
        if state.is_script && depth == 0 {
            return None;
        }
        let scope = state.scopes.last()?;
        if let Some(map) = &scope.local_map {
            self.bump_steps(1);
            let &pos = map.get(&id)?;
            let local = state.locals.get(pos)?;
            return Some((local.reg, local.is_const));
        }
        for local in state.locals.get(scope.local_start..)?.iter().rev() {
            self.bump_steps(1);
            if local.name == id {
                return Some((local.reg, local.is_const));
            }
        }
        None
    }

    #[inline]
    pub(super) fn lookup_local_in_root_scope(&self, name: &str) -> Option<u16> {
        let id = self.names.lookup(name)?;
        self.lookup_local_in_root_scope_id(id)
    }

    pub(super) fn lookup_local_in_root_scope_id(&self, id: NameId) -> Option<u16> {
        let state = self.funcs.last()?;
        let scope = state.scopes.first()?;
        if let Some(map) = &scope.local_map {
            self.bump_steps(1);
            let &pos = map.get(&id)?;
            return state.locals.get(pos).map(|l| l.reg);
        }
        let end = state
            .scopes
            .get(1)
            .map_or(state.locals.len(), |s| s.local_start);
        for local in state.locals.get(..end)?.iter() {
            self.bump_steps(1);
            if local.name == id {
                return Some(local.reg);
            }
        }
        None
    }

    pub(super) fn is_local_at_depth_zero(&self, frame_idx: usize, name: &str) -> bool {
        let Some(id) = self.names.lookup(name) else {
            return false;
        };
        let Some(state) = self.funcs.get(frame_idx) else {
            return false;
        };
        let mut end = state.locals.len();
        for (depth, scope) in state.scopes.iter().enumerate().rev() {
            let start = scope.local_start;
            if let Some(map) = &scope.local_map {
                self.bump_steps(1);
                if map.contains_key(&id) {
                    return depth == 0;
                }
            } else {
                for pos in (start..end).rev() {
                    self.bump_steps(1);
                    if state.locals.get(pos).is_some_and(|l| l.name == id) {
                        return depth == 0;
                    }
                }
            }
            end = start;
        }
        false
    }

    /// Finds the innermost visible local named `name` in frame `frame_idx`.
    ///
    /// Top-level script bindings are globals, so depth-0 script locals are skipped
    /// except the compiler's script TDZ flags.
    fn find_local_pos(&self, frame_idx: usize, name: &str) -> Option<usize> {
        let id = self.names.lookup(name)?;
        self.find_local_pos_inner(frame_idx, id, name.starts_with(SCRIPT_TDZ_FLAG_PREFIX))
    }

    fn find_local_pos_id(&self, frame_idx: usize, id: NameId) -> Option<usize> {
        let is_tdz_flag = self.names.resolve(id).starts_with(SCRIPT_TDZ_FLAG_PREFIX);
        self.find_local_pos_inner(frame_idx, id, is_tdz_flag)
    }

    fn find_local_pos_inner(
        &self,
        frame_idx: usize,
        id: NameId,
        is_tdz_flag: bool,
    ) -> Option<usize> {
        let state = self.funcs.get(frame_idx)?;
        let mut end = state.locals.len();
        for (depth, scope) in state.scopes.iter().enumerate().rev() {
            if state.is_script && depth == 0 && !is_tdz_flag {
                break;
            }
            let start = scope.local_start;
            if let Some(map) = &scope.local_map {
                self.bump_steps(1);
                if let Some(&pos) = map.get(&id) {
                    return Some(pos);
                }
            } else {
                for pos in (start..end).rev() {
                    self.bump_steps(1);
                    if let Some(local) = state.locals.get(pos)
                        && local.name == id
                    {
                        return Some(pos);
                    }
                }
            }
            end = start;
        }
        None
    }

    #[inline]
    pub(super) fn resolve_local_at(&self, frame_idx: usize, name: &str) -> Option<(u16, bool)> {
        let pos = self.find_local_pos(frame_idx, name)?;
        let local = self.funcs.get(frame_idx)?.locals.get(pos)?;
        Some((local.reg, local.is_const))
    }

    #[inline]
    pub(super) fn resolve_local_at_id(&self, frame_idx: usize, id: NameId) -> Option<(u16, bool)> {
        let pos = self.find_local_pos_id(frame_idx, id)?;
        let local = self.funcs.get(frame_idx)?.locals.get(pos)?;
        Some((local.reg, local.is_const))
    }

    /// Resolves `name` in an enclosing function of frame `frame_idx` (or a lazy capture).
    ///
    /// A register binding found in an enclosing frame is recorded as captured, and that
    /// frame recompiles; the returned location is then a placeholder for the discarded pass.
    pub(super) fn resolve_outer_binding(&mut self, frame_idx: usize, name: &str) -> Option<CtxRef> {
        let depth = self.funcs.get(frame_idx)?.active_ctx_count();
        self.resolve_ctx_from(frame_idx.checked_sub(1), depth, name)
    }

    /// Resolves `name` for a closure created in frame `frame_idx`.
    ///
    /// The location is relative to the context the closure captures.
    pub(super) fn resolve_closure_capture(
        &mut self,
        frame_idx: usize,
        name: &str,
    ) -> Option<CtxRef> {
        self.resolve_ctx_from(Some(frame_idx), 0, name)
    }

    /// Walks frames `start..=0`, then the root frame's lazy captures, accumulating `depth`.
    fn resolve_ctx_from(
        &mut self,
        start: Option<usize>,
        mut depth: u32,
        name: &str,
    ) -> Option<CtxRef> {
        let mut next = start;
        while let Some(j) = next {
            if let Some(pos) = self.find_local_pos(j, name) {
                let state = self.funcs.get_mut(j)?;
                let local = state.locals.get(pos)?;
                let (is_const, tdz, decl_id, local_depth) =
                    (local.is_const, local.lexical, local.decl_id, local.depth);
                let strict_only_const = local.is_strict_only_const;
                let with_level = state.local_with_level(local, &self.names);
                let Some(slot) = local.ctx_slot else {
                    state.discovered_captures.insert(decl_id);
                    return Some(CtxRef {
                        depth: 0,
                        slot: 0,
                        is_const,
                        tdz,
                        strict_only_const,
                        with_level,
                    });
                };
                depth += state.ctx_scopes_above(local_depth);
                return Some(CtxRef {
                    depth: u16::try_from(depth).ok()?,
                    slot,
                    is_const,
                    tdz,
                    strict_only_const,
                    with_level,
                });
            }
            depth += self.funcs.get(j)?.active_ctx_count();
            next = j.checked_sub(1);
        }
        let cap = self
            .funcs
            .first()?
            .prebound
            .iter()
            .find(|c| c.name == name)?;
        Some(CtxRef {
            depth: u16::try_from(depth + u32::from(cap.depth)).ok()?,
            slot: cap.slot,
            is_const: cap.is_const,
            tdz: cap.tdz,
            strict_only_const: cap.strict_only_const,
            with_level: cap.with_level,
        })
    }

    pub(super) fn alloc_temp(&mut self) -> EcmaResult<u16> {
        self.cur_mut()?.alloc_reg()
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
            Stmt::Expr(Expr::String(s), _) => {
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
            crate::ast::ExportDecl::Default(e) => expr_has_await(e),
            crate::ast::ExportDecl::Decl(s) => stmt_has_await(s),
            crate::ast::ExportDecl::Named { .. } | crate::ast::ExportDecl::All { .. } => false,
        },
    }
}

fn expr_has_await(expr: &Expr) -> bool {
    expr.any_along_spine(node_has_await)
}

/// Checks one node of a chain, without its chain child.
fn node_has_await(expr: &Expr) -> bool {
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
            crate::ast::ArrayElem::Value(x) | crate::ast::ArrayElem::Spread(x, _) => {
                expr_has_await(x)
            }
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
            crate::ast::CallArg::Value(x) | crate::ast::CallArg::Spread(x) => expr_has_await(x),
        }),
        Expr::Yield { arg, .. } => arg.as_deref().is_some_and(expr_has_await),
        Expr::DynamicImport {
            spec: e, options, ..
        } => expr_has_await(e) || options.as_deref().is_some_and(expr_has_await),
    }
}

pub(super) fn pattern_binds_name(
    pattern: &crate::ast::Pattern,
    name: &str,
    names: &NameTable,
) -> bool {
    let Some(id) = names.lookup(name) else {
        return false;
    };
    pattern_binds_id(pattern, id)
}

pub(super) fn pattern_binds_id(pattern: &crate::ast::Pattern, id: NameId) -> bool {
    match pattern {
        crate::ast::Pattern::Ident(n) => *n == id,
        crate::ast::Pattern::Array(elems) => elems
            .iter()
            .any(|e| e.pattern.as_ref().is_some_and(|p| pattern_binds_id(p, id))),
        crate::ast::Pattern::Object(props) => props.iter().any(|p| match p {
            crate::ast::ObjectPatProp::Key { pattern, .. } => pattern_binds_id(pattern, id),
            crate::ast::ObjectPatProp::Rest(n) => *n == id,
        }),
    }
}

pub(super) fn stmts_mention_ident(stmts: &[Stmt], name: &str, names: &NameTable) -> bool {
    let Some(id) = names.lookup(name) else {
        return false;
    };
    stmts_mention_ident_mode(stmts, id, id != NameId::ARGUMENTS)
}

fn stmts_mention_ident_mode(stmts: &[Stmt], id: NameId, include_non_arrow: bool) -> bool {
    stmts
        .iter()
        .any(|s| stmt_mentions_ident_mode(s, id, include_non_arrow))
}

/// Returns `true` if `arguments` escapes or cannot be safely lowered to frame-arg opcodes.
///
/// Only returns `false` when:
/// - `has_eval` is `false`
/// - Every parameter is a simple identifier with no default and no rest
/// - `"arguments"` is not shadowed by any parameter or body binding
/// - No parameter is mutated anywhere in `body` (preserves both sloppy-mode mapped
///   aliasing and strict-mode unmapped argument immutability)
/// - No inner function/arrow/class captures `"arguments"`
/// - Every reference to `"arguments"` in `body` is strictly one of:
///   - `arguments.length` (read-only)
///   - `arguments[idx]` (read-only)
///   - `callee.apply(thisArg, arguments)` (2-arg method call, non-optional, non-spread)
pub(super) fn arguments_escapes(
    params: &[crate::ast::Param],
    body: &[Stmt],
    _is_strict: bool,
    has_eval: bool,
    names: &NameTable,
) -> bool {
    if has_eval {
        return true;
    }
    let mut param_ids: HashSet<NameId> = HashSet::new();
    for p in params {
        if p.default.is_some() || p.is_rest {
            return true;
        }
        match &p.pattern {
            crate::ast::Pattern::Ident(id) => {
                if *id == NameId::ARGUMENTS {
                    return true;
                }
                param_ids.insert(*id);
            }
            _ => return true,
        }
    }
    if stmts_bind_name(body, NameId::ARGUMENTS, names) {
        return true;
    }
    if !param_ids.is_empty() && stmts_mutate_any(body, &param_ids) {
        return true;
    }
    stmts_escape_arguments(body, names)
}

fn stmts_bind_name(stmts: &[Stmt], id: NameId, names: &NameTable) -> bool {
    stmts.iter().any(|s| stmt_binds_name(s, id, names))
}

fn stmt_binds_name(stmt: &Stmt, id: NameId, names: &NameTable) -> bool {
    match stmt {
        Stmt::Empty
        | Stmt::Break(_)
        | Stmt::Continue(_)
        | Stmt::Import(_)
        | Stmt::Expr(..)
        | Stmt::Throw(_)
        | Stmt::Return(..) => false,
        Stmt::VarDecl { pattern, .. } => pattern_binds_id(pattern, id),
        Stmt::VarDeclList(ss) | Stmt::Block(ss) => stmts_bind_name(ss, id, names),
        Stmt::Function(f) => f.name == Some(id),
        Stmt::Class(c) => c.name.as_deref() == Some(names.resolve(id)),
        Stmt::Labeled { body, .. } => stmt_binds_name(body, id, names),
        Stmt::If {
            then_branch,
            else_branch,
            ..
        } => {
            stmt_binds_name(then_branch, id, names)
                || else_branch
                    .as_deref()
                    .is_some_and(|s| stmt_binds_name(s, id, names))
        }
        Stmt::Switch(sw) => sw.cases.iter().any(|c| stmts_bind_name(&c.body, id, names)),
        Stmt::While { body, .. } | Stmt::DoWhile { body, .. } | Stmt::With { body, .. } => {
            stmt_binds_name(body, id, names)
        }
        Stmt::For(f) => {
            let init_binds = match &f.init {
                Some(crate::ast::ForInit::Vars(_, decls)) => {
                    decls.iter().any(|(p, _)| pattern_binds_id(p, id))
                }
                Some(crate::ast::ForInit::Expr(_)) | None => false,
            };
            init_binds || stmt_binds_name(&f.body, id, names)
        }
        Stmt::ForOf(fo) => {
            pattern_binds_id(&fo.pattern, id) || stmt_binds_name(&fo.body, id, names)
        }
        Stmt::ForIn(fi) => {
            pattern_binds_id(&fi.pattern, id) || stmt_binds_name(&fi.body, id, names)
        }
        Stmt::Try(t) => {
            stmts_bind_name(&t.block, id, names)
                || t.catch_param.as_deref() == Some(names.resolve(id))
                || t.catch_body
                    .as_deref()
                    .is_some_and(|ss| stmts_bind_name(ss, id, names))
                || t.finally_body
                    .as_deref()
                    .is_some_and(|ss| stmts_bind_name(ss, id, names))
        }
        Stmt::Export(ex) => match ex.as_ref() {
            crate::ast::ExportDecl::Decl(s) => stmt_binds_name(s, id, names),
            crate::ast::ExportDecl::Default(_)
            | crate::ast::ExportDecl::Named { .. }
            | crate::ast::ExportDecl::All { .. } => false,
        },
    }
}

fn stmts_mutate_any(stmts: &[Stmt], names: &HashSet<NameId>) -> bool {
    stmts.iter().any(|s| stmt_mutates_any(s, names))
}

fn params_mutate_any(params: &[crate::ast::Param], names: &HashSet<NameId>) -> bool {
    params.iter().any(|p| {
        pattern_mutates_any(&p.pattern, names)
            || p.default
                .as_ref()
                .is_some_and(|e| expr_mutates_any(e, names))
    })
}

fn pattern_mutates_any(pattern: &Pattern, names: &HashSet<NameId>) -> bool {
    match pattern {
        Pattern::Ident(_) => false,
        Pattern::Array(elems) => elems.iter().any(|e| {
            e.pattern
                .as_ref()
                .is_some_and(|p| pattern_mutates_any(p, names))
                || e.default
                    .as_ref()
                    .is_some_and(|x| expr_mutates_any(x, names))
        }),
        Pattern::Object(props) => props.iter().any(|p| match p {
            crate::ast::ObjectPatProp::Key {
                key,
                computed,
                pattern,
                default,
                ..
            } => {
                (*computed && expr_mutates_any(key, names))
                    || pattern_mutates_any(pattern, names)
                    || default.as_ref().is_some_and(|x| expr_mutates_any(x, names))
            }
            crate::ast::ObjectPatProp::Rest(_) => false,
        }),
    }
}

fn class_mutates_any(c: &crate::ast::ClassDecl, names: &HashSet<NameId>) -> bool {
    c.super_class
        .as_deref()
        .is_some_and(|e| expr_mutates_any(e, names))
        || c.methods.iter().any(|m| {
            m.computed_key
                .as_ref()
                .is_some_and(|e| expr_mutates_any(e, names))
                || params_mutate_any(&m.func.params, names)
                || stmts_mutate_any(&m.func.body, names)
        })
        || c.fields.iter().any(|f| {
            f.computed_key
                .as_ref()
                .is_some_and(|e| expr_mutates_any(e, names))
                || f.init.as_ref().is_some_and(|e| expr_mutates_any(e, names))
        })
        || c.static_blocks.iter().any(|b| stmts_mutate_any(b, names))
}

/// Returns `true` if binding `pattern` writes a function-level variable in `names`.
///
/// `var` shares its binding with a parameter of the same name; `let` and `const` do not.
fn var_binds_any(kind: Option<VarKind>, pattern: &Pattern, names: &HashSet<NameId>) -> bool {
    matches!(kind, None | Some(VarKind::Var))
        && names.iter().any(|&id| pattern_binds_id(pattern, id))
}

fn stmt_mutates_any(stmt: &Stmt, names: &HashSet<NameId>) -> bool {
    match stmt {
        Stmt::Empty | Stmt::Break(_) | Stmt::Continue(_) | Stmt::Import(_) => false,
        Stmt::Expr(e, _) | Stmt::Throw(e) => expr_mutates_any(e, names),
        Stmt::Return(opt, _) => opt.as_ref().is_some_and(|e| expr_mutates_any(e, names)),
        Stmt::Block(ss) | Stmt::VarDeclList(ss) => stmts_mutate_any(ss, names),
        Stmt::VarDecl {
            kind,
            pattern,
            init,
            ..
        } => {
            pattern_mutates_any(pattern, names)
                || init.as_deref().is_some_and(|e| {
                    var_binds_any(Some(*kind), pattern, names) || expr_mutates_any(e, names)
                })
        }
        Stmt::Function(f) => {
            f.name.is_some_and(|id| names.contains(&id))
                || params_mutate_any(&f.params, names)
                || stmts_mutate_any(&f.body, names)
                || f.preparsed
                    .as_ref()
                    .is_some_and(|p| p.free_idents.iter().any(|id| names.contains(id)))
        }
        Stmt::Class(c) => class_mutates_any(c, names),
        Stmt::Labeled { body, .. } => stmt_mutates_any(body, names),
        Stmt::If {
            cond,
            then_branch,
            else_branch,
        } => {
            expr_mutates_any(cond, names)
                || stmt_mutates_any(then_branch, names)
                || else_branch
                    .as_deref()
                    .is_some_and(|s| stmt_mutates_any(s, names))
        }
        Stmt::Switch(sw) => {
            expr_mutates_any(&sw.discr, names)
                || sw.cases.iter().any(|c| {
                    c.test.as_ref().is_some_and(|e| expr_mutates_any(e, names))
                        || stmts_mutate_any(&c.body, names)
                })
        }
        Stmt::While { cond, body } | Stmt::DoWhile { body, cond } => {
            expr_mutates_any(cond, names) || stmt_mutates_any(body, names)
        }
        Stmt::For(f) => {
            let init_mut = match &f.init {
                Some(crate::ast::ForInit::Vars(kind, decls)) => decls.iter().any(|(p, e)| {
                    pattern_mutates_any(p, names)
                        || e.as_ref().is_some_and(|expr| {
                            var_binds_any(Some(*kind), p, names) || expr_mutates_any(expr, names)
                        })
                }),
                Some(crate::ast::ForInit::Expr(e)) => expr_mutates_any(e, names),
                None => false,
            };
            init_mut
                || f.cond.as_ref().is_some_and(|e| expr_mutates_any(e, names))
                || f.update
                    .as_ref()
                    .is_some_and(|e| expr_mutates_any(e, names))
                || stmt_mutates_any(&f.body, names)
        }
        Stmt::ForOf(fo) => {
            var_binds_any(fo.kind, &fo.pattern, names)
                || pattern_mutates_any(&fo.pattern, names)
                || expr_mutates_any(&fo.iterable, names)
                || stmt_mutates_any(&fo.body, names)
        }
        Stmt::ForIn(fi) => {
            var_binds_any(fi.kind, &fi.pattern, names)
                || pattern_mutates_any(&fi.pattern, names)
                || expr_mutates_any(&fi.object, names)
                || stmt_mutates_any(&fi.body, names)
        }
        Stmt::Try(t) => {
            stmts_mutate_any(&t.block, names)
                || t.catch_body
                    .as_deref()
                    .is_some_and(|ss| stmts_mutate_any(ss, names))
                || t.finally_body
                    .as_deref()
                    .is_some_and(|ss| stmts_mutate_any(ss, names))
        }
        Stmt::With { object, body } => {
            expr_mutates_any(object, names) || stmt_mutates_any(body, names)
        }
        Stmt::Export(ex) => match ex.as_ref() {
            crate::ast::ExportDecl::Default(e) => expr_mutates_any(e, names),
            crate::ast::ExportDecl::Decl(s) => stmt_mutates_any(s, names),
            crate::ast::ExportDecl::Named { .. } | crate::ast::ExportDecl::All { .. } => false,
        },
    }
}

fn target_mutates_any(expr: &Expr, names: &HashSet<NameId>) -> bool {
    match expr {
        Expr::Ident(id) => names.contains(id),
        Expr::Array(elems) => elems.iter().any(|e| match e {
            crate::ast::ArrayElem::Value(x) | crate::ast::ArrayElem::Spread(x, _) => {
                target_mutates_any(x, names)
            }
            crate::ast::ArrayElem::Hole => false,
        }),
        Expr::Object(props) => props.iter().any(|p| match p {
            crate::ast::ObjectProp::KeyValue {
                key,
                value,
                computed,
                ..
            } => (*computed && expr_mutates_any(key, names)) || target_mutates_any(value, names),
            crate::ast::ObjectProp::Spread(x) => target_mutates_any(x, names),
            crate::ast::ObjectProp::Accessor { .. } => false,
        }),
        Expr::Assign { target, value, .. } => {
            target_mutates_any(target, names) || expr_mutates_any(value, names)
        }
        _ => expr_mutates_any(expr, names),
    }
}

fn expr_mutates_any(expr: &Expr, names: &HashSet<NameId>) -> bool {
    match expr {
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
        Expr::Assign { target, value, .. } => {
            target_mutates_any(target, names) || expr_mutates_any(value, names)
        }
        Expr::Update { target, .. } => target_mutates_any(target, names),
        Expr::Function(f) => {
            params_mutate_any(&f.params, names)
                || stmts_mutate_any(&f.body, names)
                || f.preparsed
                    .as_ref()
                    .is_some_and(|p| p.free_idents.iter().any(|id| names.contains(id)))
        }
        Expr::Class(c) => class_mutates_any(c, names),
        Expr::Array(elems) => elems.iter().any(|e| match e {
            crate::ast::ArrayElem::Value(x) | crate::ast::ArrayElem::Spread(x, _) => {
                expr_mutates_any(x, names)
            }
            crate::ast::ArrayElem::Hole => false,
        }),
        Expr::Object(props) => props.iter().any(|p| match p {
            crate::ast::ObjectProp::KeyValue {
                key,
                value,
                computed,
                ..
            } => (*computed && expr_mutates_any(key, names)) || expr_mutates_any(value, names),
            crate::ast::ObjectProp::Accessor {
                key,
                computed,
                func,
                ..
            } => {
                (*computed && expr_mutates_any(key, names))
                    || params_mutate_any(&func.params, names)
                    || stmts_mutate_any(&func.body, names)
            }
            crate::ast::ObjectProp::Spread(x) => expr_mutates_any(x, names),
        }),
        Expr::Template(tpl) => tpl.exprs.iter().any(|e| expr_mutates_any(e, names)),
        Expr::Sequence(exprs) => exprs.iter().any(|e| expr_mutates_any(e, names)),
        Expr::Unary { arg, .. } => expr_mutates_any(arg, names),
        Expr::Binary { left, right, .. } => {
            expr_mutates_any(left, names) || expr_mutates_any(right, names)
        }
        Expr::HasPrivate { object, .. } => expr_mutates_any(object, names),
        Expr::Conditional {
            cond,
            then_expr,
            else_expr,
        } => {
            expr_mutates_any(cond, names)
                || expr_mutates_any(then_expr, names)
                || expr_mutates_any(else_expr, names)
        }
        Expr::OptionalChain(inner) => expr_mutates_any(inner, names),
        Expr::Member { object, .. } => expr_mutates_any(object, names),
        Expr::Index { object, index, .. } => {
            expr_mutates_any(object, names) || expr_mutates_any(index, names)
        }
        Expr::Call { callee, args, .. } | Expr::New { callee, args, .. } => {
            expr_mutates_any(callee, names)
                || args.iter().any(|a| match a {
                    crate::ast::CallArg::Value(x) | crate::ast::CallArg::Spread(x) => {
                        expr_mutates_any(x, names)
                    }
                })
        }
        Expr::Yield { arg, .. } => arg.as_deref().is_some_and(|e| expr_mutates_any(e, names)),
        Expr::Await { arg: e, .. } => expr_mutates_any(e, names),
        Expr::DynamicImport { spec, options, .. } => {
            expr_mutates_any(spec, names)
                || options
                    .as_deref()
                    .is_some_and(|o| expr_mutates_any(o, names))
        }
    }
}

fn stmts_escape_arguments(stmts: &[Stmt], names: &NameTable) -> bool {
    stmts.iter().any(|s| stmt_escapes_arguments(s, names))
}

fn pattern_escapes_arguments(pattern: &Pattern, names: &NameTable) -> bool {
    match pattern {
        Pattern::Ident(_) => false,
        Pattern::Array(elems) => elems.iter().any(|e| {
            e.pattern
                .as_ref()
                .is_some_and(|p| pattern_escapes_arguments(p, names))
                || e.default
                    .as_ref()
                    .is_some_and(|x| expr_escapes_arguments(x, names))
        }),
        Pattern::Object(props) => props.iter().any(|p| match p {
            crate::ast::ObjectPatProp::Key {
                key,
                computed,
                pattern,
                default,
                ..
            } => {
                (*computed && expr_escapes_arguments(key, names))
                    || pattern_escapes_arguments(pattern, names)
                    || default
                        .as_ref()
                        .is_some_and(|x| expr_escapes_arguments(x, names))
            }
            crate::ast::ObjectPatProp::Rest(_) => false,
        }),
    }
}

fn stmt_escapes_arguments(stmt: &Stmt, names: &NameTable) -> bool {
    match stmt {
        Stmt::Empty | Stmt::Break(_) | Stmt::Continue(_) | Stmt::Import(_) => false,
        Stmt::With { .. } => true,
        Stmt::Function(_) => false,
        Stmt::Class(c) => {
            c.super_class
                .as_deref()
                .is_some_and(|e| expr_escapes_arguments(e, names))
                || c.methods.iter().any(|m| {
                    m.computed_key
                        .as_ref()
                        .is_some_and(|e| expr_escapes_arguments(e, names))
                })
                || c.fields.iter().any(|f| {
                    f.computed_key
                        .as_ref()
                        .is_some_and(|e| expr_escapes_arguments(e, names))
                })
        }
        Stmt::Expr(e, _) | Stmt::Throw(e) => expr_escapes_arguments(e, names),
        Stmt::Return(opt, _) => opt
            .as_ref()
            .is_some_and(|e| expr_escapes_arguments(e, names)),
        Stmt::Block(ss) | Stmt::VarDeclList(ss) => stmts_escape_arguments(ss, names),
        Stmt::VarDecl { pattern, init, .. } => {
            pattern_escapes_arguments(pattern, names)
                || init
                    .as_deref()
                    .is_some_and(|e| expr_escapes_arguments(e, names))
        }
        Stmt::Labeled { body, .. } => stmt_escapes_arguments(body, names),
        Stmt::Switch(sw) => {
            expr_escapes_arguments(&sw.discr, names)
                || sw.cases.iter().any(|c| {
                    c.test
                        .as_ref()
                        .is_some_and(|e| expr_escapes_arguments(e, names))
                        || stmts_escape_arguments(&c.body, names)
                })
        }
        Stmt::If {
            cond,
            then_branch,
            else_branch,
        } => {
            expr_escapes_arguments(cond, names)
                || stmt_escapes_arguments(then_branch, names)
                || else_branch
                    .as_deref()
                    .is_some_and(|s| stmt_escapes_arguments(s, names))
        }
        Stmt::While { cond, body } | Stmt::DoWhile { body, cond } => {
            expr_escapes_arguments(cond, names) || stmt_escapes_arguments(body, names)
        }
        Stmt::For(f) => {
            let init_esc = match &f.init {
                Some(crate::ast::ForInit::Vars(_, decls)) => decls.iter().any(|(p, e)| {
                    pattern_escapes_arguments(p, names)
                        || e.as_ref().is_some_and(|x| expr_escapes_arguments(x, names))
                }),
                Some(crate::ast::ForInit::Expr(e)) => expr_escapes_arguments(e, names),
                None => false,
            };
            init_esc
                || f.cond
                    .as_ref()
                    .is_some_and(|e| expr_escapes_arguments(e, names))
                || f.update
                    .as_ref()
                    .is_some_and(|e| expr_escapes_arguments(e, names))
                || stmt_escapes_arguments(&f.body, names)
        }
        Stmt::ForOf(fo) => {
            pattern_escapes_arguments(&fo.pattern, names)
                || expr_escapes_arguments(&fo.iterable, names)
                || stmt_escapes_arguments(&fo.body, names)
        }
        Stmt::ForIn(fi) => {
            pattern_escapes_arguments(&fi.pattern, names)
                || expr_escapes_arguments(&fi.object, names)
                || stmt_escapes_arguments(&fi.body, names)
        }
        Stmt::Try(t) => {
            stmts_escape_arguments(&t.block, names)
                || t.catch_body
                    .as_deref()
                    .is_some_and(|ss| stmts_escape_arguments(ss, names))
                || t.finally_body
                    .as_deref()
                    .is_some_and(|ss| stmts_escape_arguments(ss, names))
        }
        Stmt::Export(ex) => match ex.as_ref() {
            crate::ast::ExportDecl::Default(e) => expr_escapes_arguments(e, names),
            crate::ast::ExportDecl::Decl(s) => stmt_escapes_arguments(s, names),
            crate::ast::ExportDecl::Named { .. } | crate::ast::ExportDecl::All { .. } => false,
        },
    }
}

fn is_arguments_ident(expr: &Expr) -> bool {
    matches!(expr, Expr::Ident(id) if *id == NameId::ARGUMENTS)
}

/// Matches `[].slice.call(arguments[, start[, end]])` (non-optional, `<= 2` extra value args).
///
/// Returns the extra slice argument slice (`0..=2` items) when matched.
pub(super) fn match_slice_call_arguments<'a>(
    callee: &Expr,
    args: &'a [crate::ast::CallArg],
    optional: bool,
    names: &NameTable,
) -> Option<&'a [crate::ast::CallArg]> {
    if optional || args.is_empty() || args.len() > 3 {
        return None;
    }
    let Expr::Member {
        object: slice_expr,
        property: call_prop,
        optional: false,
        ..
    } = callee
    else {
        return None;
    };
    if names.resolve(*call_prop) != "call" {
        return None;
    }
    let Expr::Member {
        object: arr_expr,
        property: slice_prop,
        optional: false,
        ..
    } = slice_expr.as_ref()
    else {
        return None;
    };
    if names.resolve(*slice_prop) != "slice" {
        return None;
    }
    if !matches!(arr_expr.as_ref(), Expr::Array(elems) if elems.is_empty()) {
        return None;
    }
    if !matches!(&args[0], crate::ast::CallArg::Value(arg0) if is_arguments_ident(arg0)) {
        return None;
    }
    let is_pure_slice_arg = |a: &crate::ast::CallArg| match a {
        crate::ast::CallArg::Value(
            Expr::Number(_) | Expr::String(_) | Expr::Bool(_) | Expr::Null,
        ) => true,
        crate::ast::CallArg::Value(Expr::Unary { op, arg, .. }) => {
            matches!(op, crate::ast::UnaryOp::Neg | crate::ast::UnaryOp::Pos)
                && matches!(arg.as_ref(), Expr::Number(_))
        }
        _ => false,
    };
    if !args[1..].iter().all(is_pure_slice_arg) {
        return None;
    }
    Some(&args[1..])
}

/// Returns the rest parameter name when a function only forwards `...r` as the sole spread
/// argument in non-optional `callee(...r)` calls, with no fixed params, defaults, `eval`,
/// `with`, or `arguments` references.
pub(super) fn rest_forward_name<'a>(
    params: &[crate::ast::Param],
    body: &[Stmt],
    has_eval: bool,
    names: &'a NameTable,
) -> Option<&'a str> {
    if has_eval || params.len() != 1 {
        return None;
    }
    let p = &params[0];
    if !p.is_rest || p.default.is_some() {
        return None;
    }
    let Pattern::Ident(id) = p.pattern else {
        return None;
    };
    if id == NameId::ARGUMENTS {
        return None;
    }
    if stmts_mention_ident_mode(body, NameId::ARGUMENTS, false) {
        return None;
    }
    if stmts_bind_name(body, id, names) {
        return None;
    }
    let mut name_set = HashSet::new();
    name_set.insert(id);
    if stmts_mutate_any(body, &name_set) {
        return None;
    }
    if stmts_have_with(body) || stmts_escape_rest_forward(body, id, names) {
        return None;
    }
    Some(names.resolve(id))
}

fn stmts_have_with(stmts: &[Stmt]) -> bool {
    stmts.iter().any(stmt_has_with)
}

fn stmt_has_with(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::With { .. } => true,
        Stmt::Empty
        | Stmt::Expr(..)
        | Stmt::VarDecl { .. }
        | Stmt::Function(_)
        | Stmt::Class(_)
        | Stmt::Return(..)
        | Stmt::Throw(_)
        | Stmt::Break(_)
        | Stmt::Continue(_)
        | Stmt::Import(_) => false,
        Stmt::Block(ss) | Stmt::VarDeclList(ss) => stmts_have_with(ss),
        Stmt::Labeled { body, .. } | Stmt::While { body, .. } | Stmt::DoWhile { body, .. } => {
            stmt_has_with(body)
        }
        Stmt::For(f) => stmt_has_with(&f.body),
        Stmt::ForOf(fo) => stmt_has_with(&fo.body),
        Stmt::ForIn(fi) => stmt_has_with(&fi.body),
        Stmt::If {
            then_branch,
            else_branch,
            ..
        } => stmt_has_with(then_branch) || else_branch.as_deref().is_some_and(stmt_has_with),
        Stmt::Switch(sw) => sw.cases.iter().any(|c| stmts_have_with(&c.body)),
        Stmt::Try(t) => {
            stmts_have_with(&t.block)
                || t.catch_body.as_deref().is_some_and(stmts_have_with)
                || t.finally_body.as_deref().is_some_and(stmts_have_with)
        }
        Stmt::Export(ex) => match ex.as_ref() {
            crate::ast::ExportDecl::Decl(s) => stmt_has_with(s),
            crate::ast::ExportDecl::Default(_)
            | crate::ast::ExportDecl::Named { .. }
            | crate::ast::ExportDecl::All { .. } => false,
        },
    }
}

fn stmts_escape_rest_forward(stmts: &[Stmt], id: NameId, names: &NameTable) -> bool {
    stmts
        .iter()
        .any(|s| stmt_escapes_rest_forward(s, id, names))
}

fn stmt_escapes_rest_forward(stmt: &Stmt, id: NameId, names: &NameTable) -> bool {
    match stmt {
        Stmt::Empty | Stmt::Break(_) | Stmt::Continue(_) | Stmt::Import(_) => false,
        Stmt::Function(f) => {
            params_mention_ident_mode(&f.params, id, true)
                || stmts_mention_ident_mode(&f.body, id, true)
                || f.preparsed
                    .as_ref()
                    .is_some_and(|p| p.free_idents.contains(&id))
        }
        Stmt::Class(c) => class_mentions_ident_mode(c, id, true),
        Stmt::With { object, body } => {
            expr_mentions_ident_mode(object, id, true) || stmt_mentions_ident_mode(body, id, true)
        }
        Stmt::Expr(e, _) | Stmt::Throw(e) => expr_escapes_rest_forward(e, id, names),
        Stmt::Return(opt, _) => opt
            .as_ref()
            .is_some_and(|e| expr_escapes_rest_forward(e, id, names)),
        Stmt::Block(ss) | Stmt::VarDeclList(ss) => stmts_escape_rest_forward(ss, id, names),
        Stmt::VarDecl { pattern, init, .. } => {
            pattern_mentions_ident_mode(pattern, id, true)
                || init
                    .as_deref()
                    .is_some_and(|e| expr_escapes_rest_forward(e, id, names))
        }
        Stmt::Labeled { body, .. } => stmt_escapes_rest_forward(body, id, names),
        Stmt::Switch(sw) => {
            expr_escapes_rest_forward(&sw.discr, id, names)
                || sw.cases.iter().any(|c| {
                    c.test
                        .as_ref()
                        .is_some_and(|e| expr_escapes_rest_forward(e, id, names))
                        || stmts_escape_rest_forward(&c.body, id, names)
                })
        }
        Stmt::If {
            cond,
            then_branch,
            else_branch,
        } => {
            expr_escapes_rest_forward(cond, id, names)
                || stmt_escapes_rest_forward(then_branch, id, names)
                || else_branch
                    .as_deref()
                    .is_some_and(|s| stmt_escapes_rest_forward(s, id, names))
        }
        Stmt::While { cond, body } | Stmt::DoWhile { body, cond } => {
            expr_escapes_rest_forward(cond, id, names) || stmt_escapes_rest_forward(body, id, names)
        }
        Stmt::For(f) => {
            let init_esc = match &f.init {
                Some(crate::ast::ForInit::Vars(_, decls)) => decls.iter().any(|(p, e)| {
                    pattern_mentions_ident_mode(p, id, true)
                        || e.as_ref()
                            .is_some_and(|x| expr_escapes_rest_forward(x, id, names))
                }),
                Some(crate::ast::ForInit::Expr(e)) => expr_escapes_rest_forward(e, id, names),
                None => false,
            };
            init_esc
                || f.cond
                    .as_ref()
                    .is_some_and(|e| expr_escapes_rest_forward(e, id, names))
                || f.update
                    .as_ref()
                    .is_some_and(|e| expr_escapes_rest_forward(e, id, names))
                || stmt_escapes_rest_forward(&f.body, id, names)
        }
        Stmt::ForOf(fo) => {
            pattern_mentions_ident_mode(&fo.pattern, id, true)
                || expr_escapes_rest_forward(&fo.iterable, id, names)
                || stmt_escapes_rest_forward(&fo.body, id, names)
        }
        Stmt::ForIn(fi) => {
            pattern_mentions_ident_mode(&fi.pattern, id, true)
                || expr_escapes_rest_forward(&fi.object, id, names)
                || stmt_escapes_rest_forward(&fi.body, id, names)
        }
        Stmt::Try(t) => {
            stmts_escape_rest_forward(&t.block, id, names)
                || t.catch_body
                    .as_deref()
                    .is_some_and(|ss| stmts_escape_rest_forward(ss, id, names))
                || t.finally_body
                    .as_deref()
                    .is_some_and(|ss| stmts_escape_rest_forward(ss, id, names))
        }
        Stmt::Export(ex) => match ex.as_ref() {
            crate::ast::ExportDecl::Default(e) => expr_escapes_rest_forward(e, id, names),
            crate::ast::ExportDecl::Decl(s) => stmt_escapes_rest_forward(s, id, names),
            crate::ast::ExportDecl::Named { .. } | crate::ast::ExportDecl::All { .. } => false,
        },
    }
}

fn expr_escapes_rest_forward(expr: &Expr, id: NameId, names: &NameTable) -> bool {
    match expr {
        Expr::Call {
            callee,
            args,
            optional: false,
            ..
        } if args.len() == 1
            && matches!(&args[0], crate::ast::CallArg::Spread(Expr::Ident(r)) if *r == id)
            && !matches!(callee.as_ref(), Expr::Super)
            && !matches!(
                callee.as_ref(),
                Expr::Member {
                    property,
                    ..
                } if names.resolve(*property).starts_with('#')
            )
            && !matches!(
                callee.as_ref(),
                Expr::Member { object, .. } | Expr::Index { object, .. }
                    if matches!(object.as_ref(), Expr::Super)
            ) =>
        {
            expr_mentions_ident_mode(callee, id, true)
        }
        _ => expr_mentions_ident_mode(expr, id, true),
    }
}

fn expr_escapes_arguments(expr: &Expr, names: &NameTable) -> bool {
    match expr {
        // Any bare `arguments` reference escapes.
        Expr::Ident(id) => *id == NameId::ARGUMENTS,
        // Allowed form (a): read-only `arguments.length`.
        Expr::Member {
            object,
            property,
            optional: false,
            ..
        } if is_arguments_ident(object) && *property == NameId::LENGTH => false,
        // Allowed form (b): read-only `arguments[idx]`.
        Expr::Index {
            object,
            index,
            optional: false,
            ..
        } if is_arguments_ident(object) => expr_escapes_arguments(index, names),
        // Calling a computed property of `arguments` (e.g. `arguments[Symbol.iterator]()`)
        // passes `arguments` as `this`, so it escapes.
        // Allowed form (c): `callee.apply(thisArg, arguments)`.
        Expr::Call {
            callee,
            args,
            optional,
            ..
        } => {
            if matches!(
                callee.as_ref(),
                Expr::Index { object, .. } if is_arguments_ident(object)
            ) {
                return true;
            }
            if !optional
                && args.len() == 2
                && let (
                    Expr::Member {
                        object,
                        property,
                        optional: false,
                        ..
                    },
                    crate::ast::CallArg::Value(this_arg),
                    crate::ast::CallArg::Value(second_arg),
                ) = (callee.as_ref(), &args[0], &args[1])
                && names.resolve(*property) == "apply"
                && is_arguments_ident(second_arg)
            {
                return expr_escapes_arguments(object, names)
                    || expr_escapes_arguments(this_arg, names);
            }
            if let Some(extra) = match_slice_call_arguments(callee, args, *optional, names) {
                return extra.iter().any(|a| match a {
                    crate::ast::CallArg::Value(x) | crate::ast::CallArg::Spread(x) => {
                        expr_escapes_arguments(x, names)
                    }
                });
            }
            expr_escapes_arguments(callee, names)
                || args.iter().any(|a| match a {
                    crate::ast::CallArg::Value(x) | crate::ast::CallArg::Spread(x) => {
                        expr_escapes_arguments(x, names)
                    }
                })
        }
        // Mutation/delete of `arguments.length` or `arguments[i]` escapes.
        Expr::Assign { target, value, .. } => {
            target_escapes_arguments(target, names) || expr_escapes_arguments(value, names)
        }
        Expr::Update { target, .. } => target_escapes_arguments(target, names),
        Expr::Unary {
            op: crate::ast::UnaryOp::Delete,
            arg,
            ..
        } => target_escapes_arguments(arg, names),
        // Inner arrow functions capture enclosing `arguments`.
        Expr::Function(f) => {
            f.is_arrow
                && (params_mention_ident_mode(&f.params, NameId::ARGUMENTS, false)
                    || stmts_mention_ident_mode(&f.body, NameId::ARGUMENTS, false)
                    || f.preparsed.as_ref().is_some_and(|p| {
                        (p.flags & crate::ast::PREPARSE_FLAG_USES_ARGUMENTS) != 0
                            || p.free_idents.contains(&NameId::ARGUMENTS)
                    }))
        }
        Expr::Class(c) => {
            c.super_class
                .as_deref()
                .is_some_and(|e| expr_escapes_arguments(e, names))
                || c.methods.iter().any(|m| {
                    m.computed_key
                        .as_ref()
                        .is_some_and(|e| expr_escapes_arguments(e, names))
                })
                || c.fields.iter().any(|f| {
                    f.computed_key
                        .as_ref()
                        .is_some_and(|e| expr_escapes_arguments(e, names))
                })
        }
        Expr::Array(elems) => elems.iter().any(|e| match e {
            crate::ast::ArrayElem::Value(x) | crate::ast::ArrayElem::Spread(x, _) => {
                expr_escapes_arguments(x, names)
            }
            crate::ast::ArrayElem::Hole => false,
        }),
        Expr::Object(props) => props.iter().any(|p| match p {
            crate::ast::ObjectProp::KeyValue { key, value, .. } => {
                expr_escapes_arguments(key, names) || expr_escapes_arguments(value, names)
            }
            crate::ast::ObjectProp::Accessor { key, computed, .. } => {
                *computed && expr_escapes_arguments(key, names)
            }
            crate::ast::ObjectProp::Spread(x) => expr_escapes_arguments(x, names),
        }),
        Expr::Template(tpl) => tpl.exprs.iter().any(|e| expr_escapes_arguments(e, names)),
        Expr::Sequence(exprs) => exprs.iter().any(|e| expr_escapes_arguments(e, names)),
        Expr::Unary { arg, .. } => expr_escapes_arguments(arg, names),
        Expr::Binary { left, right, .. } => {
            expr_escapes_arguments(left, names) || expr_escapes_arguments(right, names)
        }
        Expr::HasPrivate { object, .. } => expr_escapes_arguments(object, names),
        Expr::Conditional {
            cond,
            then_expr,
            else_expr,
        } => {
            expr_escapes_arguments(cond, names)
                || expr_escapes_arguments(then_expr, names)
                || expr_escapes_arguments(else_expr, names)
        }
        Expr::OptionalChain(inner) => expr_escapes_arguments(inner, names),
        Expr::Member { object, .. } => expr_escapes_arguments(object, names),
        Expr::Index { object, index, .. } => {
            expr_escapes_arguments(object, names) || expr_escapes_arguments(index, names)
        }
        Expr::New { callee, args, .. } => {
            expr_escapes_arguments(callee, names)
                || args.iter().any(|a| match a {
                    crate::ast::CallArg::Value(x) | crate::ast::CallArg::Spread(x) => {
                        expr_escapes_arguments(x, names)
                    }
                })
        }
        Expr::Yield { arg, .. } => arg
            .as_deref()
            .is_some_and(|e| expr_escapes_arguments(e, names)),
        Expr::Await { arg: e, .. } => expr_escapes_arguments(e, names),
        Expr::DynamicImport { spec, options, .. } => {
            expr_escapes_arguments(spec, names)
                || options
                    .as_deref()
                    .is_some_and(|o| expr_escapes_arguments(o, names))
        }
        Expr::Number(_)
        | Expr::BigInt(_)
        | Expr::String(_)
        | Expr::RegExp(_)
        | Expr::Bool(_)
        | Expr::Null
        | Expr::This
        | Expr::NewTarget
        | Expr::Super
        | Expr::TemplateObject(_)
        | Expr::ImportMeta => false,
    }
}

fn target_escapes_arguments(expr: &Expr, names: &NameTable) -> bool {
    match expr {
        Expr::Ident(id) => *id == NameId::ARGUMENTS,
        Expr::Member { object, .. } => expr_mentions_ident_mode(object, NameId::ARGUMENTS, false),
        Expr::Index { object, index, .. } => {
            expr_mentions_ident_mode(object, NameId::ARGUMENTS, false)
                || expr_escapes_arguments(index, names)
        }
        _ => expr_escapes_arguments(expr, names),
    }
}

pub(super) fn params_mention_ident(
    params: &[crate::ast::Param],
    name: &str,
    names: &NameTable,
) -> bool {
    let Some(id) = names.lookup(name) else {
        return false;
    };
    params_mention_ident_mode(params, id, id != NameId::ARGUMENTS)
}

fn params_mention_ident_mode(
    params: &[crate::ast::Param],
    id: NameId,
    include_non_arrow: bool,
) -> bool {
    params.iter().any(|p| {
        p.default
            .as_ref()
            .is_some_and(|e| expr_mentions_ident_mode(e, id, include_non_arrow))
            || pattern_mentions_ident_mode(&p.pattern, id, include_non_arrow)
    })
}

fn pattern_mentions_ident_mode(
    pattern: &crate::ast::Pattern,
    id: NameId,
    include_non_arrow: bool,
) -> bool {
    match pattern {
        crate::ast::Pattern::Ident(_) => false,
        crate::ast::Pattern::Array(elems) => elems.iter().any(|e| {
            e.default
                .as_ref()
                .is_some_and(|expr| expr_mentions_ident_mode(expr, id, include_non_arrow))
                || e.pattern
                    .as_ref()
                    .is_some_and(|p| pattern_mentions_ident_mode(p, id, include_non_arrow))
        }),
        crate::ast::Pattern::Object(props) => props.iter().any(|p| match p {
            crate::ast::ObjectPatProp::Key {
                key,
                computed,
                pattern,
                default,
                ..
            } => {
                (*computed && expr_mentions_ident_mode(key, id, include_non_arrow))
                    || default
                        .as_ref()
                        .is_some_and(|expr| expr_mentions_ident_mode(expr, id, include_non_arrow))
                    || pattern_mentions_ident_mode(pattern, id, include_non_arrow)
            }
            crate::ast::ObjectPatProp::Rest(_) => false,
        }),
    }
}

fn class_mentions_ident_mode(
    c: &crate::ast::ClassDecl,
    id: NameId,
    include_non_arrow: bool,
) -> bool {
    c.super_class
        .as_deref()
        .is_some_and(|e| expr_mentions_ident_mode(e, id, include_non_arrow))
        || c.methods.iter().any(|m| {
            m.computed_key
                .as_ref()
                .is_some_and(|e| expr_mentions_ident_mode(e, id, include_non_arrow))
                || (include_non_arrow
                    && (params_mention_ident_mode(&m.func.params, id, include_non_arrow)
                        || stmts_mention_ident_mode(&m.func.body, id, include_non_arrow)))
        })
        || c.fields.iter().any(|f| {
            f.computed_key
                .as_ref()
                .is_some_and(|e| expr_mentions_ident_mode(e, id, include_non_arrow))
                || (include_non_arrow
                    && f.init
                        .as_ref()
                        .is_some_and(|e| expr_mentions_ident_mode(e, id, include_non_arrow)))
        })
        || (include_non_arrow
            && c.static_blocks
                .iter()
                .any(|b| stmts_mention_ident_mode(b, id, include_non_arrow)))
}

fn stmt_mentions_ident_mode(stmt: &Stmt, id: NameId, include_non_arrow: bool) -> bool {
    match stmt {
        Stmt::Empty | Stmt::Break(_) | Stmt::Continue(_) | Stmt::Import(_) => false,
        Stmt::Function(f) => {
            include_non_arrow
                && (params_mention_ident_mode(&f.params, id, include_non_arrow)
                    || stmts_mention_ident_mode(&f.body, id, include_non_arrow)
                    || f.preparsed.as_ref().is_some_and(|p| {
                        p.free_idents.contains(&id)
                            || (id == NameId::ARGUMENTS
                                && (p.flags & crate::ast::PREPARSE_FLAG_USES_ARGUMENTS) != 0)
                    }))
        }
        Stmt::Class(c) => class_mentions_ident_mode(c, id, include_non_arrow),
        Stmt::Expr(e, _) | Stmt::Throw(e) => expr_mentions_ident_mode(e, id, include_non_arrow),
        Stmt::Return(opt, _) => opt
            .as_ref()
            .is_some_and(|e| expr_mentions_ident_mode(e, id, include_non_arrow)),
        Stmt::Block(ss) | Stmt::VarDeclList(ss) => {
            stmts_mention_ident_mode(ss, id, include_non_arrow)
        }
        Stmt::VarDecl { pattern, init, .. } => {
            pattern_mentions_ident_mode(pattern, id, include_non_arrow)
                || init
                    .as_deref()
                    .is_some_and(|e| expr_mentions_ident_mode(e, id, include_non_arrow))
        }
        Stmt::Labeled { body, .. } => stmt_mentions_ident_mode(body, id, include_non_arrow),
        Stmt::Switch(sw) => {
            expr_mentions_ident_mode(&sw.discr, id, include_non_arrow)
                || sw.cases.iter().any(|c| {
                    c.test
                        .as_ref()
                        .is_some_and(|e| expr_mentions_ident_mode(e, id, include_non_arrow))
                        || stmts_mention_ident_mode(&c.body, id, include_non_arrow)
                })
        }
        Stmt::If {
            cond,
            then_branch,
            else_branch,
        } => {
            expr_mentions_ident_mode(cond, id, include_non_arrow)
                || stmt_mentions_ident_mode(then_branch, id, include_non_arrow)
                || else_branch
                    .as_deref()
                    .is_some_and(|s| stmt_mentions_ident_mode(s, id, include_non_arrow))
        }
        Stmt::While { cond, body } | Stmt::DoWhile { body, cond } => {
            expr_mentions_ident_mode(cond, id, include_non_arrow)
                || stmt_mentions_ident_mode(body, id, include_non_arrow)
        }
        Stmt::For(f) => {
            let init_mentions = match &f.init {
                Some(crate::ast::ForInit::Vars(_, decls)) => decls.iter().any(|(p, e)| {
                    pattern_mentions_ident_mode(p, id, include_non_arrow)
                        || e.as_ref().is_some_and(|expr| {
                            expr_mentions_ident_mode(expr, id, include_non_arrow)
                        })
                }),
                Some(crate::ast::ForInit::Expr(e)) => {
                    expr_mentions_ident_mode(e, id, include_non_arrow)
                }
                None => false,
            };
            init_mentions
                || f.cond
                    .as_ref()
                    .is_some_and(|e| expr_mentions_ident_mode(e, id, include_non_arrow))
                || f.update
                    .as_ref()
                    .is_some_and(|e| expr_mentions_ident_mode(e, id, include_non_arrow))
                || stmt_mentions_ident_mode(&f.body, id, include_non_arrow)
        }
        Stmt::ForOf(fo) => {
            pattern_mentions_ident_mode(&fo.pattern, id, include_non_arrow)
                || expr_mentions_ident_mode(&fo.iterable, id, include_non_arrow)
                || stmt_mentions_ident_mode(&fo.body, id, include_non_arrow)
        }
        Stmt::ForIn(fi) => {
            pattern_mentions_ident_mode(&fi.pattern, id, include_non_arrow)
                || expr_mentions_ident_mode(&fi.object, id, include_non_arrow)
                || stmt_mentions_ident_mode(&fi.body, id, include_non_arrow)
        }
        Stmt::Try(t) => {
            stmts_mention_ident_mode(&t.block, id, include_non_arrow)
                || t.catch_body
                    .as_deref()
                    .is_some_and(|ss| stmts_mention_ident_mode(ss, id, include_non_arrow))
                || t.finally_body
                    .as_deref()
                    .is_some_and(|ss| stmts_mention_ident_mode(ss, id, include_non_arrow))
        }
        Stmt::With { object, body } => {
            expr_mentions_ident_mode(object, id, include_non_arrow)
                || stmt_mentions_ident_mode(body, id, include_non_arrow)
        }
        Stmt::Export(ex) => match ex.as_ref() {
            crate::ast::ExportDecl::Default(e) => {
                expr_mentions_ident_mode(e, id, include_non_arrow)
            }
            crate::ast::ExportDecl::Decl(s) => stmt_mentions_ident_mode(s, id, include_non_arrow),
            crate::ast::ExportDecl::Named { .. } | crate::ast::ExportDecl::All { .. } => false,
        },
    }
}

pub(super) fn expr_mentions_ident(expr: &Expr, name: &str, names: &NameTable) -> bool {
    let Some(id) = names.lookup(name) else {
        return false;
    };
    expr_mentions_ident_mode(expr, id, id != NameId::ARGUMENTS)
}

fn expr_mentions_ident_mode(expr: &Expr, id: NameId, include_non_arrow: bool) -> bool {
    expr.any_along_spine(|node| node_mentions_ident_mode(node, id, include_non_arrow))
}

/// Checks one node of a chain, without its chain child.
fn node_mentions_ident_mode(expr: &Expr, id: NameId, include_non_arrow: bool) -> bool {
    match expr {
        Expr::Ident(eid) => *eid == id,
        Expr::Function(f) => {
            (f.is_arrow || include_non_arrow)
                && (params_mention_ident_mode(&f.params, id, include_non_arrow)
                    || stmts_mention_ident_mode(&f.body, id, include_non_arrow)
                    || f.preparsed.as_ref().is_some_and(|p| {
                        p.free_idents.contains(&id)
                            || (id == NameId::ARGUMENTS
                                && (p.flags & crate::ast::PREPARSE_FLAG_USES_ARGUMENTS) != 0)
                    }))
        }
        Expr::Class(c) => class_mentions_ident_mode(c, id, include_non_arrow),
        Expr::Number(_)
        | Expr::BigInt(_)
        | Expr::String(_)
        | Expr::RegExp(_)
        | Expr::Bool(_)
        | Expr::Null
        | Expr::This
        | Expr::NewTarget
        | Expr::Super
        | Expr::TemplateObject(_)
        | Expr::ImportMeta => false,
        Expr::Array(elems) => elems.iter().any(|e| match e {
            crate::ast::ArrayElem::Value(x) | crate::ast::ArrayElem::Spread(x, _) => {
                expr_mentions_ident_mode(x, id, include_non_arrow)
            }
            crate::ast::ArrayElem::Hole => false,
        }),
        Expr::Object(props) => props.iter().any(|p| match p {
            crate::ast::ObjectProp::KeyValue {
                key,
                value,
                computed,
                ..
            } => {
                (*computed && expr_mentions_ident_mode(key, id, include_non_arrow))
                    || expr_mentions_ident_mode(value, id, include_non_arrow)
            }
            crate::ast::ObjectProp::Accessor {
                key,
                computed,
                func,
                ..
            } => {
                (*computed && expr_mentions_ident_mode(key, id, include_non_arrow))
                    || (include_non_arrow
                        && (params_mention_ident_mode(&func.params, id, include_non_arrow)
                            || stmts_mention_ident_mode(&func.body, id, include_non_arrow)))
            }
            crate::ast::ObjectProp::Spread(x) => expr_mentions_ident_mode(x, id, include_non_arrow),
        }),
        Expr::Template(tpl) => tpl
            .exprs
            .iter()
            .any(|e| expr_mentions_ident_mode(e, id, include_non_arrow)),
        Expr::Sequence(exprs) => exprs
            .iter()
            .any(|e| expr_mentions_ident_mode(e, id, include_non_arrow)),
        Expr::Unary { arg, .. } => expr_mentions_ident_mode(arg, id, include_non_arrow),
        Expr::Update { target, .. } => expr_mentions_ident_mode(target, id, include_non_arrow),
        Expr::Binary { right, .. } => expr_mentions_ident_mode(right, id, include_non_arrow),
        Expr::HasPrivate { object, .. } => expr_mentions_ident_mode(object, id, include_non_arrow),
        Expr::Conditional {
            cond,
            then_expr,
            else_expr,
        } => {
            expr_mentions_ident_mode(cond, id, include_non_arrow)
                || expr_mentions_ident_mode(then_expr, id, include_non_arrow)
                || expr_mentions_ident_mode(else_expr, id, include_non_arrow)
        }
        Expr::Assign { target, value, .. } => {
            expr_mentions_ident_mode(target, id, include_non_arrow)
                || expr_mentions_ident_mode(value, id, include_non_arrow)
        }
        Expr::OptionalChain(_) | Expr::Member { .. } => false,
        Expr::Index { index, .. } => expr_mentions_ident_mode(index, id, include_non_arrow),
        Expr::Call { args, .. } | Expr::New { args, .. } => args.iter().any(|a| match a {
            crate::ast::CallArg::Value(x) | crate::ast::CallArg::Spread(x) => {
                expr_mentions_ident_mode(x, id, include_non_arrow)
            }
        }),
        Expr::Yield { arg, .. } => arg
            .as_deref()
            .is_some_and(|e| expr_mentions_ident_mode(e, id, include_non_arrow)),
        Expr::Await { arg: e, .. } => expr_mentions_ident_mode(e, id, include_non_arrow),
        Expr::DynamicImport {
            spec: e, options, ..
        } => {
            expr_mentions_ident_mode(e, id, include_non_arrow)
                || options
                    .as_deref()
                    .is_some_and(|o| expr_mentions_ident_mode(o, id, include_non_arrow))
        }
    }
}

/// Collects free identifier references appearing in parameter patterns and
/// default expressions, returning `None` if any parameter expression requires
/// eager compilation (`eval`, `super`, `new.target`, classes, etc.).
pub(super) fn collect_param_free_identifiers(params: &[crate::ast::Param]) -> Option<Vec<NameId>> {
    let mut out = Vec::new();
    let mut seen = FxHashSet::default();
    let mut bound = FxHashSet::default();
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
    unbind_names(&mut bound, added);
    Some(out)
}

/// Collects all candidate free identifier names referenced inside a function's
/// parameters and body (including nested functions).
///
/// Returns `None` if the function contains syntax that prevents safe lazy
/// compilation (`eval`, `with`, `super`, `new.target`, classes, or module
/// import/export syntax).
pub(super) fn collect_free_identifiers(
    params: &[crate::ast::Param],
    body: &[Stmt],
    names: &mut NameTable,
) -> Option<Vec<NameId>> {
    let mut out = Vec::new();
    let mut seen = FxHashSet::default();
    let mut bound = FxHashSet::default();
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
    if !collect_stmts_free_idents(body, names, &mut bound, &mut seen, &mut out) {
        return None;
    }
    unbind_names(&mut bound, added);
    Some(out)
}

fn bind_name(id: NameId, bound: &mut FxHashSet<NameId>, added: &mut Vec<NameId>) {
    if bound.insert(id) {
        added.push(id);
    }
}

fn unbind_names(bound: &mut FxHashSet<NameId>, added: Vec<NameId>) {
    for id in added {
        bound.remove(&id);
    }
}

fn bind_pattern_names(
    pattern: &crate::ast::Pattern,
    bound: &mut FxHashSet<NameId>,
    added: &mut Vec<NameId>,
) {
    match pattern {
        crate::ast::Pattern::Ident(id) => bind_name(*id, bound, added),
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
                    crate::ast::ObjectPatProp::Rest(id) => {
                        bind_name(*id, bound, added);
                    }
                }
            }
        }
    }
}

fn bind_hoisted_vars_in_stmts(
    stmts: &[Stmt],
    bound: &mut FxHashSet<NameId>,
    added: &mut Vec<NameId>,
) {
    for stmt in stmts {
        bind_hoisted_vars_in_stmt(stmt, bound, added);
    }
}

fn bind_hoisted_vars_in_stmt(stmt: &Stmt, bound: &mut FxHashSet<NameId>, added: &mut Vec<NameId>) {
    match stmt {
        Stmt::VarDecl {
            kind: crate::ast::VarKind::Var,
            pattern,
            ..
        } => bind_pattern_names(pattern, bound, added),
        Stmt::Block(ss) | Stmt::VarDeclList(ss) => bind_hoisted_vars_in_stmts(ss, bound, added),
        Stmt::Labeled { body, .. } => bind_hoisted_vars_in_stmt(body, bound, added),
        Stmt::Switch(sw) => {
            for c in &sw.cases {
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
        Stmt::For(f) => {
            if let Some(crate::ast::ForInit::Vars(crate::ast::VarKind::Var, decls)) = &f.init {
                for (pat, _) in decls {
                    bind_pattern_names(pat, bound, added);
                }
            }
            bind_hoisted_vars_in_stmt(&f.body, bound, added);
        }
        Stmt::ForOf(fo) => {
            if fo.kind == Some(crate::ast::VarKind::Var) {
                bind_pattern_names(&fo.pattern, bound, added);
            }
            bind_hoisted_vars_in_stmt(&fo.body, bound, added);
        }
        Stmt::ForIn(fi) => {
            if fi.kind == Some(crate::ast::VarKind::Var) {
                bind_pattern_names(&fi.pattern, bound, added);
            }
            bind_hoisted_vars_in_stmt(&fi.body, bound, added);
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
        | Stmt::Expr(..)
        | Stmt::Class(_)
        | Stmt::Return(..)
        | Stmt::Throw(_)
        | Stmt::Break(_)
        | Stmt::Continue(_)
        | Stmt::With { .. }
        | Stmt::Import(_)
        | Stmt::Export(_) => {}
    }
}

fn bind_lexical_decls_in_stmts(
    stmts: &[Stmt],
    bound: &mut FxHashSet<NameId>,
    added: &mut Vec<NameId>,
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
                if let Some(id) = f.name {
                    bind_name(id, bound, added);
                }
            }
            _ => {}
        }
    }
}

fn push_free_ident(
    id: NameId,
    bound: &FxHashSet<NameId>,
    seen: &mut FxHashSet<NameId>,
    out: &mut Vec<NameId>,
) {
    if !bound.contains(&id) && seen.insert(id) {
        out.push(id);
    }
}

fn collect_stmts_free_idents(
    stmts: &[Stmt],
    names: &mut NameTable,
    bound: &mut FxHashSet<NameId>,
    seen: &mut FxHashSet<NameId>,
    out: &mut Vec<NameId>,
) -> bool {
    stmts
        .iter()
        .all(|s| collect_stmt_free_idents(s, names, bound, seen, out))
}

fn collect_scoped_stmts_free_idents(
    stmts: &[Stmt],
    extra_binding: Option<NameId>,
    names: &mut NameTable,
    bound: &mut FxHashSet<NameId>,
    seen: &mut FxHashSet<NameId>,
    out: &mut Vec<NameId>,
) -> bool {
    let mut added = Vec::new();
    if let Some(id) = extra_binding {
        bind_name(id, bound, &mut added);
    }
    bind_lexical_decls_in_stmts(stmts, bound, &mut added);
    let ok = collect_stmts_free_idents(stmts, names, bound, seen, out);
    unbind_names(bound, added);
    ok
}

fn collect_stmt_free_idents(
    stmt: &Stmt,
    names: &mut NameTable,
    bound: &mut FxHashSet<NameId>,
    seen: &mut FxHashSet<NameId>,
    out: &mut Vec<NameId>,
) -> bool {
    match stmt {
        Stmt::Empty | Stmt::Break(_) | Stmt::Continue(_) => true,
        Stmt::With { .. } | Stmt::Class(_) | Stmt::Import(_) | Stmt::Export(_) => false,
        Stmt::Function(f) => collect_func_free_idents(f, names, bound, seen, out),
        Stmt::Expr(e, _) | Stmt::Throw(e) => collect_expr_free_idents(e, bound, seen, out),
        Stmt::Return(opt, _) => opt
            .as_ref()
            .is_none_or(|e| collect_expr_free_idents(e, bound, seen, out)),
        Stmt::Block(ss) => collect_scoped_stmts_free_idents(ss, None, names, bound, seen, out),
        Stmt::VarDeclList(ss) => collect_stmts_free_idents(ss, names, bound, seen, out),
        Stmt::VarDecl { pattern, init, .. } => {
            collect_pattern_free_idents(pattern, bound, seen, out)
                && init
                    .as_deref()
                    .is_none_or(|e| collect_expr_free_idents(e, bound, seen, out))
        }
        Stmt::Labeled { body, .. } => collect_stmt_free_idents(body, names, bound, seen, out),
        Stmt::Switch(sw) => {
            if !collect_expr_free_idents(&sw.discr, bound, seen, out) {
                return false;
            }
            let mut added = Vec::new();
            for c in &sw.cases {
                bind_lexical_decls_in_stmts(&c.body, bound, &mut added);
            }
            let ok = sw.cases.iter().all(|c| {
                c.test
                    .as_ref()
                    .is_none_or(|e| collect_expr_free_idents(e, bound, seen, out))
                    && collect_stmts_free_idents(&c.body, names, bound, seen, out)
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
                && collect_stmt_free_idents(then_branch, names, bound, seen, out)
                && else_branch
                    .as_deref()
                    .is_none_or(|s| collect_stmt_free_idents(s, names, bound, seen, out))
        }
        Stmt::While { cond, body } | Stmt::DoWhile { body, cond } => {
            collect_expr_free_idents(cond, bound, seen, out)
                && collect_stmt_free_idents(body, names, bound, seen, out)
        }
        Stmt::For(f) => {
            let mut added = Vec::new();
            if let Some(crate::ast::ForInit::Vars(
                crate::ast::VarKind::Let
                | crate::ast::VarKind::Const
                | crate::ast::VarKind::Using
                | crate::ast::VarKind::AwaitUsing,
                decls,
            )) = &f.init
            {
                for (pat, _) in decls {
                    bind_pattern_names(pat, bound, &mut added);
                }
            }
            let init_ok = match &f.init {
                Some(crate::ast::ForInit::Vars(_, decls)) => decls.iter().all(|(pat, e)| {
                    collect_pattern_free_idents(pat, bound, seen, out)
                        && e.as_ref()
                            .is_none_or(|expr| collect_expr_free_idents(expr, bound, seen, out))
                }),
                Some(crate::ast::ForInit::Expr(e)) => collect_expr_free_idents(e, bound, seen, out),
                None => true,
            };
            let ok = init_ok
                && f.cond
                    .as_ref()
                    .is_none_or(|e| collect_expr_free_idents(e, bound, seen, out))
                && f.update
                    .as_ref()
                    .is_none_or(|e| collect_expr_free_idents(e, bound, seen, out))
                && collect_stmt_free_idents(&f.body, names, bound, seen, out);
            unbind_names(bound, added);
            ok
        }
        Stmt::ForOf(fo) => {
            let mut added = Vec::new();
            if matches!(
                fo.kind,
                Some(
                    crate::ast::VarKind::Let
                        | crate::ast::VarKind::Const
                        | crate::ast::VarKind::Using
                        | crate::ast::VarKind::AwaitUsing
                )
            ) {
                bind_pattern_names(&fo.pattern, bound, &mut added);
            }
            let ok = collect_pattern_free_idents(&fo.pattern, bound, seen, out)
                && collect_expr_free_idents(&fo.iterable, bound, seen, out)
                && collect_stmt_free_idents(&fo.body, names, bound, seen, out);
            unbind_names(bound, added);
            ok
        }
        Stmt::ForIn(fi) => {
            let mut added = Vec::new();
            if matches!(
                fi.kind,
                Some(
                    crate::ast::VarKind::Let
                        | crate::ast::VarKind::Const
                        | crate::ast::VarKind::Using
                        | crate::ast::VarKind::AwaitUsing
                )
            ) {
                bind_pattern_names(&fi.pattern, bound, &mut added);
            }
            let ok = collect_pattern_free_idents(&fi.pattern, bound, seen, out)
                && collect_expr_free_idents(&fi.object, bound, seen, out)
                && collect_stmt_free_idents(&fi.body, names, bound, seen, out);
            unbind_names(bound, added);
            ok
        }
        Stmt::Try(t) => {
            let catch_id = t.catch_param.as_deref().map(|s| names.intern(s));
            collect_scoped_stmts_free_idents(&t.block, None, names, bound, seen, out)
                && t.catch_body.as_deref().is_none_or(|ss| {
                    collect_scoped_stmts_free_idents(ss, catch_id, names, bound, seen, out)
                })
                && t.finally_body.as_deref().is_none_or(|ss| {
                    collect_scoped_stmts_free_idents(ss, None, names, bound, seen, out)
                })
        }
    }
}

fn collect_func_free_idents(
    func: &crate::ast::FuncDecl,
    names: &mut NameTable,
    bound: &mut FxHashSet<NameId>,
    seen: &mut FxHashSet<NameId>,
    out: &mut Vec<NameId>,
) -> bool {
    let mut added = Vec::new();
    let mut ok = true;
    for param in func.params.iter() {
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
        if let Some(pre) = &func.preparsed {
            if (pre.flags
                & (crate::ast::PREPARSE_FLAG_HAS_DIRECT_EVAL | crate::ast::PREPARSE_FLAG_HAS_WITH))
                != 0
            {
                ok = false;
            } else {
                for &id in pre.free_idents.iter() {
                    if id == NameId::EVAL {
                        ok = false;
                        break;
                    }
                    push_free_ident(id, bound, seen, out);
                }
                if ok
                    && func.is_arrow
                    && (pre.flags & crate::ast::PREPARSE_FLAG_USES_ARGUMENTS) != 0
                {
                    push_free_ident(NameId::ARGUMENTS, bound, seen, out);
                }
            }
        } else {
            bind_hoisted_vars_in_stmts(&func.body, bound, &mut added);
            bind_lexical_decls_in_stmts(&func.body, bound, &mut added);
            ok = collect_stmts_free_idents(&func.body, names, bound, seen, out);
        }
    }
    unbind_names(bound, added);
    ok
}

fn collect_expr_free_idents(
    expr: &Expr,
    bound: &mut FxHashSet<NameId>,
    seen: &mut FxHashSet<NameId>,
    out: &mut Vec<NameId>,
) -> bool {
    expr.all_along_spine(|node| collect_node_free_idents(node, bound, seen, out))
}

/// Collects from one node of a chain, without its chain child.
fn collect_node_free_idents(
    expr: &Expr,
    bound: &mut FxHashSet<NameId>,
    seen: &mut FxHashSet<NameId>,
    out: &mut Vec<NameId>,
) -> bool {
    match expr {
        Expr::Ident(id) => {
            if *id == NameId::EVAL {
                return false;
            }
            push_free_ident(*id, bound, seen, out);
            true
        }
        Expr::NewTarget | Expr::Super | Expr::Class(_) | Expr::DynamicImport { .. } => false,
        Expr::Number(_)
        | Expr::BigInt(_)
        | Expr::String(_)
        | Expr::RegExp(_)
        | Expr::Bool(_)
        | Expr::Null
        | Expr::This
        | Expr::TemplateObject(_)
        | Expr::ImportMeta => true,
        Expr::Function(f) => {
            if let Some(pre) = &f.preparsed {
                if (pre.flags
                    & (crate::ast::PREPARSE_FLAG_HAS_DIRECT_EVAL
                        | crate::ast::PREPARSE_FLAG_HAS_WITH))
                    != 0
                {
                    return false;
                }
                let mut added = Vec::new();
                for param in f.params.iter() {
                    if !collect_pattern_free_idents(&param.pattern, bound, seen, out) {
                        unbind_names(bound, added);
                        return false;
                    }
                    if let Some(d) = &param.default
                        && !collect_expr_free_idents(d, bound, seen, out)
                    {
                        unbind_names(bound, added);
                        return false;
                    }
                    bind_pattern_names(&param.pattern, bound, &mut added);
                }
                for &id in pre.free_idents.iter() {
                    if id == NameId::EVAL {
                        unbind_names(bound, added);
                        return false;
                    }
                    push_free_ident(id, bound, seen, out);
                }
                if f.is_arrow && (pre.flags & crate::ast::PREPARSE_FLAG_USES_ARGUMENTS) != 0 {
                    push_free_ident(NameId::ARGUMENTS, bound, seen, out);
                }
                unbind_names(bound, added);
                true
            } else {
                false
            }
        }
        Expr::Array(elems) => elems.iter().all(|e| match e {
            crate::ast::ArrayElem::Value(x) | crate::ast::ArrayElem::Spread(x, _) => {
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
                    && func.preparsed.is_some()
                    && {
                        let mut dummy = NameTable::new();
                        collect_func_free_idents(func, &mut dummy, bound, seen, out)
                    }
            }
            crate::ast::ObjectProp::Spread(x) => collect_expr_free_idents(x, bound, seen, out),
        }),
        Expr::Template(tpl) => tpl
            .exprs
            .iter()
            .all(|e| collect_expr_free_idents(e, bound, seen, out)),
        Expr::Sequence(exprs) => exprs
            .iter()
            .all(|e| collect_expr_free_idents(e, bound, seen, out)),
        Expr::Unary { arg, .. } => collect_expr_free_idents(arg, bound, seen, out),
        Expr::Update { target, .. } => collect_expr_free_idents(target, bound, seen, out),
        Expr::Binary { right, .. } => collect_expr_free_idents(right, bound, seen, out),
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
        Expr::OptionalChain(_) | Expr::Member { .. } => true,
        Expr::Index { index, .. } => collect_expr_free_idents(index, bound, seen, out),
        Expr::Call { args, .. } | Expr::New { args, .. } => args.iter().all(|a| match a {
            crate::ast::CallArg::Value(x) | crate::ast::CallArg::Spread(x) => {
                collect_expr_free_idents(x, bound, seen, out)
            }
        }),
        Expr::Yield { arg, .. } => arg
            .as_deref()
            .is_none_or(|e| collect_expr_free_idents(e, bound, seen, out)),
        Expr::Await { arg: e, .. } => collect_expr_free_idents(e, bound, seen, out),
    }
}

fn collect_pattern_free_idents(
    pattern: &crate::ast::Pattern,
    bound: &mut FxHashSet<NameId>,
    seen: &mut FxHashSet<NameId>,
    out: &mut Vec<NameId>,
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
                ..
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
    pattern: &crate::ast::Pattern,
    table: &'a NameTable,
    out: &mut HashSet<&'a str>,
) {
    match pattern {
        crate::ast::Pattern::Ident(id) => {
            out.insert(table.resolve(*id));
        }
        crate::ast::Pattern::Array(elems) => {
            for elem in elems {
                if let Some(pat) = &elem.pattern {
                    collect_pattern_bound_names_ref(pat, table, out);
                }
            }
        }
        crate::ast::Pattern::Object(props) => {
            for prop in props {
                match prop {
                    crate::ast::ObjectPatProp::Key { pattern, .. } => {
                        collect_pattern_bound_names_ref(pattern, table, out);
                    }
                    crate::ast::ObjectPatProp::Rest(id) => {
                        out.insert(table.resolve(*id));
                    }
                }
            }
        }
    }
}

pub(super) fn collect_stmt_lex_names<'a>(
    stmt: &'a Stmt,
    include_funcs: bool,
    table: &'a NameTable,
    out: &mut HashSet<&'a str>,
) {
    match stmt {
        Stmt::VarDecl { kind, pattern, .. } if is_lexical_var_kind(*kind) => {
            collect_pattern_bound_names_ref(pattern, table, out);
        }
        Stmt::VarDeclList(decls) => {
            for d in decls {
                collect_stmt_lex_names(d, include_funcs, table, out);
            }
        }
        Stmt::Class(class) => {
            if let Some(name) = class.name.as_deref().filter(|n| !n.is_empty()) {
                out.insert(name);
            }
        }
        Stmt::Function(func) if include_funcs => {
            if let Some(id) = func.name.filter(|&id| id != NameId::EMPTY) {
                out.insert(table.resolve(id));
            }
        }
        Stmt::Export(exp) => {
            if let crate::ast::ExportDecl::Decl(inner) = exp.as_ref() {
                collect_stmt_lex_names(inner, include_funcs, table, out);
            }
        }
        _ => {}
    }
}

fn record_annex_b_fn<'a>(
    func: &'a crate::ast::FuncDecl,
    param_names: &HashSet<&str>,
    outer_lex: &HashSet<&'a str>,
    table: &'a NameTable,
    ptrs: &mut HashSet<usize>,
    seen_names: &mut FxHashSet<&'a str>,
    names: &mut Vec<String>,
) {
    if func.is_async || func.is_generator {
        return;
    }
    let Some(id) = func.name.filter(|&id| id != NameId::EMPTY) else {
        return;
    };
    let name = table.resolve(id);
    if param_names.contains(name) || outer_lex.contains(name) {
        return;
    }
    ptrs.insert(func as *const crate::ast::FuncDecl as usize);
    if seen_names.insert(name) {
        names.push(name.to_owned());
    }
}

#[allow(clippy::too_many_arguments)]
fn walk_annex_b_stmts<'a>(
    stmts: &'a [Stmt],
    is_block: bool,
    param_names: &HashSet<&str>,
    outer_lex: &HashSet<&'a str>,
    table: &'a NameTable,
    ptrs: &mut HashSet<usize>,
    seen_names: &mut FxHashSet<&'a str>,
    names: &mut Vec<String>,
) {
    let mut inner_lex = outer_lex.clone();
    for s in stmts {
        collect_stmt_lex_names(s, is_block, table, &mut inner_lex);
    }
    for s in stmts {
        if is_block && let Stmt::Function(func) = s {
            record_annex_b_fn(func, param_names, outer_lex, table, ptrs, seen_names, names);
            continue;
        }
        walk_annex_b_stmt(s, param_names, &inner_lex, table, ptrs, seen_names, names);
    }
}

fn walk_annex_b_stmt<'a>(
    stmt: &'a Stmt,
    param_names: &HashSet<&str>,
    outer_lex: &HashSet<&'a str>,
    table: &'a NameTable,
    ptrs: &mut HashSet<usize>,
    seen_names: &mut FxHashSet<&'a str>,
    names: &mut Vec<String>,
) {
    match stmt {
        Stmt::Block(stmts) => {
            walk_annex_b_stmts(
                stmts,
                true,
                param_names,
                outer_lex,
                table,
                ptrs,
                seen_names,
                names,
            );
        }
        Stmt::If {
            then_branch,
            else_branch,
            ..
        } => {
            match then_branch.as_ref() {
                Stmt::Function(func) => {
                    record_annex_b_fn(func, param_names, outer_lex, table, ptrs, seen_names, names);
                }
                other => {
                    walk_annex_b_stmt(
                        other,
                        param_names,
                        outer_lex,
                        table,
                        ptrs,
                        seen_names,
                        names,
                    );
                }
            }
            if let Some(els) = else_branch {
                match els.as_ref() {
                    Stmt::Function(func) => {
                        record_annex_b_fn(
                            func,
                            param_names,
                            outer_lex,
                            table,
                            ptrs,
                            seen_names,
                            names,
                        );
                    }
                    other => {
                        walk_annex_b_stmt(
                            other,
                            param_names,
                            outer_lex,
                            table,
                            ptrs,
                            seen_names,
                            names,
                        );
                    }
                }
            }
        }
        Stmt::Switch(sw) => {
            let mut switch_lex = outer_lex.clone();
            for case in &sw.cases {
                for s in &case.body {
                    collect_stmt_lex_names(s, true, table, &mut switch_lex);
                }
            }
            for case in &sw.cases {
                for s in &case.body {
                    if let Stmt::Function(func) = s {
                        record_annex_b_fn(
                            func,
                            param_names,
                            outer_lex,
                            table,
                            ptrs,
                            seen_names,
                            names,
                        );
                    } else {
                        walk_annex_b_stmt(
                            s,
                            param_names,
                            &switch_lex,
                            table,
                            ptrs,
                            seen_names,
                            names,
                        );
                    }
                }
            }
        }
        Stmt::For(f) => {
            if let Some(crate::ast::ForInit::Vars(kind, decls)) = &f.init
                && is_lexical_var_kind(*kind)
            {
                let mut child_lex = outer_lex.clone();
                for (pat, _) in decls {
                    collect_pattern_bound_names_ref(pat, table, &mut child_lex);
                }
                walk_annex_b_stmt(
                    &f.body,
                    param_names,
                    &child_lex,
                    table,
                    ptrs,
                    seen_names,
                    names,
                );
            } else {
                walk_annex_b_stmt(
                    &f.body,
                    param_names,
                    outer_lex,
                    table,
                    ptrs,
                    seen_names,
                    names,
                );
            }
        }
        Stmt::ForIn(fi) => {
            if fi.kind.is_some_and(is_lexical_var_kind) {
                let mut child_lex = outer_lex.clone();
                collect_pattern_bound_names_ref(&fi.pattern, table, &mut child_lex);
                walk_annex_b_stmt(
                    &fi.body,
                    param_names,
                    &child_lex,
                    table,
                    ptrs,
                    seen_names,
                    names,
                );
            } else {
                walk_annex_b_stmt(
                    &fi.body,
                    param_names,
                    outer_lex,
                    table,
                    ptrs,
                    seen_names,
                    names,
                );
            }
        }
        Stmt::ForOf(fo) => {
            if fo.kind.is_some_and(is_lexical_var_kind) {
                let mut child_lex = outer_lex.clone();
                collect_pattern_bound_names_ref(&fo.pattern, table, &mut child_lex);
                walk_annex_b_stmt(
                    &fo.body,
                    param_names,
                    &child_lex,
                    table,
                    ptrs,
                    seen_names,
                    names,
                );
            } else {
                walk_annex_b_stmt(
                    &fo.body,
                    param_names,
                    outer_lex,
                    table,
                    ptrs,
                    seen_names,
                    names,
                );
            }
        }
        Stmt::While { body, .. } | Stmt::DoWhile { body, .. } | Stmt::With { body, .. } => {
            walk_annex_b_stmt(body, param_names, outer_lex, table, ptrs, seen_names, names);
        }
        Stmt::Labeled { body, .. } => match body.as_ref() {
            Stmt::Function(func) => {
                record_annex_b_fn(func, param_names, outer_lex, table, ptrs, seen_names, names);
            }
            other => walk_annex_b_stmt(
                other,
                param_names,
                outer_lex,
                table,
                ptrs,
                seen_names,
                names,
            ),
        },
        Stmt::Try(try_stmt) => {
            walk_annex_b_stmts(
                &try_stmt.block,
                true,
                param_names,
                outer_lex,
                table,
                ptrs,
                seen_names,
                names,
            );
            if let Some(catch_body) = &try_stmt.catch_body {
                // Annex B.3.5: simple `catch (f)` does NOT block hoisting of `function f() {}`
                // inside the catch block. Destructured catch params are desugared by the parser
                // into a leading `let` statement inside `catch_body`, so `walk_annex_b_stmts`
                // automatically adds them to `inner_lex`.
                walk_annex_b_stmts(
                    catch_body,
                    true,
                    param_names,
                    outer_lex,
                    table,
                    ptrs,
                    seen_names,
                    names,
                );
            }
            if let Some(finally_body) = &try_stmt.finally_body {
                walk_annex_b_stmts(
                    finally_body,
                    true,
                    param_names,
                    outer_lex,
                    table,
                    ptrs,
                    seen_names,
                    names,
                );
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
    table: &NameTable,
) -> (HashSet<usize>, Vec<String>) {
    let outer_lex = HashSet::new();
    let mut ptrs = HashSet::new();
    let mut seen_names = FxHashSet::default();
    let mut names = Vec::new();
    walk_annex_b_stmts(
        stmts,
        false,
        param_names,
        &outer_lex,
        table,
        &mut ptrs,
        &mut seen_names,
        &mut names,
    );
    (ptrs, names)
}
