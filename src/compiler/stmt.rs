//! Statement bytecode compilation.

use crate::ast::{
    ArrayElem, ArrayPatElem, AssignOp, CallArg, ClassDecl, ClassField, ClassMethod, Expr, ForInit,
    FuncDecl, Link, MethodKind, ObjectPatProp, ObjectProp, Param, Pattern, Stmt, SwitchCase,
    TryStmt, VarKind,
};
use crate::bytecode::{DERIVED_BRAND_PREFIX, LazyCapture, OpCode, PRIVATE_CLAIM_PREFIX};
use crate::compiler::scope::{
    CapturePlan, Compiler, FuncState, LoopCtx, MAX_CAPTURE_PASSES, ObjectScope, PrivateNameInfo,
    PrivateScope, TryCtx, capture_hint_key, expr_mentions_ident, next_super_name,
    params_mention_ident, pattern_binds_name, stmts_mention_ident,
};
use crate::error::{EcmaError, EcmaResult};

#[allow(clippy::too_many_arguments)]
fn reparse_preparsed_body(
    src: &str,
    body_start: u32,
    body_end: u32,
    body_start_line: u32,
    body_start_col: u32,
    inner_functions: &[crate::ast::PreparsedBody],
    is_strict: bool,
    is_module: bool,
    is_async: bool,
    is_generator: bool,
    allow_super_property: bool,
    allow_super_call: bool,
    allow_new_target: bool,
    in_class_field_init: bool,
) -> EcmaResult<Vec<Stmt>> {
    let start = body_start as usize;
    let end = body_end as usize;
    let sliced_src = if start <= end && src.is_char_boundary(start) {
        src.get(..end)
    } else {
        None
    }
    .ok_or_else(|| EcmaError::SyntaxError("Invalid source range for lazy function body".into()))?;
    let lexer = crate::lexer::Lexer::new_at_with_pos(
        sliced_src,
        start,
        body_start_line,
        body_start_col,
        is_module,
    );
    let mut parser = crate::parser::Parser::from_lexer(lexer);
    if !inner_functions.is_empty() {
        parser.set_skip_table(crate::parser::SkipTable::new(inner_functions.into()));
    }
    parser.set_strict(is_strict);
    parser.set_is_module(is_module);
    parser.set_in_function(true);
    parser.set_body_ctx(
        is_async,
        is_generator,
        allow_super_property,
        allow_super_call,
        allow_new_target,
        in_class_field_init,
    );
    parser.parse_function_body()
}
fn next_using_name() -> String {
    static NEXT_USING_ID: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let id = NEXT_USING_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    format!("__ecmar_using_{id}")
}

fn next_pm_bind_name() -> String {
    static NEXT_PM_BIND_ID: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let id = NEXT_PM_BIND_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    format!("\0pm_bind_{id}")
}

fn next_private_class_id() -> usize {
    static NEXT_PRIV_CLASS_ID: std::sync::atomic::AtomicUsize =
        std::sync::atomic::AtomicUsize::new(1);
    NEXT_PRIV_CLASS_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

fn stmts_have_hoisted_var_name(stmts: &[Stmt], name: &str) -> bool {
    stmts.iter().any(|s| stmt_has_hoisted_var_name(s, name))
}

fn stmts_have_hoisted_var_or_fn_name(stmts: &[Stmt], name: &str) -> bool {
    stmts.iter().any(|s| {
        matches!(s, Stmt::Function(f) if f.name.as_deref() == Some(name))
            || stmt_has_hoisted_var_name(s, name)
    })
}

fn pattern_has_expr(pattern: &Pattern) -> bool {
    match pattern {
        Pattern::Ident(_) => false,
        Pattern::Array(elems) => elems.iter().any(|elem| {
            elem.default.is_some() || elem.pattern.as_ref().is_some_and(pattern_has_expr)
        }),
        Pattern::Object(props) => props.iter().any(|prop| match prop {
            crate::ast::ObjectPatProp::Key {
                computed,
                pattern,
                default,
                ..
            } => *computed || default.is_some() || pattern_has_expr(pattern),
            crate::ast::ObjectPatProp::Rest(_) => false,
        }),
    }
}

fn params_have_exprs(params: &[Param]) -> bool {
    params
        .iter()
        .any(|p| p.default.is_some() || p.is_rest || pattern_has_expr(&p.pattern))
}

fn stmt_has_hoisted_var_name(stmt: &Stmt, name: &str) -> bool {
    match stmt {
        Stmt::VarDecl {
            kind: VarKind::Var,
            pattern,
            ..
        } => pattern_binds_name(pattern, name),
        Stmt::VarDeclList(decls) | Stmt::Block(decls) => stmts_have_hoisted_var_name(decls, name),
        Stmt::If {
            then_branch,
            else_branch,
            ..
        } => {
            stmt_has_hoisted_var_name(then_branch, name)
                || else_branch
                    .as_deref()
                    .is_some_and(|e| stmt_has_hoisted_var_name(e, name))
        }
        Stmt::While { body, .. }
        | Stmt::DoWhile { body, .. }
        | Stmt::Labeled { body, .. }
        | Stmt::With { body, .. } => stmt_has_hoisted_var_name(body, name),
        Stmt::For(f) => {
            let init_has = matches!(
                &f.init,
                Some(ForInit::Vars(VarKind::Var, decls))
                    if decls.iter().any(|(p, _)| pattern_binds_name(p, name))
            );
            init_has || stmt_has_hoisted_var_name(&f.body, name)
        }
        Stmt::ForIn(fi) => {
            (fi.kind == Some(VarKind::Var) && pattern_binds_name(&fi.pattern, name))
                || stmt_has_hoisted_var_name(&fi.body, name)
        }
        Stmt::ForOf(fo) => {
            (fo.kind == Some(VarKind::Var) && pattern_binds_name(&fo.pattern, name))
                || stmt_has_hoisted_var_name(&fo.body, name)
        }
        Stmt::Switch(sw) => sw
            .cases
            .iter()
            .any(|case| stmts_have_hoisted_var_name(&case.body, name)),
        Stmt::Try(t) => {
            stmts_have_hoisted_var_name(&t.block, name)
                || t.catch_body
                    .as_deref()
                    .is_some_and(|b| stmts_have_hoisted_var_name(b, name))
                || t.finally_body
                    .as_deref()
                    .is_some_and(|b| stmts_have_hoisted_var_name(b, name))
        }
        _ => false,
    }
}

fn expr_to_assign_pattern(expr: &Expr) -> Option<Pattern> {
    match expr {
        Expr::Ident(name) => Some(Pattern::Ident(name.clone())),
        Expr::Array(elems) => {
            let mut pat_elems = Vec::with_capacity(elems.len());
            for elem in elems {
                match elem {
                    ArrayElem::Hole => pat_elems.push(ArrayPatElem {
                        pattern: None,
                        default: None,
                        is_rest: false,
                    }),
                    ArrayElem::Spread(inner, _) => pat_elems.push(ArrayPatElem {
                        pattern: Some(expr_to_assign_pattern(inner)?),
                        default: None,
                        is_rest: true,
                    }),
                    ArrayElem::Value(inner) => {
                        if let Expr::Assign {
                            op: AssignOp::Assign,
                            target,
                            value,
                            ..
                        } = inner
                        {
                            pat_elems.push(ArrayPatElem {
                                pattern: Some(expr_to_assign_pattern(target)?),
                                default: Some(value.as_ref().clone()),
                                is_rest: false,
                            });
                        } else {
                            pat_elems.push(ArrayPatElem {
                                pattern: Some(expr_to_assign_pattern(inner)?),
                                default: None,
                                is_rest: false,
                            });
                        }
                    }
                }
            }
            Some(Pattern::Array(pat_elems))
        }
        Expr::Object(props) => {
            let mut pat_props = Vec::with_capacity(props.len());
            for prop in props {
                match prop {
                    ObjectProp::Spread(Expr::Ident(name)) => {
                        pat_props.push(ObjectPatProp::Rest(name.clone()));
                    }
                    ObjectProp::KeyValue {
                        key,
                        value,
                        computed,
                        ..
                    } => {
                        if let Expr::Assign {
                            op: AssignOp::Assign,
                            target,
                            value: default,
                            ..
                        } = value
                        {
                            pat_props.push(ObjectPatProp::Key {
                                key: key.clone(),
                                computed: *computed,
                                pattern: expr_to_assign_pattern(target)?,
                                default: Some(default.as_ref().clone()),
                                offset: u32::MAX,
                            });
                        } else {
                            pat_props.push(ObjectPatProp::Key {
                                key: key.clone(),
                                computed: *computed,
                                pattern: expr_to_assign_pattern(value)?,
                                default: None,
                                offset: u32::MAX,
                            });
                        }
                    }
                    _ => return None,
                }
            }
            Some(Pattern::Object(pat_props))
        }
        _ => None,
    }
}

/// Collects all binding names declared directly or via hoisted `var`/`function` in `stmt`.
fn collect_ctor_bound_names<'a>(stmt: &'a Stmt, out: &mut std::collections::HashSet<&'a str>) {
    match stmt {
        Stmt::VarDecl { pattern, .. } => {
            super::scope::collect_pattern_bound_names_ref(pattern, out);
        }
        Stmt::VarDeclList(decls) => {
            for d in decls {
                collect_ctor_bound_names(d, out);
            }
        }
        Stmt::Function(f) => {
            if let Some(name) = f.name.as_deref().filter(|n| !n.is_empty()) {
                out.insert(name);
            }
        }
        Stmt::Class(c) => {
            if let Some(name) = c.name.as_deref().filter(|n| !n.is_empty()) {
                out.insert(name);
            }
        }
        Stmt::Block(stmts) => {
            for s in stmts {
                collect_ctor_bound_names(s, out);
            }
        }
        Stmt::If {
            then_branch,
            else_branch,
            ..
        } => {
            collect_ctor_bound_names(then_branch, out);
            if let Some(eb) = else_branch {
                collect_ctor_bound_names(eb, out);
            }
        }
        Stmt::While { body, .. }
        | Stmt::DoWhile { body, .. }
        | Stmt::With { body, .. }
        | Stmt::Labeled { body, .. } => collect_ctor_bound_names(body, out),
        Stmt::For(f) => {
            if let Some(crate::ast::ForInit::Vars(_, decls)) = &f.init {
                for (pat, _) in decls {
                    super::scope::collect_pattern_bound_names_ref(pat, out);
                }
            }
            collect_ctor_bound_names(&f.body, out);
        }
        Stmt::ForIn(f) => {
            if f.kind.is_some() {
                super::scope::collect_pattern_bound_names_ref(&f.pattern, out);
            }
            collect_ctor_bound_names(&f.body, out);
        }
        Stmt::ForOf(f) => {
            if f.kind.is_some() {
                super::scope::collect_pattern_bound_names_ref(&f.pattern, out);
            }
            collect_ctor_bound_names(&f.body, out);
        }
        Stmt::Switch(sw) => {
            for case in &sw.cases {
                for s in &case.body {
                    collect_ctor_bound_names(s, out);
                }
            }
        }
        Stmt::Try(t) => {
            for s in &t.block {
                collect_ctor_bound_names(s, out);
            }
            if let Some(name) = &t.catch_param {
                out.insert(name.as_str());
            }
            if let Some(cb) = &t.catch_body {
                for s in cb {
                    collect_ctor_bound_names(s, out);
                }
            }
            if let Some(fb) = &t.finally_body {
                for s in fb {
                    collect_ctor_bound_names(s, out);
                }
            }
        }
        _ => {}
    }
}

/// Returns `true` if evaluating `fields` inline inside `ctor` could resolve an identifier
/// to one of `ctor`'s parameters or local bindings instead of the class's outer scope.
fn ctor_shadows_field_inits(ctor: &FuncDecl, fields: &[ClassField]) -> bool {
    if fields.is_empty() || (ctor.params.is_empty() && ctor.body.is_empty()) {
        return false;
    }
    if !fields.iter().any(|f| f.init.is_some()) {
        return false;
    }
    let mut bound = std::collections::HashSet::new();
    for p in ctor.params.iter() {
        super::scope::collect_pattern_bound_names_ref(&p.pattern, &mut bound);
    }
    for s in ctor.body.iter() {
        collect_ctor_bound_names(s, &mut bound);
    }
    if bound.is_empty() {
        return false;
    }
    fields.iter().any(|f| {
        f.init.as_ref().is_some_and(|init| {
            expr_has_direct_eval(init) || bound.iter().any(|&name| expr_mentions_ident(init, name))
        })
    })
}

/// Returns the hidden class-scope local that holds the function which initializes the instance
/// members of the derived class with home object binding `home`.
pub(super) fn instance_init_name(home: &str) -> String {
    format!("{home}_init")
}

pub(super) fn next_home_name() -> String {
    static NEXT_HOME_ID: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let id = NEXT_HOME_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    format!("__ecmar_home_{id}")
}

pub(super) fn func_has_super(func: &FuncDecl) -> bool {
    func.params
        .iter()
        .any(|p| pattern_has_super(&p.pattern) || p.default.as_ref().is_some_and(expr_has_super))
        || func.body.iter().any(stmt_has_super)
        || func.preparsed.as_ref().is_some_and(|p| {
            (p.flags
                & (crate::ast::PREPARSE_FLAG_USES_SUPER
                    | crate::ast::PREPARSE_FLAG_HAS_DIRECT_EVAL))
                != 0
        })
}

fn pattern_has_super(pat: &Pattern) -> bool {
    match pat {
        Pattern::Ident(_) => false,
        Pattern::Array(elems) => elems.iter().any(|e| {
            e.pattern.as_ref().is_some_and(pattern_has_super)
                || e.default.as_ref().is_some_and(expr_has_super)
        }),
        Pattern::Object(props) => props.iter().any(|p| match p {
            crate::ast::ObjectPatProp::Key {
                key,
                computed,
                pattern,
                default,
                ..
            } => {
                (*computed && expr_has_super(key))
                    || pattern_has_super(pattern)
                    || default.as_ref().is_some_and(expr_has_super)
            }
            crate::ast::ObjectPatProp::Rest(_) => false,
        }),
    }
}

fn class_header_has_super(c: &crate::ast::ClassDecl) -> bool {
    c.super_class.as_deref().is_some_and(expr_has_super)
        || c.methods
            .iter()
            .any(|m| m.computed_key.as_ref().is_some_and(expr_has_super))
        || c.fields
            .iter()
            .any(|f| f.computed_key.as_ref().is_some_and(expr_has_super))
}

fn stmt_has_super(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Function(_) => false,
        Stmt::Class(c) => class_header_has_super(c),
        Stmt::Empty | Stmt::Break(_) | Stmt::Continue(_) | Stmt::Import(_) => false,
        Stmt::Expr(e, _) | Stmt::Throw(e) => expr_has_super(e),
        Stmt::Return(opt, _) => opt.as_ref().is_some_and(expr_has_super),
        Stmt::Block(ss) | Stmt::VarDeclList(ss) => ss.iter().any(stmt_has_super),
        Stmt::VarDecl { pattern, init, .. } => {
            pattern_has_super(pattern) || init.as_deref().is_some_and(expr_has_super)
        }
        Stmt::Labeled { body, .. } => stmt_has_super(body),
        Stmt::Switch(sw) => {
            expr_has_super(&sw.discr)
                || sw.cases.iter().any(|c| {
                    c.test.as_ref().is_some_and(expr_has_super) || c.body.iter().any(stmt_has_super)
                })
        }
        Stmt::If {
            cond,
            then_branch,
            else_branch,
        } => {
            expr_has_super(cond)
                || stmt_has_super(then_branch)
                || else_branch.as_deref().is_some_and(stmt_has_super)
        }
        Stmt::While { cond, body } | Stmt::DoWhile { body, cond } => {
            expr_has_super(cond) || stmt_has_super(body)
        }
        Stmt::For(f) => {
            let init_has = match &f.init {
                Some(ForInit::Vars(_, decls)) => decls.iter().any(|(pat, e)| {
                    pattern_has_super(pat) || e.as_ref().is_some_and(expr_has_super)
                }),
                Some(ForInit::Expr(e)) => expr_has_super(e),
                None => false,
            };
            init_has
                || f.cond.as_ref().is_some_and(expr_has_super)
                || f.update.as_ref().is_some_and(expr_has_super)
                || stmt_has_super(&f.body)
        }
        Stmt::ForOf(fo) => {
            pattern_has_super(&fo.pattern)
                || expr_has_super(&fo.iterable)
                || stmt_has_super(&fo.body)
        }
        Stmt::ForIn(fi) => {
            pattern_has_super(&fi.pattern) || expr_has_super(&fi.object) || stmt_has_super(&fi.body)
        }
        Stmt::Try(t) => {
            t.block.iter().any(stmt_has_super)
                || t.catch_body
                    .as_deref()
                    .is_some_and(|ss| ss.iter().any(stmt_has_super))
                || t.finally_body
                    .as_deref()
                    .is_some_and(|ss| ss.iter().any(stmt_has_super))
        }
        Stmt::With { object, body } => expr_has_super(object) || stmt_has_super(body),
        Stmt::Export(ex) => match ex.as_ref() {
            crate::ast::ExportDecl::Default(e) => expr_has_super(e),
            crate::ast::ExportDecl::Decl(s) => stmt_has_super(s),
            crate::ast::ExportDecl::Named { .. } | crate::ast::ExportDecl::All { .. } => false,
        },
    }
}

/// Returns `true` if `expr` uses `super`, or contains a direct `eval` that could.
pub(super) fn expr_has_super(expr: &Expr) -> bool {
    expr.any_along_spine(node_has_super)
}

/// Checks one node of a chain, without its chain child.
fn node_has_super(expr: &Expr) -> bool {
    match expr {
        Expr::Super => true,
        Expr::Function(f) => f.is_arrow && func_has_super(f),
        Expr::Class(c) => class_header_has_super(c),
        Expr::Number(_)
        | Expr::BigInt(_)
        | Expr::String(_)
        | Expr::RegExp(_)
        | Expr::Bool(_)
        | Expr::Null
        | Expr::This
        | Expr::NewTarget
        | Expr::Ident(_)
        | Expr::TemplateObject(_)
        | Expr::ImportMeta => false,
        Expr::Array(elems) => elems.iter().any(|e| match e {
            crate::ast::ArrayElem::Value(x) | crate::ast::ArrayElem::Spread(x, _) => {
                expr_has_super(x)
            }
            crate::ast::ArrayElem::Hole => false,
        }),
        Expr::Object(props) => props.iter().any(|p| match p {
            crate::ast::ObjectProp::KeyValue {
                key,
                computed,
                value,
                ..
            } => (*computed && expr_has_super(key)) || expr_has_super(value),
            crate::ast::ObjectProp::Accessor { key, computed, .. } => {
                *computed && expr_has_super(key)
            }
            crate::ast::ObjectProp::Spread(x) => expr_has_super(x),
        }),
        Expr::Template(tpl) => tpl.exprs.iter().any(expr_has_super),
        Expr::Sequence(exprs) => exprs.iter().any(expr_has_super),
        Expr::Unary { arg, .. } => expr_has_super(arg),
        Expr::Update { target, .. } => expr_has_super(target),
        Expr::Binary { right, .. } => expr_has_super(right),
        Expr::HasPrivate { object, .. } => expr_has_super(object),
        Expr::Conditional {
            cond,
            then_expr,
            else_expr,
        } => expr_has_super(cond) || expr_has_super(then_expr) || expr_has_super(else_expr),
        Expr::Assign { target, value, .. } => expr_has_super(target) || expr_has_super(value),
        Expr::OptionalChain(_) | Expr::Member { .. } => false,
        Expr::Index { index, .. } => expr_has_super(index),
        Expr::Call {
            callee,
            optional: false,
            ..
        } if matches!(callee.as_ref(), Expr::Ident(n) if n == "eval") => true,
        Expr::Call { args, .. } | Expr::New { args, .. } => args.iter().any(|a| match a {
            CallArg::Value(x) | CallArg::Spread(x) => expr_has_super(x),
        }),
        Expr::Yield { arg, .. } => arg.as_deref().is_some_and(expr_has_super),
        Expr::Await { arg: e, .. } | Expr::DynamicImport { spec: e, .. } => expr_has_super(e),
    }
}

fn stmt_has_direct_eval(stmt: &Stmt) -> bool {
    stmt_has_direct_eval_mode(stmt, false)
}

fn expr_has_direct_eval(expr: &Expr) -> bool {
    expr_has_direct_eval_mode(expr, false)
}

fn stmts_have_any_direct_eval(stmts: &[Stmt]) -> bool {
    stmts.iter().any(|s| stmt_has_direct_eval_mode(s, true))
}

fn func_has_direct_eval_mode(func: &FuncDecl, include_non_arrow: bool) -> bool {
    func.params.iter().any(|p| {
        pattern_has_direct_eval_mode(&p.pattern, include_non_arrow)
            || p.default
                .as_ref()
                .is_some_and(|e| expr_has_direct_eval_mode(e, include_non_arrow))
    }) || func
        .body
        .iter()
        .any(|s| stmt_has_direct_eval_mode(s, include_non_arrow))
        || func
            .preparsed
            .as_ref()
            .is_some_and(|p| (p.flags & crate::ast::PREPARSE_FLAG_HAS_DIRECT_EVAL) != 0)
}

fn class_has_direct_eval_mode(c: &crate::ast::ClassDecl, include_non_arrow: bool) -> bool {
    c.super_class
        .as_deref()
        .is_some_and(|e| expr_has_direct_eval_mode(e, include_non_arrow))
        || c.methods.iter().any(|m| {
            m.computed_key
                .as_ref()
                .is_some_and(|e| expr_has_direct_eval_mode(e, include_non_arrow))
                || (include_non_arrow && func_has_direct_eval_mode(&m.func, include_non_arrow))
        })
        || c.fields.iter().any(|f| {
            f.computed_key
                .as_ref()
                .is_some_and(|e| expr_has_direct_eval_mode(e, include_non_arrow))
                || (include_non_arrow
                    && f.init
                        .as_ref()
                        .is_some_and(|e| expr_has_direct_eval_mode(e, include_non_arrow)))
        })
        || (include_non_arrow
            && c.static_blocks.iter().any(|b| {
                b.iter()
                    .any(|s| stmt_has_direct_eval_mode(s, include_non_arrow))
            }))
}

fn pattern_has_direct_eval_mode(pat: &Pattern, include_non_arrow: bool) -> bool {
    match pat {
        Pattern::Ident(_) => false,
        Pattern::Array(elems) => elems.iter().any(|e| {
            e.pattern
                .as_ref()
                .is_some_and(|p| pattern_has_direct_eval_mode(p, include_non_arrow))
                || e.default
                    .as_ref()
                    .is_some_and(|x| expr_has_direct_eval_mode(x, include_non_arrow))
        }),
        Pattern::Object(props) => props.iter().any(|p| match p {
            crate::ast::ObjectPatProp::Key {
                key,
                computed,
                pattern,
                default,
                ..
            } => {
                (*computed && expr_has_direct_eval_mode(key, include_non_arrow))
                    || pattern_has_direct_eval_mode(pattern, include_non_arrow)
                    || default
                        .as_ref()
                        .is_some_and(|x| expr_has_direct_eval_mode(x, include_non_arrow))
            }
            crate::ast::ObjectPatProp::Rest(_) => false,
        }),
    }
}

fn stmt_has_direct_eval_mode(stmt: &Stmt, include_non_arrow: bool) -> bool {
    match stmt {
        Stmt::Function(f) => include_non_arrow && func_has_direct_eval_mode(f, include_non_arrow),
        Stmt::Class(c) => class_has_direct_eval_mode(c, include_non_arrow),
        Stmt::Empty | Stmt::Break(_) | Stmt::Continue(_) | Stmt::Import(_) => false,
        Stmt::Expr(e, _) | Stmt::Throw(e) => expr_has_direct_eval_mode(e, include_non_arrow),
        Stmt::Return(opt, _) => opt
            .as_ref()
            .is_some_and(|e| expr_has_direct_eval_mode(e, include_non_arrow)),
        Stmt::Block(ss) | Stmt::VarDeclList(ss) => ss
            .iter()
            .any(|s| stmt_has_direct_eval_mode(s, include_non_arrow)),
        Stmt::VarDecl { pattern, init, .. } => {
            pattern_has_direct_eval_mode(pattern, include_non_arrow)
                || init
                    .as_deref()
                    .is_some_and(|e| expr_has_direct_eval_mode(e, include_non_arrow))
        }
        Stmt::Labeled { body, .. } => stmt_has_direct_eval_mode(body, include_non_arrow),
        Stmt::Switch(sw) => {
            expr_has_direct_eval_mode(&sw.discr, include_non_arrow)
                || sw.cases.iter().any(|c| {
                    c.test
                        .as_ref()
                        .is_some_and(|e| expr_has_direct_eval_mode(e, include_non_arrow))
                        || c.body
                            .iter()
                            .any(|s| stmt_has_direct_eval_mode(s, include_non_arrow))
                })
        }
        Stmt::If {
            cond,
            then_branch,
            else_branch,
        } => {
            expr_has_direct_eval_mode(cond, include_non_arrow)
                || stmt_has_direct_eval_mode(then_branch, include_non_arrow)
                || else_branch
                    .as_deref()
                    .is_some_and(|s| stmt_has_direct_eval_mode(s, include_non_arrow))
        }
        Stmt::While { cond, body } | Stmt::DoWhile { body, cond } => {
            expr_has_direct_eval_mode(cond, include_non_arrow)
                || stmt_has_direct_eval_mode(body, include_non_arrow)
        }
        Stmt::For(f) => {
            let init_has = match &f.init {
                Some(crate::ast::ForInit::Vars(_, decls)) => decls.iter().any(|(p, init)| {
                    pattern_has_direct_eval_mode(p, include_non_arrow)
                        || init
                            .as_ref()
                            .is_some_and(|e| expr_has_direct_eval_mode(e, include_non_arrow))
                }),
                Some(crate::ast::ForInit::Expr(e)) => {
                    expr_has_direct_eval_mode(e, include_non_arrow)
                }
                None => false,
            };
            init_has
                || f.cond
                    .as_ref()
                    .is_some_and(|e| expr_has_direct_eval_mode(e, include_non_arrow))
                || f.update
                    .as_ref()
                    .is_some_and(|e| expr_has_direct_eval_mode(e, include_non_arrow))
                || stmt_has_direct_eval_mode(&f.body, include_non_arrow)
        }
        Stmt::ForIn(fi) => {
            pattern_has_direct_eval_mode(&fi.pattern, include_non_arrow)
                || expr_has_direct_eval_mode(&fi.object, include_non_arrow)
                || stmt_has_direct_eval_mode(&fi.body, include_non_arrow)
        }
        Stmt::ForOf(fo) => {
            pattern_has_direct_eval_mode(&fo.pattern, include_non_arrow)
                || expr_has_direct_eval_mode(&fo.iterable, include_non_arrow)
                || stmt_has_direct_eval_mode(&fo.body, include_non_arrow)
        }
        Stmt::Try(t) => {
            t.block
                .iter()
                .any(|s| stmt_has_direct_eval_mode(s, include_non_arrow))
                || t.catch_body.as_ref().is_some_and(|b| {
                    b.iter()
                        .any(|s| stmt_has_direct_eval_mode(s, include_non_arrow))
                })
                || t.finally_body.as_ref().is_some_and(|b| {
                    b.iter()
                        .any(|s| stmt_has_direct_eval_mode(s, include_non_arrow))
                })
        }
        Stmt::With { object, body } => {
            expr_has_direct_eval_mode(object, include_non_arrow)
                || stmt_has_direct_eval_mode(body, include_non_arrow)
        }
        Stmt::Export(ex) => match ex.as_ref() {
            crate::ast::ExportDecl::Default(e) => expr_has_direct_eval_mode(e, include_non_arrow),
            crate::ast::ExportDecl::Decl(s) => stmt_has_direct_eval_mode(s, include_non_arrow),
            crate::ast::ExportDecl::Named { .. } | crate::ast::ExportDecl::All { .. } => false,
        },
    }
}

fn expr_has_direct_eval_mode(expr: &Expr, include_non_arrow: bool) -> bool {
    expr.any_along_spine(|node| node_has_direct_eval_mode(node, include_non_arrow))
}

/// Checks one node of a chain, without its chain child.
fn node_has_direct_eval_mode(expr: &Expr, include_non_arrow: bool) -> bool {
    match expr {
        Expr::Call {
            callee,
            args,
            optional,
            ..
        } => {
            (!optional && matches!(callee.as_ref(), Expr::Ident(n) if n == "eval"))
                || args.iter().any(|a| match a {
                    CallArg::Value(x) | CallArg::Spread(x) => {
                        expr_has_direct_eval_mode(x, include_non_arrow)
                    }
                })
        }
        Expr::New { args, .. } => args.iter().any(|a| match a {
            CallArg::Value(x) | CallArg::Spread(x) => {
                expr_has_direct_eval_mode(x, include_non_arrow)
            }
        }),
        Expr::Function(f) => {
            (f.is_arrow || include_non_arrow) && func_has_direct_eval_mode(f, include_non_arrow)
        }
        Expr::Class(c) => class_has_direct_eval_mode(c, include_non_arrow),
        Expr::Number(_)
        | Expr::BigInt(_)
        | Expr::String(_)
        | Expr::RegExp(_)
        | Expr::Bool(_)
        | Expr::Null
        | Expr::This
        | Expr::Super
        | Expr::NewTarget
        | Expr::Ident(_)
        | Expr::TemplateObject(_)
        | Expr::ImportMeta => false,
        Expr::Array(elems) => elems.iter().any(|e| match e {
            crate::ast::ArrayElem::Value(x) | crate::ast::ArrayElem::Spread(x, _) => {
                expr_has_direct_eval_mode(x, include_non_arrow)
            }
            crate::ast::ArrayElem::Hole => false,
        }),
        Expr::Object(props) => props.iter().any(|p| match p {
            crate::ast::ObjectProp::KeyValue {
                key,
                computed,
                value,
                ..
            } => {
                (*computed && expr_has_direct_eval_mode(key, include_non_arrow))
                    || expr_has_direct_eval_mode(value, include_non_arrow)
            }
            crate::ast::ObjectProp::Accessor {
                key,
                computed,
                func,
                ..
            } => {
                (*computed && expr_has_direct_eval_mode(key, include_non_arrow))
                    || (include_non_arrow && func_has_direct_eval_mode(func, include_non_arrow))
            }
            crate::ast::ObjectProp::Spread(x) => expr_has_direct_eval_mode(x, include_non_arrow),
        }),
        Expr::Template(tpl) => tpl
            .exprs
            .iter()
            .any(|e| expr_has_direct_eval_mode(e, include_non_arrow)),
        Expr::Sequence(exprs) => exprs
            .iter()
            .any(|e| expr_has_direct_eval_mode(e, include_non_arrow)),
        Expr::Unary { arg, .. } => expr_has_direct_eval_mode(arg, include_non_arrow),
        Expr::Update { target, .. } => expr_has_direct_eval_mode(target, include_non_arrow),
        Expr::Binary { right, .. } => expr_has_direct_eval_mode(right, include_non_arrow),
        Expr::HasPrivate { object, .. } => expr_has_direct_eval_mode(object, include_non_arrow),
        Expr::Conditional {
            cond,
            then_expr,
            else_expr,
        } => {
            expr_has_direct_eval_mode(cond, include_non_arrow)
                || expr_has_direct_eval_mode(then_expr, include_non_arrow)
                || expr_has_direct_eval_mode(else_expr, include_non_arrow)
        }
        Expr::Assign { target, value, .. } => {
            expr_has_direct_eval_mode(target, include_non_arrow)
                || expr_has_direct_eval_mode(value, include_non_arrow)
        }
        Expr::OptionalChain(_) | Expr::Member { .. } => false,
        Expr::Index { index, .. } => expr_has_direct_eval_mode(index, include_non_arrow),
        Expr::Yield { arg, .. } => arg
            .as_deref()
            .is_some_and(|e| expr_has_direct_eval_mode(e, include_non_arrow)),
        Expr::Await { arg: e, .. } => expr_has_direct_eval_mode(e, include_non_arrow),
        Expr::DynamicImport { spec, options, .. } => {
            expr_has_direct_eval_mode(spec, include_non_arrow)
                || options
                    .as_deref()
                    .is_some_and(|o| expr_has_direct_eval_mode(o, include_non_arrow))
        }
    }
}

fn func_has_outer_new_target(func: &FuncDecl) -> bool {
    func.params.iter().any(|p| {
        pattern_has_outer_new_target(&p.pattern)
            || p.default.as_ref().is_some_and(expr_has_outer_new_target)
    }) || func.body.iter().any(stmt_has_outer_new_target)
}

fn pattern_has_outer_new_target(pat: &Pattern) -> bool {
    match pat {
        Pattern::Ident(_) => false,
        Pattern::Array(elems) => elems.iter().any(|e| {
            e.pattern.as_ref().is_some_and(pattern_has_outer_new_target)
                || e.default.as_ref().is_some_and(expr_has_outer_new_target)
        }),
        Pattern::Object(props) => props.iter().any(|p| match p {
            crate::ast::ObjectPatProp::Key {
                key,
                computed,
                pattern,
                default,
                ..
            } => {
                (*computed && expr_has_outer_new_target(key))
                    || pattern_has_outer_new_target(pattern)
                    || default.as_ref().is_some_and(expr_has_outer_new_target)
            }
            crate::ast::ObjectPatProp::Rest(_) => false,
        }),
    }
}

fn class_header_has_outer_new_target(class: &ClassDecl) -> bool {
    class
        .super_class
        .as_deref()
        .is_some_and(expr_has_outer_new_target)
        || class.methods.iter().any(|m| {
            m.computed_key
                .as_ref()
                .is_some_and(expr_has_outer_new_target)
        })
        || class.fields.iter().any(|f| {
            f.computed_key
                .as_ref()
                .is_some_and(expr_has_outer_new_target)
        })
}

fn stmt_has_outer_new_target(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Function(_)
        | Stmt::Empty
        | Stmt::Break(_)
        | Stmt::Continue(_)
        | Stmt::Import(_)
        | Stmt::Export(_) => false,
        Stmt::Class(c) => class_header_has_outer_new_target(c),
        Stmt::Expr(e, _) | Stmt::Throw(e) => expr_has_outer_new_target(e),
        Stmt::Return(opt, _) => opt.as_ref().is_some_and(expr_has_outer_new_target),
        Stmt::Block(ss) | Stmt::VarDeclList(ss) => ss.iter().any(stmt_has_outer_new_target),
        Stmt::VarDecl { pattern, init, .. } => {
            pattern_has_outer_new_target(pattern)
                || init.as_deref().is_some_and(expr_has_outer_new_target)
        }
        Stmt::Labeled { body, .. } => stmt_has_outer_new_target(body),
        Stmt::Switch(sw) => {
            expr_has_outer_new_target(&sw.discr)
                || sw.cases.iter().any(|c| {
                    c.test.as_ref().is_some_and(expr_has_outer_new_target)
                        || c.body.iter().any(stmt_has_outer_new_target)
                })
        }
        Stmt::If {
            cond,
            then_branch,
            else_branch,
        } => {
            expr_has_outer_new_target(cond)
                || stmt_has_outer_new_target(then_branch)
                || else_branch
                    .as_deref()
                    .is_some_and(stmt_has_outer_new_target)
        }
        Stmt::While { cond, body } | Stmt::DoWhile { body, cond } => {
            expr_has_outer_new_target(cond) || stmt_has_outer_new_target(body)
        }
        Stmt::For(f) => {
            let init_has = match &f.init {
                Some(crate::ast::ForInit::Vars(_, decls)) => decls.iter().any(|(p, init)| {
                    pattern_has_outer_new_target(p)
                        || init.as_ref().is_some_and(expr_has_outer_new_target)
                }),
                Some(crate::ast::ForInit::Expr(e)) => expr_has_outer_new_target(e),
                None => false,
            };
            init_has
                || f.cond.as_ref().is_some_and(expr_has_outer_new_target)
                || f.update.as_ref().is_some_and(expr_has_outer_new_target)
                || stmt_has_outer_new_target(&f.body)
        }
        Stmt::ForIn(fi) => {
            pattern_has_outer_new_target(&fi.pattern)
                || expr_has_outer_new_target(&fi.object)
                || stmt_has_outer_new_target(&fi.body)
        }
        Stmt::ForOf(fo) => {
            pattern_has_outer_new_target(&fo.pattern)
                || expr_has_outer_new_target(&fo.iterable)
                || stmt_has_outer_new_target(&fo.body)
        }
        Stmt::Try(t) => {
            t.block.iter().any(stmt_has_outer_new_target)
                || t.catch_body
                    .as_ref()
                    .is_some_and(|b| b.iter().any(stmt_has_outer_new_target))
                || t.finally_body
                    .as_ref()
                    .is_some_and(|b| b.iter().any(stmt_has_outer_new_target))
        }
        Stmt::With { object, body } => {
            expr_has_outer_new_target(object) || stmt_has_outer_new_target(body)
        }
    }
}

fn expr_has_outer_new_target(expr: &Expr) -> bool {
    expr.any_along_spine(node_has_outer_new_target)
}

/// Checks one node of a chain, without its chain child.
fn node_has_outer_new_target(expr: &Expr) -> bool {
    match expr {
        Expr::NewTarget => true,
        Expr::Function(f) => f.is_arrow && func_has_outer_new_target(f),
        Expr::Class(c) => class_header_has_outer_new_target(c),
        Expr::Number(_)
        | Expr::BigInt(_)
        | Expr::String(_)
        | Expr::RegExp(_)
        | Expr::Bool(_)
        | Expr::Null
        | Expr::This
        | Expr::Super
        | Expr::Ident(_)
        | Expr::TemplateObject(_)
        | Expr::ImportMeta => false,
        Expr::Array(elems) => elems.iter().any(|e| match e {
            crate::ast::ArrayElem::Value(x) | crate::ast::ArrayElem::Spread(x, _) => {
                expr_has_outer_new_target(x)
            }
            crate::ast::ArrayElem::Hole => false,
        }),
        Expr::Object(props) => props.iter().any(|p| match p {
            crate::ast::ObjectProp::KeyValue {
                key,
                computed,
                value,
                ..
            } => (*computed && expr_has_outer_new_target(key)) || expr_has_outer_new_target(value),
            crate::ast::ObjectProp::Accessor { key, computed, .. } => {
                *computed && expr_has_outer_new_target(key)
            }
            crate::ast::ObjectProp::Spread(x) => expr_has_outer_new_target(x),
        }),
        Expr::Template(tpl) => tpl.exprs.iter().any(expr_has_outer_new_target),
        Expr::Sequence(exprs) => exprs.iter().any(expr_has_outer_new_target),
        Expr::Unary { arg, .. } => expr_has_outer_new_target(arg),
        Expr::Update { target, .. } => expr_has_outer_new_target(target),
        Expr::Binary { right, .. } => expr_has_outer_new_target(right),
        Expr::HasPrivate { object, .. } => expr_has_outer_new_target(object),
        Expr::Conditional {
            cond,
            then_expr,
            else_expr,
        } => {
            expr_has_outer_new_target(cond)
                || expr_has_outer_new_target(then_expr)
                || expr_has_outer_new_target(else_expr)
        }
        Expr::Assign { target, value, .. } => {
            expr_has_outer_new_target(target) || expr_has_outer_new_target(value)
        }
        Expr::OptionalChain(_) | Expr::Member { .. } => false,
        Expr::Index { index, .. } => expr_has_outer_new_target(index),
        Expr::Call { args, .. } | Expr::New { args, .. } => args.iter().any(|a| match a {
            CallArg::Value(x) | CallArg::Spread(x) => expr_has_outer_new_target(x),
        }),
        Expr::Yield { arg, .. } => arg.as_deref().is_some_and(expr_has_outer_new_target),
        Expr::Await { arg: e, .. } | Expr::DynamicImport { spec: e, .. } => {
            expr_has_outer_new_target(e)
        }
    }
}

/// Whether compiling `expr` writes its destination only once, with the final value.
fn expr_writes_dst_once(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Number(_)
            | Expr::BigInt(_)
            | Expr::String(_)
            | Expr::RegExp(_)
            | Expr::Bool(_)
            | Expr::Null
            | Expr::This
            | Expr::Ident(_)
            | Expr::Function(_)
    )
}

fn scan_using_decls(stmt: &Stmt, has_using: &mut bool, has_await_using: &mut bool) {
    match stmt {
        Stmt::VarDecl {
            kind: VarKind::Using,
            ..
        } => *has_using = true,
        Stmt::VarDecl {
            kind: VarKind::AwaitUsing,
            ..
        } => {
            *has_using = true;
            *has_await_using = true;
        }
        Stmt::VarDeclList(decls) => {
            for d in decls {
                scan_using_decls(d, has_using, has_await_using);
            }
        }
        _ => {}
    }
}

fn rewrite_using_stmt(stmt: &Stmt, stack_name: &str, await_flag: Option<&str>) -> Stmt {
    match stmt {
        Stmt::VarDecl {
            kind,
            pattern,
            init,
            ..
        } if matches!(kind, VarKind::Using | VarKind::AwaitUsing) => {
            let init_expr = init
                .as_deref()
                .cloned()
                .unwrap_or_else(|| Expr::Ident("undefined".into()));
            let is_await = *kind == VarKind::AwaitUsing;
            let mark_awaited = if is_await {
                await_flag.map(|flag| {
                    Stmt::Expr(
                        Expr::Assign {
                            op: AssignOp::Assign,
                            target: Box::new(Expr::Ident(flag.into())),
                            value: Box::new(Expr::Bool(true)),
                            offset: u32::MAX,
                        },
                        u32::MAX,
                    )
                })
            } else {
                None
            };
            if let Pattern::Ident(name) = pattern {
                // Keep the initializer unwrapped so NamedEvaluation sets `.name` on
                // anonymous functions/classes before registering the resource.
                let mut stmts = vec![
                    Stmt::VarDecl {
                        kind: VarKind::Const,
                        pattern: Pattern::Ident(name.clone()),
                        init: Some(Box::new(init_expr)),
                        init_offset: u32::MAX,
                    },
                    Stmt::Expr(
                        Expr::Call {
                            callee: Link::new(Expr::Member {
                                object: Link::new(Expr::Ident(stack_name.into())),
                                property: "use".into(),
                                optional: false,
                                offset: u32::MAX,
                            }),
                            args: vec![CallArg::Value(Expr::Ident(name.clone()))],
                            optional: false,
                            offset: u32::MAX,
                        },
                        u32::MAX,
                    ),
                ];
                if let Some(mark) = mark_awaited {
                    stmts.push(mark);
                }
                Stmt::VarDeclList(stmts)
            } else {
                let decl = Stmt::VarDecl {
                    kind: VarKind::Const,
                    pattern: pattern.clone(),
                    init: Some(Box::new(Expr::Call {
                        callee: Link::new(Expr::Member {
                            object: Link::new(Expr::Ident(stack_name.into())),
                            property: "use".into(),
                            optional: false,
                            offset: u32::MAX,
                        }),
                        args: vec![CallArg::Value(init_expr)],
                        optional: false,
                        offset: u32::MAX,
                    })),
                    init_offset: u32::MAX,
                };
                if let Some(mark) = mark_awaited {
                    Stmt::VarDeclList(vec![decl, mark])
                } else {
                    decl
                }
            }
        }
        Stmt::VarDeclList(decls) => Stmt::VarDeclList(
            decls
                .iter()
                .map(|d| rewrite_using_stmt(d, stack_name, await_flag))
                .collect(),
        ),
        other => other.clone(),
    }
}

/// Desugars direct `using` / `await using` declarations in `stmts` into a hidden
/// `DisposableStack` / `AsyncDisposableStack` wrapped in `try { ... } finally { ... }`.
/// Returns `None` when `stmts` contains no direct `using` or `await using` declarations.
pub(super) fn desugar_using_stmts(stmts: &[Stmt]) -> Option<Vec<Stmt>> {
    let mut has_using = false;
    let mut has_await_using = false;
    for s in stmts {
        scan_using_decls(s, &mut has_using, &mut has_await_using);
    }
    if !has_using {
        return None;
    }
    let stack_name = next_using_name();
    let await_flag = has_await_using.then(next_using_name);
    let ctor_name = if has_await_using {
        "AsyncDisposableStack"
    } else {
        "DisposableStack"
    };
    let stack_decl = Stmt::VarDecl {
        kind: VarKind::Const,
        pattern: Pattern::Ident(stack_name.clone()),
        init: Some(Box::new(Expr::New {
            callee: Link::new(Expr::Ident(ctor_name.into())),
            args: Vec::new(),
            offset: u32::MAX,
        })),
        init_offset: u32::MAX,
    };
    let rewritten: Vec<Stmt> = stmts
        .iter()
        .map(|s| rewrite_using_stmt(s, &stack_name, await_flag.as_deref()))
        .collect();
    let dispose_call = Expr::Call {
        callee: Link::new(Expr::Member {
            object: Link::new(Expr::Ident(stack_name)),
            property: if has_await_using {
                "disposeAsync".into()
            } else {
                "dispose".into()
            },
            optional: false,
            offset: u32::MAX,
        }),
        args: Vec::new(),
        optional: false,
        offset: u32::MAX,
    };
    let mut out = vec![stack_decl];
    let finally_stmt = if let Some(flag_name) = await_flag {
        out.push(Stmt::VarDecl {
            kind: VarKind::Let,
            pattern: Pattern::Ident(flag_name.clone()),
            init: Some(Box::new(Expr::Bool(false))),
            init_offset: u32::MAX,
        });
        Stmt::If {
            cond: Expr::Ident(flag_name),
            then_branch: Box::new(Stmt::Expr(
                Expr::Await {
                    arg: Box::new(dispose_call.clone()),
                    offset: u32::MAX,
                },
                u32::MAX,
            )),
            else_branch: Some(Box::new(Stmt::Expr(dispose_call, u32::MAX))),
        }
    } else {
        Stmt::Expr(dispose_call, u32::MAX)
    };
    let try_stmt = Stmt::Try(Box::new(TryStmt {
        block: vec![Stmt::Block(rewritten)],
        catch_param: None,
        catch_body: None,
        finally_body: Some(vec![finally_stmt]),
    }));
    out.push(try_stmt);
    Some(out)
}

/// Mirrors Annex B.3.3 function-declaration pointer entries from `orig_stmts`
/// onto their cloned counterparts inside `cloned_stmts`.
fn copy_annex_b_fn_ptrs(
    orig_stmts: &[Stmt],
    cloned_stmts: &[Stmt],
    ptrs: &mut std::collections::HashSet<usize>,
) {
    for (orig, cloned) in orig_stmts.iter().zip(cloned_stmts.iter()) {
        copy_annex_b_fn_ptrs_stmt(orig, cloned, ptrs);
    }
}

fn copy_annex_b_fn_ptrs_stmt(
    orig: &Stmt,
    cloned: &Stmt,
    ptrs: &mut std::collections::HashSet<usize>,
) {
    match (orig, cloned) {
        (Stmt::Function(orig_f), Stmt::Function(cloned_f)) => {
            let orig_ptr = std::ptr::from_ref::<FuncDecl>(orig_f) as usize;
            if ptrs.contains(&orig_ptr) {
                ptrs.insert(std::ptr::from_ref::<FuncDecl>(cloned_f) as usize);
            }
        }
        (Stmt::Block(os), Stmt::Block(cs)) => copy_annex_b_fn_ptrs(os, cs, ptrs),
        (
            Stmt::If {
                then_branch: ot,
                else_branch: oe,
                ..
            },
            Stmt::If {
                then_branch: ct,
                else_branch: ce,
                ..
            },
        ) => {
            copy_annex_b_fn_ptrs_stmt(ot, ct, ptrs);
            if let (Some(oe), Some(ce)) = (oe.as_deref(), ce.as_deref()) {
                copy_annex_b_fn_ptrs_stmt(oe, ce, ptrs);
            }
        }
        (Stmt::While { body: ob, .. }, Stmt::While { body: cb, .. })
        | (Stmt::DoWhile { body: ob, .. }, Stmt::DoWhile { body: cb, .. })
        | (Stmt::With { body: ob, .. }, Stmt::With { body: cb, .. })
        | (Stmt::Labeled { body: ob, .. }, Stmt::Labeled { body: cb, .. }) => {
            copy_annex_b_fn_ptrs_stmt(ob, cb, ptrs);
        }
        (Stmt::For(of), Stmt::For(cf)) => {
            copy_annex_b_fn_ptrs_stmt(&of.body, &cf.body, ptrs);
        }
        (Stmt::ForIn(of), Stmt::ForIn(cf)) => {
            copy_annex_b_fn_ptrs_stmt(&of.body, &cf.body, ptrs);
        }
        (Stmt::ForOf(of), Stmt::ForOf(cf)) => {
            copy_annex_b_fn_ptrs_stmt(&of.body, &cf.body, ptrs);
        }
        (Stmt::Switch(os), Stmt::Switch(cs)) => {
            for (o_case, c_case) in os.cases.iter().zip(cs.cases.iter()) {
                copy_annex_b_fn_ptrs(&o_case.body, &c_case.body, ptrs);
            }
        }
        (Stmt::Try(ot), Stmt::Try(ct)) => {
            copy_annex_b_fn_ptrs(&ot.block, &ct.block, ptrs);
            if let (Some(oc), Some(cc)) = (ot.catch_body.as_deref(), ct.catch_body.as_deref()) {
                copy_annex_b_fn_ptrs(oc, cc, ptrs);
            }
            if let (Some(of), Some(cf)) = (ot.finally_body.as_deref(), ct.finally_body.as_deref()) {
                copy_annex_b_fn_ptrs(of, cf, ptrs);
            }
        }
        _ => {}
    }
}

impl Compiler {
    pub(super) fn compile_stmt(&mut self, stmt: &Stmt) -> EcmaResult<()> {
        match stmt {
            Stmt::Empty => Ok(()),
            Stmt::Expr(expr, stmt_offset) => self.with_saved_regs(|c| {
                let tmp = c.alloc_temp()?;
                // An expression statement's completion value is discarded, so postfix
                // `x++`/`x--` is observably identical to prefix `++x`/`--x`.
                if let Expr::Update {
                    target,
                    increment,
                    prefix: false,
                    offset,
                } = expr
                {
                    c.compile_update(target, *increment, true, *offset, tmp)
                } else {
                    if *stmt_offset != u32::MAX {
                        c.cur_mut()?.record_offset(*stmt_offset);
                    }
                    c.compile_expr(expr, tmp)
                }
            }),
            Stmt::VarDeclList(decls) => {
                for d in decls {
                    self.compile_stmt(d)?;
                }
                Ok(())
            }
            Stmt::Block(stmts) => {
                if let Some(desugared) = desugar_using_stmts(stmts) {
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
                        self.compile_stmt(s)?;
                    }
                    self.pop_scope()
                }
            }
            Stmt::VarDecl {
                kind,
                pattern,
                init,
                init_offset,
            } => self.compile_var_decl(*kind, pattern, init.as_deref(), *init_offset),
            Stmt::Function(func) => self.compile_func_stmt(func),
            Stmt::Class(class) => self.compile_class_stmt(class),
            Stmt::Return(expr, kw_offset) => self.with_saved_regs(|c| {
                let reg = c.alloc_temp()?;
                if let Some(e) = expr {
                    if *kw_offset != u32::MAX && matches!(e, Expr::Ident(_)) {
                        c.cur_mut()?.record_offset(*kw_offset);
                    }
                    c.compile_expr(e, reg)?;
                    // `return expr` in an async generator awaits before unwinding.
                    let cur = c.cur()?;
                    if cur.is_async && cur.is_generator {
                        c.cur_mut()?.emit(OpCode::Await { dst: reg, src: reg });
                    }
                } else {
                    c.cur_mut()?.emit(OpCode::LoadUndef { dst: reg });
                }
                c.emit_finally_unwind(0)?;
                if c.cur()?.is_derived_ctor && c.cur()?.uses_derived_this_box {
                    if expr.is_some() {
                        let j_undef = c.cur_mut()?.emit(OpCode::JumpIfUndef {
                            val: reg,
                            target: 0,
                        });
                        let j_ret = c.cur_mut()?.emit(OpCode::Jump { target: 0 });
                        let undef_pc = c.cur()?.code.len() as u32;
                        c.cur_mut()?.patch_jump(j_undef, undef_pc);
                        c.emit_load_this(reg)?;
                        let ret_pc = c.cur()?.code.len() as u32;
                        c.cur_mut()?.patch_jump(j_ret, ret_pc);
                    } else {
                        c.emit_load_this(reg)?;
                    }
                }
                c.cur_mut()?.emit(OpCode::Return { src: reg });
                Ok(())
            }),
            Stmt::Throw(expr) => self.with_saved_regs(|c| {
                let reg = c.alloc_temp()?;
                c.compile_expr(expr, reg)?;
                c.cur_mut()?.emit(OpCode::Throw { src: reg });
                Ok(())
            }),
            Stmt::Break(label) => {
                let target_idx = {
                    let state = self.cur()?;
                    match label {
                        Some(lbl) => state
                            .loops
                            .iter()
                            .rposition(|ctx| ctx.labels.iter().any(|l| l == lbl)),
                        None => state.loops.len().checked_sub(1),
                    }
                };
                let Some(target_idx) = target_idx else {
                    return Err(EcmaError::SyntaxError("Illegal break statement".into()));
                };
                let target_depth = self.cur()?.loops[target_idx].scope_depth;
                self.emit_finally_unwind(target_idx + 1)?;
                self.emit_pop_contexts_above(target_depth)?;
                let j = self.cur_mut()?.emit(OpCode::Jump { target: 0 });
                if let Some(loop_ctx) = self.cur_mut()?.loops.get_mut(target_idx) {
                    loop_ctx.break_jumps.push(j);
                }
                Ok(())
            }
            Stmt::Continue(label) => {
                let target_idx = {
                    let state = self.cur()?;
                    match label {
                        Some(lbl) => state
                            .loops
                            .iter()
                            .rposition(|ctx| !ctx.is_switch && ctx.labels.iter().any(|l| l == lbl)),
                        None => state.loops.iter().rposition(|ctx| !ctx.is_switch),
                    }
                };
                let Some(target_idx) = target_idx else {
                    return Err(EcmaError::SyntaxError("Illegal continue statement".into()));
                };
                let target_depth = self.cur()?.loops[target_idx].scope_depth;
                self.emit_finally_unwind(target_idx + 1)?;
                self.emit_pop_contexts_above(target_depth)?;
                let j = self.cur_mut()?.emit(OpCode::Jump { target: 0 });
                if let Some(loop_ctx) = self.cur_mut()?.loops.get_mut(target_idx) {
                    loop_ctx.continue_jumps.push(j);
                }
                Ok(())
            }
            Stmt::Labeled { label, body } => self.compile_labeled(label, body),
            Stmt::Switch(sw) => self.compile_switch(&sw.discr, &sw.cases),
            Stmt::If {
                cond,
                then_branch,
                else_branch,
            } => self.compile_if(cond, then_branch, else_branch.as_deref()),
            Stmt::While { cond, body } => self.compile_while(cond, body),
            Stmt::DoWhile { body, cond } => self.compile_do_while(body, cond),
            Stmt::For(f) => {
                self.compile_for(f.init.as_ref(), f.cond.as_ref(), f.update.as_ref(), &f.body)
            }
            Stmt::ForOf(fo) => self.compile_for_of(
                fo.kind,
                &fo.pattern,
                &fo.iterable,
                &fo.body,
                fo.is_await,
                fo.iterable_offset,
                fo.binding_offset,
            ),
            Stmt::ForIn(fi) => self.compile_for_in(fi.kind, &fi.pattern, &fi.object, &fi.body),
            Stmt::Try(try_stmt) => self.compile_try(try_stmt),
            Stmt::With { object, body } => self.compile_with(object, body),
            Stmt::Import(_) => Ok(()),
            Stmt::Export(export) => self.compile_export(export),
        }
    }

    fn compile_export(&mut self, export: &crate::ast::ExportDecl) -> EcmaResult<()> {
        match export {
            crate::ast::ExportDecl::Default(expr) => match &**expr {
                Expr::Function(f) if f.name.is_some() => {
                    self.compile_func_stmt(f)?;
                    if self.is_module
                        && let Some(name) = f.name.as_deref()
                        && self.exported_bindings.get(name).map(String::as_str) != Some("default")
                        && let Some((reg, _)) = self.lookup_local_in_scope(name)
                    {
                        self.emit_load_local(reg)?;
                        self.emit_set_module_export("default", reg)?;
                    }
                    Ok(())
                }
                Expr::Class(c) if c.name.is_some() => {
                    let class_name = c.name.clone().unwrap_or_default();
                    let reg = match self.lookup_local_in_scope(&class_name) {
                        Some((existing, _)) => existing,
                        None => self.declare_local(&class_name, false)?,
                    };
                    self.compile_class_value_with_binding(c, reg, None, None)?;
                    self.emit_sync_local(reg)?;
                    self.set_local_tdz(reg, false);
                    if self.is_module && self.funcs.len() == 1 && self.cur()?.scope_depth == 0 {
                        self.sync_module_export_if_needed(&class_name, reg)?;
                    }
                    if self.is_module
                        && self.exported_bindings.get(&class_name).map(String::as_str)
                            != Some("default")
                    {
                        self.emit_set_module_export("default", reg)?;
                    }
                    Ok(())
                }
                _ => self.with_saved_regs(|c| {
                    let tmp = c.alloc_temp()?;
                    c.compile_expr_named(expr, tmp, "default")?;
                    if c.is_module {
                        c.emit_set_module_export("default", tmp)?;
                    }
                    Ok(())
                }),
            },
            crate::ast::ExportDecl::Decl(inner) => {
                self.compile_stmt(inner)?;
                Ok(())
            }
            crate::ast::ExportDecl::Named {
                specs,
                source: None,
                ..
            } => {
                if self.is_module {
                    for spec in specs {
                        self.with_saved_regs(|c| {
                            let tmp = c.alloc_temp()?;
                            c.emit_read_ident(&spec.local, tmp)?;
                            c.emit_set_module_export(&spec.exported, tmp)?;
                            Ok(())
                        })?;
                    }
                }
                Ok(())
            }
            crate::ast::ExportDecl::Named {
                source: Some(_), ..
            }
            | crate::ast::ExportDecl::All { .. } => Ok(()),
        }
    }

    pub(super) fn emit_set_module_export(
        &mut self,
        export_name: &str,
        val_reg: u16,
    ) -> EcmaResult<()> {
        self.with_saved_regs(|c| {
            let ns_reg = c.alloc_temp()?;
            let depth = c.module_ctx_depth()?;
            c.cur_mut()?.emit(OpCode::LoadCtx {
                dst: ns_reg,
                depth,
                slot: 0,
            });
            let name_idx = c.cur_mut()?.add_string_const(export_name)?;
            let ic_idx = c.cur_mut()?.add_ic()?;
            c.cur_mut()?.emit(OpCode::SetPropIc {
                obj: ns_reg,
                name_idx,
                val: val_reg,
                ic_idx,
            });
            Ok(())
        })
    }

    pub(super) fn is_module_top_level_binding(&self, frame_idx: usize, name: &str) -> bool {
        if !self.is_module {
            return false;
        }
        for idx in (1..=frame_idx).rev() {
            if self.resolve_local_at(idx, name).is_some() {
                return false;
            }
        }
        self.is_local_at_depth_zero(0, name)
    }

    pub(super) fn sync_module_export_if_needed(
        &mut self,
        name: &str,
        val_reg: u16,
    ) -> EcmaResult<()> {
        let frame_idx = self.funcs.len().saturating_sub(1);
        if self.is_module
            && self.is_module_top_level_binding(frame_idx, name)
            && let Some(exp) = self.exported_bindings.get(name).cloned()
        {
            self.emit_set_module_export(&exp, val_reg)?;
        }
        Ok(())
    }

    fn compile_labeled(&mut self, label: &str, body: &Stmt) -> EcmaResult<()> {
        self.compile_labeled_with_result(label, body, None)
    }

    pub(super) fn compile_labeled_with_result(
        &mut self,
        label: &str,
        body: &Stmt,
        result_reg: Option<u16>,
    ) -> EcmaResult<()> {
        let is_breakable_target = matches!(
            body,
            Stmt::While { .. }
                | Stmt::DoWhile { .. }
                | Stmt::For(_)
                | Stmt::ForOf(_)
                | Stmt::ForIn(_)
                | Stmt::Switch(_)
                | Stmt::Labeled { .. }
        );
        if is_breakable_target {
            self.cur_mut()?.pending_labels.push(label.to_owned());
            let res = match result_reg {
                Some(r) => self.compile_script_stmt(body, r),
                None => self.compile_stmt(body),
            };
            self.cur_mut()?.pending_labels.clear();
            return res;
        }
        let mut labels = std::mem::take(&mut self.cur_mut()?.pending_labels);
        labels.push(label.to_owned());
        let scope_depth = self.cur()?.scope_depth;
        self.cur_mut()?.loops.push(LoopCtx {
            labels,
            is_switch: true,
            break_jumps: Vec::new(),
            continue_jumps: Vec::new(),
            scope_depth,
        });
        let res = match result_reg {
            Some(r) => self.compile_script_stmt(body, r),
            None => self.compile_stmt(body),
        };
        let end = self.cur()?.code.len() as u32;
        if let Some(ctx) = self.cur_mut()?.loops.pop() {
            for j in ctx.break_jumps {
                self.cur_mut()?.patch_jump(j, end);
            }
        }
        res
    }

    fn compile_switch(&mut self, discr: &crate::ast::Expr, cases: &[SwitchCase]) -> EcmaResult<()> {
        self.compile_switch_with_result(discr, cases, None)
    }

    pub(super) fn compile_switch_with_result(
        &mut self,
        discr: &crate::ast::Expr,
        cases: &[SwitchCase],
        result_reg: Option<u16>,
    ) -> EcmaResult<()> {
        let labels = std::mem::take(&mut self.cur_mut()?.pending_labels);
        if let Some(r) = result_reg {
            self.cur_mut()?.emit(OpCode::LoadUndef { dst: r });
        }
        let discr_reg = self.alloc_temp()?;
        self.compile_expr(discr, discr_reg)?;
        self.push_scope()?;
        let local_start = self.cur()?.locals.len();
        for case in cases {
            self.predeclare_bindings(&case.body)?;
        }
        self.enable_scope_runtime_tdz(local_start)?;
        for case in cases {
            self.preinit_block_functions(&case.body)?;
        }

        let mut case_jumps: Vec<(usize, usize)> = Vec::new();
        let mut default_idx: Option<usize> = None;
        let test_reg = self.alloc_temp()?;
        let cmp_reg = self.alloc_temp()?;
        for (i, case) in cases.iter().enumerate() {
            if let Some(test_expr) = &case.test {
                self.compile_expr(test_expr, test_reg)?;
                self.cur_mut()?.emit(OpCode::StrictEq {
                    dst: cmp_reg,
                    a: discr_reg,
                    b: test_reg,
                });
                let j = self.cur_mut()?.emit(OpCode::JumpIfTrue {
                    cond: cmp_reg,
                    target: 0,
                });
                case_jumps.push((i, j));
            } else {
                if default_idx.is_some() {
                    return Err(EcmaError::SyntaxError(
                        "More than one default clause in switch statement".into(),
                    ));
                }
                default_idx = Some(i);
            }
        }

        let j_default_or_end = self.cur_mut()?.emit(OpCode::Jump { target: 0 });
        let scope_depth = self.cur()?.scope_depth;
        self.cur_mut()?.loops.push(LoopCtx {
            labels,
            is_switch: true,
            break_jumps: Vec::new(),
            continue_jumps: Vec::new(),
            scope_depth,
        });

        let mut case_starts = vec![0u32; cases.len()];
        for (i, case) in cases.iter().enumerate() {
            case_starts[i] = self.cur()?.code.len() as u32;
            for s in &case.body {
                if let Some(r) = result_reg {
                    self.compile_script_stmt(s, r)?;
                } else {
                    self.compile_stmt(s)?;
                }
            }
        }
        let switch_end = self.cur()?.code.len() as u32;

        for (i, j) in case_jumps {
            if let Some(&target) = case_starts.get(i) {
                self.cur_mut()?.patch_jump(j, target);
            }
        }
        let fallback_target = default_idx
            .and_then(|i| case_starts.get(i).copied())
            .unwrap_or(switch_end);
        self.cur_mut()?
            .patch_jump(j_default_or_end, fallback_target);

        if let Some(ctx) = self.cur_mut()?.loops.pop() {
            for j in ctx.break_jumps {
                self.cur_mut()?.patch_jump(j, switch_end);
            }
        }
        self.pop_scope()
    }

    pub(super) fn predeclare_hoisted_vars(&mut self, stmts: &[Stmt]) -> EcmaResult<()> {
        if self.cur()?.is_script {
            return Ok(());
        }
        for stmt in stmts {
            self.predeclare_hoisted_vars_stmt(stmt)?;
        }
        Ok(())
    }

    fn predeclare_hoisted_vars_stmt(&mut self, stmt: &Stmt) -> EcmaResult<()> {
        match stmt {
            Stmt::VarDecl {
                kind: VarKind::Var,
                pattern,
                ..
            } => self.predeclare_pattern(pattern, false, false),
            Stmt::VarDeclList(decls) | Stmt::Block(decls) => self.predeclare_hoisted_vars(decls),
            Stmt::If {
                then_branch,
                else_branch,
                ..
            } => {
                self.predeclare_hoisted_vars_stmt(then_branch)?;
                if let Some(els) = else_branch {
                    self.predeclare_hoisted_vars_stmt(els)?;
                }
                Ok(())
            }
            Stmt::While { body, .. }
            | Stmt::DoWhile { body, .. }
            | Stmt::Labeled { body, .. }
            | Stmt::With { body, .. } => self.predeclare_hoisted_vars_stmt(body),
            Stmt::For(f) => {
                if let Some(ForInit::Vars(VarKind::Var, decls)) = &f.init {
                    for (pattern, _) in decls {
                        self.predeclare_pattern(pattern, false, false)?;
                    }
                }
                self.predeclare_hoisted_vars_stmt(&f.body)
            }
            Stmt::ForIn(fi) => {
                if fi.kind == Some(VarKind::Var) {
                    self.predeclare_pattern(&fi.pattern, false, false)?;
                }
                self.predeclare_hoisted_vars_stmt(&fi.body)
            }
            Stmt::ForOf(fo) => {
                if fo.kind == Some(VarKind::Var) {
                    self.predeclare_pattern(&fo.pattern, false, false)?;
                }
                self.predeclare_hoisted_vars_stmt(&fo.body)
            }
            Stmt::Switch(sw) => {
                for case in &sw.cases {
                    self.predeclare_hoisted_vars(&case.body)?;
                }
                Ok(())
            }
            Stmt::Try(try_stmt) => {
                self.predeclare_hoisted_vars(&try_stmt.block)?;
                if let Some(catch_body) = &try_stmt.catch_body {
                    self.predeclare_hoisted_vars(catch_body)?;
                }
                if let Some(finally_body) = &try_stmt.finally_body {
                    self.predeclare_hoisted_vars(finally_body)?;
                }
                Ok(())
            }
            Stmt::Export(exp) => {
                if let crate::ast::ExportDecl::Decl(inner) = exp.as_ref() {
                    self.predeclare_hoisted_vars_stmt(inner)
                } else {
                    Ok(())
                }
            }
            _ => Ok(()),
        }
    }

    /// Initializes exported module `var` bindings to `undefined` on `mod_ctx[0]`
    /// before module body statements run so cyclic imports read `undefined`
    /// while uninitialized `let`/`const`/`class`/`default` bindings throw TDZ `ReferenceError`.
    pub(super) fn sync_exported_hoisted_vars(&mut self, stmts: &[Stmt]) -> EcmaResult<()> {
        if self.exported_bindings.is_empty() {
            return Ok(());
        }
        let mut names = std::collections::HashSet::new();
        Self::collect_module_hoisted_var_names(stmts, &mut names);
        if names.is_empty() {
            return Ok(());
        }
        let mut exported: Vec<String> = names
            .into_iter()
            .filter_map(|n| self.exported_bindings.get(n).cloned())
            .collect();
        if exported.is_empty() {
            return Ok(());
        }
        exported.sort();
        self.with_saved_regs(|c| {
            let undef_reg = c.alloc_temp()?;
            c.cur_mut()?.emit(OpCode::LoadUndef { dst: undef_reg });
            for exp in exported {
                c.emit_set_module_export(&exp, undef_reg)?;
            }
            Ok(())
        })
    }

    fn collect_module_hoisted_var_names<'a>(
        stmts: &'a [Stmt],
        names: &mut std::collections::HashSet<&'a str>,
    ) {
        for stmt in stmts {
            Self::collect_module_hoisted_var_names_stmt(stmt, names);
        }
    }

    fn collect_module_hoisted_var_names_stmt<'a>(
        stmt: &'a Stmt,
        names: &mut std::collections::HashSet<&'a str>,
    ) {
        match stmt {
            Stmt::VarDecl {
                kind: VarKind::Var,
                pattern,
                ..
            } => super::scope::collect_pattern_bound_names_ref(pattern, names),
            Stmt::VarDeclList(decls) | Stmt::Block(decls) => {
                Self::collect_module_hoisted_var_names(decls, names);
            }
            Stmt::If {
                then_branch,
                else_branch,
                ..
            } => {
                Self::collect_module_hoisted_var_names_stmt(then_branch, names);
                if let Some(els) = else_branch {
                    Self::collect_module_hoisted_var_names_stmt(els, names);
                }
            }
            Stmt::While { body, .. }
            | Stmt::DoWhile { body, .. }
            | Stmt::Labeled { body, .. }
            | Stmt::With { body, .. } => {
                Self::collect_module_hoisted_var_names_stmt(body, names);
            }
            Stmt::For(f) => {
                if let Some(ForInit::Vars(VarKind::Var, decls)) = &f.init {
                    for (pattern, _) in decls {
                        super::scope::collect_pattern_bound_names_ref(pattern, names);
                    }
                }
                Self::collect_module_hoisted_var_names_stmt(&f.body, names);
            }
            Stmt::ForIn(fi) => {
                if fi.kind == Some(VarKind::Var) {
                    super::scope::collect_pattern_bound_names_ref(&fi.pattern, names);
                }
                Self::collect_module_hoisted_var_names_stmt(&fi.body, names);
            }
            Stmt::ForOf(fo) => {
                if fo.kind == Some(VarKind::Var) {
                    super::scope::collect_pattern_bound_names_ref(&fo.pattern, names);
                }
                Self::collect_module_hoisted_var_names_stmt(&fo.body, names);
            }
            Stmt::Switch(sw) => {
                for case in &sw.cases {
                    Self::collect_module_hoisted_var_names(&case.body, names);
                }
            }
            Stmt::Try(try_stmt) => {
                Self::collect_module_hoisted_var_names(&try_stmt.block, names);
                if let Some(catch_body) = &try_stmt.catch_body {
                    Self::collect_module_hoisted_var_names(catch_body, names);
                }
                if let Some(finally_body) = &try_stmt.finally_body {
                    Self::collect_module_hoisted_var_names(finally_body, names);
                }
            }
            Stmt::Export(exp) => {
                if let crate::ast::ExportDecl::Decl(inner) = exp.as_ref() {
                    Self::collect_module_hoisted_var_names_stmt(inner, names);
                }
            }
            _ => {}
        }
    }

    pub(super) fn predeclare_bindings(&mut self, stmts: &[Stmt]) -> EcmaResult<()> {
        if self.cur()?.is_script {
            if self.cur()?.scope_depth > 0 && !self.is_module {
                for stmt in stmts {
                    match stmt {
                        Stmt::VarDecl {
                            kind,
                            pattern: Pattern::Ident(name),
                            ..
                        } if matches!(
                            *kind,
                            VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing
                        ) =>
                        {
                            if self.lookup_local_in_scope(name).is_none() {
                                let is_const = matches!(
                                    *kind,
                                    VarKind::Const | VarKind::Using | VarKind::AwaitUsing
                                );
                                let reg = self.declare_local(name, is_const)?;
                                self.set_local_tdz(reg, true);
                                self.cur_mut()?.emit(OpCode::LoadUndef { dst: reg });
                            }
                        }
                        Stmt::VarDeclList(decls) => {
                            self.predeclare_bindings(decls)?;
                        }
                        Stmt::Class(class) => {
                            if let Some(name) = class.name.as_deref().filter(|n| !n.is_empty())
                                && self.lookup_local_in_scope(name).is_none()
                            {
                                let reg = self.declare_local(name, false)?;
                                self.set_local_tdz(reg, true);
                                self.cur_mut()?.emit(OpCode::LoadUndef { dst: reg });
                            }
                        }
                        Stmt::Function(func) => {
                            if let Some(name) = func.name.as_deref().filter(|n| !n.is_empty())
                                && self.lookup_local_in_scope(name).is_none()
                            {
                                let reg = self.declare_local(name, false)?;
                                self.cur_mut()?.emit(OpCode::LoadUndef { dst: reg });
                            }
                        }
                        _ => {}
                    }
                }
            }
            return Ok(());
        }
        for stmt in stmts {
            match stmt {
                Stmt::VarDecl { kind, pattern, .. } => {
                    if *kind == VarKind::Var && self.cur()?.scope_depth > 0 {
                        continue;
                    }
                    let is_lexical = matches!(
                        *kind,
                        VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing
                    );
                    self.predeclare_pattern(
                        pattern,
                        matches!(*kind, VarKind::Const | VarKind::Using | VarKind::AwaitUsing),
                        is_lexical,
                    )?;
                }
                Stmt::VarDeclList(decls) => {
                    self.predeclare_bindings(decls)?;
                }
                Stmt::Class(class) => {
                    if let Some(name) = class.name.as_deref().filter(|n| !n.is_empty())
                        && self.lookup_local_in_scope(name).is_none()
                    {
                        let reg = self.declare_local(name, false)?;
                        self.set_local_tdz(reg, true);
                        self.cur_mut()?.emit(OpCode::LoadUndef { dst: reg });
                    }
                }
                Stmt::Function(func) => {
                    if let Some(name) = func.name.as_deref().filter(|n| !n.is_empty())
                        && self.lookup_local_in_scope(name).is_none()
                    {
                        let reg = self.declare_local(name, false)?;
                        self.cur_mut()?.emit(OpCode::LoadUndef { dst: reg });
                    }
                }
                Stmt::Export(exp) => {
                    if let crate::ast::ExportDecl::Decl(inner) = exp.as_ref() {
                        self.predeclare_bindings(std::slice::from_ref(inner.as_ref()))?;
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Initializes block-scoped `FunctionDeclaration` bindings at the start of a block so calls
    /// inside the block before the declaration line resolve to the block-local function.
    pub(super) fn preinit_block_functions(&mut self, stmts: &[Stmt]) -> EcmaResult<()> {
        if self.cur()?.scope_depth == 0 {
            return Ok(());
        }
        for stmt in stmts {
            if let Stmt::Function(func) = stmt
                && let Some(name) = func.name.as_deref().filter(|n| !n.is_empty())
                && let Some((reg, _)) = self.lookup_local_in_scope(name)
            {
                self.compile_func_value(func, reg)?;
                self.emit_sync_local(reg)?;
            }
        }
        Ok(())
    }

    fn predeclare_pattern(
        &mut self,
        pattern: &Pattern,
        is_const: bool,
        is_tdz: bool,
    ) -> EcmaResult<()> {
        match pattern {
            Pattern::Ident(name) => {
                if let Some((reg, _)) = self.lookup_local_in_scope(name) {
                    // Only `let arguments` can find a local here. It takes over that local.
                    if is_tdz && let Some(local) = self.cur_mut()?.local_for_reg_mut(reg) {
                        local.lexical = true;
                    }
                } else {
                    let reg = self.declare_local(name, is_const)?;
                    if is_tdz {
                        self.set_local_tdz(reg, true);
                    }
                    self.cur_mut()?.emit(OpCode::LoadUndef { dst: reg });
                }
                Ok(())
            }
            Pattern::Array(elems) => {
                for elem in elems {
                    if let Some(pat) = &elem.pattern {
                        self.predeclare_pattern(pat, is_const, is_tdz)?;
                    }
                }
                Ok(())
            }
            Pattern::Object(props) => {
                for prop in props {
                    match prop {
                        crate::ast::ObjectPatProp::Key { pattern, .. } => {
                            self.predeclare_pattern(pattern, is_const, is_tdz)?;
                        }
                        crate::ast::ObjectPatProp::Rest(name) => {
                            if self.lookup_local_in_scope(name).is_none() {
                                let reg = self.declare_local(name, is_const)?;
                                if is_tdz {
                                    self.set_local_tdz(reg, true);
                                }
                                self.cur_mut()?.emit(OpCode::LoadUndef { dst: reg });
                            }
                        }
                    }
                }
                Ok(())
            }
        }
    }

    pub(super) fn compile_expr_named(
        &mut self,
        expr: &Expr,
        dst: u16,
        inferred_name: &str,
    ) -> EcmaResult<()> {
        match expr {
            Expr::Function(func) if func.name.is_none() => {
                let mut named = func.clone();
                named.name = Some(inferred_name.to_owned());
                self.compile_func_value(&named, dst)
            }
            Expr::Class(class) if class.name.is_none() => {
                let has_static_name = class.methods.iter().any(|m| {
                    m.is_static && !m.is_private && m.computed_key.is_none() && m.name == "name"
                }) || class.fields.iter().any(|f| {
                    f.is_static && !f.is_private && f.computed_key.is_none() && f.name == "name"
                });
                let class_name = (!has_static_name).then_some(inferred_name);
                self.compile_class_value_named(class, dst, class_name)
            }
            Expr::Array(elems) => self.compile_array_named(elems, dst, Some(inferred_name)),
            _ => self.compile_expr(expr, dst),
        }
    }

    fn compile_var_decl(
        &mut self,
        kind: VarKind,
        pattern: &Pattern,
        init: Option<&crate::ast::Expr>,
        init_offset: u32,
    ) -> EcmaResult<()> {
        if let Pattern::Ident(name) = pattern {
            let frame_idx = self.funcs.len().saturating_sub(1);
            let is_script_global = self.cur()?.is_script
                && (kind == VarKind::Var || self.cur()?.scope_depth == 0)
                && !(self.cur()?.is_strict
                    && kind == VarKind::Var
                    && self.resolve_local_at(frame_idx, name).is_some());
            if is_script_global {
                if kind == VarKind::Var && init.is_none() {
                    return Ok(());
                }
                let res = self.with_saved_regs(|c| {
                    let tmp = c.alloc_temp()?;
                    if kind == VarKind::Var
                        && let Some(max_depth) = c.with_check_depth(name)
                    {
                        let hit_reg = c.alloc_temp()?;
                        let obj_reg = c.alloc_temp()?;
                        let name_idx = c.cur_mut()?.add_string_const(name)?;
                        c.emit_has_with(hit_reg, name_idx, obj_reg, max_depth)?;
                        if let Some(e) = init {
                            c.compile_expr_named(e, tmp, name)?;
                        } else {
                            c.cur_mut()?.emit(OpCode::LoadUndef { dst: tmp });
                        }
                        let j_miss = c.cur_mut()?.emit(OpCode::JumpIfFalse {
                            cond: hit_reg,
                            target: 0,
                        });
                        c.emit_with_set(obj_reg, name_idx, tmp, name)?;
                        let j_end = c.cur_mut()?.emit(OpCode::Jump { target: 0 });
                        let miss_pc = c.cur()?.code.len() as u32;
                        c.cur_mut()?.patch_jump(j_miss, miss_pc);
                        c.emit_set_script_var(name, tmp)?;
                        let end_pc = c.cur()?.code.len() as u32;
                        c.cur_mut()?.patch_jump(j_end, end_pc);
                    } else {
                        if let Some(e) = init {
                            c.compile_expr_named(e, tmp, name)?;
                        } else {
                            c.cur_mut()?.emit(OpCode::LoadUndef { dst: tmp });
                        }
                        if kind == VarKind::Var && c.cur()?.is_strict {
                            let name_idx = c.cur_mut()?.add_string_const(name)?;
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
                            c.emit_define_data_prop(gt_reg, name, tmp, true, true, true)?;
                            let after = c.cur()?.code.len() as u32;
                            c.cur_mut()?.patch_jump(j_skip, after);
                        }
                        if kind == VarKind::Var {
                            c.emit_set_script_var(name, tmp)?;
                        } else {
                            let name_idx = c.cur_mut()?.add_string_const(name)?;
                            c.cur_mut()?.emit(OpCode::SetGlobal { name_idx, src: tmp });
                        }
                    }
                    if c.is_module
                        && let Some(exp) = c.exported_bindings.get(name).cloned()
                    {
                        c.emit_set_module_export(&exp, tmp)?;
                    }
                    Ok(())
                });
                if matches!(
                    kind,
                    VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing
                ) {
                    self.clear_script_tdz(name);
                }
                return res;
            }
            let (reg, existed) = if kind == VarKind::Var {
                let frame_idx = self.funcs.len().saturating_sub(1);
                match self.resolve_local_at(frame_idx, name) {
                    Some((r, _)) => (r, true),
                    None => (self.declare_local(name, false)?, false),
                }
            } else {
                match self.lookup_local_in_scope(name) {
                    Some((r, _)) => (r, true),
                    None => (
                        self.declare_local(
                            name,
                            matches!(kind, VarKind::Const | VarKind::Using | VarKind::AwaitUsing),
                        )?,
                        false,
                    ),
                }
            };
            let is_lexical_kind = matches!(
                kind,
                VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing
            );
            if let Some(e) = init {
                if kind == VarKind::Var && self.cur()?.with_depth() > self.cur()?.outer_with_depth {
                    if !existed {
                        self.cur_mut()?.emit(OpCode::LoadUndef { dst: reg });
                    }
                    self.with_saved_regs(|c| {
                        let max_depth = c.with_check_depth(name).unwrap_or(0);
                        let tmp = c.alloc_temp()?;
                        let hit_reg = c.alloc_temp()?;
                        let obj_reg = c.alloc_temp()?;
                        let name_idx = c.cur_mut()?.add_string_const(name)?;
                        c.emit_has_with(hit_reg, name_idx, obj_reg, max_depth)?;
                        c.compile_expr_named(e, tmp, name)?;
                        let j_miss = c.cur_mut()?.emit(OpCode::JumpIfFalse {
                            cond: hit_reg,
                            target: 0,
                        });
                        c.emit_with_set(obj_reg, name_idx, tmp, name)?;
                        let j_end = c.cur_mut()?.emit(OpCode::Jump { target: 0 });
                        let miss_pc = c.cur()?.code.len() as u32;
                        c.cur_mut()?.patch_jump(j_miss, miss_pc);
                        if reg != tmp {
                            c.cur_mut()?.emit(OpCode::Move { dst: reg, src: tmp });
                        }
                        c.emit_sync_local(reg)?;
                        let end_pc = c.cur()?.code.len() as u32;
                        c.cur_mut()?.patch_jump(j_end, end_pc);
                        Ok(())
                    })?;
                } else if kind == VarKind::Var
                    && !expr_writes_dst_once(e)
                    && (!self.cur()?.try_stack.is_empty() || expr_mentions_ident(e, name))
                {
                    // The variable's old value is still needed, so intermediate results
                    // must not go into its register. Closures read it from its context slot,
                    // which changes only once the initializer is done.
                    self.with_saved_regs(|c| {
                        let tmp = c.alloc_temp()?;
                        c.compile_expr_named(e, tmp, name)?;
                        c.cur_mut()?.emit(OpCode::Move { dst: reg, src: tmp });
                        c.emit_sync_local(reg)
                    })?;
                } else {
                    self.compile_expr_named(e, reg, name)?;
                    self.emit_sync_local(reg)?;
                }
            } else if !existed || is_lexical_kind {
                self.cur_mut()?.emit(OpCode::LoadUndef { dst: reg });
                self.emit_sync_local(reg)?;
            }
            if is_lexical_kind {
                self.mark_local_lexical(reg);
                self.set_local_tdz(reg, false);
            }
            if self.is_module && self.funcs.len() == 1 && self.cur()?.scope_depth == 0 {
                self.sync_module_export_if_needed(name, reg)?;
            }
            return Ok(());
        }
        let val_reg = self.alloc_temp()?;
        if let Some(e) = init {
            self.compile_expr(e, val_reg)?;
        } else {
            self.cur_mut()?.emit(OpCode::LoadUndef { dst: val_reg });
        }
        let is_lexical = matches!(
            kind,
            VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing
        );
        let flip_script = is_lexical && self.cur()?.is_script && self.cur()?.scope_depth > 0;
        if flip_script {
            self.cur_mut()?.is_script = false;
        }
        if init_offset != u32::MAX {
            self.cur_mut()?.record_offset(init_offset);
        }
        let bind_res = self.emit_bind_pattern(pattern, val_reg, Some(kind));
        if flip_script {
            self.cur_mut()?.is_script = true;
        }
        bind_res?;
        if is_lexical {
            let mut names = std::collections::HashSet::new();
            super::scope::collect_pattern_bound_names_ref(pattern, &mut names);
            for name in names {
                if let Some((r, _)) = self.lookup_local_in_scope(name) {
                    self.mark_local_lexical(r);
                }
            }
            self.clear_pattern_tdz(pattern);
        }
        Ok(())
    }

    /// Creates body-scope bindings shadowing any parameter whose name also appears as a
    /// hoisted body `var` or top-level `function` declaration (ES §10.2.11).
    fn emit_body_param_shadows(&mut self, params: &[Param], body_stmts: &[Stmt]) -> EcmaResult<()> {
        let mut param_names = std::collections::HashSet::new();
        for p in params {
            super::scope::collect_pattern_bound_names_ref(&p.pattern, &mut param_names);
        }
        for name in param_names {
            if !stmts_have_hoisted_var_or_fn_name(body_stmts, name) {
                continue;
            }
            if let Some((param_reg, _)) = self.lookup_local_in_scope(name) {
                let body_reg = self.declare_local(name, false)?;
                self.emit_load_local(param_reg)?;
                self.cur_mut()?.emit(OpCode::Move {
                    dst: body_reg,
                    src: param_reg,
                });
                self.emit_sync_local(body_reg)?;
            }
        }
        Ok(())
    }

    pub(super) fn compile_func_stmt(&mut self, func: &FuncDecl) -> EcmaResult<()> {
        let name = func.name.clone().unwrap_or_default();
        if self.cur()?.is_script && self.cur()?.scope_depth > 0 && self.cur()?.is_strict {
            if self.lookup_local_in_scope(&name).is_some() {
                return Ok(());
            }
            let reg = self.declare_local(&name, false)?;
            self.compile_func_value(func, reg)?;
            self.emit_sync_local(reg)?;
            return Ok(());
        }
        if self.cur()?.is_script && self.cur()?.scope_depth > 0 && !self.cur()?.is_strict {
            let func_ptr = func as *const FuncDecl as usize;
            let is_annex_b = self.cur()?.annex_b_fn_ptrs.contains(&func_ptr);
            let block_reg = match self.lookup_local_in_scope(&name) {
                Some((existing, _)) => existing,
                None => {
                    let r = self.declare_local(&name, false)?;
                    self.compile_func_value(func, r)?;
                    self.emit_sync_local(r)?;
                    r
                }
            };
            if is_annex_b {
                self.emit_load_local(block_reg)?;
                self.emit_set_script_func(&name, block_reg)?;
            }
            return Ok(());
        }
        if self.cur()?.is_script {
            self.with_saved_regs(|c| {
                let tmp = c.alloc_temp()?;
                c.compile_func_value(func, tmp)?;
                c.emit_set_script_func(&name, tmp)?;
                if c.is_module
                    && let Some(exp) = c.exported_bindings.get(&name).cloned()
                {
                    c.emit_set_module_export(&exp, tmp)?;
                }
                Ok(())
            })
        } else if !self.is_module && !self.cur()?.is_strict && self.cur()?.scope_depth > 0 {
            // Annex B.3.3: block-scoped function keeps its own block-local binding,
            // and updates the hoisted depth-0 var binding only when eligible.
            let func_ptr = func as *const FuncDecl as usize;
            let is_annex_b = self.cur()?.annex_b_fn_ptrs.contains(&func_ptr);
            let block_reg = match self.lookup_local_in_scope(&name) {
                Some((existing, _)) => existing,
                None => {
                    let r = self.declare_local(&name, false)?;
                    self.compile_func_value(func, r)?;
                    self.emit_sync_local(r)?;
                    r
                }
            };
            if is_annex_b && let Some(outer_reg) = self.lookup_local_in_root_scope(&name) {
                self.emit_load_local(block_reg)?;
                self.cur_mut()?.emit(OpCode::Move {
                    dst: outer_reg,
                    src: block_reg,
                });
                self.emit_sync_local(outer_reg)?;
            }
            Ok(())
        } else {
            let reg = match self.lookup_local_in_scope(&name) {
                Some(_) if self.cur()?.scope_depth > 0 => return Ok(()),
                Some((existing, _)) => existing,
                None => self.declare_local(&name, false)?,
            };
            self.compile_func_value(func, reg)?;
            self.emit_sync_local(reg)?;
            if self.is_module && self.funcs.len() == 1 && self.cur()?.scope_depth == 0 {
                self.sync_module_export_if_needed(&name, reg)?;
            }
            Ok(())
        }
    }

    pub(super) fn compile_func_value(&mut self, func: &FuncDecl, dst: u16) -> EcmaResult<()> {
        self.compile_func_value_with_inits(func, dst, &[], &[], &[], &[], None, None, false, None)
    }

    pub(super) fn compile_func_value_with_super(
        &mut self,
        func: &FuncDecl,
        dst: u16,
        super_ctx: Option<(String, bool)>,
    ) -> EcmaResult<()> {
        self.compile_func_value_with_inits(
            func,
            dst,
            &[],
            &[],
            &[],
            &[],
            None,
            super_ctx,
            false,
            None,
        )
    }

    /// Throws `TypeError` when a static computed class field key resolves to `"prototype"`
    /// (ES2024 `MakeConstructor` defines `F.prototype` as non-writable and non-configurable).
    fn emit_check_not_prototype_key(&mut self, key_reg: u16) -> EcmaResult<()> {
        let typeof_reg = self.alloc_temp()?;
        self.cur_mut()?.emit(OpCode::Typeof {
            dst: typeof_reg,
            src: key_reg,
        });
        let sym_str_idx = self.cur_mut()?.add_string_const("symbol")?;
        let sym_str_reg = self.alloc_temp()?;
        self.cur_mut()?.emit(OpCode::LoadConst {
            dst: sym_str_reg,
            idx: sym_str_idx,
        });
        let is_sym_reg = self.alloc_temp()?;
        self.cur_mut()?.emit(OpCode::StrictEq {
            dst: is_sym_reg,
            a: typeof_reg,
            b: sym_str_reg,
        });
        let j_sym = self.cur_mut()?.emit(OpCode::JumpIfTrue {
            cond: is_sym_reg,
            target: 0,
        });
        let empty_idx = self.cur_mut()?.add_string_const("")?;
        let empty_reg = self.alloc_temp()?;
        self.cur_mut()?.emit(OpCode::LoadConst {
            dst: empty_reg,
            idx: empty_idx,
        });
        self.cur_mut()?.emit(OpCode::Add {
            dst: key_reg,
            a: key_reg,
            b: empty_reg,
        });
        let proto_idx = self.cur_mut()?.add_string_const("prototype")?;
        let proto_reg = self.alloc_temp()?;
        self.cur_mut()?.emit(OpCode::LoadConst {
            dst: proto_reg,
            idx: proto_idx,
        });
        let is_proto_reg = self.alloc_temp()?;
        self.cur_mut()?.emit(OpCode::StrictEq {
            dst: is_proto_reg,
            a: key_reg,
            b: proto_reg,
        });
        let j_ok = self.cur_mut()?.emit(OpCode::JumpIfFalse {
            cond: is_proto_reg,
            target: 0,
        });
        let msg_idx = self
            .cur_mut()?
            .add_string_const("Classes may not have a static property named 'prototype'")?;
        self.cur_mut()?.emit(OpCode::ThrowTypeError { msg_idx });
        let ok_pc = self.cur()?.code.len() as u32;
        self.cur_mut()?.patch_jump(j_sym, ok_pc);
        self.cur_mut()?.patch_jump(j_ok, ok_pc);
        Ok(())
    }

    /// Marks `obj` as initialized by the running evaluation of this class.
    ///
    /// With `claim`, `obj` can hold members of other evaluations, which are set aside. It
    /// is then safe to repeat the call for the same evaluation.
    fn emit_private_brand_init(
        &mut self,
        obj: u16,
        is_static: bool,
        claim: bool,
    ) -> EcmaResult<()> {
        if let Some((brand_binding, brand_slot)) = self.cur_private_brand_init(is_static) {
            self.with_saved_regs(|c| {
                let val = c.alloc_temp()?;
                c.emit_read_ident(&brand_binding, val)?;
                let name = if claim {
                    format!("{PRIVATE_CLAIM_PREFIX}{brand_slot}")
                } else {
                    brand_slot
                };
                let name_idx = c.cur_mut()?.add_string_const(&name)?;
                c.cur_mut()?
                    .emit(OpCode::InitPrivate { obj, name_idx, val });
                Ok(())
            })?;
        }
        Ok(())
    }

    /// Initializes the instance members after a `super()` call that is not in the
    /// constructor body itself, but in an arrow function, a parameter or a direct `eval`.
    pub(super) fn emit_call_instance_init(&mut self, home: &str) -> EcmaResult<()> {
        let name = instance_init_name(home);
        let Some(b) = self.resolve_outer_binding(self.funcs.len() - 1, &name) else {
            return Ok(());
        };
        self.with_saved_regs(|c| {
            let callee = c.alloc_temp()?;
            c.emit_load_ctx_ref(b, callee, &name)?;
            let this_reg = c.alloc_temp()?;
            c.emit_load_this(this_reg)?;
            let call_ic_idx = c.cur_mut()?.alloc_call_ic();
            c.cur_mut()?.emit(OpCode::CallMethod {
                dst: callee,
                this_reg,
                callee,
                base: 0,
                argc: 0,
                call_ic_idx,
            });
            Ok(())
        })
    }

    pub(super) fn emit_instance_inits(
        &mut self,
        fields: &[ClassField],
        private_methods: &[ClassMethod],
        after_super: bool,
    ) -> EcmaResult<()> {
        self.emit_instance_inits_inner(fields, private_methods, after_super, true)
    }

    fn emit_instance_inits_inner(
        &mut self,
        fields: &[ClassField],
        private_methods: &[ClassMethod],
        after_super: bool,
        emit_brand: bool,
    ) -> EcmaResult<()> {
        let super_ctx = self.cur()?.super_ctx.clone();
        self.with_saved_regs(|c| {
            let this_reg = c.alloc_temp()?;
            c.emit_load_this(this_reg)?;
            let is_static_init = fields.first().is_some_and(|f| f.is_static)
                || private_methods.first().is_some_and(|m| m.is_static);
            // ECMA-262 PrivateMethodOrAccessorAdd / PrivateFieldAdd: throw TypeError if
            // this object already has this class's private members. Only `super()` can
            // return such an object; otherwise `this` is always fresh.
            //
            // `InitPrivate` rejects duplicates by itself, but evaluations of a class share
            // their slots. Such an object is therefore claimed for the running evaluation
            // before a member is installed. Field initializers and public fields can run
            // code that constructs another evaluation on it, so it is claimed again after
            // them.
            let claims = after_super && c.cur_private_brand_init(is_static_init).is_some();
            let mut claimed = false;
            if claims && !private_methods.is_empty() {
                c.emit_private_brand_init(this_reg, is_static_init, true)?;
                claimed = true;
            } else if !claims && emit_brand {
                c.emit_private_brand_init(this_reg, is_static_init, false)?;
            }
            // ECMA-262 InitializeInstanceElements: install private methods before
            // evaluating instance field initializers (which may call `this.#method()`).
            for pm in private_methods {
                let mreg = c.alloc_temp()?;
                if let [Stmt::Expr(Expr::Ident(binding), _)] = &*pm.func.body
                    && binding.starts_with("\0pm_bind_")
                {
                    c.emit_read_ident(binding, mreg)?;
                } else {
                    c.compile_func_value_with_super(&pm.func, mreg, super_ctx.clone())?;
                }
                let mangled = c.resolve_private_name(&pm.name);
                let class_name = c.cur_private_class_name().unwrap_or("");
                let encoded_name = match pm.kind {
                    MethodKind::Getter => format!("\0get:{mangled}\x01{class_name}"),
                    MethodKind::Setter => format!("\0set:{mangled}\x01{class_name}"),
                    MethodKind::Normal => format!("\0meth:{mangled}\x01{class_name}"),
                };
                let name_idx = c.cur_mut()?.add_string_const(&encoded_name)?;
                c.cur_mut()?.emit(OpCode::InitPrivate {
                    obj: this_reg,
                    name_idx,
                    val: mreg,
                });
            }
            for field in fields {
                claimed &= field.is_private
                    && matches!(
                        field.init,
                        None | Some(Expr::Number(_) | Expr::String(_) | Expr::Bool(_) | Expr::Null)
                    );
                let val_reg = c.alloc_temp()?;
                if let Some(init) = &field.init {
                    if expr_has_direct_eval(init)
                        || (!field.is_static && expr_has_outer_new_target(init))
                    {
                        let field_fn = FuncDecl {
                            name: Some("<field_init>".into()),
                            params: std::sync::Arc::from([]),
                            body: std::sync::Arc::from([Stmt::Return(
                                Some(init.clone()),
                                u32::MAX,
                            )]),
                            is_async: false,
                            is_generator: false,
                            is_arrow: false,
                            is_method: false,
                            source_span: (0, 0),
                            preparsed: None,
                        };
                        let fn_reg = c.alloc_temp()?;
                        c.compile_func_value_with_super(&field_fn, fn_reg, super_ctx.clone())?;
                        let call_ic_idx = c.cur_mut()?.alloc_call_ic();
                        c.cur_mut()?.emit(OpCode::CallMethod {
                            dst: val_reg,
                            this_reg,
                            callee: fn_reg,
                            base: 0,
                            argc: 0,
                            call_ic_idx,
                        });
                    } else if field.computed_key.is_none() {
                        c.compile_expr_named(init, val_reg, &field.name)?;
                    } else {
                        c.compile_expr(init, val_reg)?;
                    }
                } else {
                    c.cur_mut()?.emit(OpCode::LoadUndef { dst: val_reg });
                }
                if let Some(key_expr) = &field.computed_key {
                    let key_reg = c.alloc_temp()?;
                    c.compile_expr(key_expr, key_reg)?;
                    if field.is_static {
                        c.emit_check_not_prototype_key(key_reg)?;
                    }
                    if let Some(init) = &field.init {
                        let is_anon = match init {
                            Expr::Function(func) => func.name.as_deref().is_none_or(str::is_empty),
                            Expr::Class(class) => {
                                class.name.as_deref().is_none_or(str::is_empty)
                                    && !class.methods.iter().any(|m| {
                                        m.is_static
                                            && !m.is_private
                                            && m.computed_key.is_none()
                                            && m.name == "name"
                                    })
                                    && !class.fields.iter().any(|f| {
                                        f.is_static
                                            && !f.is_private
                                            && f.computed_key.is_none()
                                            && f.name == "name"
                                    })
                            }
                            _ => false,
                        };
                        if is_anon {
                            c.emit_set_fn_name_from_key(val_reg, key_reg, "")?;
                        }
                    }
                    c.cur_mut()?.emit(OpCode::DefineOwnIndex {
                        obj: this_reg,
                        key: key_reg,
                        val: val_reg,
                    });
                } else if field.is_private {
                    if claims && !claimed {
                        c.emit_private_brand_init(this_reg, is_static_init, true)?;
                        claimed = true;
                    }
                    let name = c.resolve_private_name(&field.name);
                    let name_idx = c.cur_mut()?.add_string_const(&name)?;
                    c.cur_mut()?.emit(OpCode::InitPrivate {
                        obj: this_reg,
                        name_idx,
                        val: val_reg,
                    });
                } else {
                    let name_idx = c.cur_mut()?.add_string_const(&field.name)?;
                    let ic_idx = c.cur_mut()?.add_ic()?;
                    c.cur_mut()?.emit(OpCode::DefineOwnPropIc {
                        obj: this_reg,
                        name_idx,
                        val: val_reg,
                        ic_idx,
                    });
                }
            }
            Ok(())
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn compile_func_value_with_inits(
        &mut self,
        func: &FuncDecl,
        dst: u16,
        fields: &[ClassField],
        private_methods: &[&ClassMethod],
        extra_stmts: &[Vec<Stmt>],
        static_order: &[bool],
        bind_this_as: Option<&str>,
        super_ctx: Option<(String, bool)>,
        is_derived_ctor_return: bool,
        call_instance_init_home: Option<&str>,
    ) -> EcmaResult<()> {
        let is_derived_ctor = super_ctx.as_ref().is_some_and(|(_, is_static)| !is_static);
        let effective_super = if super_ctx.is_some() {
            super_ctx
        } else if func.is_arrow {
            self.funcs.last().and_then(|f| f.super_ctx.clone())
        } else {
            None
        };
        let uses_derived_this_box = if is_derived_ctor_return {
            true
        } else if func.is_arrow {
            self.funcs.last().is_some_and(|f| f.uses_derived_this_box)
        } else {
            false
        };
        let parent_strict = self.funcs.last().is_some_and(|f| f.is_strict);
        let is_strict = parent_strict
            || func.preparsed.as_deref().is_some_and(|pre| pre.is_strict)
            || super::scope::has_use_strict_directive(&func.body);
        let (
            eval_allow_super_property,
            eval_allow_super_call,
            eval_allow_new_target,
            eval_in_class_field_init,
        ) = if func.is_arrow {
            self.funcs
                .last()
                .map(|p| {
                    (
                        p.eval_allow_super_property || effective_super.is_some(),
                        p.eval_allow_super_call,
                        p.eval_allow_new_target,
                        p.eval_in_class_field_init,
                    )
                })
                .unwrap_or((effective_super.is_some(), false, false, false))
        } else {
            let is_field_init = func.name.as_deref() == Some("<field_init>");
            let is_static_init = func.name.as_deref() == Some("<static_init>");
            (
                effective_super.is_some() || is_field_init,
                is_derived_ctor_return && !is_field_init,
                true,
                is_field_init || is_static_init,
            )
        };
        let eval_has_non_simple_params = func
            .params
            .iter()
            .any(|p| p.default.is_some() || p.is_rest || !matches!(p.pattern, Pattern::Ident(_)));
        let eval_param_names: Vec<String> = if eval_has_non_simple_params {
            let mut refs = std::collections::HashSet::new();
            for p in func.params.iter() {
                super::scope::collect_pattern_bound_names_ref(&p.pattern, &mut refs);
            }
            refs.into_iter().map(str::to_owned).collect()
        } else {
            Vec::new()
        };

        let is_simple_empty = func.preparsed.is_none()
            && func.body.is_empty()
            && !func.is_async
            && !func.is_generator
            && !self.is_module
            && fields.is_empty()
            && private_methods.is_empty()
            && extra_stmts.is_empty()
            && bind_this_as.is_none()
            && effective_super.is_none()
            && call_instance_init_home.is_none()
            && self.private_scopes.is_empty()
            && func.params.iter().all(|p| {
                !p.is_rest && p.default.is_none() && matches!(p.pattern, Pattern::Ident(_))
            });
        if is_simple_empty {
            let param_count = func.params.len() as u16;
            let mut proto = crate::bytecode::FunctionProto::default();
            proto.name = func.name.clone();
            proto.param_count = param_count;
            proto.reg_count = param_count.max(1);
            proto.is_arrow = func.is_arrow;
            proto.is_strict = is_strict;
            proto.source_start = func.source_span.0;
            proto.source_end = func.source_span.1;
            proto.code = std::sync::Arc::new(vec![
                OpCode::LoadUndef { dst: 0 },
                OpCode::Return { src: 0 },
            ]);
            proto.eval_allow_super_property = eval_allow_super_property;
            proto.eval_allow_super_call = eval_allow_super_call;
            proto.eval_allow_new_target = eval_allow_new_target;
            proto.eval_in_class_field_init = eval_in_class_field_init;
            if func.is_arrow && eval_allow_new_target {
                proto.call_flags |= crate::bytecode::CALL_FLAG_USES_NEW_TARGET;
            }
            if func.is_method {
                proto.call_flags |= crate::bytecode::CALL_FLAG_NON_CONSTRUCTOR;
            }
            proto.sync_call_flags();
            let proto_id = self.finished.len() as u32;
            self.finished.push(proto);
            self.cur_mut()?.emit(OpCode::MakeClosure { dst, proto_id });
            return Ok(());
        }

        let can_defer_base = !func.is_async
            && !func.is_generator
            && !self.is_module
            && fields.is_empty()
            && private_methods.is_empty()
            && extra_stmts.is_empty()
            && bind_this_as.is_none()
            && effective_super.is_none()
            && call_instance_init_home.is_none()
            && self.private_scopes.is_empty()
            && self.cur()?.with_depth() == 0;
        let lazy_candidate: Option<(Vec<LazyCapture>, crate::bytecode::LazyBodyRepr)> =
            if can_defer_base && let Some(pre) = &func.preparsed {
                let parent_idx = self.funcs.len() - 1;
                let mut captures: Vec<LazyCapture> = Vec::new();
                let mut seen_captures: crate::fxhash::FxHashSet<String> =
                    crate::fxhash::FxHashSet::default();
                let has_dynamic = (pre.flags
                    & (crate::ast::PREPARSE_FLAG_HAS_DIRECT_EVAL
                        | crate::ast::PREPARSE_FLAG_HAS_WITH))
                    != 0;
                if has_dynamic {
                    None
                } else if let Some(param_free) =
                    super::scope::collect_param_free_identifiers(&func.params)
                {
                    for name in param_free
                        .into_iter()
                        .chain(pre.free_idents.iter().map(String::as_str))
                    {
                        self.bump_steps(1);
                        if !seen_captures.insert(name.to_owned()) {
                            continue;
                        }
                        if let Some(b) = self.resolve_closure_capture(parent_idx, name) {
                            captures.push(b.into_capture(name));
                        }
                        let tdz_name = super::scope::script_tdz_flag_name(name);
                        if let Some(b) = self.resolve_closure_capture(parent_idx, &tdz_name) {
                            captures.push(b.into_capture(&tdz_name));
                        }
                    }
                    if func.is_arrow
                        && (pre.flags & crate::ast::PREPARSE_FLAG_USES_ARGUMENTS) != 0
                        && seen_captures.insert("arguments".to_owned())
                        && let Some(b) = self.resolve_closure_capture(parent_idx, "arguments")
                    {
                        captures.push(b.into_capture("arguments"));
                    }
                    Some((
                        captures,
                        crate::bytecode::LazyBodyRepr::Source {
                            params: std::sync::Arc::clone(&func.params),
                            body_start: pre.body_start,
                            body_end: pre.body_end,
                            body_start_line: pre.body_start_line,
                            body_start_col: pre.body_start_col,
                            flags: pre.flags,
                            inner_functions: pre.inner_functions.clone(),
                            is_module: self.is_module,
                        },
                    ))
                } else {
                    None
                }
            } else if can_defer_base
                && func.body.len() >= 3
                && let Some(candidate_names) =
                    super::scope::collect_free_identifiers(&func.params, &func.body)
            {
                let parent_idx = self.funcs.len() - 1;
                let mut captures: Vec<LazyCapture> = Vec::new();
                if !candidate_names.is_empty() {
                    let mut seen_captures: crate::fxhash::FxHashSet<&str> =
                        crate::fxhash::FxHashSet::default();
                    for name in candidate_names {
                        self.bump_steps(1);
                        if !seen_captures.insert(name) {
                            continue;
                        }
                        if let Some(b) = self.resolve_closure_capture(parent_idx, name) {
                            captures.push(b.into_capture(name));
                        }
                        let tdz_name = super::scope::script_tdz_flag_name(name);
                        if let Some(b) = self.resolve_closure_capture(parent_idx, &tdz_name) {
                            captures.push(b.into_capture(&tdz_name));
                        }
                    }
                }
                Some((
                    captures,
                    crate::bytecode::LazyBodyRepr::Ast {
                        params: std::sync::Arc::clone(&func.params),
                        body: std::sync::Arc::clone(&func.body),
                    },
                ))
            } else {
                None
            };
        if let Some((captures, repr)) = lazy_candidate {
            let param_count = func.params.iter().filter(|p| !p.is_rest).count() as u16;
            let has_rest = func.params.last().is_some_and(|p| p.is_rest);
            let mut proto = crate::bytecode::FunctionProto::default();
            proto.name = func.name.clone();
            proto.param_count = param_count;
            proto.has_rest = has_rest;
            proto.reg_count = 1;
            proto.is_arrow = func.is_arrow;
            proto.observes_lexical_this = true;
            proto.is_strict = is_strict;
            proto.source_start = func.source_span.0;
            proto.source_end = func.source_span.1;
            proto.lazy_body = Some(Box::new(crate::bytecode::LazyFunctionBody {
                name: func.name.clone(),
                repr,
                is_arrow: func.is_arrow,
                is_strict,
                captures,
            }));
            proto.eval_allow_super_property = eval_allow_super_property;
            proto.eval_allow_super_call = eval_allow_super_call;
            proto.eval_allow_new_target = eval_allow_new_target;
            proto.eval_in_class_field_init = eval_in_class_field_init;
            let arrow_uses_new_target = func.is_arrow
                && (eval_allow_new_target
                    || func.preparsed.as_deref().is_some_and(|p| {
                        (p.flags & crate::ast::PREPARSE_FLAG_USES_NEW_TARGET) != 0
                    }));
            if arrow_uses_new_target {
                proto.call_flags |= crate::bytecode::CALL_FLAG_USES_NEW_TARGET;
            }
            if func.is_method {
                proto.call_flags |= crate::bytecode::CALL_FLAG_NON_CONSTRUCTOR;
            }
            proto.sync_call_flags();
            let expected_arg_count = func
                .params
                .iter()
                .take_while(|p| !p.is_rest && p.default.is_none())
                .count() as u16;
            let proto_id = self.finished.len() as u32;
            self.finished.push(proto);
            self.cur_mut()?.emit(OpCode::MakeClosure { dst, proto_id });
            if expected_arg_count != param_count {
                self.emit_define_fn_length(dst, expected_arg_count)?;
            }
            return Ok(());
        }

        let reparsed_func: FuncDecl;
        let func = if func.body.is_empty()
            && let Some(pre) = &func.preparsed
        {
            let src = self.source.as_deref().ok_or_else(|| {
                EcmaError::SyntaxError(
                    "Missing source text for non-deferrable preparsed function body".into(),
                )
            })?;
            let body = reparse_preparsed_body(
                src,
                pre.body_start,
                pre.body_end,
                pre.body_start_line,
                pre.body_start_col,
                &pre.inner_functions,
                is_strict,
                self.is_module,
                func.is_async,
                func.is_generator,
                eval_allow_super_property,
                eval_allow_super_call,
                eval_allow_new_target,
                eval_in_class_field_init,
            )?;
            reparsed_func = FuncDecl {
                name: func.name.clone(),
                params: std::sync::Arc::clone(&func.params),
                body: std::sync::Arc::from(body),
                is_async: func.is_async,
                is_generator: func.is_generator,
                is_arrow: func.is_arrow,
                is_method: func.is_method,
                source_span: func.source_span,
                preparsed: None,
            };
            &reparsed_func
        } else {
            func
        };

        let outer_scopes = self
            .cur()
            .map_or_else(|_| Vec::new(), |s| s.object_scopes.clone());
        let hint_key = capture_hint_key(func);
        let finished_mark = self.finished.len();
        let private_mark = self.private_scopes.len();
        let mut plan = self
            .capture_hints
            .get(&hint_key)
            .cloned()
            .unwrap_or_default();
        let mut converged: Option<FuncState> = None;
        for _ in 0..MAX_CAPTURE_PASSES {
            self.finished.truncate(finished_mark);
            self.private_scopes.truncate(private_mark);
            let mut state = FuncState::new(
                func.name.clone(),
                false,
                func.is_async,
                func.is_generator,
                func.is_arrow,
                is_strict,
            );
            state.super_ctx = effective_super.clone();
            state.is_derived_ctor = is_derived_ctor_return;
            state.uses_derived_this_box = uses_derived_this_box;
            state.eval_allow_super_property = eval_allow_super_property;
            state.eval_allow_super_call = eval_allow_super_call;
            state.eval_allow_new_target = eval_allow_new_target;
            state.eval_in_class_field_init = eval_in_class_field_init;
            state.is_static_init = func.name.as_deref() == Some("<static_init>");
            state.has_param_exprs = params_have_exprs(&func.params);
            state.eval_param_names = eval_param_names.clone();
            state.outer_with_depth = outer_scopes.len() as u32;
            state.object_scopes.clone_from(&outer_scopes);
            state.param_count = func.params.iter().filter(|p| !p.is_rest).count() as u16;
            state.has_rest = func.params.last().is_some_and(|p| p.is_rest);
            if state.has_rest && !func.is_generator && !func.is_async {
                let has_eval = stmts_have_any_direct_eval(&func.body);
                if let Some(rest_name) =
                    super::scope::rest_forward_name(&func.params, &func.body, has_eval)
                {
                    state.has_rest = false;
                    state.unescaped_arguments = true;
                    state.rest_forward_param = Some(rest_name.to_string());
                }
            }
            state.capture_plan = plan;
            state.open_root_context();
            self.funcs.push(state);
            let body_res = self.compile_function_body(
                func,
                fields,
                private_methods,
                extra_stmts,
                static_order,
                bind_this_as,
                is_derived_ctor,
                is_derived_ctor_return,
                is_strict,
                call_instance_init_home,
            );
            let Some(state) = self.funcs.pop() else {
                return Err(EcmaError::SyntaxError(
                    "Missing function compiler frame".into(),
                ));
            };
            body_res?;
            match state.next_capture_plan() {
                Some(next) => plan = next,
                None => {
                    converged = Some(state);
                    break;
                }
            }
        }
        let Some(finished_state) = converged else {
            return Err(EcmaError::SyntaxError(
                "Internal compiler error: captured-variable analysis did not converge".into(),
            ));
        };
        self.capture_hints
            .insert(hint_key, finished_state.final_capture_plan());
        let proto_id = self.finished.len() as u32;
        let mut proto = finished_state.finish(&self.finished);
        proto.source_start = func.source_span.0;
        proto.source_end = func.source_span.1;
        if func.is_method {
            proto.call_flags |= crate::bytecode::CALL_FLAG_NON_CONSTRUCTOR;
        }
        self.finished.push(proto);

        let param_count = func.params.iter().filter(|p| !p.is_rest).count() as u16;
        let expected_arg_count = func
            .params
            .iter()
            .take_while(|p| !p.is_rest && p.default.is_none())
            .count() as u16;
        self.cur_mut()?.emit(OpCode::MakeClosure { dst, proto_id });
        if expected_arg_count != param_count {
            self.emit_define_fn_length(dst, expected_arg_count)?;
        }
        Ok(())
    }

    /// Links sloppy-mode simple parameters to their corresponding `arguments[i]`
    /// slots in `ArgumentsData`'s `[[ParameterMap]]` (ES §10.4.4.7).
    ///
    /// Only called for non-strict, non-arrow functions with a materialized `arguments`
    /// object. Forces simple parameters to be captured in the function's root context
    /// so reads/writes to either the parameter or `arguments[i]` stay synchronized
    /// while `arguments[i]` remains an ordinary data property.
    fn emit_mapped_arguments_links(
        &mut self,
        params: &[Param],
        param_regs: &[u16],
        args_reg: u16,
    ) -> EcmaResult<()> {
        if params.is_empty()
            || !params.iter().all(|p| {
                p.default.is_none() && !p.is_rest && matches!(p.pattern, Pattern::Ident(_))
            })
        {
            return Ok(());
        }
        let mut seen_names: std::collections::HashSet<&str> = std::collections::HashSet::new();
        let mut links: Vec<(usize, String, u16)> = Vec::new();
        let mut need_retry = false;
        for (i, param) in params.iter().enumerate().rev() {
            let Pattern::Ident(name) = &param.pattern else {
                continue;
            };
            if !seen_names.insert(name.as_str()) {
                continue;
            }
            let Some(&reg) = param_regs.get(i) else {
                continue;
            };
            let state = self.cur_mut()?;
            if let Some(local) = state.local_for_reg(reg) {
                if let Some(slot) = local.ctx_slot {
                    links.push((i, name.clone(), slot));
                } else {
                    let decl_id = local.decl_id;
                    state.discovered_captures.insert(decl_id);
                    need_retry = true;
                }
            }
        }
        if need_retry || links.is_empty() {
            return Ok(());
        }
        links.reverse();
        let saved_regs = self.cur()?.next_reg;
        let argc_reg = self.alloc_temp()?;
        let idx_reg = self.alloc_temp()?;
        let cmp_reg = self.alloc_temp()?;
        let key_reg = self.alloc_temp()?;
        let fn_reg = self.alloc_temp()?;
        self.cur_mut()?.emit(OpCode::GetArgCount { dst: argc_reg });
        let mut done_jumps: Vec<usize> = Vec::with_capacity(links.len());
        for (i, _name, slot) in links {
            self.cur_mut()?.emit(OpCode::LoadSmi {
                dst: idx_reg,
                val: i as i32,
            });
            self.cur_mut()?.emit(OpCode::Lt {
                dst: cmp_reg,
                a: idx_reg,
                b: argc_reg,
            });
            let j_done = self.cur_mut()?.emit(OpCode::JumpIfFalse {
                cond: cmp_reg,
                target: 0,
            });
            done_jumps.push(j_done);

            let mut link_proto = crate::bytecode::FunctionProto::default();
            link_proto.reg_count = 1;
            link_proto.code = std::sync::Arc::new(vec![
                OpCode::LoadCtx {
                    dst: 0,
                    depth: 0,
                    slot,
                },
                OpCode::Return { src: 0 },
            ]);
            link_proto.sync_call_flags();
            let link_pid = self.finished.len() as u32;
            self.finished.push(link_proto);

            let key_idx = self.cur_mut()?.add_string_const(&i.to_string())?;
            self.cur_mut()?.emit(OpCode::LoadConst {
                dst: key_reg,
                idx: key_idx,
            });
            self.cur_mut()?.emit(OpCode::MakeClosure {
                dst: fn_reg,
                proto_id: link_pid,
            });
            self.cur_mut()?.emit(OpCode::DefineObjectAccessor {
                obj: args_reg,
                key: key_reg,
                func: fn_reg,
                is_setter: false,
            });
        }
        let end_pc = self.cur()?.code.len() as u32;
        for j in done_jumps {
            self.cur_mut()?.patch_jump(j, end_pc);
        }
        self.cur_mut()?.restore_regs(saved_regs);
        Ok(())
    }

    /// Compiles parameters and body of `func` into the frame already pushed on `self.funcs`.
    #[allow(clippy::too_many_arguments)]
    fn compile_function_body(
        &mut self,
        func: &FuncDecl,
        fields: &[ClassField],
        private_methods: &[&ClassMethod],
        extra_stmts: &[Vec<Stmt>],
        static_order: &[bool],
        bind_this_as: Option<&str>,
        is_derived_ctor: bool,
        is_derived_ctor_return: bool,
        is_strict: bool,
        call_instance_init_home: Option<&str>,
    ) -> EcmaResult<()> {
        type ParamInit<'a> = (u16, Option<&'a Expr>, Option<&'a Pattern>, Option<&'a str>);
        let mut param_inits: Vec<ParamInit<'_>> = Vec::new();
        let mut has_param_inits = false;
        if self.cur()?.rest_forward_param.is_none() {
            for (i, param) in func.params.iter().enumerate() {
                let (reg, destruct, inferred_name) = match &param.pattern {
                    Pattern::Ident(name) => {
                        (self.declare_local(name, false)?, None, Some(name.as_str()))
                    }
                    pat => {
                        let r = self.declare_local(&format!("__param_{i}"), false)?;
                        (r, Some(pat), None)
                    }
                };
                self.emit_sync_local(reg)?;
                if param.default.is_some() || destruct.is_some() {
                    has_param_inits = true;
                }
                param_inits.push((reg, param.default.as_ref(), destruct, inferred_name));
            }
        }

        if is_derived_ctor_return {
            let init_flag_reg = self.declare_local("__ecmar_super_init", false)?;
            self.cur_mut()?.emit(OpCode::LoadBool {
                dst: init_flag_reg,
                val: false,
            });
            self.emit_sync_local(init_flag_reg)?;
            let derived_this_reg = self.declare_local("__ecmar_derived_this", false)?;
            self.cur_mut()?.emit(OpCode::LoadUndef {
                dst: derived_this_reg,
            });
            self.emit_sync_local(derived_this_reg)?;
        }
        let param_shadows_arguments = func
            .params
            .iter()
            .any(|p| pattern_binds_name(&p.pattern, "arguments"));
        let has_eval = !func.is_arrow
            && !param_shadows_arguments
            && (func.body.iter().any(stmt_has_direct_eval)
                || func.params.iter().any(|p| {
                    pattern_has_direct_eval_mode(&p.pattern, false)
                        || p.default.as_ref().is_some_and(expr_has_direct_eval)
                }));
        if !func.is_arrow
            && !param_shadows_arguments
            && (has_eval
                || params_mention_ident(&func.params, "arguments")
                || stmts_mention_ident(&func.body, "arguments"))
        {
            if !has_eval
                && !func.is_generator
                && !func.is_async
                && !params_mention_ident(&func.params, "arguments")
                && !super::scope::arguments_escapes(
                    &func.params,
                    &func.body,
                    self.cur()?.is_strict,
                    has_eval,
                )
            {
                self.cur_mut()?.unescaped_arguments = true;
            } else {
                let args_reg = self.declare_local("arguments", false)?;
                self.cur_mut()?.arguments_reg = Some(args_reg);
                self.emit_sync_local(args_reg)?;
                if !is_strict && !has_param_inits {
                    let param_regs: Vec<u16> = param_inits.iter().map(|&(r, _, _, _)| r).collect();
                    self.emit_mapped_arguments_links(&func.params, &param_regs, args_reg)?;
                }
            }
        }

        if self.cur()?.capture_plan.eval_params {
            self.emit_push_eval_scope()?;
        }
        if has_param_inits {
            self.cur_mut()?.in_params = true;
            for &(reg, _, _, _) in &param_inits {
                self.set_local_tdz(reg, true);
            }
            for (reg, default_expr, destruct_pat, inferred_name) in param_inits {
                if let Some(default_expr) = default_expr {
                    self.emit_default_if_undef_named(reg, default_expr, inferred_name)?;
                    self.emit_sync_local(reg)?;
                }
                if let Some(pat) = destruct_pat {
                    self.emit_bind_pattern(pat, reg, Some(VarKind::Let))?;
                }
                self.set_local_tdz(reg, false);
            }
            self.cur_mut()?.in_params = false;
        }

        if func.is_generator {
            let init_reg = self.alloc_temp()?;
            self.cur_mut()?.emit(OpCode::LoadUndef { dst: init_reg });
            self.cur_mut()?.emit(OpCode::Yield {
                dst: init_reg,
                src: init_reg,
            });
        }

        if let Some(self_name) = bind_this_as {
            let self_reg = self.declare_local(self_name, true)?;
            self.cur_mut()?.emit(OpCode::LoadThis { dst: self_reg });
            self.emit_sync_local(self_reg)?;
        }

        if !static_order.is_empty() {
            let mut brand_emitted = false;
            if !private_methods.is_empty() {
                let pm_vec: Vec<ClassMethod> =
                    private_methods.iter().map(|&pm| pm.clone()).collect();
                self.emit_instance_inits_inner(&[], &pm_vec, false, true)?;
                brand_emitted = true;
            }
            let mut field_idx = 0usize;
            let mut block_idx = 0usize;
            for &is_field in static_order {
                if is_field {
                    if let Some(field) = fields.get(field_idx) {
                        self.emit_instance_inits_inner(
                            std::slice::from_ref(field),
                            &[],
                            false,
                            !brand_emitted,
                        )?;
                        brand_emitted = true;
                    }
                    field_idx += 1;
                } else {
                    if let Some(block) = extra_stmts.get(block_idx) {
                        self.push_scope()?;
                        self.predeclare_bindings(block)?;
                        self.preinit_block_functions(block)?;
                        for s in block {
                            self.compile_stmt(s)?;
                        }
                        self.pop_scope()?;
                    }
                    block_idx += 1;
                }
            }
        } else {
            if let Some(home) = call_instance_init_home {
                let init_start = self.cur()?.code.len() as u32;
                self.emit_call_instance_init(home)?;
                let init_end = self.cur()?.code.len() as u32;
                if init_end > init_start {
                    self.cur_mut()?
                        .field_init_pc_ranges
                        .push((init_start, init_end, u32::MAX));
                }
            } else if !fields.is_empty() || !private_methods.is_empty() {
                let fields_vec = fields.to_vec();
                let pm_vec: Vec<ClassMethod> =
                    private_methods.iter().map(|&pm| pm.clone()).collect();
                if is_derived_ctor_return {
                    self.cur_mut()?.pending_instance_inits = Some((fields_vec, pm_vec));
                } else {
                    let init_start = self.cur()?.code.len() as u32;
                    self.emit_instance_inits(&fields_vec, &pm_vec, is_derived_ctor)?;
                    let init_end = self.cur()?.code.len() as u32;
                    if init_end > init_start {
                        self.cur_mut()?
                            .field_init_pc_ranges
                            .push((init_start, init_end, u32::MAX));
                    }
                }
            }

            for block in extra_stmts {
                self.push_scope()?;
                self.predeclare_bindings(block)?;
                self.preinit_block_functions(block)?;
                for s in block {
                    self.compile_stmt(s)?;
                }
                self.pop_scope()?;
            }
        }

        if self.cur()?.capture_plan.eval_body {
            self.emit_push_eval_scope()?;
            let lvl = self.cur()?.eval_scope;
            self.cur_mut()?.body_eval_scope = lvl;
        }

        let desugared_body = desugar_using_stmts(&func.body);
        let body_stmts: &[Stmt] = desugared_body.as_deref().unwrap_or(&func.body);
        if !is_strict && !self.is_module {
            let mut param_names: std::collections::HashSet<&str> = std::collections::HashSet::new();
            for p in func.params.iter() {
                super::scope::collect_pattern_bound_names_ref(&p.pattern, &mut param_names);
            }
            let (ptrs, names) = super::scope::collect_annex_b_hoisted_fns(body_stmts, &param_names);
            if let Some(st) = self.funcs.last_mut() {
                st.annex_b_fn_ptrs = ptrs;
                st.annex_b_hoisted_names = names;
            }
        }
        if has_param_inits
            && !func.is_arrow
            && let Some(param_args_reg) = self.cur()?.arguments_reg
            && stmts_have_hoisted_var_name(body_stmts, "arguments")
        {
            let body_args_reg = self.declare_local("arguments", false)?;
            self.emit_load_local(param_args_reg)?;
            self.cur_mut()?.emit(OpCode::Move {
                dst: body_args_reg,
                src: param_args_reg,
            });
            self.emit_sync_local(body_args_reg)?;
        }
        if self.cur()?.has_param_exprs {
            self.emit_body_param_shadows(&func.params, body_stmts)?;
        }
        self.predeclare_hoisted_vars(body_stmts)?;
        self.predeclare_bindings(body_stmts)?;
        if !is_strict && !self.is_module {
            let annex_b_names = self
                .funcs
                .last()
                .map(|s| s.annex_b_hoisted_names.clone())
                .unwrap_or_default();
            for name in annex_b_names {
                if self.lookup_local_in_scope(&name).is_none() {
                    let reg = self.declare_local(&name, false)?;
                    self.cur_mut()?.emit(OpCode::LoadUndef { dst: reg });
                }
            }
        }
        for stmt in body_stmts {
            if let Stmt::Function(f) = stmt {
                self.compile_func_stmt(f)?;
            }
        }
        for stmt in body_stmts {
            if !matches!(stmt, Stmt::Function(_)) {
                self.compile_stmt(stmt)?;
            }
        }

        let ret_reg = self.alloc_temp()?;
        if is_derived_ctor_return {
            self.emit_load_this(ret_reg)?;
        } else {
            self.cur_mut()?.emit(OpCode::LoadUndef { dst: ret_reg });
        }
        self.cur_mut()?.emit(OpCode::Return { src: ret_reg });

        Ok(())
    }

    /// Defines an own non-writable, non-enumerable, configurable data property on `obj_reg`.
    fn emit_define_non_enum_data_prop(
        &mut self,
        obj_reg: u16,
        prop_name: &str,
        val_reg: u16,
    ) -> EcmaResult<()> {
        self.emit_define_data_prop(obj_reg, prop_name, val_reg, false, false, true)
    }

    /// Defines an own data property with explicit attributes on `obj_reg`.
    pub(super) fn emit_define_data_prop(
        &mut self,
        obj_reg: u16,
        prop_name: &str,
        val_reg: u16,
        writable: bool,
        enumerable: bool,
        configurable: bool,
    ) -> EcmaResult<()> {
        self.with_saved_regs(|c| {
            let key_reg = c.alloc_temp()?;
            let pname_idx = c.cur_mut()?.add_string_const(prop_name)?;
            c.cur_mut()?.emit(OpCode::LoadConst {
                dst: key_reg,
                idx: pname_idx,
            });
            c.emit_define_data_prop_key(
                obj_reg,
                key_reg,
                val_reg,
                writable,
                enumerable,
                configurable,
            )
        })
    }

    /// Defines an own data property with a dynamic key register and explicit attributes on `obj_reg`.
    pub(super) fn emit_define_data_prop_key(
        &mut self,
        obj_reg: u16,
        key_reg: u16,
        val_reg: u16,
        writable: bool,
        enumerable: bool,
        configurable: bool,
    ) -> EcmaResult<()> {
        self.with_saved_regs(|c| {
            let desc_reg = c.alloc_temp()?;
            c.cur_mut()?.emit(OpCode::NewObject { dst: desc_reg });
            let tmp_reg = c.alloc_temp()?;

            let val_name = c.cur_mut()?.add_string_const("value")?;
            let val_ic = c.cur_mut()?.add_ic()?;
            c.cur_mut()?.emit(OpCode::SetPropIc {
                obj: desc_reg,
                name_idx: val_name,
                val: val_reg,
                ic_idx: val_ic,
            });

            c.cur_mut()?.emit(OpCode::LoadBool {
                dst: tmp_reg,
                val: writable,
            });
            let w_name = c.cur_mut()?.add_string_const("writable")?;
            let w_ic = c.cur_mut()?.add_ic()?;
            c.cur_mut()?.emit(OpCode::SetPropIc {
                obj: desc_reg,
                name_idx: w_name,
                val: tmp_reg,
                ic_idx: w_ic,
            });
            c.cur_mut()?.emit(OpCode::LoadBool {
                dst: tmp_reg,
                val: enumerable,
            });
            let e_name = c.cur_mut()?.add_string_const("enumerable")?;
            let e_ic = c.cur_mut()?.add_ic()?;
            c.cur_mut()?.emit(OpCode::SetPropIc {
                obj: desc_reg,
                name_idx: e_name,
                val: tmp_reg,
                ic_idx: e_ic,
            });

            c.cur_mut()?.emit(OpCode::LoadBool {
                dst: tmp_reg,
                val: configurable,
            });
            let c_name = c.cur_mut()?.add_string_const("configurable")?;
            let c_ic = c.cur_mut()?.add_ic()?;
            c.cur_mut()?.emit(OpCode::SetPropIc {
                obj: desc_reg,
                name_idx: c_name,
                val: tmp_reg,
                ic_idx: c_ic,
            });

            let obj_ctor = c.alloc_temp()?;
            let obj_name = c.cur_mut()?.add_string_const("Object")?;
            c.cur_mut()?.emit(OpCode::GetGlobal {
                dst: obj_ctor,
                name_idx: obj_name,
            });
            let def_prop = c.alloc_temp()?;
            let dp_name = c.cur_mut()?.add_string_const("defineProperty")?;
            let dp_ic = c.cur_mut()?.add_ic()?;
            c.cur_mut()?.emit(OpCode::GetPropIc {
                dst: def_prop,
                obj: obj_ctor,
                name_idx: dp_name,
                ic_idx: dp_ic,
            });

            let base = c.cur()?.next_reg;
            let arg0 = c.alloc_temp()?;
            let arg1 = c.alloc_temp()?;
            let arg2 = c.alloc_temp()?;
            c.cur_mut()?.emit(OpCode::Move {
                dst: arg0,
                src: obj_reg,
            });
            c.cur_mut()?.emit(OpCode::Move {
                dst: arg1,
                src: key_reg,
            });
            c.cur_mut()?.emit(OpCode::Move {
                dst: arg2,
                src: desc_reg,
            });
            let call_ic_idx = c.cur_mut()?.alloc_call_ic();
            let ret_reg = c.alloc_temp()?;
            c.cur_mut()?.emit(OpCode::CallMethod {
                dst: ret_reg,
                this_reg: obj_ctor,
                callee: def_prop,
                base,
                argc: 3,
                call_ic_idx,
            });
            Ok(())
        })
    }

    /// Defines the own `length` property on a newly created closure when its
    /// ExpectedArgumentCount differs from `param_count` (default parameters).
    fn emit_define_fn_length(&mut self, fn_reg: u16, expected_len: u16) -> EcmaResult<()> {
        self.with_saved_regs(|c| {
            let len_reg = c.alloc_temp()?;
            c.cur_mut()?.emit(OpCode::LoadSmi {
                dst: len_reg,
                val: i32::from(expected_len),
            });
            c.emit_define_non_enum_data_prop(fn_reg, "length", len_reg)
        })
    }

    /// Emits ECMAScript `SetFunctionName(fn_reg, key_reg, prefix)` for computed property keys.
    pub(super) fn emit_set_fn_name_from_key(
        &mut self,
        fn_reg: u16,
        key_reg: u16,
        prefix: &str,
    ) -> EcmaResult<()> {
        self.with_saved_regs(|c| {
            let name_reg = c.alloc_temp()?;
            let type_reg = c.alloc_temp()?;
            c.cur_mut()?.emit(OpCode::Typeof {
                dst: type_reg,
                src: key_reg,
            });
            let sym_str_reg = c.alloc_temp()?;
            let sym_idx = c.cur_mut()?.add_string_const("symbol")?;
            c.cur_mut()?.emit(OpCode::LoadConst {
                dst: sym_str_reg,
                idx: sym_idx,
            });
            let is_sym = c.alloc_temp()?;
            c.cur_mut()?.emit(OpCode::StrictEq {
                dst: is_sym,
                a: type_reg,
                b: sym_str_reg,
            });
            let j_not_sym = c.cur_mut()?.emit(OpCode::JumpIfFalse {
                cond: is_sym,
                target: 0,
            });

            // Symbol branch: "" if description is undefined, else "[" + description + "]".
            let desc_reg = c.alloc_temp()?;
            let desc_name = c.cur_mut()?.add_string_const("description")?;
            let desc_ic = c.cur_mut()?.add_ic()?;
            c.cur_mut()?.emit(OpCode::GetPropIc {
                dst: desc_reg,
                obj: key_reg,
                name_idx: desc_name,
                ic_idx: desc_ic,
            });
            let undef_reg = c.alloc_temp()?;
            c.cur_mut()?.emit(OpCode::LoadUndef { dst: undef_reg });
            let no_desc = c.alloc_temp()?;
            c.cur_mut()?.emit(OpCode::StrictEq {
                dst: no_desc,
                a: desc_reg,
                b: undef_reg,
            });
            let j_has_desc = c.cur_mut()?.emit(OpCode::JumpIfFalse {
                cond: no_desc,
                target: 0,
            });
            let empty_idx = c.cur_mut()?.add_string_const("")?;
            c.cur_mut()?.emit(OpCode::LoadConst {
                dst: name_reg,
                idx: empty_idx,
            });
            let j_sym_done = c.cur_mut()?.emit(OpCode::Jump { target: 0 });

            let has_desc_pc = c.cur()?.code.len() as u32;
            c.cur_mut()?.patch_jump(j_has_desc, has_desc_pc);
            let lbrack_reg = c.alloc_temp()?;
            let lbrack_idx = c.cur_mut()?.add_string_const("[")?;
            c.cur_mut()?.emit(OpCode::LoadConst {
                dst: lbrack_reg,
                idx: lbrack_idx,
            });
            let rbrack_reg = c.alloc_temp()?;
            let rbrack_idx = c.cur_mut()?.add_string_const("]")?;
            c.cur_mut()?.emit(OpCode::LoadConst {
                dst: rbrack_reg,
                idx: rbrack_idx,
            });
            let tmp_reg = c.alloc_temp()?;
            c.cur_mut()?.emit(OpCode::Add {
                dst: tmp_reg,
                a: lbrack_reg,
                b: desc_reg,
            });
            c.cur_mut()?.emit(OpCode::Add {
                dst: name_reg,
                a: tmp_reg,
                b: rbrack_reg,
            });
            let j_end = c.cur_mut()?.emit(OpCode::Jump { target: 0 });

            let not_sym_pc = c.cur()?.code.len() as u32;
            c.cur_mut()?.patch_jump(j_not_sym, not_sym_pc);
            c.cur_mut()?.emit(OpCode::ToString {
                dst: name_reg,
                src: key_reg,
            });

            let end_pc = c.cur()?.code.len() as u32;
            c.cur_mut()?.patch_jump(j_sym_done, end_pc);
            c.cur_mut()?.patch_jump(j_end, end_pc);

            if !prefix.is_empty() {
                let pfx_reg = c.alloc_temp()?;
                let pfx_idx = c.cur_mut()?.add_string_const(prefix)?;
                c.cur_mut()?.emit(OpCode::LoadConst {
                    dst: pfx_reg,
                    idx: pfx_idx,
                });
                c.cur_mut()?.emit(OpCode::Add {
                    dst: name_reg,
                    a: pfx_reg,
                    b: name_reg,
                });
            }

            c.emit_define_non_enum_data_prop(fn_reg, "name", name_reg)
        })
    }

    /// Materializes a deferred [`crate::bytecode::LazyFunctionBody`] into bytecode.
    ///
    /// Returns `(compiled_proto, nested_protos)` where nested `MakeClosure` prototype
    /// IDs are zero-based relative to `nested_protos`.
    pub(crate) fn compile_lazy_body(
        lazy: &crate::bytecode::LazyFunctionBody,
        source: Option<&std::sync::Arc<str>>,
    ) -> EcmaResult<(
        crate::bytecode::FunctionProto,
        Vec<crate::bytecode::FunctionProto>,
    )> {
        thread_local! {
            static LAZY_COMPILER_CACHE: std::cell::RefCell<Option<(Compiler, FuncState)>> =
                const { std::cell::RefCell::new(None) };
        }
        let parsed_body: Vec<Stmt>;
        let is_module;
        let preparse_flags: Option<u8>;
        let has_nested_fns: bool;
        let (params, body): (&[Param], &[Stmt]) = match &lazy.repr {
            crate::bytecode::LazyBodyRepr::Ast { params, body } => {
                is_module = false;
                preparse_flags = None;
                has_nested_fns = true;
                (params.as_ref(), body.as_ref())
            }
            crate::bytecode::LazyBodyRepr::Source {
                params,
                body_start,
                body_end,
                body_start_line,
                body_start_col,
                flags,
                inner_functions,
                is_module: repr_is_module,
            } => {
                is_module = *repr_is_module;
                preparse_flags = Some(*flags);
                has_nested_fns = (*flags & crate::ast::PREPARSE_FLAG_HAS_NESTED_FN_DECL) != 0;
                let src = source.ok_or_else(|| {
                    EcmaError::SyntaxError("Missing source text for lazy function body".into())
                })?;
                parsed_body = reparse_preparsed_body(
                    src,
                    *body_start,
                    *body_end,
                    *body_start_line,
                    *body_start_col,
                    inner_functions,
                    lazy.is_strict,
                    is_module,
                    false,
                    false,
                    false,
                    false,
                    true,
                    false,
                )?;
                (params.as_ref(), parsed_body.as_slice())
            }
        };
        let (mut compiler, cached_state) = LAZY_COMPILER_CACHE
            .with(|slot| slot.borrow_mut().take())
            .unwrap_or_else(|| {
                (
                    Self {
                        funcs: Vec::new(),
                        finished: Vec::new(),
                        is_module,
                        imported_bindings: std::collections::HashMap::new(),
                        exported_bindings: std::collections::HashMap::new(),
                        private_scopes: Vec::new(),
                        class_inner_names: Vec::new(),
                        capture_hints: std::collections::HashMap::new(),
                        precompiled: None,
                        source: None,
                        work_steps: std::cell::Cell::new(0),
                    },
                    FuncState::new(None, false, false, false, lazy.is_arrow, lazy.is_strict),
                )
            });
        compiler.funcs.clear();
        compiler.finished.clear();
        compiler.is_module = is_module;
        compiler.imported_bindings.clear();
        compiler.exported_bindings.clear();
        compiler.private_scopes.clear();
        compiler.class_inner_names.clear();
        compiler.capture_hints.clear();
        compiler.precompiled = None;
        compiler.source = source.cloned();
        compiler.work_steps.set(0);

        let has_param_exprs = params_have_exprs(params);
        let param_count = params.iter().filter(|p| !p.is_rest).count() as u16;
        let has_rest = params.last().is_some_and(|p| p.is_rest);
        let eval_has_non_simple_params = params
            .iter()
            .any(|p| p.default.is_some() || p.is_rest || !matches!(p.pattern, Pattern::Ident(_)));
        let param_shadows_arguments = !lazy.is_arrow
            && params
                .iter()
                .any(|p| pattern_binds_name(&p.pattern, "arguments"));
        let body_may_have_eval = match preparse_flags {
            Some(flags) => (flags & crate::ast::PREPARSE_FLAG_HAS_DIRECT_EVAL) != 0,
            None => true,
        };
        let body_may_use_arguments = match preparse_flags {
            Some(flags) => (flags & crate::ast::PREPARSE_FLAG_USES_ARGUMENTS) != 0,
            None => true,
        };
        let body_has_eval = !lazy.is_arrow
            && !param_shadows_arguments
            && body_may_have_eval
            && body.iter().any(stmt_has_direct_eval);
        let params_has_eval = !lazy.is_arrow
            && !param_shadows_arguments
            && has_param_exprs
            && params.iter().any(|p| {
                pattern_has_direct_eval_mode(&p.pattern, false)
                    || p.default.as_ref().is_some_and(expr_has_direct_eval)
            });
        let has_eval = body_has_eval || params_has_eval;
        let may_have_nested_fns = has_nested_fns || has_param_exprs;

        let mut state_opt = Some(cached_state);
        let mut next_plan: Option<CapturePlan> = None;
        let result = (|| -> EcmaResult<(
            crate::bytecode::FunctionProto,
            Vec<crate::bytecode::FunctionProto>,
        )> {
            for pass in 0..MAX_CAPTURE_PASSES {
                compiler.funcs.clear();
                compiler.finished.clear();
                compiler.private_scopes.clear();
                compiler.class_inner_names.clear();
                let mut state = match state_opt.take() {
                    Some(mut s) => {
                        if pass == 0 {
                            s.name.clone_from(&lazy.name);
                            s.is_arrow = lazy.is_arrow;
                            s.is_strict = lazy.is_strict;
                        } else {
                            s.reset_for_lazy(&lazy.name, lazy.is_arrow, lazy.is_strict);
                        }
                        s
                    }
                    None => FuncState::new(
                        lazy.name.clone(),
                        false,
                        false,
                        false,
                        lazy.is_arrow,
                        lazy.is_strict,
                    ),
                };
                state.param_count = param_count;
                state.has_rest = has_rest;
                if eval_has_non_simple_params {
                    let mut refs = std::collections::HashSet::new();
                    for p in params {
                        super::scope::collect_pattern_bound_names_ref(&p.pattern, &mut refs);
                    }
                    state.eval_param_names = refs.into_iter().map(str::to_owned).collect();
                }
                state.has_param_exprs = has_param_exprs;
                if state.has_rest
                    && let Some(rest_name) =
                        super::scope::rest_forward_name(params, body, body_has_eval)
                {
                    state.has_rest = false;
                    state.unescaped_arguments = true;
                    state.rest_forward_param = Some(rest_name.to_string());
                }
                if !lazy.captures.is_empty() {
                    state.prebound.clone_from(&lazy.captures);
                }
                if let Some(plan) = next_plan.take() {
                    state.capture_plan = plan;
                }
                state.open_root_context();
                compiler.funcs.push(state);
                let pass_res = compiler.compile_lazy_pass(
                    lazy,
                    params,
                    body,
                    param_shadows_arguments,
                    has_eval,
                    body_may_use_arguments,
                    may_have_nested_fns,
                );
                let mut compiled_state = compiler
                    .funcs
                    .pop()
                    .ok_or_else(|| EcmaError::SyntaxError("Missing lazy compiler frame".into()))?;
                if let Err(err) = pass_res {
                    state_opt = Some(compiled_state);
                    return Err(err);
                }
                if let Some(next) = compiled_state.next_capture_plan() {
                    next_plan = Some(next);
                    state_opt = Some(compiled_state);
                    continue;
                }
                let proto = compiled_state.finish_reusing(&compiler.finished);
                let finished = std::mem::take(&mut compiler.finished);
                state_opt = Some(compiled_state);
                return Ok((proto, finished));
            }
            Err(EcmaError::SyntaxError(
                "Internal compiler error: captured-variable analysis did not converge".into(),
            ))
        })();

        compiler.source = None;
        compiler.funcs.clear();
        compiler.finished.clear();
        compiler.private_scopes.clear();
        compiler.class_inner_names.clear();
        compiler.capture_hints.clear();
        compiler.precompiled = None;
        if let Some(mut st) = state_opt {
            st.reset_for_lazy(&None, false, false);
            LAZY_COMPILER_CACHE.with(|slot| {
                *slot.borrow_mut() = Some((compiler, st));
            });
        }
        result
    }

    /// Compiles one pass of a lazily deferred function body into the pushed root frame.
    #[allow(clippy::too_many_arguments)]
    fn compile_lazy_pass(
        &mut self,
        lazy: &crate::bytecode::LazyFunctionBody,
        params: &[Param],
        body: &[Stmt],
        param_shadows_arguments: bool,
        has_eval: bool,
        body_may_use_arguments: bool,
        may_have_nested_fns: bool,
    ) -> EcmaResult<()> {
        type ParamInit<'a> = (u16, Option<&'a Expr>, Option<&'a Pattern>, Option<&'a str>);
        let mut param_inits: Vec<ParamInit<'_>> = Vec::new();
        let mut has_param_inits = false;
        let mut simple_param_regs = [0u16; 8];
        let mut simple_param_count = 0usize;
        let use_inline_params = params.len() <= simple_param_regs.len();
        if self.cur()?.rest_forward_param.is_none() {
            for (i, param) in params.iter().enumerate() {
                let (reg, destruct, inferred_name) = match &param.pattern {
                    Pattern::Ident(name) => {
                        (self.declare_local(name, false)?, None, Some(name.as_str()))
                    }
                    pat => {
                        let r = self.declare_local(&format!("__param_{i}"), false)?;
                        (r, Some(pat), None)
                    }
                };
                self.emit_sync_local(reg)?;
                if param.default.is_some() || destruct.is_some() {
                    if !has_param_inits {
                        has_param_inits = true;
                        if use_inline_params {
                            for (j, prev) in params[..i].iter().enumerate() {
                                let prev_name = match &prev.pattern {
                                    Pattern::Ident(name) => Some(name.as_str()),
                                    _ => None,
                                };
                                param_inits.push((simple_param_regs[j], None, None, prev_name));
                            }
                        }
                    }
                    param_inits.push((reg, param.default.as_ref(), destruct, inferred_name));
                } else if has_param_inits || !use_inline_params {
                    param_inits.push((reg, None, None, inferred_name));
                } else {
                    simple_param_regs[simple_param_count] = reg;
                    simple_param_count += 1;
                }
            }
        }
        if !lazy.is_arrow && !param_shadows_arguments {
            let params_use_args = has_param_inits && params_mention_ident(params, "arguments");
            let body_use_args = body_may_use_arguments && stmts_mention_ident(body, "arguments");
            if has_eval || params_use_args || body_use_args {
                if !has_eval
                    && !params_use_args
                    && !super::scope::arguments_escapes(
                        params,
                        body,
                        self.cur()?.is_strict,
                        has_eval,
                    )
                {
                    self.cur_mut()?.unescaped_arguments = true;
                } else {
                    let args_reg = self.declare_local("arguments", false)?;
                    self.cur_mut()?.arguments_reg = Some(args_reg);
                    self.emit_sync_local(args_reg)?;
                    if !lazy.is_strict && !has_param_inits {
                        let param_regs: Vec<u16> = if use_inline_params {
                            simple_param_regs[..simple_param_count].to_vec()
                        } else {
                            param_inits.iter().map(|&(r, _, _, _)| r).collect()
                        };
                        self.emit_mapped_arguments_links(params, &param_regs, args_reg)?;
                    }
                }
            }
        }

        if self.cur()?.capture_plan.eval_params {
            self.emit_push_eval_scope()?;
        }
        if has_param_inits {
            self.cur_mut()?.in_params = true;
            for &(reg, _, _, _) in &param_inits {
                self.set_local_tdz(reg, true);
            }
            for (reg, default_expr, destruct_pat, inferred_name) in param_inits {
                if let Some(default_expr) = default_expr {
                    self.emit_default_if_undef_named(reg, default_expr, inferred_name)?;
                    self.emit_sync_local(reg)?;
                }
                if let Some(pat) = destruct_pat {
                    self.emit_bind_pattern(pat, reg, Some(VarKind::Let))?;
                }
                self.set_local_tdz(reg, false);
            }
            self.cur_mut()?.in_params = false;
        }
        if self.cur()?.capture_plan.eval_body {
            self.emit_push_eval_scope()?;
            let lvl = self.cur()?.eval_scope;
            self.cur_mut()?.body_eval_scope = lvl;
        }

        let desugared_body = desugar_using_stmts(body);
        let body_stmts: &[Stmt] = desugared_body.as_deref().unwrap_or(body);
        if !lazy.is_strict
            && !self.is_module
            && may_have_nested_fns
            && body_stmts.iter().any(|s| {
                !matches!(
                    s,
                    Stmt::Return(..)
                        | Stmt::Expr(..)
                        | Stmt::VarDecl { .. }
                        | Stmt::Empty
                        | Stmt::Throw(_)
                        | Stmt::Break(_)
                        | Stmt::Continue(_)
                        | Stmt::Function(_)
                        | Stmt::Class(_)
                )
            })
        {
            let mut param_names: std::collections::HashSet<&str> = std::collections::HashSet::new();
            for p in params.iter() {
                super::scope::collect_pattern_bound_names_ref(&p.pattern, &mut param_names);
            }
            let (ptrs, names) = super::scope::collect_annex_b_hoisted_fns(body_stmts, &param_names);
            if let Some(st) = self.funcs.last_mut() {
                st.annex_b_fn_ptrs = ptrs;
                st.annex_b_hoisted_names = names;
            }
        }
        if has_param_inits
            && !lazy.is_arrow
            && let Some(param_args_reg) = self.cur()?.arguments_reg
            && stmts_have_hoisted_var_name(body_stmts, "arguments")
        {
            let body_args_reg = self.declare_local("arguments", false)?;
            self.emit_load_local(param_args_reg)?;
            self.cur_mut()?.emit(OpCode::Move {
                dst: body_args_reg,
                src: param_args_reg,
            });
            self.emit_sync_local(body_args_reg)?;
        }
        if self.cur()?.has_param_exprs {
            self.emit_body_param_shadows(params, body_stmts)?;
        }
        self.predeclare_hoisted_vars(body_stmts)?;
        self.predeclare_bindings(body_stmts)?;
        if !lazy.is_strict && !self.is_module {
            let annex_b_names = self
                .funcs
                .last_mut()
                .filter(|s| !s.annex_b_hoisted_names.is_empty())
                .map(|s| std::mem::take(&mut s.annex_b_hoisted_names));
            if let Some(names) = annex_b_names {
                for name in &names {
                    if self.lookup_local_in_scope(name).is_none() {
                        let reg = self.declare_local(name, false)?;
                        self.cur_mut()?.emit(OpCode::LoadUndef { dst: reg });
                    }
                }
                if let Some(st) = self.funcs.last_mut() {
                    st.annex_b_hoisted_names = names;
                }
            }
        }
        for stmt in body_stmts {
            if let Stmt::Function(f) = stmt {
                self.compile_func_stmt(f)?;
            }
        }
        for stmt in body_stmts {
            if !matches!(stmt, Stmt::Function(_)) {
                self.compile_stmt(stmt)?;
            }
        }

        let ret_reg = self.alloc_temp()?;
        self.cur_mut()?.emit(OpCode::LoadUndef { dst: ret_reg });
        self.cur_mut()?.emit(OpCode::Return { src: ret_reg });

        Ok(())
    }

    fn compile_class_stmt(&mut self, class: &ClassDecl) -> EcmaResult<()> {
        let name = class.name.clone().unwrap_or_default();
        if self.cur()?.is_script && self.cur()?.scope_depth == 0 {
            let res = self.with_saved_regs(|c| {
                let tmp = c.alloc_temp()?;
                c.compile_class_value_with_binding(class, tmp, Some(&name), None)
            });
            if !name.is_empty() {
                self.clear_script_tdz(&name);
            }
            res
        } else {
            let reg = match self.lookup_local_in_scope(&name) {
                Some((existing, _)) => existing,
                None => self.declare_local(&name, false)?,
            };
            self.compile_class_value_with_binding(class, reg, None, None)?;
            self.emit_sync_local(reg)?;
            self.set_local_tdz(reg, false);
            if self.is_module && self.funcs.len() == 1 && self.cur()?.scope_depth == 0 {
                self.sync_module_export_if_needed(&name, reg)?;
            }
            Ok(())
        }
    }

    pub(super) fn compile_class_value(&mut self, class: &ClassDecl, dst: u16) -> EcmaResult<()> {
        self.compile_class_value_with_binding(class, dst, None, None)
    }

    pub(super) fn compile_class_value_named(
        &mut self,
        class: &ClassDecl,
        dst: u16,
        inferred_name: Option<&str>,
    ) -> EcmaResult<()> {
        self.compile_class_value_with_binding(class, dst, None, inferred_name)
    }

    fn compile_class_value_with_binding(
        &mut self,
        class: &ClassDecl,
        dst: u16,
        bind_global: Option<&str>,
        inferred_name: Option<&str>,
    ) -> EcmaResult<()> {
        let prev_strict = self.cur()?.is_strict;
        self.cur_mut()?.is_strict = true;
        let res =
            self.compile_class_value_with_binding_strict(class, dst, bind_global, inferred_name);
        if let Ok(state) = self.cur_mut() {
            state.is_strict = prev_strict;
        }
        res
    }

    fn compile_class_value_with_binding_strict(
        &mut self,
        class: &ClassDecl,
        dst: u16,
        bind_global: Option<&str>,
        inferred_name: Option<&str>,
    ) -> EcmaResult<()> {
        let inner_binding_reg =
            if let Some(inner_name) = class.name.as_deref().filter(|n| !n.is_empty()) {
                self.push_scope()?;
                let inner_reg = self.declare_local(inner_name, true)?;
                self.set_local_tdz(inner_reg, true);
                self.cur_mut()?.emit(OpCode::LoadUndef { dst: inner_reg });
                self.class_inner_names.push(inner_name.to_owned());
                Some(inner_reg)
            } else {
                None
            };

        let mut pushed_super_scope = false;
        let super_binding: Option<(String, Option<u16>)> =
            if let Some(super_expr) = &class.super_class {
                let super_name = next_super_name();
                if self.cur()?.is_script {
                    self.with_saved_regs(|c| {
                        let tmp = c.alloc_temp()?;
                        c.compile_expr(super_expr, tmp)?;
                        let name_idx = c.cur_mut()?.add_string_const(&super_name)?;
                        c.cur_mut()?.emit(OpCode::SetGlobal { name_idx, src: tmp });
                        Ok(())
                    })?;
                    Some((super_name, None))
                } else {
                    self.push_scope()?;
                    pushed_super_scope = true;
                    let sreg = self.declare_local(&super_name, true)?;
                    self.compile_expr(super_expr, sreg)?;
                    self.emit_sync_local(sreg)?;
                    Some((super_name, Some(sreg)))
                }
            } else {
                None
            };
        type HomeBinding = Option<(String, u16)>;
        let has_super_class = class.super_class.is_some();
        let needs_inst_home = has_super_class
            || class
                .methods
                .iter()
                .any(|m| !m.is_static && func_has_super(&m.func))
            || class
                .fields
                .iter()
                .any(|f| !f.is_static && f.init.as_ref().is_some_and(expr_has_super));
        let needs_static_home = has_super_class
            || class
                .methods
                .iter()
                .any(|m| m.is_static && func_has_super(&m.func))
            || class
                .fields
                .iter()
                .any(|f| f.is_static && f.init.as_ref().is_some_and(expr_has_super))
            || class
                .static_blocks
                .iter()
                .any(|b| b.iter().any(stmt_has_super));
        let inst_home_binding: HomeBinding = if needs_inst_home {
            let name = next_home_name();
            if !pushed_super_scope {
                self.push_scope()?;
                pushed_super_scope = true;
            }
            let hreg = self.declare_local(&name, true)?;
            Some((name, hreg))
        } else {
            None
        };
        let static_home_binding: HomeBinding = if needs_static_home {
            let name = next_home_name();
            if !pushed_super_scope {
                self.push_scope()?;
                pushed_super_scope = true;
            }
            let hreg = self.declare_local(&name, true)?;
            Some((name, hreg))
        } else {
            None
        };
        let inst_super_ctx = inst_home_binding
            .as_ref()
            .map(|(name, _)| (name.clone(), !has_super_class));
        let static_super_ctx = static_home_binding
            .as_ref()
            .map(|(name, _)| (name.clone(), true));

        let mut ctor_decl = class
            .methods
            .iter()
            .find(|m| {
                m.computed_key.is_none() && m.name == "constructor" && !m.is_static && !m.is_private
            })
            .map(|m| m.func.clone())
            .unwrap_or_else(|| {
                if class.super_class.is_some() {
                    FuncDecl {
                        name: class.name.clone(),
                        params: std::sync::Arc::from([]),
                        body: std::sync::Arc::from([Stmt::Expr(
                            Expr::Call {
                                callee: Link::new(Expr::Super),
                                args: vec![CallArg::Spread(Expr::Ident(
                                    "\0ecmar_super_args".into(),
                                ))],
                                optional: false,
                                offset: class.source_span.0,
                            },
                            u32::MAX,
                        )]),
                        is_async: false,
                        is_generator: false,
                        is_arrow: false,
                        is_method: false,
                        source_span: class.source_span,
                        preparsed: None,
                    }
                } else {
                    FuncDecl {
                        name: class.name.clone(),
                        params: std::sync::Arc::from([]),
                        body: std::sync::Arc::from([]),
                        is_async: false,
                        is_generator: false,
                        is_arrow: false,
                        is_method: false,
                        source_span: class.source_span,
                        preparsed: None,
                    }
                }
            });
        ctor_decl.source_span = class.source_span;
        if let Some(cname) = class.name.as_deref().filter(|n| !n.is_empty()) {
            ctor_decl.name = Some(cname.to_owned());
        } else if let Some(name) = inferred_name {
            ctor_decl.name = Some(name.to_owned());
        } else {
            ctor_decl.name = None;
        }
        // ECMA-262 ClassDefinitionEvaluation: evaluate computed field keys and
        // coerce via ToPropertyKey once at class definition time, before field
        // initializers run.
        let mut hoisted_fields: Vec<ClassField> = class.fields.clone();
        for field in &mut hoisted_fields {
            if let Some(key_expr) = field.computed_key.take() {
                let key_name = next_home_name();
                if !pushed_super_scope {
                    self.push_scope()?;
                    pushed_super_scope = true;
                }
                let kreg = self.declare_local(&key_name, true)?;
                self.with_saved_regs(|c| {
                    c.compile_expr(&key_expr, kreg)?;
                    let dummy = c.alloc_temp()?;
                    c.cur_mut()?.emit(OpCode::LoadBool {
                        dst: dummy,
                        val: false,
                    });
                    c.cur_mut()?.emit(OpCode::PrepareIndexKey {
                        obj: dummy,
                        key: kreg,
                    });
                    c.emit_sync_local(kreg)?;
                    Ok(())
                })?;
                field.computed_key = Some(Expr::Ident(key_name));
            }
        }
        let has_inst_private = class.fields.iter().any(|f| !f.is_static && f.is_private)
            || class.methods.iter().any(|m| !m.is_static && m.is_private);
        let has_static_private = class.fields.iter().any(|f| f.is_static && f.is_private)
            || class.methods.iter().any(|m| m.is_static && m.is_private);
        let pushed_private_scope = if has_inst_private || has_static_private {
            let class_id = next_private_class_id();
            let brand_binding = {
                if !pushed_super_scope {
                    self.push_scope()?;
                    pushed_super_scope = true;
                }
                let bname = format!("\0cb_{class_id}");
                let breg = self.declare_local(&bname, true)?;
                self.cur_mut()?.emit(OpCode::NewObject { dst: breg });
                self.emit_sync_local(breg)?;
                Some(bname)
            };
            // Only `super()` can return an object that already has private members.
            let inst_slot = if class.super_class.is_some() {
                format!("{DERIVED_BRAND_PREFIX}{class_id}")
            } else {
                format!("\0brand_i_{class_id}")
            };
            let static_slot = format!("\0brand_s_{class_id}");
            let private_class_name = ctor_decl.name.clone().unwrap_or_default();
            let mut names = std::collections::HashMap::new();
            for field in &class.fields {
                if field.is_private {
                    names.insert(
                        field.name.clone(),
                        PrivateNameInfo {
                            mangled: if field.is_static {
                                format!("{}\0s{class_id}", field.name)
                            } else {
                                format!("{}\0{class_id}", field.name)
                            },
                            brand_binding: brand_binding.clone(),
                            brand_slot: if field.is_static {
                                static_slot.clone()
                            } else {
                                inst_slot.clone()
                            },
                            is_field: true,
                            is_static: field.is_static,
                            class_name: private_class_name.clone(),
                        },
                    );
                }
            }
            for method in &class.methods {
                if method.is_private {
                    names.insert(
                        method.name.clone(),
                        PrivateNameInfo {
                            mangled: if method.is_static {
                                format!("{}\0s{class_id}", method.name)
                            } else {
                                format!("{}\0{class_id}", method.name)
                            },
                            brand_binding: brand_binding.clone(),
                            brand_slot: if method.is_static {
                                static_slot.clone()
                            } else {
                                inst_slot.clone()
                            },
                            is_field: false,
                            is_static: method.is_static,
                            class_name: private_class_name.clone(),
                        },
                    );
                }
            }
            let inst_brand_init = if has_inst_private {
                brand_binding.as_ref().map(|b| (b.clone(), inst_slot))
            } else {
                None
            };
            let static_brand_init = if has_static_private {
                brand_binding.as_ref().map(|b| (b.clone(), static_slot))
            } else {
                None
            };
            self.private_scopes.push(PrivateScope {
                names,
                inst_brand_init,
                static_brand_init,
                class_name: private_class_name,
            });
            true
        } else {
            false
        };
        let inst_fields: Vec<ClassField> = hoisted_fields
            .iter()
            .filter(|f| !f.is_static)
            .cloned()
            .collect();
        let mut hoisted_inst_pm: Vec<ClassMethod> = Vec::new();
        for pm in class
            .methods
            .iter()
            .filter(|m| !m.is_static && m.is_private)
        {
            let pm_name = next_pm_bind_name();
            if !pushed_super_scope {
                self.push_scope()?;
                pushed_super_scope = true;
            }
            let pm_reg = self.declare_local(&pm_name, true)?;
            self.compile_func_value_with_super(&pm.func, pm_reg, inst_super_ctx.clone())?;
            self.emit_sync_local(pm_reg)?;
            let mut stub = pm.clone();
            stub.func.body = std::sync::Arc::from([Stmt::Expr(Expr::Ident(pm_name), u32::MAX)]);
            hoisted_inst_pm.push(stub);
        }
        let inst_private_methods: Vec<&ClassMethod> = hoisted_inst_pm.iter().collect();
        let fields_shadowed = ctor_shadows_field_inits(&ctor_decl, &inst_fields);
        let mut instance_init_reg = None;
        let mut base_init_home: Option<String> = None;
        if !(inst_fields.is_empty() && inst_private_methods.is_empty()) {
            if let Some((home, false)) = &inst_super_ctx {
                if !pushed_super_scope {
                    self.push_scope()?;
                    pushed_super_scope = true;
                }
                instance_init_reg = Some(self.declare_local(&instance_init_name(home), true)?);
            } else if fields_shadowed {
                let home = next_home_name();
                if !pushed_super_scope {
                    self.push_scope()?;
                    pushed_super_scope = true;
                }
                instance_init_reg = Some(self.declare_local(&instance_init_name(&home), true)?);
                base_init_home = Some(home);
            }
        }
        let ctor_fields: &[ClassField] = if fields_shadowed { &[] } else { &inst_fields };
        let ctor_pms: &[&ClassMethod] = if fields_shadowed {
            &[]
        } else {
            &inst_private_methods
        };
        self.compile_func_value_with_inits(
            &ctor_decl,
            dst,
            ctor_fields,
            ctor_pms,
            &[],
            &[],
            None,
            inst_super_ctx.clone(),
            super_binding.is_some(),
            base_init_home.as_deref(),
        )?;
        if let Some(proto) = self.finished.last_mut() {
            proto.is_class_ctor = true;
            proto.call_flags |= crate::bytecode::CALL_FLAG_CLASS_CTOR;
            proto.eval_allow_super_property = true;
            proto.eval_allow_new_target = true;
            if super_binding.is_some() {
                proto.eval_allow_super_call = true;
                proto.call_flags |= crate::bytecode::CALL_FLAG_USES_SUPER_CALL;
            }
        }
        // Most constructors initialize the members inline and never read this function.
        if let Some(reg) =
            instance_init_reg.filter(|&reg| fields_shadowed || self.is_local_captured(reg))
        {
            let init_fn_decl = FuncDecl {
                name: Some("<instance_members_initializer>".into()),
                params: std::sync::Arc::from([]),
                body: std::sync::Arc::from([]),
                is_async: false,
                is_generator: false,
                is_arrow: false,
                is_method: false,
                source_span: (0, 0),
                preparsed: None,
            };
            self.compile_func_value_with_inits(
                &init_fn_decl,
                reg,
                &inst_fields,
                &inst_private_methods,
                &[],
                &[],
                None,
                inst_super_ctx.clone(),
                false,
                None,
            )?;
            self.emit_sync_local(reg)?;
        }

        if let Some((super_name, local_reg)) = &super_binding {
            if let Some(sreg) = local_reg {
                self.cur_mut()?.emit(OpCode::InheritClass {
                    sub_ctor: dst,
                    super_ctor: *sreg,
                });
            } else {
                self.with_saved_regs(|c| {
                    let sreg = c.alloc_temp()?;
                    c.emit_read_ident(super_name, sreg)?;
                    c.cur_mut()?.emit(OpCode::InheritClass {
                        sub_ctor: dst,
                        super_ctor: sreg,
                    });
                    Ok(())
                })?;
            }
        }

        if let Some((_, hreg)) = &inst_home_binding {
            self.with_saved_regs(|c| {
                let proto_reg = c.alloc_temp()?;
                let name_idx = c.cur_mut()?.add_string_const("prototype")?;
                let ic_idx = c.cur_mut()?.add_ic()?;
                c.cur_mut()?.emit(OpCode::GetPropIc {
                    dst: proto_reg,
                    obj: dst,
                    name_idx,
                    ic_idx,
                });
                c.cur_mut()?.emit(OpCode::Move {
                    dst: *hreg,
                    src: proto_reg,
                });
                c.emit_sync_local(*hreg)?;
                Ok(())
            })?;
        }
        if let Some((_, hreg)) = &static_home_binding {
            self.cur_mut()?.emit(OpCode::Move {
                dst: *hreg,
                src: dst,
            });
            self.emit_sync_local(*hreg)?;
        }

        for method in &class.methods {
            if method.is_private
                || (method.computed_key.is_none()
                    && method.name == "constructor"
                    && !method.is_static)
            {
                continue;
            }
            let method_super = if method.is_static {
                static_super_ctx.clone()
            } else {
                inst_super_ctx.clone()
            };
            self.with_saved_regs(|c| {
                let mreg = c.alloc_temp()?;
                c.compile_func_value_with_super(&method.func, mreg, method_super)?;
                if let Some(proto) = c.finished.last_mut() {
                    proto.eval_allow_super_property = true;
                    proto.eval_allow_new_target = true;
                }
                if let Some(key_expr) = &method.computed_key {
                    let key_reg = c.alloc_temp()?;
                    let saved_ps = if pushed_private_scope {
                        c.private_scopes.pop()
                    } else {
                        None
                    };
                    let key_res = c.compile_expr(key_expr, key_reg);
                    if let Some(ps) = saved_ps {
                        c.private_scopes.push(ps);
                    }
                    key_res?;
                    let dummy = c.alloc_temp()?;
                    c.cur_mut()?.emit(OpCode::LoadBool {
                        dst: dummy,
                        val: false,
                    });
                    c.cur_mut()?.emit(OpCode::PrepareIndexKey {
                        obj: dummy,
                        key: key_reg,
                    });
                    let prefix = match method.kind {
                        MethodKind::Normal => "",
                        MethodKind::Getter => "get ",
                        MethodKind::Setter => "set ",
                    };
                    c.emit_set_fn_name_from_key(mreg, key_reg, prefix)?;
                    match method.kind {
                        MethodKind::Normal => {
                            c.cur_mut()?.emit(OpCode::AttachMethodKey {
                                ctor: dst,
                                key: key_reg,
                                func: mreg,
                                is_static: method.is_static,
                            });
                        }
                        MethodKind::Getter => {
                            c.cur_mut()?.emit(OpCode::AttachAccessorKey {
                                ctor: dst,
                                key: key_reg,
                                func: mreg,
                                is_static: method.is_static,
                                is_setter: false,
                            });
                        }
                        MethodKind::Setter => {
                            c.cur_mut()?.emit(OpCode::AttachAccessorKey {
                                ctor: dst,
                                key: key_reg,
                                func: mreg,
                                is_static: method.is_static,
                                is_setter: true,
                            });
                        }
                    }
                } else {
                    let name_idx = c.cur_mut()?.add_string_const(&method.name)?;
                    match method.kind {
                        MethodKind::Normal => {
                            c.cur_mut()?.emit(OpCode::AttachMethod {
                                ctor: dst,
                                name_idx,
                                func: mreg,
                                is_static: method.is_static,
                            });
                        }
                        MethodKind::Getter => {
                            c.cur_mut()?.emit(OpCode::AttachAccessor {
                                ctor: dst,
                                name_idx,
                                func: mreg,
                                is_static: method.is_static,
                                is_setter: false,
                            });
                        }
                        MethodKind::Setter => {
                            c.cur_mut()?.emit(OpCode::AttachAccessor {
                                ctor: dst,
                                name_idx,
                                func: mreg,
                                is_static: method.is_static,
                                is_setter: true,
                            });
                        }
                    }
                }
                Ok(())
            })?;
        }

        // Bind class name before static initialization so static fields and
        // `static {}` blocks can reference the class constructor.
        if let Some(global_name) = bind_global {
            let name_idx = self.cur_mut()?.add_string_const(global_name)?;
            self.cur_mut()?
                .emit(OpCode::SetGlobal { name_idx, src: dst });
            if self.is_module
                && let Some(exp) = self.exported_bindings.get(global_name).cloned()
            {
                self.emit_set_module_export(&exp, dst)?;
            }
        }
        if let Some(inner_reg) = inner_binding_reg {
            self.cur_mut()?.emit(OpCode::Move {
                dst: inner_reg,
                src: dst,
            });
            self.emit_sync_local(inner_reg)?;
            self.set_local_tdz(inner_reg, false);
        }

        let static_fields: Vec<ClassField> = hoisted_fields
            .iter()
            .filter(|f| f.is_static)
            .cloned()
            .collect();
        let static_private_methods: Vec<&ClassMethod> = class
            .methods
            .iter()
            .filter(|m| m.is_static && m.is_private)
            .collect();
        if !static_fields.is_empty()
            || !static_private_methods.is_empty()
            || !class.static_blocks.is_empty()
        {
            self.with_saved_regs(|c| {
                let init_fn_decl = FuncDecl {
                    name: Some("<static_init>".into()),
                    params: std::sync::Arc::from([]),
                    body: std::sync::Arc::from([]),
                    is_async: false,
                    is_generator: false,
                    is_arrow: false,
                    is_method: false,
                    source_span: (0, 0),
                    preparsed: None,
                };
                let init_fn_reg = c.alloc_temp()?;
                c.compile_func_value_with_inits(
                    &init_fn_decl,
                    init_fn_reg,
                    &static_fields,
                    &static_private_methods,
                    &class.static_blocks,
                    &class.static_order,
                    None,
                    static_super_ctx.clone(),
                    false,
                    None,
                )?;
                if let Some(proto) = c.finished.last_mut() {
                    proto.eval_allow_super_property = true;
                    proto.eval_allow_new_target = true;
                }
                let ignore_dst = c.alloc_temp()?;
                let call_ic_idx = c.cur_mut()?.alloc_call_ic();
                c.cur_mut()?.emit(OpCode::CallMethod {
                    dst: ignore_dst,
                    this_reg: dst,
                    callee: init_fn_reg,
                    base: 0,
                    argc: 0,
                    call_ic_idx,
                });
                Ok(())
            })?;
        }
        if pushed_private_scope {
            self.private_scopes.pop();
        }
        if pushed_super_scope {
            self.pop_scope()?;
        }
        if inner_binding_reg.is_some() {
            self.class_inner_names.pop();
            self.pop_scope()?;
        }
        Ok(())
    }

    fn compile_if(
        &mut self,
        cond: &crate::ast::Expr,
        then_branch: &Stmt,
        else_branch: Option<&Stmt>,
    ) -> EcmaResult<()> {
        self.compile_if_with_result(cond, then_branch, else_branch, None)
    }

    pub(super) fn compile_if_with_result(
        &mut self,
        cond: &crate::ast::Expr,
        then_branch: &Stmt,
        else_branch: Option<&Stmt>,
        result_reg: Option<u16>,
    ) -> EcmaResult<()> {
        let cond_reg = self.alloc_temp()?;
        self.compile_expr(cond, cond_reg)?;
        if let Some(r) = result_reg {
            self.cur_mut()?.emit(OpCode::LoadUndef { dst: r });
        }
        let j_else = self.cur_mut()?.emit(OpCode::JumpIfFalse {
            cond: cond_reg,
            target: 0,
        });
        let compile_branch = |c: &mut Self, branch: &Stmt| -> EcmaResult<()> {
            match result_reg {
                Some(r) => c.compile_script_stmt(branch, r),
                None => c.compile_stmt(branch),
            }
        };
        if matches!(then_branch, Stmt::Function(_)) {
            self.push_scope()?;
            compile_branch(self, then_branch)?;
            self.pop_scope()?;
        } else {
            compile_branch(self, then_branch)?;
        }
        if let Some(els) = else_branch {
            let j_end = self.cur_mut()?.emit(OpCode::Jump { target: 0 });
            let else_start = self.cur()?.code.len() as u32;
            self.cur_mut()?.patch_jump(j_else, else_start);
            if matches!(els, Stmt::Function(_)) {
                self.push_scope()?;
                compile_branch(self, els)?;
                self.pop_scope()?;
            } else {
                compile_branch(self, els)?;
            }
            let end = self.cur()?.code.len() as u32;
            self.cur_mut()?.patch_jump(j_end, end);
        } else {
            let end = self.cur()?.code.len() as u32;
            self.cur_mut()?.patch_jump(j_else, end);
        }
        Ok(())
    }

    fn compile_while(&mut self, cond: &crate::ast::Expr, body: &Stmt) -> EcmaResult<()> {
        self.compile_while_with_result(cond, body, None)
    }

    pub(super) fn compile_while_with_result(
        &mut self,
        cond: &crate::ast::Expr,
        body: &Stmt,
        result_reg: Option<u16>,
    ) -> EcmaResult<()> {
        let labels = std::mem::take(&mut self.cur_mut()?.pending_labels);
        if let Some(r) = result_reg {
            self.cur_mut()?.emit(OpCode::LoadUndef { dst: r });
        }
        let loop_start = self.cur()?.code.len() as u32;
        let scope_depth = self.cur()?.scope_depth;
        self.cur_mut()?.loops.push(LoopCtx {
            labels,
            is_switch: false,
            break_jumps: Vec::new(),
            continue_jumps: Vec::new(),
            scope_depth,
        });

        let cond_reg = self.alloc_temp()?;
        self.compile_expr(cond, cond_reg)?;
        let j_exit = self.cur_mut()?.emit(OpCode::JumpIfFalse {
            cond: cond_reg,
            target: 0,
        });
        let body_res = match result_reg {
            Some(r) => self.compile_script_stmt(body, r),
            None => self.compile_stmt(body),
        };
        body_res?;
        self.cur_mut()?
            .emit(OpCode::LoopBack { target: loop_start });
        let loop_end = self.cur()?.code.len() as u32;
        self.cur_mut()?.patch_jump(j_exit, loop_end);

        if let Some(ctx) = self.cur_mut()?.loops.pop() {
            for j in ctx.break_jumps {
                self.cur_mut()?.patch_jump(j, loop_end);
            }
            for j in ctx.continue_jumps {
                self.cur_mut()?.patch_jump(j, loop_start);
            }
        }
        Ok(())
    }

    fn compile_do_while(&mut self, body: &Stmt, cond: &crate::ast::Expr) -> EcmaResult<()> {
        self.compile_do_while_with_result(body, cond, None)
    }

    pub(super) fn compile_do_while_with_result(
        &mut self,
        body: &Stmt,
        cond: &crate::ast::Expr,
        result_reg: Option<u16>,
    ) -> EcmaResult<()> {
        let labels = std::mem::take(&mut self.cur_mut()?.pending_labels);
        if let Some(r) = result_reg {
            self.cur_mut()?.emit(OpCode::LoadUndef { dst: r });
        }
        let loop_start = self.cur()?.code.len() as u32;
        let scope_depth = self.cur()?.scope_depth;
        self.cur_mut()?.loops.push(LoopCtx {
            labels,
            is_switch: false,
            break_jumps: Vec::new(),
            continue_jumps: Vec::new(),
            scope_depth,
        });

        let body_res = match result_reg {
            Some(r) => self.compile_script_stmt(body, r),
            None => self.compile_stmt(body),
        };
        body_res?;
        let cond_start = self.cur()?.code.len() as u32;
        let cond_reg = self.alloc_temp()?;
        self.compile_expr(cond, cond_reg)?;
        let j_exit = self.cur_mut()?.emit(OpCode::JumpIfFalse {
            cond: cond_reg,
            target: 0,
        });
        self.cur_mut()?
            .emit(OpCode::LoopBack { target: loop_start });
        let loop_end = self.cur()?.code.len() as u32;
        self.cur_mut()?.patch_jump(j_exit, loop_end);

        if let Some(ctx) = self.cur_mut()?.loops.pop() {
            for j in ctx.break_jumps {
                self.cur_mut()?.patch_jump(j, loop_end);
            }
            for j in ctx.continue_jumps {
                self.cur_mut()?.patch_jump(j, cond_start);
            }
        }
        Ok(())
    }

    fn compile_for(
        &mut self,
        init: Option<&ForInit>,
        cond: Option<&crate::ast::Expr>,
        update: Option<&crate::ast::Expr>,
        body: &Stmt,
    ) -> EcmaResult<()> {
        self.compile_for_with_result(init, cond, update, body, None)
    }

    pub(super) fn compile_for_with_result(
        &mut self,
        init: Option<&ForInit>,
        cond: Option<&crate::ast::Expr>,
        update: Option<&crate::ast::Expr>,
        body: &Stmt,
        result_reg: Option<u16>,
    ) -> EcmaResult<()> {
        if let Some(ForInit::Vars(k @ (VarKind::Using | VarKind::AwaitUsing), decls)) = init {
            let mut block_stmts = Vec::with_capacity(decls.len() + 1);
            for (pat, init_expr) in decls {
                block_stmts.push(Stmt::VarDecl {
                    kind: *k,
                    pattern: pat.clone(),
                    init: init_expr.clone().map(Box::new),
                    init_offset: u32::MAX,
                });
            }
            block_stmts.push(Stmt::For(Box::new(crate::ast::ForStmt {
                init: None,
                cond: cond.cloned(),
                update: update.cloned(),
                body: Box::new(body.clone()),
            })));
            return match result_reg {
                Some(r) => self.compile_script_stmt(&Stmt::Block(block_stmts), r),
                None => self.compile_stmt(&Stmt::Block(block_stmts)),
            };
        }
        let labels = std::mem::take(&mut self.cur_mut()?.pending_labels);
        self.push_scope()?;
        match init {
            Some(ForInit::Vars(kind, decls)) => {
                for (pattern, init_expr) in decls {
                    self.compile_var_decl(*kind, pattern, init_expr.as_ref(), u32::MAX)?;
                }
            }
            Some(ForInit::Expr(e)) => {
                self.with_saved_regs(|c| {
                    let tmp = c.alloc_temp()?;
                    c.compile_expr(e, tmp)
                })?;
            }
            None => {}
        }

        // Per-iteration `let` bindings (CreatePerIterationEnvironment): when closures capture
        // them, the head scope owns a context that each iteration copies.
        let copy_per_iteration = matches!(init, Some(ForInit::Vars(VarKind::Let, _)))
            && self.cur()?.current_scope_has_context();
        if copy_per_iteration {
            self.cur_mut()?.emit(OpCode::CopyContext);
        }

        if let Some(r) = result_reg {
            self.cur_mut()?.emit(OpCode::LoadUndef { dst: r });
        }
        let loop_start = self.cur()?.code.len() as u32;
        let scope_depth = self.cur()?.scope_depth;
        self.cur_mut()?.loops.push(LoopCtx {
            labels,
            is_switch: false,
            break_jumps: Vec::new(),
            continue_jumps: Vec::new(),
            scope_depth,
        });

        let j_exit = if let Some(c) = cond {
            let cond_reg = self.alloc_temp()?;
            self.compile_expr(c, cond_reg)?;
            Some(self.cur_mut()?.emit(OpCode::JumpIfFalse {
                cond: cond_reg,
                target: 0,
            }))
        } else {
            None
        };

        let body_res = match result_reg {
            Some(r) => self.compile_script_stmt(body, r),
            None => self.compile_stmt(body),
        };
        body_res?;
        let update_start = self.cur()?.code.len() as u32;
        if copy_per_iteration {
            self.cur_mut()?.emit(OpCode::CopyContext);
        }
        if let Some(u) = update {
            self.with_saved_regs(|c| {
                let tmp = c.alloc_temp()?;
                // A `for` update's completion value is always discarded (ECMA-262 §14.7.4.3),
                // so postfix `x++`/`x--` is observably identical to prefix `++x`/`--x`.
                if let Expr::Update {
                    target,
                    increment,
                    prefix: false,
                    offset,
                } = u
                {
                    c.compile_update(target, *increment, true, *offset, tmp)
                } else {
                    c.compile_expr(u, tmp)
                }
            })?;
        }
        self.cur_mut()?
            .emit(OpCode::LoopBack { target: loop_start });
        let loop_end = self.cur()?.code.len() as u32;
        if let Some(j) = j_exit {
            self.cur_mut()?.patch_jump(j, loop_end);
        }

        if let Some(ctx) = self.cur_mut()?.loops.pop() {
            for j in ctx.break_jumps {
                self.cur_mut()?.patch_jump(j, loop_end);
            }
            for j in ctx.continue_jumps {
                self.cur_mut()?.patch_jump(j, update_start);
            }
        }
        self.pop_scope()
    }

    #[allow(clippy::too_many_arguments)]
    fn compile_for_of(
        &mut self,
        kind: Option<VarKind>,
        pattern: &Pattern,
        iterable: &crate::ast::Expr,
        body: &Stmt,
        is_await: bool,
        iterable_offset: u32,
        binding_offset: u32,
    ) -> EcmaResult<()> {
        self.compile_for_of_with_result(
            kind,
            pattern,
            iterable,
            body,
            is_await,
            iterable_offset,
            binding_offset,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn compile_for_of_with_result(
        &mut self,
        kind: Option<VarKind>,
        pattern: &Pattern,
        iterable: &crate::ast::Expr,
        body: &Stmt,
        is_await: bool,
        iterable_offset: u32,
        binding_offset: u32,
        result_reg: Option<u16>,
    ) -> EcmaResult<()> {
        if let (Some(VarKind::Const), Pattern::Ident(tmp_name), Stmt::Block(stmts)) =
            (kind, pattern, body)
            && tmp_name == "\0for_lhs"
            && stmts.len() == 2
            && let Stmt::Expr(
                Expr::Assign {
                    op: AssignOp::Assign,
                    target,
                    value,
                    ..
                },
                _,
            ) = &stmts[0]
            && matches!(value.as_ref(), Expr::Ident(v) if v == "\0for_lhs")
            && let Some(assign_pat) = expr_to_assign_pattern(target)
        {
            return self.compile_for_of_with_result(
                None,
                &assign_pat,
                iterable,
                &stmts[1],
                is_await,
                iterable_offset,
                binding_offset,
                result_reg,
            );
        }
        if let (Some(k @ (VarKind::Using | VarKind::AwaitUsing)), Pattern::Ident(name)) =
            (kind, pattern)
        {
            let tmp_name = next_using_name();
            let desugared_body = Stmt::Block(vec![
                Stmt::VarDecl {
                    kind: k,
                    pattern: Pattern::Ident(name.clone()),
                    init: Some(Box::new(Expr::Ident(tmp_name.clone()))),
                    init_offset: u32::MAX,
                },
                body.clone(),
            ]);
            self.push_scope()?;
            let tdz_reg = self.declare_local(name, true)?;
            self.set_local_tdz(tdz_reg, true);
            let res = self.compile_for_of_with_result(
                Some(VarKind::Const),
                &Pattern::Ident(tmp_name),
                iterable,
                &desugared_body,
                is_await,
                iterable_offset,
                binding_offset,
                result_reg,
            );
            res?;
            return self.pop_scope();
        }
        let labels = std::mem::take(&mut self.cur_mut()?.pending_labels);
        if let Some(r) = result_reg {
            self.cur_mut()?.emit(OpCode::LoadUndef { dst: r });
        }
        self.push_scope()?;
        let is_lexical = matches!(
            kind,
            Some(VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing)
        );
        let item_reg = if let (Some(k), Pattern::Ident(name)) = (kind, pattern) {
            if !self.cur()?.is_script || k != VarKind::Var {
                if k == VarKind::Var {
                    let frame_idx = self.funcs.len().saturating_sub(1);
                    if let Some((r, _)) = self.resolve_local_at(frame_idx, name) {
                        Some(r)
                    } else {
                        Some(self.declare_local(name, false)?)
                    }
                } else {
                    Some(self.declare_local(
                        name,
                        matches!(k, VarKind::Const | VarKind::Using | VarKind::AwaitUsing),
                    )?)
                }
            } else {
                None
            }
        } else {
            None
        };
        let mut tdz_regs: Vec<u16> = Vec::new();
        if is_lexical {
            if let Some(r) = item_reg {
                self.set_local_tdz(r, true);
                tdz_regs.push(r);
            } else {
                let mut names = std::collections::HashSet::new();
                super::scope::collect_pattern_bound_names_ref(pattern, &mut names);
                for name in names {
                    let r = self.declare_local(
                        name,
                        matches!(
                            kind,
                            Some(VarKind::Const | VarKind::Using | VarKind::AwaitUsing)
                        ),
                    )?;
                    self.set_local_tdz(r, true);
                    tdz_regs.push(r);
                }
            }
        }
        let src_reg = self.alloc_temp()?;
        self.compile_expr(iterable, src_reg)?;
        for &r in &tdz_regs {
            self.set_local_tdz(r, false);
        }
        let iter_reg = self.cur_mut()?.alloc_pinned_reg()?;
        self.cur_mut()?.record_offset(iterable_offset);
        self.cur_mut()?.emit(OpCode::GetIterator {
            dst: iter_reg,
            src: src_reg,
            is_async: is_await,
        });
        // Closing this iterator awaits the result of `return`.
        if is_await {
            self.cur_mut()?.for_await_iters.push(iter_reg);
        }
        let undef_reg = self.alloc_temp()?;
        self.cur_mut()?.emit(OpCode::LoadUndef { dst: undef_reg });
        let step_reg = self.alloc_temp()?;
        let done_reg = self.alloc_temp()?;
        let catch_reg = self.alloc_temp()?;
        let done_name = self.cur_mut()?.add_string_const("done")?;
        let done_ic = self.cur_mut()?.add_ic()?;
        let val_name = self.cur_mut()?.add_string_const("value")?;
        let val_ic = self.cur_mut()?.add_ic()?;
        let ret_name = self.cur_mut()?.add_string_const("return")?;
        let iter_in_body_reg = self.alloc_temp()?;
        self.cur_mut()?.emit(OpCode::LoadBool {
            dst: iter_in_body_reg,
            val: false,
        });

        // Push the IteratorClose handler once outside the loop so hot `for-of`
        // loops incur zero per-iteration PushTry/PopTry overhead.
        let push_idx = self.cur_mut()?.emit(OpCode::PushTry {
            catch_target: u32::MAX,
            catch_reg,
            finally_target: u32::MAX,
        });

        let loop_start = self.cur()?.code.len() as u32;
        let scope_depth = self.cur()?.scope_depth;
        self.cur_mut()?.loops.push(LoopCtx {
            labels,
            is_switch: false,
            break_jumps: Vec::new(),
            continue_jumps: Vec::new(),
            scope_depth,
        });

        self.cur_mut()?.record_offset(binding_offset);
        self.cur_mut()?.emit(OpCode::IteratorNext {
            dst: step_reg,
            iter: iter_reg,
            val: undef_reg,
        });
        if is_await {
            self.cur_mut()?.emit(OpCode::Await {
                dst: step_reg,
                src: step_reg,
            });
        }
        self.cur_mut()?.emit(OpCode::GetPropIc {
            dst: done_reg,
            obj: step_reg,
            name_idx: done_name,
            ic_idx: done_ic,
        });
        let j_exit = self.cur_mut()?.emit(OpCode::JumpIfTrue {
            cond: done_reg,
            target: 0,
        });

        // Fresh bindings per iteration: copy the head context when closures capture them.
        if is_lexical && self.cur()?.current_scope_has_context() {
            self.cur_mut()?.emit(OpCode::CopyContext);
        }
        let val_reg = match item_reg {
            Some(r) => r,
            None => self.alloc_temp()?,
        };
        self.cur_mut()?.emit(OpCode::GetPropIc {
            dst: val_reg,
            obj: step_reg,
            name_idx: val_name,
            ic_idx: val_ic,
        });
        if item_reg.is_some() {
            self.emit_sync_local(val_reg)?;
        }
        self.cur_mut()?.emit(OpCode::LoadBool {
            dst: iter_in_body_reg,
            val: true,
        });
        let for_of_loop_depth = self.cur()?.loops.len().saturating_sub(1);
        self.cur_mut()?.try_stack.push(TryCtx {
            finally_body: None,
            iter_close: Some((iter_reg, done_reg, step_reg, ret_name)),
            loop_depth: for_of_loop_depth,
            is_with: false,
        });
        if item_reg.is_none() {
            let flip_script = is_lexical && self.cur()?.is_script && self.cur()?.scope_depth > 0;
            if flip_script {
                self.cur_mut()?.is_script = false;
            }
            let bind_res = self.emit_bind_pattern(pattern, val_reg, kind);
            if flip_script {
                self.cur_mut()?.is_script = true;
            }
            bind_res?;
        }

        let body_res = match result_reg {
            Some(r) => self.compile_script_stmt(body, r),
            None => self.compile_stmt(body),
        };
        self.cur_mut()?.try_stack.pop();
        body_res?;

        // Normal iteration exit (and `continue`): clear in-body flag and loop back.
        let update_start = self.cur()?.code.len() as u32;
        self.cur_mut()?.emit(OpCode::LoadBool {
            dst: iter_in_body_reg,
            val: false,
        });
        self.cur_mut()?
            .emit(OpCode::LoopBack { target: loop_start });

        let mut j_break_end = None;
        if let Some(ctx) = self.cur_mut()?.loops.pop() {
            for j in ctx.continue_jumps {
                self.cur_mut()?.patch_jump(j, update_start);
            }
            if !ctx.break_jumps.is_empty() {
                let break_close_pc = self.cur()?.code.len() as u32;
                for j in ctx.break_jumps {
                    self.cur_mut()?.patch_jump(j, break_close_pc);
                }
                self.cur_mut()?.emit(OpCode::PopTry);
                self.emit_iter_close_checked(iter_reg, done_reg, step_reg, ret_name)?;
                j_break_end = Some(self.cur_mut()?.emit(OpCode::Jump { target: 0 }));
            }
        }

        // Abrupt throw during LHS binding or body: pop the finally-only handler
        // re-pushed by the VM; if throw came from `next()`/`done`/`value`, skip close.
        let catch_target = self.cur()?.code.len() as u32;
        self.cur_mut()?.emit(OpCode::PopTry);
        let j_skip_abrupt_close = self.cur_mut()?.emit(OpCode::JumpIfFalse {
            cond: iter_in_body_reg,
            target: 0,
        });
        let catch_saved = self.cur()?.next_reg;
        let ret_reg = self.alloc_temp()?;
        let ret_ic = self.cur_mut()?.add_ic()?;
        let ignore_reg = self.alloc_temp()?;
        let inner_push = self.cur_mut()?.emit(OpCode::PushTry {
            catch_target: u32::MAX,
            catch_reg: ignore_reg,
            finally_target: u32::MAX,
        });
        self.cur_mut()?.emit(OpCode::GetPropIc {
            dst: ret_reg,
            obj: iter_reg,
            name_idx: ret_name,
            ic_idx: ret_ic,
        });
        let j_no_return_abrupt = self.cur_mut()?.emit(OpCode::JumpIfNullish {
            val: ret_reg,
            target: 0,
        });
        let abrupt_call_ic = self.cur_mut()?.alloc_call_ic();
        self.cur_mut()?.emit(OpCode::CallMethod {
            dst: ignore_reg,
            this_reg: iter_reg,
            callee: ret_reg,
            base: 0,
            argc: 0,
            call_ic_idx: abrupt_call_ic,
        });
        // AsyncIteratorClose awaits the result. The throw completion wins over its error.
        if is_await {
            self.cur_mut()?.emit(OpCode::Await {
                dst: ignore_reg,
                src: ignore_reg,
            });
        }
        let inner_done = self.cur()?.code.len() as u32;
        self.cur_mut()?.patch_jump(j_no_return_abrupt, inner_done);
        self.cur_mut()?.emit(OpCode::PopTry);
        let rethrow_pc = self.cur()?.code.len() as u32;
        self.cur_mut()?.patch_jump(j_skip_abrupt_close, rethrow_pc);
        if let Some(OpCode::PushTry {
            catch_target: ct, ..
        }) = self.cur_mut()?.code.get_mut(inner_push)
        {
            *ct = rethrow_pc;
        }
        self.cur_mut()?.restore_regs(catch_saved);
        self.cur_mut()?.emit(OpCode::Throw { src: catch_reg });

        // Generator `return()` exit (`GEN_RETURN_SENTINEL`): close iterator with
        // object-result validation per ES2024 7.4.6 when inside the loop body.
        let finally_target = self.cur()?.code.len() as u32;
        let j_skip_finally_close = self.cur_mut()?.emit(OpCode::JumpIfFalse {
            cond: iter_in_body_reg,
            target: 0,
        });
        self.emit_iter_close_checked(iter_reg, done_reg, step_reg, ret_name)?;
        let end_finally_pc = self.cur()?.code.len() as u32;
        self.cur_mut()?
            .patch_jump(j_skip_finally_close, end_finally_pc);
        self.cur_mut()?.emit(OpCode::EndFinally { finally_target });

        if let Some(OpCode::PushTry {
            catch_target: ct,
            finally_target: ft,
            ..
        }) = self.cur_mut()?.code.get_mut(push_idx)
        {
            *ct = catch_target;
            *ft = finally_target;
        }

        let normal_exit_pc = self.cur()?.code.len() as u32;
        self.cur_mut()?.patch_jump(j_exit, normal_exit_pc);
        self.cur_mut()?.emit(OpCode::PopTry);

        let loop_end = self.cur()?.code.len() as u32;
        if let Some(j) = j_break_end {
            self.cur_mut()?.patch_jump(j, loop_end);
        }
        if is_await {
            self.cur_mut()?.for_await_iters.pop();
        }
        self.pop_scope()
    }

    fn compile_for_in(
        &mut self,
        kind: Option<VarKind>,
        pattern: &Pattern,
        object: &crate::ast::Expr,
        body: &Stmt,
    ) -> EcmaResult<()> {
        self.compile_for_in_with_result(kind, pattern, object, body, None)
    }

    pub(super) fn compile_for_in_with_result(
        &mut self,
        kind: Option<VarKind>,
        pattern: &Pattern,
        object: &crate::ast::Expr,
        body: &Stmt,
        result_reg: Option<u16>,
    ) -> EcmaResult<()> {
        let labels = std::mem::take(&mut self.cur_mut()?.pending_labels);
        if let Some(r) = result_reg {
            self.cur_mut()?.emit(OpCode::LoadUndef { dst: r });
        }
        self.push_scope()?;
        let is_lexical = matches!(
            kind,
            Some(VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing)
        );
        let mut tdz_regs: Vec<u16> = Vec::new();
        if is_lexical {
            if let Pattern::Ident(name) = pattern {
                let r = self.declare_local(
                    name,
                    matches!(
                        kind,
                        Some(VarKind::Const | VarKind::Using | VarKind::AwaitUsing)
                    ),
                )?;
                self.set_local_tdz(r, true);
                tdz_regs.push(r);
            } else {
                let mut names = std::collections::HashSet::new();
                super::scope::collect_pattern_bound_names_ref(pattern, &mut names);
                for name in names {
                    let r = self.declare_local(
                        name,
                        matches!(
                            kind,
                            Some(VarKind::Const | VarKind::Using | VarKind::AwaitUsing)
                        ),
                    )?;
                    self.set_local_tdz(r, true);
                    tdz_regs.push(r);
                }
            }
        }
        let obj_reg = self.alloc_temp()?;
        self.compile_expr(object, obj_reg)?;
        for r in tdz_regs {
            self.set_local_tdz(r, false);
        }
        let keys_reg = self.alloc_temp()?;
        let snap_reg = self.alloc_temp()?;
        let snap_epoch_reg = self.alloc_temp()?;
        debug_assert_eq!(snap_epoch_reg, snap_reg + 1);
        self.cur_mut()?.emit(OpCode::ObjectKeys {
            dst: keys_reg,
            obj: obj_reg,
            snap: snap_reg,
        });
        self.compile_array_iter_loop(
            labels,
            kind,
            pattern,
            (obj_reg, keys_reg, snap_reg),
            body,
            result_reg,
        )?;
        self.pop_scope()
    }

    fn compile_array_iter_loop(
        &mut self,
        labels: Vec<String>,
        kind: Option<VarKind>,
        pattern: &Pattern,
        (obj_reg, arr_reg, snap_reg): (u16, u16, u16),
        body: &Stmt,
        result_reg: Option<u16>,
    ) -> EcmaResult<()> {
        let idx_reg = self.alloc_temp()?;
        self.cur_mut()?.emit(OpCode::LoadSmi {
            dst: idx_reg,
            val: 0,
        });
        let len_reg = self.alloc_temp()?;
        let len_name = self.cur_mut()?.add_string_const("length")?;
        let len_ic = self.cur_mut()?.add_ic()?;
        self.cur_mut()?.emit(OpCode::GetPropIc {
            dst: len_reg,
            obj: arr_reg,
            name_idx: len_name,
            ic_idx: len_ic,
        });

        let item_reg = if let (Some(k), Pattern::Ident(name)) = (kind, pattern) {
            if !self.cur()?.is_script || k != VarKind::Var {
                if k == VarKind::Var {
                    let frame_idx = self.funcs.len().saturating_sub(1);
                    if let Some((r, _)) = self.resolve_local_at(frame_idx, name) {
                        Some(r)
                    } else {
                        Some(self.declare_local(name, false)?)
                    }
                } else if let Some((r, _)) = self.lookup_local_in_scope(name) {
                    Some(r)
                } else {
                    Some(self.declare_local(
                        name,
                        matches!(k, VarKind::Const | VarKind::Using | VarKind::AwaitUsing),
                    )?)
                }
            } else {
                None
            }
        } else {
            None
        };

        let loop_start = self.cur()?.code.len() as u32;
        let scope_depth = self.cur()?.scope_depth;
        self.cur_mut()?.loops.push(LoopCtx {
            labels,
            is_switch: false,
            break_jumps: Vec::new(),
            continue_jumps: Vec::new(),
            scope_depth,
        });

        let cond_reg = self.alloc_temp()?;
        self.cur_mut()?.emit(OpCode::Lt {
            dst: cond_reg,
            a: idx_reg,
            b: len_reg,
        });
        let j_exit = self.cur_mut()?.emit(OpCode::JumpIfFalse {
            cond: cond_reg,
            target: 0,
        });

        let key_reg = self.alloc_temp()?;
        self.cur_mut()?.emit(OpCode::GetIndex {
            dst: key_reg,
            obj: arr_reg,
            key: idx_reg,
        });
        let exists_reg = self.alloc_temp()?;
        self.cur_mut()?.emit(OpCode::ForInHasKey {
            dst: exists_reg,
            obj: obj_reg,
            snap: snap_reg,
            key: key_reg,
        });
        let j_skip_deleted = self.cur_mut()?.emit(OpCode::JumpIfFalse {
            cond: exists_reg,
            target: 0,
        });

        let is_lexical = matches!(
            kind,
            Some(VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing)
        );
        // Fresh bindings per iteration: copy the head context when closures capture them.
        if is_lexical && self.cur()?.current_scope_has_context() {
            self.cur_mut()?.emit(OpCode::CopyContext);
        }
        if let Some(r) = item_reg {
            if r != key_reg {
                self.cur_mut()?.emit(OpCode::Move {
                    dst: r,
                    src: key_reg,
                });
            }
            self.emit_sync_local(r)?;
        } else {
            let flip_script = is_lexical && self.cur()?.is_script && self.cur()?.scope_depth > 0;
            if flip_script {
                self.cur_mut()?.is_script = false;
            }
            let bind_res = self.emit_bind_pattern(pattern, key_reg, kind);
            if flip_script {
                self.cur_mut()?.is_script = true;
            }
            bind_res?;
        }

        let body_res = match result_reg {
            Some(r) => self.compile_script_stmt(body, r),
            None => self.compile_stmt(body),
        };
        body_res?;
        let update_start = self.cur()?.code.len() as u32;
        self.cur_mut()?.patch_jump(j_skip_deleted, update_start);
        let one = self.alloc_temp()?;
        self.cur_mut()?.emit(OpCode::LoadSmi { dst: one, val: 1 });
        self.cur_mut()?.emit(OpCode::Add {
            dst: idx_reg,
            a: idx_reg,
            b: one,
        });
        self.cur_mut()?
            .emit(OpCode::LoopBack { target: loop_start });
        let loop_end = self.cur()?.code.len() as u32;
        self.cur_mut()?.patch_jump(j_exit, loop_end);

        if let Some(ctx) = self.cur_mut()?.loops.pop() {
            for j in ctx.break_jumps {
                self.cur_mut()?.patch_jump(j, loop_end);
            }
            for j in ctx.continue_jumps {
                self.cur_mut()?.patch_jump(j, update_start);
            }
        }
        Ok(())
    }

    fn emit_finally_unwind(&mut self, min_loop_depth: usize) -> EcmaResult<()> {
        let mut popped: Vec<TryCtx> = Vec::new();
        while self
            .cur()?
            .try_stack
            .last()
            .is_some_and(|ctx| ctx.loop_depth >= min_loop_depth)
        {
            let Some(ctx) = self.cur_mut()?.try_stack.pop() else {
                break;
            };
            if ctx.is_with {
                self.cur_mut()?.emit(OpCode::PopWith);
                popped.push(ctx);
                continue;
            }
            self.cur_mut()?.emit(OpCode::PopTry);
            let res = if let Some((iter_reg, done_reg, step_reg, ret_name)) = ctx.iter_close {
                self.emit_iter_close_checked(iter_reg, done_reg, step_reg, ret_name)
            } else if let Some(body) = ctx.finally_body.as_ref().map(std::rc::Rc::clone) {
                (|| -> EcmaResult<()> {
                    self.push_scope()?;
                    self.predeclare_bindings(&body)?;
                    self.preinit_block_functions(&body)?;
                    for s in body.iter() {
                        self.compile_stmt(s)?;
                    }
                    self.pop_scope()?;
                    Ok(())
                })()
            } else {
                Ok(())
            };
            popped.push(ctx);
            res?;
        }
        if let Ok(state) = self.cur_mut() {
            while let Some(ctx) = popped.pop() {
                state.try_stack.push(ctx);
            }
        }
        Ok(())
    }

    fn compile_with(&mut self, object: &Expr, body: &Stmt) -> EcmaResult<()> {
        self.compile_with_with_result(object, body, None)
    }

    pub(super) fn compile_with_with_result(
        &mut self,
        object: &Expr,
        body: &Stmt,
        result_reg: Option<u16>,
    ) -> EcmaResult<()> {
        let obj_reg = self.alloc_temp()?;
        self.compile_expr(object, obj_reg)?;
        if let Some(r) = result_reg {
            self.cur_mut()?.emit(OpCode::LoadUndef { dst: r });
        }
        self.cur_mut()?.emit(OpCode::PushWith { obj: obj_reg });
        let loop_depth = self.cur()?.loops.len();
        let state = self.cur_mut()?;
        state.object_scopes.push(ObjectScope::With);
        state.try_stack.push(TryCtx {
            finally_body: None,
            iter_close: None,
            loop_depth,
            is_with: true,
        });
        let res = match result_reg {
            Some(r) => self.compile_script_stmt(body, r),
            None => self.compile_stmt(body),
        };
        let state = self.cur_mut()?;
        state.try_stack.pop();
        state.object_scopes.pop();
        state.emit(OpCode::PopWith);
        res
    }

    fn compile_try(&mut self, try_stmt: &TryStmt) -> EcmaResult<()> {
        self.compile_try_with_result(try_stmt, None)
    }

    pub(super) fn compile_try_with_result(
        &mut self,
        try_stmt: &TryStmt,
        result_reg: Option<u16>,
    ) -> EcmaResult<()> {
        let has_finally = try_stmt.finally_body.is_some();
        let catch_reg = self.alloc_temp()?;
        if let Some(r) = result_reg {
            self.cur_mut()?.emit(OpCode::LoadUndef { dst: r });
        }
        let push_idx = self.cur_mut()?.emit(OpCode::PushTry {
            catch_target: u32::MAX,
            catch_reg,
            finally_target: u32::MAX,
        });

        let finally_body_rc = try_stmt.finally_body.as_ref().map(|orig| {
            let cloned = std::rc::Rc::new(orig.clone());
            if let Ok(cur) = self.cur_mut()
                && !cur.annex_b_fn_ptrs.is_empty()
            {
                copy_annex_b_fn_ptrs(orig, &cloned, &mut cur.annex_b_fn_ptrs);
            }
            cloned
        });
        let loop_depth = self.cur()?.loops.len();
        self.cur_mut()?.try_stack.push(TryCtx {
            finally_body: finally_body_rc,
            iter_close: None,
            loop_depth,
            is_with: false,
        });

        self.push_scope()?;
        self.predeclare_bindings(&try_stmt.block)?;
        self.preinit_block_functions(&try_stmt.block)?;
        for s in &try_stmt.block {
            if let Some(r) = result_reg {
                self.compile_script_stmt(s, r)?;
            } else {
                self.compile_stmt(s)?;
            }
        }
        self.pop_scope()?;
        self.cur_mut()?.emit(OpCode::PopTry);
        let j_after_try = self.cur_mut()?.emit(OpCode::Jump { target: 0 });

        // Without `finally`, the VM pops the `PushTry` entry when entering `catch`.
        if !has_finally {
            self.cur_mut()?.try_stack.pop();
        }

        let mut catch_target = u32::MAX;
        if let Some(catch_body) = &try_stmt.catch_body {
            catch_target = self.cur()?.code.len() as u32;
            if let Some(r) = result_reg {
                self.cur_mut()?.emit(OpCode::LoadUndef { dst: r });
            }
            self.push_scope()?;
            if let Some(param) = &try_stmt.catch_param {
                let local_reg = self.declare_local(param, false)?;
                self.cur_mut()?.emit(OpCode::Move {
                    dst: local_reg,
                    src: catch_reg,
                });
                self.emit_sync_local(local_reg)?;
            }
            self.predeclare_bindings(catch_body)?;
            self.preinit_block_functions(catch_body)?;
            for s in catch_body {
                if let Some(r) = result_reg {
                    self.compile_script_stmt(s, r)?;
                } else {
                    self.compile_stmt(s)?;
                }
            }
            self.pop_scope()?;
            if has_finally {
                self.cur_mut()?.emit(OpCode::PopTry);
            }
        }

        if has_finally {
            self.cur_mut()?.try_stack.pop();
        }

        let after_catch = self.cur()?.code.len() as u32;
        self.cur_mut()?.patch_jump(j_after_try, after_catch);

        let mut finally_target = u32::MAX;
        if let Some(finally_body) = &try_stmt.finally_body {
            finally_target = self.cur()?.code.len() as u32;
            self.push_scope()?;
            self.predeclare_bindings(finally_body)?;
            self.preinit_block_functions(finally_body)?;
            let saved_res = if let Some(r) = result_reg {
                let saved = self.alloc_temp()?;
                self.cur_mut()?.emit(OpCode::Move { dst: saved, src: r });
                self.cur_mut()?.emit(OpCode::LoadUndef { dst: r });
                Some((r, saved))
            } else {
                None
            };
            for s in finally_body {
                if let Some((r, _)) = saved_res {
                    self.compile_script_stmt(s, r)?;
                } else {
                    self.compile_stmt(s)?;
                }
            }
            if let Some((r, saved)) = saved_res {
                self.cur_mut()?.emit(OpCode::Move { dst: r, src: saved });
            }
            self.pop_scope()?;
            self.cur_mut()?.emit(OpCode::EndFinally { finally_target });
        }

        if let Some(OpCode::PushTry {
            catch_target: ct,
            finally_target: ft,
            ..
        }) = self.cur_mut()?.code.get_mut(push_idx)
        {
            *ct = catch_target;
            *ft = finally_target;
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use crate::Realm;

    #[test]
    fn class_self_reference_in_static_field_and_block() {
        let mut realm = Realm::new().expect("create realm");
        let x = realm
            .eval(
                r#"
                class Point {
                    constructor(x, y) {
                        this.x = x;
                        this.y = y;
                    }
                    static zero = new Point(0, 0);
                    static {
                        Point.origin = new Point(1, 2);
                    }
                }
                Point.zero.x === 0 && Point.origin.x === 1 && Point.origin.y === 2;
                "#,
            )
            .expect("eval class");
        assert_eq!(x.as_bool(), Some(true));
    }

    #[test]
    fn named_class_expr_self_reference_in_static_init() {
        let mut realm = Realm::new().expect("create realm");
        let ok = realm
            .eval(
                r#"
                const P = class Point {
                    constructor(x, y) {
                        this.x = x;
                        this.y = y;
                    }
                    static zero = new Point(0, 0);
                    static {
                        Point.origin = new Point(3, 4);
                    }
                };
                P.zero.x === 0 && P.origin.y === 4 && typeof Point === "undefined";
                "#,
            )
            .expect("eval class expr");
        assert_eq!(ok.as_bool(), Some(true));
    }

    #[test]
    fn const_reassignment_in_untaken_branch_does_not_throw() {
        let mut realm = Realm::new().expect("create realm");
        let v = realm
            .eval("const x = 1; if (false) { x = 2; } x")
            .expect("eval const dead branch");
        assert_eq!(v.as_int(), Some(1));
    }

    #[test]
    fn const_reassignment_throws_runtime_type_error() {
        let mut realm = Realm::new().expect("create realm");
        let v = realm
            .eval("function f() { const x = 1; try { x = 2; } catch (e) { return e.name; } } f()")
            .expect("eval const reassignment catch");
        assert_eq!(realm.vm().format_value(v), "TypeError");
    }

    #[test]
    fn class_super_constructor_and_method_call() {
        let mut realm = Realm::new().expect("create realm");
        let ok = realm
            .eval(
                r#"
                class A {
                    constructor(x) { this.x = x; }
                    getX() { return this.x; }
                    static kind() { return 'A'; }
                }
                class B extends A {
                    constructor(x, y) { super(x); this.y = y; }
                    getX() { return super.getX() + this.y; }
                }
                const b = new B(10, 5);
                b.getX() === 15 && (b instanceof A) && (b instanceof B);
                "#,
            )
            .expect("eval super class");
        assert_eq!(ok.as_bool(), Some(true));
    }

    #[test]
    fn default_derived_constructor_forwards_args() {
        let mut realm = Realm::new().expect("create realm");
        let ok = realm
            .eval(
                r#"
                class A {
                    constructor(x) { this.x = x; }
                }
                class C extends A {}
                new C(7).x === 7;
                "#,
            )
            .expect("eval default derived ctor");
        assert_eq!(ok.as_bool(), Some(true));
    }

    #[test]
    fn hoisted_function_captures_sibling_lexical_bindings() {
        let mut realm = Realm::new().expect("create realm");
        let v = realm
            .eval(
                r#"
                (() => {
                    const h = class { constructor(x) { this.x = x; } };
                    let v;
                    function f(e) { this.s = new h(e); }
                    return () => { v = new f(42); return v.s.x; };
                })()();
                "#,
            )
            .expect("eval webpack iife");
        assert_eq!(v.as_int(), Some(42));

        let v2 = realm
            .eval(
                r#"
                (() => {
                    function f(e) { this.s = new h(e); }
                    const h = class { constructor(x) { this.x = x; } };
                    let v;
                    return () => { v = new f(42); return v.s.x; };
                })()();
                "#,
            )
            .expect("eval hoisted func before const class");
        assert_eq!(v2.as_int(), Some(42));
    }

    #[test]
    fn await_super_method_in_async_subclass() {
        let mut realm = Realm::new().expect("create realm");
        realm
            .eval(
                r#"
                class Base {
                    async init(x) { return x + 1; }
                }
                class Sub extends Base {
                    async init(x) {
                        const a = await super.init(x);
                        return a * 2;
                    }
                }
                let out = 0;
                new Sub().init(5).then(v => { out = v; });
                "#,
            )
            .expect("eval async super");
        realm.drain_microtasks().expect("drain microtasks");
        let out = realm.eval("out").expect("read out");
        assert_eq!(out.as_int(), Some(12));
    }

    #[test]
    fn arguments_object_length_and_index() {
        let mut realm = Realm::new().expect("create realm");
        let ok = realm
            .eval(
                "function sum() { let s = 0; for (let i = 0; i < arguments.length; i++) s += arguments[i]; return s; } sum(1, 2, 3, 4) === 10",
            )
            .expect("eval arguments sum");
        assert_eq!(ok.as_bool(), Some(true));
    }

    #[test]
    fn arrow_captures_outer_arguments() {
        let mut realm = Realm::new().expect("create realm");
        let ok = realm
            .eval(
                "function outer() { const arrow = () => arguments.length; return arrow(); } outer(1, 2, 3) === 3",
            )
            .expect("eval arrow arguments");
        assert_eq!(ok.as_bool(), Some(true));
    }

    #[test]
    fn hoisted_var_does_not_clobber_outer_lexical() {
        let mut realm = Realm::new().expect("create realm");
        let ok = realm
            .eval(
                r#"
                let l = 99;
                function f() {
                    if (true) { var l = 1; }
                    l = null;
                    for (var k = 0; k < 1; k++) {}
                    k = 7;
                    return k;
                }
                f() === 7 && l === 99
                "#,
            )
            .expect("eval hoisted var");
        assert_eq!(ok.as_bool(), Some(true));
    }

    #[test]
    fn default_param_expr_does_not_clobber_later_param_registers() {
        let mut realm = Realm::new().expect("create realm");
        let ok = realm
            .eval(
                r#"
                const marker = Symbol('m');
                function create(e, t = null, n = null, r = 0, i = null, s = (e === marker ? 0 : 1), c = false, l = false) {
                    return [e, t, n, r, i, s, c, l].join(',');
                }
                create('footer', 'v', 'kids', 512, undefined, undefined, true) === 'footer,v,kids,512,,1,true,false'
                "#,
            )
            .expect("eval default params");
        assert_eq!(ok.as_bool(), Some(true));
    }

    #[test]
    fn destructuring_clears_tdz_per_binding_for_later_defaults() {
        let mut realm = Realm::new().expect("create realm");
        let val = realm
            .eval(
                r#"
                const r1 = (function(o) {
                    const { margin = 0, marginTop = margin, marginRight = marginTop + 5 } = o;
                    return margin + ',' + marginTop + ',' + marginRight;
                })({});
                const r2 = (function(arr) {
                    let [a = 10, b = a * 2] = arr;
                    return a + ',' + b;
                })([]);
                let selfRefThrew = false;
                try {
                    (function(o) {
                        const { a = a } = o;
                        return a;
                    })({});
                } catch (e) {
                    selfRefThrew = e instanceof ReferenceError;
                }
                const { topA = 7, topB = topA + 1 } = {};
                r1 + '|' + r2 + '|' + selfRefThrew + '|' + topB
                "#,
            )
            .expect("eval destructuring tdz");
        assert_eq!(realm.format_value(val), "0,0,5|10,20|true|8");
    }

    #[test]
    fn large_object_literal_exceeding_u16_ic_table_uses_uncached_sentinel() {
        // Reproduces NewsSite-Next / NewsSite-Nuxt bundles with >65,535 static object-literal
        // properties in a single top-level function.
        let mut src = String::with_capacity(900_000);
        src.push_str("const arr = [");
        for i in 0..16_500usize {
            if i > 0 {
                src.push(',');
            }
            src.push_str("{a:");
            src.push_str(&i.to_string());
            src.push_str(",b:1,c:2,d:3}");
        }
        src.push_str("]; arr[0].a + arr[16499].a + arr[16499].d");
        let mut realm = crate::Realm::new().expect("realm");
        let val = realm
            .eval(&src)
            .expect("66,000 static properties should compile and evaluate without IC overflow");
        assert_eq!(val.as_number(), Some(16_502.0));
    }
}
