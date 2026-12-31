//! Statement parser and core cursor helpers for [`Parser`].

use std::borrow::Cow;
use std::collections::{HashMap, HashSet, VecDeque};

use crate::fxhash::FxHashSet;

use crate::ast::{
    ArrayElem, AssignOp, CallArg, ClassDecl, ClassField, ClassMethod, ExportDecl, ExportSpec, Expr,
    ForInStmt, ForInit, ForOfStmt, ForStmt, FuncDecl, ImportDecl, ImportSpec, MethodKind,
    ObjectPatProp, ObjectProp, Param, Pattern, PreparsedBody, Program, Stmt, SwitchCase,
    SwitchStmt, TryStmt, VarKind,
};
use crate::bytecode::EvalPrivateName;
use crate::error::{EcmaError, EcmaResult};
use crate::lexer::{Lexer, Token, TokenKind};

/// Maximum nesting depth permitted by [`Parser`].
const MAX_PARSE_DEPTH: usize = 256;

pub(super) struct ParserCtx {
    is_strict: bool,
    in_async: bool,
    in_async_params: bool,
    in_static_block: bool,
    in_generator: bool,
    in_method: bool,
    in_derived_ctor: bool,
    in_function: bool,
    allow_in: bool,
    in_new_target: bool,
    in_class_field_init: bool,
    loop_depth: u32,
    switch_depth: u32,
    paren_depth: u32,
    class_depth: u32,
    active_labels: Vec<(String, bool)>,
}

/// Recursive-descent and Pratt parser producing an AST [`Program`].
pub struct Parser<'a> {
    pub(super) lexer: Lexer<'a>,
    pub(super) window: VecDeque<Token<'a>>,
    pub(super) last_tok: Token<'a>,
    pub(super) eof_tok: Token<'a>,
    pub(super) lex_eof: bool,
    pub(super) pending_lex_error: Option<EcmaError>,
    pub(super) last_legacy_octal_pos: Option<usize>,
    pub(super) arrow_decisions: HashMap<usize, bool>,
    pub(super) cover_init_decisions: HashMap<usize, bool>,
    pub(super) pos: usize,
    pub(super) step_count: usize,
    pub(super) depth: usize,
    pub(super) native_stack_limit: usize,
    pub(super) is_module: bool,
    pub(super) is_strict: bool,
    pub(super) in_async: bool,
    pub(super) in_async_params: bool,
    pub(super) in_static_block: bool,
    pub(super) in_generator: bool,
    pub(super) in_method: bool,
    pub(super) in_derived_ctor: bool,
    pub(super) in_function: bool,
    pub(super) allow_in: bool,
    pub(super) in_new_target: bool,
    pub(super) in_class_field_init: bool,
    pub(super) loop_depth: u32,
    pub(super) switch_depth: u32,
    pub(super) paren_depth: u32,
    pub(super) with_depth: u32,
    pub(super) class_depth: u32,
    pub(super) disable_preparse: bool,
    pub(super) active_labels: Vec<(String, bool)>,
}

impl<'a> Parser<'a> {
    /// Creates a streaming parser backed by `lexer`.
    pub fn from_lexer(lexer: Lexer<'a>) -> Self {
        Self {
            lexer,
            window: VecDeque::with_capacity(8),
            last_tok: Token::eof(),
            eof_tok: Token::eof(),
            lex_eof: false,
            pending_lex_error: None,
            last_legacy_octal_pos: None,
            arrow_decisions: HashMap::new(),
            cover_init_decisions: HashMap::new(),
            pos: 0,
            step_count: 0,
            depth: 0,
            native_stack_limit: crate::vm::stack_guard::compute_parser_stack_limit(),
            is_module: false,
            is_strict: false,
            in_async: false,
            in_async_params: false,
            in_static_block: false,
            in_generator: false,
            in_method: false,
            in_derived_ctor: false,
            in_function: false,
            allow_in: true,
            in_new_target: false,
            in_class_field_init: false,
            loop_depth: 0,
            switch_depth: 0,
            paren_depth: 0,
            with_depth: 0,
            class_depth: 0,
            disable_preparse: false,
            active_labels: Vec::new(),
        }
    }

    /// Creates a parser from a pre-tokenized stream.
    pub fn new(tokens: Vec<Token<'a>>) -> Self {
        let window: VecDeque<Token<'a>> = tokens.into();
        let mut p = Self::from_lexer(Lexer::new(""));
        p.window = window;
        p.lex_eof = true;
        p
    }

    /// Configures whether the parser begins in ECMAScript strict mode.
    #[inline]
    pub(crate) fn set_strict(&mut self, strict: bool) {
        self.is_strict = strict;
    }

    pub(crate) fn set_in_function(&mut self, in_fn: bool) {
        self.in_function = in_fn;
    }

    fn ensure_window(&mut self, needed: usize) {
        while self.window.len() < needed && !self.lex_eof {
            match self.lexer.next_token() {
                Ok(tok) => {
                    let is_eof = matches!(tok.kind, TokenKind::Eof);
                    self.window.push_back(tok);
                    if is_eof {
                        self.lex_eof = true;
                    }
                }
                Err(e) => {
                    if self.pending_lex_error.is_none() {
                        self.pending_lex_error = Some(e);
                    }
                    self.lex_eof = true;
                    self.window.push_back(Token::eof());
                }
            }
        }
    }

    #[inline]
    pub(super) fn take_lex_error(&mut self) -> EcmaResult<()> {
        if let Some(err) = self.pending_lex_error.take() {
            Err(err)
        } else {
            Ok(())
        }
    }

    #[inline]
    pub(super) fn current_byte_pos(&mut self) -> usize {
        self.ensure_window(1);
        self.window
            .front()
            .map_or(self.lexer.src().len(), |t| t.byte_pos)
    }

    #[inline]
    pub(super) fn current_has_escape(&mut self) -> bool {
        self.ensure_window(1);
        self.window.front().is_some_and(|t| t.has_escape())
    }

    #[inline]
    pub(super) fn current_has_lone_surrogate(&mut self) -> bool {
        self.ensure_window(1);
        self.window.front().is_some_and(|t| t.has_lone_surrogate())
    }

    #[inline]
    pub(super) fn prev_has_escape(&self) -> bool {
        self.last_tok.has_escape()
    }

    /// Determines whether the `(` at `offset` starts an arrow parameter list, using a
    /// single-pass lexical scan that caches the result for every nested `(` it visits.
    pub(super) fn is_paren_arrow(&mut self, offset: usize) -> bool {
        self.ensure_window(offset + 1);
        let Some(lparen) = self.window.get(offset) else {
            return false;
        };
        if !matches!(lparen.kind, TokenKind::LParen) {
            return false;
        }
        let lparen_byte = lparen.byte_pos;
        if let Some(&cached) = self.arrow_decisions.get(&lparen_byte) {
            if offset == 0 {
                self.arrow_decisions.remove(&lparen_byte);
            }
            return cached;
        }
        // Quick 1-token reject: arrow parameter lists can only begin with `)`, `...`,
        // `[`, `{`, or an identifier / contextual keyword. Anything else (e.g. `(function`,
        // `((`, `(1`, `("`, `(!`, `(new`) can never be an arrow parameter list.
        let can_start_param = matches!(
            self.peek_at(offset + 1),
            TokenKind::RParen
                | TokenKind::Ellipsis
                | TokenKind::LBracket
                | TokenKind::LBrace
                | TokenKind::Ident(_)
                | TokenKind::Await
                | TokenKind::Yield
                | TokenKind::Async
                | TokenKind::Let
                | TokenKind::Static
                | TokenKind::Of
        );
        if !can_start_param {
            return false;
        }

        let mut stack = vec![lparen_byte];
        let mut win_idx = offset + 1;
        let win_len = self.window.len();
        let mut scan_lex = self.lexer.clone();
        let mut scan_eof = self.lex_eof;
        let mut pending: Option<(TokenKind<'a>, usize, u32)> = None;

        let mut next_item = |win_idx: &mut usize,
                             pending: &mut Option<(TokenKind<'a>, usize, u32)>|
         -> Option<(TokenKind<'a>, usize, u32)> {
            if let Some(p) = pending.take() {
                return Some(p);
            }
            if *win_idx < win_len {
                let t = &self.window[*win_idx];
                *win_idx += 1;
                return Some((t.kind.clone(), t.byte_pos, t.span.line));
            }
            if scan_eof {
                return None;
            }
            match scan_lex.next_token() {
                Ok(t) => {
                    if matches!(t.kind, TokenKind::Eof) {
                        scan_eof = true;
                        return None;
                    }
                    Some((t.kind, t.byte_pos, t.span.line))
                }
                Err(_) => {
                    scan_eof = true;
                    None
                }
            }
        };

        while let Some((kind, byte_pos, line)) = next_item(&mut win_idx, &mut pending) {
            match kind {
                TokenKind::LParen => stack.push(byte_pos),
                TokenKind::RParen => {
                    if let Some(open_byte) = stack.pop() {
                        let after = next_item(&mut win_idx, &mut pending);
                        let is_arrow = matches!(
                            &after,
                            Some((TokenKind::Arrow, _, after_line)) if *after_line == line
                        );
                        self.arrow_decisions.insert(open_byte, is_arrow);
                        pending = after;
                        if stack.is_empty() {
                            break;
                        }
                    } else {
                        break;
                    }
                }
                TokenKind::Eof => break,
                _ => {}
            }
        }

        if offset == 0 {
            self.arrow_decisions.remove(&lparen_byte).unwrap_or(false)
        } else {
            self.arrow_decisions
                .get(&lparen_byte)
                .copied()
                .unwrap_or(false)
        }
    }

    pub(super) fn save_ctx(&self) -> ParserCtx {
        ParserCtx {
            is_strict: self.is_strict,
            in_async: self.in_async,
            in_async_params: self.in_async_params,
            in_static_block: self.in_static_block,
            in_generator: self.in_generator,
            in_method: self.in_method,
            in_derived_ctor: self.in_derived_ctor,
            in_function: self.in_function,
            allow_in: self.allow_in,
            in_new_target: self.in_new_target,
            in_class_field_init: self.in_class_field_init,
            loop_depth: self.loop_depth,
            switch_depth: self.switch_depth,
            paren_depth: self.paren_depth,
            class_depth: self.class_depth,
            active_labels: self.active_labels.clone(),
        }
    }

    pub(super) fn restore_ctx(&mut self, ctx: ParserCtx) {
        self.is_strict = ctx.is_strict;
        self.in_async = ctx.in_async;
        self.in_async_params = ctx.in_async_params;
        self.in_static_block = ctx.in_static_block;
        self.in_generator = ctx.in_generator;
        self.in_method = ctx.in_method;
        self.in_derived_ctor = ctx.in_derived_ctor;
        self.in_function = ctx.in_function;
        self.allow_in = ctx.allow_in;
        self.in_new_target = ctx.in_new_target;
        self.in_class_field_init = ctx.in_class_field_init;
        self.loop_depth = ctx.loop_depth;
        self.switch_depth = ctx.switch_depth;
        self.paren_depth = ctx.paren_depth;
        self.class_depth = ctx.class_depth;
        self.active_labels = ctx.active_labels;
    }

    #[inline]
    pub(super) fn with_allow_in<T>(
        &mut self,
        allow_in: bool,
        f: impl FnOnce(&mut Self) -> EcmaResult<T>,
    ) -> EcmaResult<T> {
        let saved = self.allow_in;
        self.allow_in = allow_in;
        let res = f(self);
        self.allow_in = saved;
        res
    }

    pub(super) fn validate_ident_ref(&self, name: &str) -> EcmaResult<()> {
        if is_reserved_word(name) {
            return Err(EcmaError::SyntaxError(format!(
                "Unexpected reserved word '{name}'"
            )));
        }
        if (self.in_async || self.in_static_block || self.is_module) && name == "await" {
            return Err(EcmaError::SyntaxError(
                "Identifier 'await' may not be used as an identifier reference in this context"
                    .into(),
            ));
        }
        if (self.in_generator || self.is_strict) && name == "yield" {
            return Err(EcmaError::SyntaxError(
                "Identifier 'yield' may not be used as an identifier reference in this context"
                    .into(),
            ));
        }
        if self.in_class_field_init && name == "arguments" {
            return Err(EcmaError::SyntaxError(
                "'arguments' is not allowed in class field initializer or static block".into(),
            ));
        }
        if self.is_strict && is_strict_mode_reserved_word(name) {
            return Err(EcmaError::SyntaxError(format!(
                "Unexpected strict mode reserved word '{name}'"
            )));
        }
        Ok(())
    }

    fn is_iteration_stmt_ahead(&mut self) -> bool {
        let mut offset = 0;
        loop {
            let is_iter = matches!(
                self.peek_at(offset),
                TokenKind::While | TokenKind::Do | TokenKind::For
            );
            if is_iter {
                return true;
            }
            let is_label = matches!(
                self.peek_at(offset),
                TokenKind::Ident(_) | TokenKind::Await | TokenKind::Yield
            );
            if is_label && matches!(self.peek_at(offset + 1), TokenKind::Colon) {
                offset += 2;
            } else {
                return false;
            }
        }
    }

    fn parse_loop_body(&mut self) -> EcmaResult<Box<Stmt>> {
        self.loop_depth += 1;
        let res = self.parse_substatement(false);
        self.loop_depth -= 1;
        res.map(Box::new)
    }

    pub(super) fn body_has_use_strict(stmts: &[Stmt]) -> bool {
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

    pub(super) fn check_use_strict_params(params: &[Param], body: &[Stmt]) -> EcmaResult<()> {
        if Self::body_has_use_strict(body) && !is_simple_params(params) {
            return Err(EcmaError::SyntaxError(
                "Illegal 'use strict' directive in function with non-simple parameter list".into(),
            ));
        }
        Ok(())
    }

    pub(super) fn check_params_body_lex_duplicates(
        params: &[Param],
        body: &[Stmt],
    ) -> EcmaResult<()> {
        if body.is_empty() {
            return Ok(());
        }
        let mut lex_names = Vec::new();
        for stmt in body {
            collect_top_level_lex_names(stmt, &mut lex_names);
        }
        if lex_names.is_empty() {
            return Ok(());
        }
        validate_script_redeclarations(body)?;
        if params.is_empty() {
            return Ok(());
        }
        let mut param_names = Vec::new();
        for p in params {
            collect_pattern_bound_names(&p.pattern, &mut param_names);
        }
        if param_names.len() <= 16 {
            for name in &lex_names {
                if param_names.iter().any(|p| p == name) {
                    return Err(EcmaError::SyntaxError(format!(
                        "Identifier '{name}' has already been declared"
                    )));
                }
            }
        } else {
            let param_set: HashSet<&str> = param_names.iter().map(String::as_str).collect();
            for name in &lex_names {
                if param_set.contains(name.as_str()) {
                    return Err(EcmaError::SyntaxError(format!(
                        "Identifier '{name}' has already been declared"
                    )));
                }
            }
        }
        Ok(())
    }

    fn validate_binding_name(&self, name: &str) -> EcmaResult<()> {
        validate_binding_name(
            name,
            self.in_async || self.in_static_block,
            self.in_generator,
            self.is_module,
            self.is_strict,
        )
    }

    fn validate_pattern_bindings(&self, pat: &Pattern) -> EcmaResult<()> {
        let mut names = Vec::new();
        collect_pattern_bound_names(pat, &mut names);
        for name in &names {
            self.validate_binding_name(name)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn validate_params(
        &self,
        params: &[Param],
        in_async: bool,
        in_generator: bool,
        is_arrow: bool,
        is_method: bool,
        strict: bool,
    ) -> EcmaResult<()> {
        let mut seen = HashSet::new();
        let mut names = Vec::new();
        let require_unique = is_arrow
            || is_method
            || in_async
            || in_generator
            || strict
            || !is_simple_params(params);
        for p in params {
            if pat_contains(&p.pattern, InitCheck::AwaitExpr)
                || p.default.as_ref().is_some_and(expr_contains_await)
            {
                return Err(EcmaError::SyntaxError(
                    "'await' expression is not allowed in formal parameters".into(),
                ));
            }
            if pat_contains(&p.pattern, InitCheck::YieldExpr)
                || p.default.as_ref().is_some_and(expr_contains_yield)
            {
                return Err(EcmaError::SyntaxError(
                    "'yield' expression is not allowed in formal parameters".into(),
                ));
            }
            names.clear();
            collect_pattern_bound_names(&p.pattern, &mut names);
            for name in &names {
                validate_binding_name(name, in_async, in_generator, self.is_module, strict)?;
                if require_unique && !seen.insert(name.clone()) {
                    return Err(EcmaError::SyntaxError(format!(
                        "Duplicate parameter name '{name}' not allowed in this context"
                    )));
                }
            }
        }
        Ok(())
    }

    pub(super) fn with_depth<T>(
        &mut self,
        f: impl FnOnce(&mut Self) -> EcmaResult<T>,
    ) -> EcmaResult<T> {
        self.nest()?;
        let res = f(self);
        self.depth -= 1;
        res
    }

    /// Returns `RangeError` if the native stack pointer crossed below the guard limit.
    #[inline]
    pub(super) fn check_native_stack(&self) -> EcmaResult<()> {
        if self.native_stack_limit != 0
            && crate::vm::Vm::current_stack_ptr() < self.native_stack_limit
        {
            return Err(Self::stack_overflow_error());
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn stack_overflow_error() -> EcmaError {
        EcmaError::RangeError("Maximum call stack size exceeded".to_owned())
    }

    /// Enters one level of syntax tree nesting. The caller restores `depth`.
    pub(super) fn nest(&mut self) -> EcmaResult<()> {
        self.check_native_stack()?;
        if self.depth >= MAX_PARSE_DEPTH {
            return Err(Self::depth_error());
        }
        self.depth += 1;
        Ok(())
    }

    #[inline(never)]
    fn depth_error() -> EcmaError {
        EcmaError::SyntaxError("Maximum parser nesting depth exceeded".into())
    }

    /// Lexes and parses an ECMAScript source string into a [`Program`].
    pub fn parse_source(source: &'a str) -> EcmaResult<Program> {
        let mut parser = Self::from_lexer(Lexer::new(source));
        parser.parse_program(false)
    }

    #[doc(hidden)]
    pub fn parse_source_step_count_for_test(source: &'a str) -> EcmaResult<(usize, usize)> {
        let mut parser = Self::from_lexer(Lexer::new(source));
        parser.parse_program(false)?;
        Ok((parser.pos + 1, parser.step_count))
    }

    /// Lexes and parses direct `eval` source using the caller frame's static context.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn parse_direct_eval_source(
        source: &'a str,
        strict: bool,
        allow_super_property: bool,
        allow_super_call: bool,
        allow_new_target: bool,
        in_class_field_init: bool,
        param_names: &[String],
        private_names: &[EvalPrivateName],
    ) -> EcmaResult<Program> {
        let mut parser = Self::from_lexer(Lexer::new(source));
        parser.in_method = allow_super_property;
        parser.in_derived_ctor = allow_super_call;
        parser.in_new_target = allow_new_target;
        parser.in_class_field_init = in_class_field_init;
        parser.disable_preparse = true;
        let program = parser.parse_program_with_initial_strict(false, strict, private_names)?;
        if !param_names.is_empty() {
            let mut var_names = Vec::new();
            for stmt in &program.body {
                if let Stmt::Function(f) = stmt
                    && let Some(name) = &f.name
                {
                    var_names.push(name.clone());
                }
                collect_var_declared_names(stmt, &mut var_names);
            }
            if param_names.len() <= 16 {
                for name in &var_names {
                    if param_names.iter().any(|p| p == name) {
                        return Err(EcmaError::SyntaxError(format!(
                            "Identifier '{name}' has already been declared"
                        )));
                    }
                }
            } else {
                let param_set: FxHashSet<&str> = param_names.iter().map(String::as_str).collect();
                for name in &var_names {
                    if param_set.contains(name.as_str()) {
                        return Err(EcmaError::SyntaxError(format!(
                            "Identifier '{name}' has already been declared"
                        )));
                    }
                }
            }
        }
        Ok(program)
    }

    /// Lexes and parses an ES module source string into a [`Program`].
    pub fn parse_module_source(source: &'a str) -> EcmaResult<Program> {
        let mut parser = Self::from_lexer(Lexer::new_module(source));
        parser.parse_program(true)
    }

    fn process_directive_stmt(
        &mut self,
        is_string_tok: bool,
        has_escape: bool,
        stmt: &mut Stmt,
        stmts: &mut [Stmt],
        in_directive_prologue: &mut bool,
        escaped_directive_indices: &mut Vec<usize>,
    ) {
        if !*in_directive_prologue {
            return;
        }
        match stmt {
            Stmt::Expr(Expr::String(s)) if s == "use strict" => {
                if is_string_tok && !has_escape {
                    self.is_strict = true;
                    for idx in escaped_directive_indices.drain(..) {
                        if let Some(slot) = stmts.get_mut(idx) {
                            *slot = Stmt::Expr(Expr::String(String::new()));
                        }
                    }
                } else {
                    if is_string_tok {
                        escaped_directive_indices.push(stmts.len());
                    } else {
                        *in_directive_prologue = false;
                    }
                    let inner = std::mem::take(s);
                    *stmt = Stmt::Expr(Expr::Sequence(vec![Expr::String(inner)]));
                }
            }
            Stmt::Expr(Expr::String(_)) => {}
            _ => *in_directive_prologue = false,
        }
    }

    fn check_legacy_octal_in_range(&self, start: usize, end: usize) -> EcmaResult<()> {
        if start < end
            && self
                .last_legacy_octal_pos
                .is_some_and(|p| p >= start && p < end)
        {
            return Err(EcmaError::SyntaxError(
                "Octal literals and octal/non-octal escape sequences are not allowed in strict mode"
                    .into(),
            ));
        }
        Ok(())
    }

    /// Parses a complete program until EOF.
    pub fn parse_program(&mut self, is_module: bool) -> EcmaResult<Program> {
        self.parse_program_with_initial_strict(is_module, is_module, &[])
    }

    fn parse_program_with_initial_strict(
        &mut self,
        is_module: bool,
        initial_strict: bool,
        outer_private_names: &[EvalPrivateName],
    ) -> EcmaResult<Program> {
        self.is_module = is_module;
        self.is_strict = initial_strict;
        self.in_async = is_module;
        let mut body = Vec::new();
        let mut in_directive_prologue = true;
        let mut escaped_directive_indices = Vec::new();
        while !self.is_eof() {
            self.take_lex_error()?;
            let start_is_string = matches!(self.peek(), TokenKind::String(_));
            let start_has_escape = self.current_has_escape();
            let mut stmt = if is_module {
                if matches!(self.peek(), TokenKind::Import)
                    && !matches!(self.peek_at(1), TokenKind::Dot | TokenKind::LParen)
                {
                    self.parse_import_decl()?
                } else if matches!(self.peek(), TokenKind::Export) {
                    self.parse_export_decl()?
                } else {
                    self.parse_stmt()?
                }
            } else {
                let s = self.parse_stmt()?;
                if is_using_stmt(&s) {
                    return Err(EcmaError::SyntaxError(
                        "using declaration cannot appear at the top level of a script".into(),
                    ));
                }
                s
            };
            self.process_directive_stmt(
                start_is_string,
                start_has_escape,
                &mut stmt,
                &mut body,
                &mut in_directive_prologue,
                &mut escaped_directive_indices,
            );
            body.push(stmt);
        }
        self.take_lex_error()?;
        if self.is_strict {
            self.check_legacy_octal_in_range(0, self.pos)?;
        }
        if is_module {
            validate_module_exports(&body)?;
        } else {
            validate_script_redeclarations(&body)?;
        }
        let mut private_scopes = Vec::new();
        if !outer_private_names.is_empty() {
            private_scopes.push(
                outer_private_names
                    .iter()
                    .map(|p| p.name.as_str())
                    .collect(),
            );
        }
        validate_private_names_stmts(&body, &mut private_scopes)?;
        Ok(Program { body, is_module })
    }

    pub(super) fn peek(&mut self) -> &TokenKind<'a> {
        self.ensure_window(1);
        self.window
            .front()
            .map(|t| &t.kind)
            .unwrap_or(&self.eof_tok.kind)
    }

    pub(super) fn peek_at(&mut self, offset: usize) -> &TokenKind<'a> {
        self.ensure_window(offset + 1);
        self.window
            .get(offset)
            .map(|t| &t.kind)
            .unwrap_or(&self.eof_tok.kind)
    }

    pub(super) fn is_eof(&mut self) -> bool {
        matches!(self.peek(), TokenKind::Eof)
    }

    /// Returns the starting byte offset of the current lookahead token.
    #[inline]
    pub(super) fn peek_byte_pos(&mut self) -> u32 {
        self.ensure_window(1);
        self.window
            .front()
            .filter(|t| !matches!(t.kind, TokenKind::Eof))
            .map_or_else(
                || u32::try_from(self.lexer.src().len()).unwrap_or(u32::MAX),
                |t| u32::try_from(t.byte_pos).unwrap_or(u32::MAX),
            )
    }

    /// Returns the exclusive end byte offset of the most recently consumed token.
    #[inline]
    pub(super) fn last_tok_end_byte_pos(&self) -> u32 {
        let src = self.lexer.src();
        if src.is_empty() {
            return 0;
        }
        let start = self.last_tok.byte_pos.min(src.len());
        let bytes = src.as_bytes();
        let exact = match &self.last_tok.kind {
            TokenKind::RBrace | TokenKind::RParen | TokenKind::RBracket | TokenKind::Semi => {
                Some(start.saturating_add(1))
            }
            TokenKind::Ident(s) if !self.last_tok.has_escape() => {
                Some(start.saturating_add(s.len()))
            }
            TokenKind::PrivateIdent(s) if !self.last_tok.has_escape() => {
                Some(start.saturating_add(1 + s.len()))
            }
            TokenKind::True | TokenKind::Null | TokenKind::This => Some(start.saturating_add(4)),
            TokenKind::False => Some(start.saturating_add(5)),
            TokenKind::RegExp { pattern, flags } => {
                Some(start.saturating_add(2 + pattern.len() + flags.len()))
            }
            TokenKind::String(_) => bytes.get(start).and_then(|&quote| {
                if quote != b'\'' && quote != b'"' {
                    return None;
                }
                let mut i = start + 1;
                while i < bytes.len() {
                    match bytes[i] {
                        b'\\' => i = i.saturating_add(2),
                        b if b == quote => return Some(i + 1),
                        _ => i += 1,
                    }
                }
                None
            }),
            TokenKind::TemplateNoSub { .. } | TokenKind::TemplateTail { .. } => {
                let mut i = start.saturating_add(1);
                let mut found = None;
                while i < bytes.len() {
                    match bytes[i] {
                        b'\\' => i = i.saturating_add(2),
                        b'`' => {
                            found = Some(i + 1);
                            break;
                        }
                        _ => i += 1,
                    }
                }
                found
            }
            TokenKind::Number(_) | TokenKind::BigInt(_) => {
                let mut i = start;
                if bytes.get(i) == Some(&b'0') {
                    match bytes.get(i + 1) {
                        Some(b'x' | b'X') => {
                            i += 2;
                            while i < bytes.len()
                                && (bytes[i].is_ascii_hexdigit() || bytes[i] == b'_')
                            {
                                i += 1;
                            }
                        }
                        Some(b'b' | b'B') => {
                            i += 2;
                            while i < bytes.len() && matches!(bytes[i], b'0' | b'1' | b'_') {
                                i += 1;
                            }
                        }
                        Some(b'o' | b'O') => {
                            i += 2;
                            while i < bytes.len() && matches!(bytes[i], b'0'..=b'7' | b'_') {
                                i += 1;
                            }
                        }
                        _ => {
                            while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_')
                            {
                                i += 1;
                            }
                        }
                    }
                } else {
                    while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                        i += 1;
                    }
                }
                if matches!(self.last_tok.kind, TokenKind::BigInt(_)) {
                    if bytes.get(i) == Some(&b'n') {
                        i += 1;
                    }
                } else {
                    if bytes.get(i) == Some(&b'.') {
                        i += 1;
                        while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                            i += 1;
                        }
                    }
                    if matches!(bytes.get(i), Some(b'e' | b'E')) {
                        i += 1;
                        if matches!(bytes.get(i), Some(b'+' | b'-')) {
                            i += 1;
                        }
                        while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                            i += 1;
                        }
                    }
                }
                Some(i)
            }
            _ => None,
        };
        if let Some(end) = exact {
            return u32::try_from(end.min(src.len())).unwrap_or(u32::MAX);
        }
        let bound = self
            .window
            .front()
            .filter(|t| !matches!(t.kind, TokenKind::Eof))
            .map_or(src.len(), |t| t.byte_pos.min(src.len()));
        if bound <= start {
            return u32::try_from(start).unwrap_or(u32::MAX);
        }
        let slice_bytes = &bytes[start..bound];
        let mut end = slice_bytes.len();
        let mut i = 0;
        while i + 1 < slice_bytes.len() {
            if slice_bytes[i] == b'/' && matches!(slice_bytes[i + 1], b'/' | b'*') {
                end = i;
                break;
            }
            i += 1;
        }
        let trimmed = src[start..start + end].trim_end_matches(|c: char| {
            c.is_ascii_whitespace()
                || matches!(c, '\u{00a0}' | '\u{feff}' | '\u{2028}' | '\u{2029}')
        });
        u32::try_from(start.saturating_add(trimmed.len()).min(src.len())).unwrap_or(u32::MAX)
    }

    pub(super) fn advance(&mut self) -> &TokenKind<'a> {
        self.step_count += 1;
        let tok = if let Some(t) = self.window.pop_front() {
            t
        } else if !self.lex_eof {
            match self.lexer.next_token() {
                Ok(t) => {
                    if matches!(t.kind, TokenKind::Eof) {
                        self.lex_eof = true;
                    }
                    t
                }
                Err(e) => {
                    if self.pending_lex_error.is_none() {
                        self.pending_lex_error = Some(e);
                    }
                    self.lex_eof = true;
                    Token::eof()
                }
            }
        } else {
            Token::eof()
        };
        if !matches!(tok.kind, TokenKind::Eof) {
            if tok.has_legacy_octal() {
                self.last_legacy_octal_pos = Some(self.pos);
            }
            self.pos += 1;
        }
        self.last_tok = tok;
        &self.last_tok.kind
    }

    pub(super) fn eat(&mut self, expected: &TokenKind<'_>) -> bool {
        if self.peek() == expected {
            self.advance();
            true
        } else {
            false
        }
    }

    pub(super) fn expect(&mut self, expected: &TokenKind<'_>) -> EcmaResult<()> {
        if self.eat(expected) {
            Ok(())
        } else {
            self.take_lex_error()?;
            Err(EcmaError::SyntaxError(format!(
                "Expected {expected:?}, got {:?}",
                self.peek()
            )))
        }
    }

    pub(super) fn is_contextual_ident(tok: &TokenKind<'_>) -> bool {
        matches!(
            tok,
            TokenKind::Ident(_)
                | TokenKind::Of
                | TokenKind::Async
                | TokenKind::Static
                | TokenKind::Await
                | TokenKind::Yield
                | TokenKind::Let
        )
    }

    pub(super) fn expect_ident(&mut self) -> EcmaResult<String> {
        match self.advance() {
            TokenKind::Ident(s) => Ok(s.as_ref().to_owned()),
            TokenKind::Of => Ok("of".into()),
            TokenKind::Async => Ok("async".into()),
            TokenKind::Static => Ok("static".into()),
            TokenKind::Await => Ok("await".into()),
            TokenKind::Yield => Ok("yield".into()),
            TokenKind::Let => Ok("let".into()),
            other => {
                let msg = format!("Expected identifier, got {other:?}");
                self.take_lex_error()?;
                Err(EcmaError::SyntaxError(msg))
            }
        }
    }

    pub(super) fn eat_semi(&mut self) -> EcmaResult<()> {
        if self.eat(&TokenKind::Semi)
            || matches!(self.peek(), TokenKind::RBrace | TokenKind::Eof)
            || self.has_newline_before_current()
        {
            self.take_lex_error()?;
            Ok(())
        } else {
            self.take_lex_error()?;
            Err(EcmaError::SyntaxError(format!(
                "Expected ';', got {:?}",
                self.peek()
            )))
        }
    }

    pub(super) fn has_newline_before_current(&mut self) -> bool {
        self.ensure_window(1);
        self.window
            .front()
            .is_some_and(Token::had_line_terminator_before)
    }

    pub(super) fn has_newline_before_at(&mut self, offset: usize) -> bool {
        self.ensure_window(offset + 1);
        self.window
            .get(offset)
            .is_some_and(Token::had_line_terminator_before)
    }

    /// Parses dynamic function parameter text alone as `FormalParameters` up to EOF.
    pub(crate) fn parse_dynamic_function_params(
        params_src: &str,
        is_async: bool,
        is_generator: bool,
    ) -> EcmaResult<()> {
        let wrapped = format!("({params_src}\n)");
        let mut p = Parser::from_lexer(Lexer::new(&wrapped));
        p.in_async = is_async;
        p.in_async_params = is_async;
        p.in_generator = is_generator;
        p.in_function = true;
        p.in_new_target = true;
        p.parse_params()?;
        p.expect(&TokenKind::Eof)?;
        Ok(())
    }

    /// Parses dynamic function body text alone as `FunctionBody` up to EOF.
    pub(crate) fn parse_dynamic_function_body(
        body_src: &str,
        is_async: bool,
        is_generator: bool,
    ) -> EcmaResult<()> {
        let wrapped = format!("{{\n{body_src}\n}}");
        let mut p = Parser::from_lexer(Lexer::new(&wrapped));
        p.in_async = is_async;
        p.in_async_params = false;
        p.in_generator = is_generator;
        p.in_function = true;
        p.in_new_target = true;
        let body = p.parse_function_body()?;
        validate_script_redeclarations(&body)?;
        p.expect(&TokenKind::Eof)?;
        Ok(())
    }

    pub(super) fn is_unescaped_ident(&mut self, offset: usize, name: &str) -> bool {
        self.ensure_window(offset + 1);
        match self.window.get(offset) {
            Some(t) => !t.has_escape() && matches!(&t.kind, TokenKind::Ident(s) if s == name),
            None => false,
        }
    }

    fn is_using_binding_start(&mut self, offset: usize) -> bool {
        self.ensure_window(offset + 1);
        matches!(
            self.window.get(offset).map(|t| &t.kind),
            Some(
                TokenKind::Ident(_)
                    | TokenKind::Let
                    | TokenKind::Of
                    | TokenKind::Async
                    | TokenKind::Static
                    | TokenKind::Await
                    | TokenKind::Yield
            )
        )
    }

    fn is_using_decl_ahead(&mut self) -> bool {
        self.is_unescaped_ident(0, "using")
            && !self.has_newline_before_at(1)
            && self.is_using_binding_start(1)
    }

    fn is_await_using_decl_ahead(&mut self) -> bool {
        self.in_async
            && matches!(self.peek(), TokenKind::Await)
            && !self.current_has_escape()
            && !self.has_newline_before_at(1)
            && self.is_unescaped_ident(1, "using")
            && !self.has_newline_before_at(2)
            && self.is_using_binding_start(2)
    }

    fn is_let_binding_start(&mut self, offset: usize) -> bool {
        matches!(
            self.peek_at(offset),
            TokenKind::Ident(_)
                | TokenKind::LBrace
                | TokenKind::LBracket
                | TokenKind::Await
                | TokenKind::Yield
                | TokenKind::Async
                | TokenKind::Of
                | TokenKind::Static
                | TokenKind::Let
        )
    }

    fn is_let_decl_ahead(&mut self) -> bool {
        matches!(self.peek(), TokenKind::Let) && (self.is_strict || self.is_let_binding_start(1))
    }

    pub(super) fn parse_stmt(&mut self) -> EcmaResult<Stmt> {
        self.with_depth(|p| p.parse_stmt_inner())
    }

    fn parse_substatement(&mut self, allow_sloppy_func: bool) -> EcmaResult<Stmt> {
        if self.is_using_decl_ahead() || self.is_await_using_decl_ahead() {
            return Err(EcmaError::SyntaxError(
                "Lexical declaration cannot appear in a single-statement context".into(),
            ));
        }
        if matches!(self.peek(), TokenKind::Let) {
            if self.is_strict
                || matches!(self.peek_at(1), TokenKind::LBracket)
                || (!self.has_newline_before_at(1) && self.is_let_binding_start(1))
            {
                return Err(EcmaError::SyntaxError(
                    "Lexical declaration cannot appear in a single-statement context".into(),
                ));
            }
            let expr = self.parse_expr()?;
            self.eat_semi()?;
            return Ok(Stmt::Expr(expr));
        } else if matches!(self.peek(), TokenKind::Const) {
            return Err(EcmaError::SyntaxError(
                "Lexical declaration cannot appear in a single-statement context".into(),
            ));
        } else if matches!(self.peek(), TokenKind::Class) {
            return Err(EcmaError::SyntaxError(
                "Class declaration cannot appear in a single-statement context".into(),
            ));
        } else if matches!(self.peek(), TokenKind::Async)
            && matches!(self.peek_at(1), TokenKind::Function)
            && !self.has_newline_before_at(1)
        {
            return Err(EcmaError::SyntaxError(
                "Async function declaration cannot appear in a single-statement context".into(),
            ));
        } else if matches!(self.peek(), TokenKind::Function) {
            if matches!(self.peek_at(1), TokenKind::Star) {
                return Err(EcmaError::SyntaxError(
                    "Generator declaration cannot appear in a single-statement context".into(),
                ));
            }
            if !allow_sloppy_func || self.is_strict {
                return Err(EcmaError::SyntaxError(
                    "Function declaration cannot appear in a single-statement context".into(),
                ));
            }
        }
        let stmt = self.parse_stmt()?;
        if !allow_sloppy_func && is_labelled_function(&stmt) {
            return Err(EcmaError::SyntaxError(
                "Function declaration cannot appear in a single-statement context".into(),
            ));
        }
        Ok(stmt)
    }

    fn parse_stmt_inner(&mut self) -> EcmaResult<Stmt> {
        if matches!(self.peek(), TokenKind::Let) && self.is_let_decl_ahead() {
            return self.parse_var_stmt(VarKind::Let);
        }
        if matches!(self.peek(), TokenKind::Await) && self.is_await_using_decl_ahead() {
            self.advance();
            return self.parse_var_stmt(VarKind::AwaitUsing);
        }
        if matches!(self.peek(), TokenKind::Ident(_)) && self.is_using_decl_ahead() {
            return self.parse_var_stmt(VarKind::Using);
        }
        if matches!(self.peek(), TokenKind::Async)
            && matches!(self.peek_at(1), TokenKind::Function)
            && !self.has_newline_before_at(1)
        {
            self.advance();
            return Ok(Stmt::Function(Box::new(self.parse_func_decl(true, true)?)));
        }
        if matches!(
            self.peek(),
            TokenKind::Ident(_) | TokenKind::Await | TokenKind::Yield
        ) && matches!(self.peek_at(1), TokenKind::Colon)
        {
            let label = match self.advance() {
                TokenKind::Ident(s) => s.as_ref().to_owned(),
                TokenKind::Await => "await".into(),
                _ => "yield".into(),
            };
            self.validate_ident_ref(&label)?;
            if self.active_labels.iter().any(|(l, _)| l == &label) {
                return Err(EcmaError::SyntaxError(format!(
                    "Label '{label}' has already been declared"
                )));
            }
            self.expect(&TokenKind::Colon)?;
            let is_iter = self.is_iteration_stmt_ahead();
            self.active_labels.push((label.clone(), is_iter));
            let body_res = self.parse_substatement(true);
            self.active_labels.pop();
            let body = Box::new(body_res?);
            return Ok(Stmt::Labeled { label, body });
        }
        match self.peek() {
            TokenKind::Semi => {
                self.advance();
                Ok(Stmt::Empty)
            }
            TokenKind::LBrace => {
                let stmts = self.parse_block()?;
                validate_block_redeclarations(&stmts, self.is_strict)?;
                Ok(Stmt::Block(stmts))
            }
            TokenKind::Const => self.parse_var_stmt(VarKind::Const),
            TokenKind::Var => self.parse_var_stmt(VarKind::Var),
            TokenKind::Function => Ok(Stmt::Function(Box::new(self.parse_func_decl(false, true)?))),
            TokenKind::Class => Ok(Stmt::Class(Box::new(self.parse_class_decl(true)?))),
            TokenKind::Return => self.parse_return(),
            TokenKind::Throw => self.parse_throw(),
            TokenKind::Break => {
                self.advance();
                let label = if matches!(self.peek(), TokenKind::Ident(_))
                    && !self.has_newline_before_current()
                {
                    let name = self.expect_ident()?;
                    self.validate_ident_ref(&name)?;
                    Some(name)
                } else {
                    None
                };
                match &label {
                    None => {
                        if self.loop_depth == 0 && self.switch_depth == 0 {
                            return Err(EcmaError::SyntaxError("Illegal break statement".into()));
                        }
                    }
                    Some(name) => {
                        if !self.active_labels.iter().any(|(l, _)| l == name) {
                            return Err(EcmaError::SyntaxError(format!(
                                "Undefined label '{name}'"
                            )));
                        }
                    }
                }
                self.eat_semi()?;
                Ok(Stmt::Break(label))
            }
            TokenKind::Continue => {
                self.advance();
                let label = if matches!(self.peek(), TokenKind::Ident(_))
                    && !self.has_newline_before_current()
                {
                    let name = self.expect_ident()?;
                    self.validate_ident_ref(&name)?;
                    Some(name)
                } else {
                    None
                };
                match &label {
                    None => {
                        if self.loop_depth == 0 {
                            return Err(EcmaError::SyntaxError(
                                "Illegal continue statement: no surrounding iteration statement"
                                    .into(),
                            ));
                        }
                    }
                    Some(name) => {
                        if !self
                            .active_labels
                            .iter()
                            .any(|(l, is_iter)| l == name && *is_iter)
                        {
                            return Err(EcmaError::SyntaxError(format!(
                                "Undefined or non-iteration label '{name}'"
                            )));
                        }
                    }
                }
                self.eat_semi()?;
                Ok(Stmt::Continue(label))
            }
            TokenKind::Switch => self.parse_switch(),
            TokenKind::If => self.parse_if(),
            TokenKind::While => self.parse_while(),
            TokenKind::Do => self.parse_do_while(),
            TokenKind::For => self.parse_for(),
            TokenKind::Try => self.parse_try(),
            TokenKind::With => self.parse_with(),
            TokenKind::Ident(s) if s == "debugger" => {
                self.advance();
                self.eat_semi()?;
                Ok(Stmt::Empty)
            }
            _ => {
                let expr = self.parse_expr()?;
                self.eat_semi()?;
                Ok(Stmt::Expr(expr))
            }
        }
    }

    pub(super) fn parse_block(&mut self) -> EcmaResult<Vec<Stmt>> {
        self.with_depth(|p| {
            p.expect(&TokenKind::LBrace)?;
            let mut stmts = Vec::new();
            while !matches!(p.peek(), TokenKind::RBrace | TokenKind::Eof) {
                stmts.push(p.parse_stmt()?);
            }
            p.expect(&TokenKind::RBrace)?;
            Ok(stmts)
        })
    }

    pub(crate) fn parse_function_body(&mut self) -> EcmaResult<Vec<Stmt>> {
        self.with_depth(|p| {
            p.expect(&TokenKind::LBrace)?;
            let body_start = p.pos;
            let mut stmts = Vec::new();
            let mut in_directive_prologue = true;
            let mut escaped_directive_indices = Vec::new();
            while !matches!(p.peek(), TokenKind::RBrace | TokenKind::Eof) {
                p.take_lex_error()?;
                let start_is_string = matches!(p.peek(), TokenKind::String(_));
                let start_has_escape = p.current_has_escape();
                let mut stmt = p.parse_stmt()?;
                p.process_directive_stmt(
                    start_is_string,
                    start_has_escape,
                    &mut stmt,
                    &mut stmts,
                    &mut in_directive_prologue,
                    &mut escaped_directive_indices,
                );
                stmts.push(stmt);
            }
            if p.is_strict {
                p.check_legacy_octal_in_range(body_start, p.pos)?;
            }
            p.expect(&TokenKind::RBrace)?;
            Ok(stmts)
        })
    }

    fn parse_var_stmt(&mut self, kind: VarKind) -> EcmaResult<Stmt> {
        self.advance();
        let mut decls = Vec::new();
        loop {
            let pattern = self.parse_pattern()?;
            if matches!(kind, VarKind::Let | VarKind::Const) {
                let mut bound = Vec::new();
                collect_pattern_bound_names(&pattern, &mut bound);
                if bound.iter().any(|n| n == "let") {
                    return Err(EcmaError::SyntaxError(
                        "'let' is disallowed as a lexically bound name".into(),
                    ));
                }
            } else if matches!(kind, VarKind::Using | VarKind::AwaitUsing) {
                match &pattern {
                    Pattern::Ident(name) if name == "let" => {
                        return Err(EcmaError::SyntaxError(
                            "'let' is disallowed as a lexically bound name".into(),
                        ));
                    }
                    Pattern::Ident(_) => {}
                    _ => {
                        return Err(EcmaError::SyntaxError(
                            "Destructuring binding pattern is not allowed in using declaration"
                                .into(),
                        ));
                    }
                }
            }
            self.validate_pattern_bindings(&pattern)?;
            let init = if self.eat(&TokenKind::Eq) {
                Some(self.parse_assign_expr()?)
            } else if kind == VarKind::Const {
                return Err(EcmaError::SyntaxError(
                    "Missing initializer in const declaration".into(),
                ));
            } else if matches!(kind, VarKind::Using | VarKind::AwaitUsing) {
                return Err(EcmaError::SyntaxError(
                    "Missing initializer in using declaration".into(),
                ));
            } else {
                None
            };
            decls.push(Stmt::VarDecl {
                kind,
                pattern,
                init: init.map(Box::new),
            });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.eat_semi()?;
        if decls.len() == 1 {
            Ok(decls.pop().unwrap_or(Stmt::Empty))
        } else {
            Ok(Stmt::VarDeclList(decls))
        }
    }

    pub(super) fn parse_params(&mut self) -> EcmaResult<Vec<Param>> {
        self.expect(&TokenKind::LParen)?;
        let mut params = Vec::new();
        while !matches!(self.peek(), TokenKind::RParen | TokenKind::Eof) {
            let is_rest = self.eat(&TokenKind::Ellipsis);
            let pattern = self.parse_pattern()?;
            let default = if !is_rest && self.eat(&TokenKind::Eq) {
                Some(self.parse_assign_expr()?)
            } else {
                None
            };
            params.push(Param {
                pattern,
                default,
                is_rest,
            });
            if is_rest {
                if matches!(self.peek(), TokenKind::Comma) {
                    return Err(EcmaError::SyntaxError(
                        "Rest parameter must be last formal parameter".into(),
                    ));
                }
                break;
            }
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RParen)?;
        Ok(params)
    }

    pub(super) fn parse_func_decl(
        &mut self,
        is_async: bool,
        require_name: bool,
    ) -> EcmaResult<FuncDecl> {
        let src_start = if is_async {
            u32::try_from(self.last_tok.byte_pos).unwrap_or(u32::MAX)
        } else {
            self.peek_byte_pos()
        };
        self.expect(&TokenKind::Function)?;
        let is_generator = self.eat(&TokenKind::Star);
        let name = if Self::is_contextual_ident(self.peek()) {
            Some(self.expect_ident()?)
        } else if require_name {
            return Err(EcmaError::SyntaxError("Expected function name".into()));
        } else {
            None
        };
        if let Some(n) = &name {
            if require_name {
                self.validate_binding_name(n)?;
            } else {
                validate_binding_name(
                    n,
                    is_async || self.is_module,
                    is_generator,
                    self.is_module,
                    self.is_strict,
                )?;
            }
        }
        let saved = self.save_ctx();
        self.allow_in = true;
        self.in_async = is_async;
        self.in_async_params = is_async;
        self.in_static_block = false;
        self.in_generator = is_generator;
        self.in_method = false;
        self.in_derived_ctor = false;
        self.in_function = true;
        self.in_new_target = true;
        self.in_class_field_init = false;
        let skip_preparse = self.paren_depth > 0 || saved.in_function || self.disable_preparse;
        self.loop_depth = 0;
        self.switch_depth = 0;
        self.paren_depth = 0;
        self.active_labels.clear();
        let outer_strict = self.is_strict;
        let res = (|| {
            let params = self.parse_params()?;
            self.in_async_params = false;
            let can_try_preparse = !skip_preparse
                && !is_async
                && !is_generator
                && !self.is_module
                && self.with_depth == 0
                && self.class_depth == 0
                && !self.in_method
                && !self.in_derived_ctor
                && !self.in_class_field_init
                && params.iter().all(|p| {
                    !p.is_rest && p.default.is_none() && matches!(p.pattern, Pattern::Ident(_))
                });
            if can_try_preparse {
                let param_names: Vec<&str> = params
                    .iter()
                    .filter_map(|p| match &p.pattern {
                        Pattern::Ident(s) => Some(s.as_str()),
                        _ => None,
                    })
                    .collect();
                if let Some(pre) = self.try_preparse_simple_body(&param_names, name.as_deref()) {
                    self.validate_params(&params, false, false, false, false, outer_strict)?;
                    let src_end = self.last_tok_end_byte_pos();
                    return Ok(FuncDecl {
                        name,
                        params: std::sync::Arc::from(params),
                        body: std::sync::Arc::from([]),
                        is_async: false,
                        is_generator: false,
                        is_arrow: false,
                        is_method: false,
                        source_span: (src_start, src_end),
                        preparsed: Some(Box::new(pre)),
                    });
                }
            }
            let body = self.parse_function_body()?;
            Self::check_use_strict_params(&params, &body)?;
            Self::check_params_body_lex_duplicates(&params, &body)?;
            let strict = outer_strict || Self::body_has_use_strict(&body);
            if strict
                && !outer_strict
                && let Some(n) = &name
            {
                validate_binding_name(
                    n,
                    is_async || self.is_module,
                    is_generator,
                    self.is_module,
                    true,
                )?;
            }
            self.validate_params(&params, is_async, is_generator, false, false, strict)?;
            let src_end = self.last_tok_end_byte_pos();
            Ok(FuncDecl {
                name,
                params: std::sync::Arc::from(params),
                body: std::sync::Arc::from(body),
                is_async,
                is_generator,
                is_arrow: false,
                is_method: false,
                source_span: (src_start, src_end),
                preparsed: None,
            })
        })();
        self.restore_ctx(saved);
        res
    }

    pub(super) fn parse_class_decl(&mut self, require_name: bool) -> EcmaResult<ClassDecl> {
        let class_src_start = self.peek_byte_pos();
        self.expect(&TokenKind::Class)?;
        let class_saved = self.save_ctx();
        self.class_depth += 1;
        self.allow_in = true;
        self.is_strict = true;
        let res = (|| {
            let name = if Self::is_contextual_ident(self.peek()) {
                Some(self.expect_ident()?)
            } else if require_name {
                return Err(EcmaError::SyntaxError("Expected class name".into()));
            } else {
                None
            };
            if let Some(n) = &name {
                self.validate_binding_name(n)?;
            }
            let super_class = if self.eat(&TokenKind::Extends) {
                Some(Box::new(self.parse_left_hand_expr()?))
            } else {
                None
            };
            self.expect(&TokenKind::LBrace)?;
            let mut methods = Vec::new();
            let mut fields = Vec::new();
            let mut static_blocks = Vec::new();
            let mut static_order = Vec::new();
            let mut has_constructor = false;
            let mut private_decls: HashMap<String, (u8, bool)> = HashMap::new();
            while !matches!(self.peek(), TokenKind::RBrace | TokenKind::Eof) {
                if self.eat(&TokenKind::Semi) {
                    continue;
                }
                let cur_has_escape = self.current_has_escape();
                let is_static = !cur_has_escape
                    && matches!(self.peek(), TokenKind::Static)
                    && !matches!(
                        self.peek_at(1),
                        TokenKind::LParen | TokenKind::Eq | TokenKind::Semi | TokenKind::RBrace
                    );
                if is_static {
                    self.advance();
                }
                let member_src_start = self.peek_byte_pos();
                if is_static && matches!(self.peek(), TokenKind::LBrace) {
                    let saved = self.save_ctx();
                    self.allow_in = true;
                    self.in_async = false;
                    self.in_async_params = false;
                    self.in_static_block = true;
                    self.in_generator = false;
                    self.in_method = true;
                    self.in_derived_ctor = false;
                    self.in_function = false;
                    self.in_new_target = true;
                    self.loop_depth = 0;
                    self.switch_depth = 0;
                    self.active_labels.clear();
                    let block_res = self.parse_block();
                    self.restore_ctx(saved);
                    let block_stmts = block_res?;
                    validate_block_redeclarations(&block_stmts, true)?;
                    if block_stmts
                        .iter()
                        .any(|s| stmt_contains(s, InitCheck::Arguments))
                    {
                        return Err(EcmaError::SyntaxError(
                            "'arguments' is not allowed in class static block".into(),
                        ));
                    }
                    static_blocks.push(block_stmts);
                    static_order.push(false);
                    continue;
                }
                let cur_has_escape = self.current_has_escape();
                let is_async = !cur_has_escape
                    && matches!(self.peek(), TokenKind::Async)
                    && !matches!(
                        self.peek_at(1),
                        TokenKind::LParen | TokenKind::Eq | TokenKind::Semi | TokenKind::RBrace
                    );
                if is_async {
                    self.advance();
                }
                let is_generator = self.eat(&TokenKind::Star);
                let cur_has_escape = self.current_has_escape();
                let kind = if !is_async
                    && !is_generator
                    && !cur_has_escape
                    && !matches!(
                        self.peek_at(1),
                        TokenKind::LParen
                            | TokenKind::Eq
                            | TokenKind::Semi
                            | TokenKind::RBrace
                            | TokenKind::Star
                    ) {
                    match self.peek() {
                        TokenKind::Ident(s) if s == "get" => {
                            self.advance();
                            MethodKind::Getter
                        }
                        TokenKind::Ident(s) if s == "set" => {
                            self.advance();
                            MethodKind::Setter
                        }
                        _ => MethodKind::Normal,
                    }
                } else {
                    MethodKind::Normal
                };
                let (member_name, computed_key, is_private) = if self.eat(&TokenKind::LBracket) {
                    let expr = self.parse_assign_expr()?;
                    self.expect(&TokenKind::RBracket)?;
                    (String::new(), Some(expr), false)
                } else {
                    match self.peek() {
                        TokenKind::PrivateIdent(s) => {
                            let s = s.as_ref().to_owned();
                            self.advance();
                            (s, None, true)
                        }
                        _ => (self.expect_property_name()?, None, false),
                    }
                };
                if is_private {
                    if member_name == "#constructor" {
                        return Err(EcmaError::SyntaxError(
                            "Private identifier '#constructor' is not allowed".into(),
                        ));
                    }
                    let is_method =
                        is_async || is_generator || matches!(self.peek(), TokenKind::LParen);
                    let kind_bit = if is_method {
                        match kind {
                            MethodKind::Getter => 1u8,
                            MethodKind::Setter => 2u8,
                            MethodKind::Normal => 4u8,
                        }
                    } else {
                        4u8
                    };
                    if let Some((existing_bits, existing_static)) =
                        private_decls.get_mut(&member_name)
                    {
                        if (*existing_bits & kind_bit) != 0
                            || (*existing_bits | kind_bit) != 3
                            || *existing_static != is_static
                        {
                            return Err(EcmaError::SyntaxError(format!(
                                "Private name '{member_name}' has already been declared"
                            )));
                        }
                        *existing_bits |= kind_bit;
                    } else {
                        private_decls.insert(member_name.clone(), (kind_bit, is_static));
                    }
                }
                if is_async || is_generator || matches!(self.peek(), TokenKind::LParen) {
                    if !is_private && computed_key.is_none() {
                        if is_static && member_name == "prototype" {
                            return Err(EcmaError::SyntaxError(
                                "Classes may not have a static property named 'prototype'".into(),
                            ));
                        }
                        if !is_static && member_name == "constructor" {
                            if is_async || is_generator || !matches!(kind, MethodKind::Normal) {
                                return Err(EcmaError::SyntaxError(
                                    "Class constructor may not be async, generator, getter, or setter"
                                        .into(),
                                ));
                            }
                            if has_constructor {
                                return Err(EcmaError::SyntaxError(
                                    "A class may only have one constructor".into(),
                                ));
                            }
                            has_constructor = true;
                        }
                    }
                    let is_derived_ctor = !is_static
                        && !is_async
                        && !is_generator
                        && matches!(kind, MethodKind::Normal)
                        && computed_key.is_none()
                        && member_name == "constructor"
                        && super_class.is_some();
                    let saved = self.save_ctx();
                    self.allow_in = true;
                    self.in_async = is_async;
                    self.in_async_params = is_async;
                    self.in_static_block = false;
                    self.in_generator = is_generator;
                    self.in_method = true;
                    self.in_derived_ctor = is_derived_ctor;
                    self.in_function = true;
                    self.in_new_target = true;
                    self.in_class_field_init = false;
                    self.loop_depth = 0;
                    self.switch_depth = 0;
                    self.active_labels.clear();
                    let m_res = (|| {
                        let params = self.parse_params()?;
                        match kind {
                            MethodKind::Getter if !params.is_empty() => {
                                return Err(EcmaError::SyntaxError(
                                    "Getter must not have any formal parameters".into(),
                                ));
                            }
                            MethodKind::Setter if params.len() != 1 || params[0].is_rest => {
                                return Err(EcmaError::SyntaxError(
                                    "Setter must have exactly one formal parameter".into(),
                                ));
                            }
                            _ => {}
                        }
                        self.in_async_params = false;
                        let body = self.parse_block()?;
                        Self::check_use_strict_params(&params, &body)?;
                        Self::check_params_body_lex_duplicates(&params, &body)?;
                        self.validate_params(&params, is_async, is_generator, false, true, true)?;
                        Ok((params, body))
                    })();
                    self.restore_ctx(saved);
                    let (params, body) = m_res?;
                    let fn_name = if computed_key.is_some() {
                        None
                    } else {
                        match kind {
                            MethodKind::Getter => Some(format!("get {member_name}")),
                            MethodKind::Setter => Some(format!("set {member_name}")),
                            MethodKind::Normal => Some(member_name.clone()),
                        }
                    };
                    let member_src_end = self.last_tok_end_byte_pos();
                    methods.push(ClassMethod {
                        name: member_name,
                        computed_key,
                        func: FuncDecl {
                            name: fn_name,
                            params: std::sync::Arc::from(params),
                            body: std::sync::Arc::from(body),
                            is_async,
                            is_generator,
                            is_arrow: false,
                            is_method: false,
                            source_span: (member_src_start, member_src_end),
                            preparsed: None,
                        },
                        is_static,
                        is_private,
                        kind,
                    });
                } else {
                    if !is_private && computed_key.is_none() {
                        if is_static && member_name == "prototype" {
                            return Err(EcmaError::SyntaxError(
                                "Classes may not have a static property named 'prototype'".into(),
                            ));
                        }
                        if member_name == "constructor" {
                            return Err(EcmaError::SyntaxError(
                                "Classes may not have a field named 'constructor'".into(),
                            ));
                        }
                    }
                    let init = if self.eat(&TokenKind::Eq) {
                        let saved = self.save_ctx();
                        self.allow_in = true;
                        self.in_async = false;
                        self.in_async_params = false;
                        self.in_static_block = false;
                        self.in_generator = false;
                        self.in_method = true;
                        self.in_derived_ctor = false;
                        self.in_function = false;
                        self.in_new_target = true;
                        self.loop_depth = 0;
                        self.switch_depth = 0;
                        self.active_labels.clear();
                        let f_res = self.parse_assign_expr();
                        self.restore_ctx(saved);
                        let expr = f_res?;
                        if expr_contains_arguments(&expr) {
                            return Err(EcmaError::SyntaxError(
                                "'arguments' is not allowed in class field initializer".into(),
                            ));
                        }
                        if expr_contains_super_call(&expr) {
                            return Err(EcmaError::SyntaxError(
                                "'super()' is not allowed in class field initializer".into(),
                            ));
                        }
                        Some(expr)
                    } else {
                        None
                    };
                    if !self.eat(&TokenKind::Semi)
                        && !matches!(self.peek(), TokenKind::RBrace | TokenKind::Eof)
                        && !self.has_newline_before_current()
                    {
                        return Err(EcmaError::SyntaxError(format!(
                            "Expected ';' or newline after class field, got {:?}",
                            self.peek()
                        )));
                    }
                    if is_static {
                        static_order.push(true);
                    }
                    fields.push(ClassField {
                        name: member_name,
                        computed_key,
                        init,
                        is_static,
                        is_private,
                    });
                }
            }
            self.expect(&TokenKind::RBrace)?;
            let class_src_end = self.last_tok_end_byte_pos();
            Ok(ClassDecl {
                name,
                super_class,
                methods,
                fields,
                static_blocks,
                static_order,
                source_span: (class_src_start, class_src_end),
            })
        })();
        self.restore_ctx(class_saved);
        res
    }

    fn parse_switch(&mut self) -> EcmaResult<Stmt> {
        self.advance();
        self.expect(&TokenKind::LParen)?;
        let discr = self.parse_expr()?;
        self.expect(&TokenKind::RParen)?;
        self.expect(&TokenKind::LBrace)?;
        let mut cases = Vec::new();
        let mut has_default = false;
        self.switch_depth += 1;
        let switch_res = (|| {
            while !matches!(self.peek(), TokenKind::RBrace | TokenKind::Eof) {
                let test = if self.eat(&TokenKind::Case) {
                    let expr = self.parse_expr()?;
                    self.expect(&TokenKind::Colon)?;
                    Some(expr)
                } else if self.eat(&TokenKind::Default) {
                    if has_default {
                        return Err(EcmaError::SyntaxError(
                            "More than one default clause in switch statement".into(),
                        ));
                    }
                    has_default = true;
                    self.expect(&TokenKind::Colon)?;
                    None
                } else {
                    return Err(EcmaError::SyntaxError(format!(
                        "Expected 'case' or 'default' in switch, got {:?}",
                        self.peek()
                    )));
                };
                let mut body = Vec::new();
                while !matches!(
                    self.peek(),
                    TokenKind::Case | TokenKind::Default | TokenKind::RBrace | TokenKind::Eof
                ) {
                    let stmt = self.parse_stmt()?;
                    if is_using_stmt(&stmt) {
                        return Err(EcmaError::SyntaxError(
                            "using declaration cannot appear directly in a switch case clause"
                                .into(),
                        ));
                    }
                    body.push(stmt);
                }
                cases.push(SwitchCase { test, body });
            }
            self.expect(&TokenKind::RBrace)?;
            Ok(())
        })();
        self.switch_depth -= 1;
        switch_res?;
        validate_switch_redeclarations(&cases, self.is_strict)?;
        Ok(Stmt::Switch(Box::new(SwitchStmt { discr, cases })))
    }

    fn parse_return(&mut self) -> EcmaResult<Stmt> {
        if !self.in_function {
            return Err(EcmaError::SyntaxError("Illegal return statement".into()));
        }
        self.advance();
        if matches!(
            self.peek(),
            TokenKind::Semi | TokenKind::RBrace | TokenKind::Eof
        ) || self.has_newline_before_current()
        {
            self.eat_semi()?;
            return Ok(Stmt::Return(None));
        }
        let expr = self.parse_expr()?;
        self.eat_semi()?;
        Ok(Stmt::Return(Some(expr)))
    }

    fn parse_throw(&mut self) -> EcmaResult<Stmt> {
        self.advance();
        if self.has_newline_before_current() {
            return Err(EcmaError::SyntaxError("Illegal newline after throw".into()));
        }
        let expr = self.parse_expr()?;
        self.eat_semi()?;
        Ok(Stmt::Throw(expr))
    }

    fn parse_if(&mut self) -> EcmaResult<Stmt> {
        self.advance();
        self.expect(&TokenKind::LParen)?;
        let cond = self.parse_expr()?;
        self.expect(&TokenKind::RParen)?;
        let then_branch = Box::new(self.parse_substatement(true)?);
        if is_labelled_function(&then_branch) {
            return Err(EcmaError::SyntaxError(
                "Function declaration cannot appear in a single-statement context".into(),
            ));
        }
        let else_branch = if self.eat(&TokenKind::Else) {
            let b = Box::new(self.parse_substatement(true)?);
            if is_labelled_function(&b) {
                return Err(EcmaError::SyntaxError(
                    "Function declaration cannot appear in a single-statement context".into(),
                ));
            }
            Some(b)
        } else {
            None
        };
        Ok(Stmt::If {
            cond,
            then_branch,
            else_branch,
        })
    }

    fn parse_while(&mut self) -> EcmaResult<Stmt> {
        self.advance();
        self.expect(&TokenKind::LParen)?;
        let cond = self.parse_expr()?;
        self.expect(&TokenKind::RParen)?;
        let body = self.parse_loop_body()?;
        Ok(Stmt::While { cond, body })
    }

    fn parse_do_while(&mut self) -> EcmaResult<Stmt> {
        self.advance();
        let body = self.parse_loop_body()?;
        self.expect(&TokenKind::While)?;
        self.expect(&TokenKind::LParen)?;
        let cond = self.parse_expr()?;
        self.expect(&TokenKind::RParen)?;
        self.eat(&TokenKind::Semi);
        Ok(Stmt::DoWhile { body, cond })
    }

    fn parse_for(&mut self) -> EcmaResult<Stmt> {
        self.advance();
        let is_await = self.eat(&TokenKind::Await);
        if is_await && !self.in_async {
            return Err(EcmaError::SyntaxError(
                "for await..of is only valid in async functions and the top level bodies of modules"
                    .into(),
            ));
        }
        self.expect(&TokenKind::LParen)?;
        if self.eat(&TokenKind::Semi) {
            return self.parse_for_tail(None);
        }
        let kind = if matches!(self.peek(), TokenKind::Let) && self.is_let_decl_ahead() {
            Some(VarKind::Let)
        } else if matches!(self.peek(), TokenKind::Const) {
            Some(VarKind::Const)
        } else if matches!(self.peek(), TokenKind::Var) {
            Some(VarKind::Var)
        } else if self.is_await_using_decl_ahead() {
            self.advance();
            Some(VarKind::AwaitUsing)
        } else if self.is_using_decl_ahead()
            && !(matches!(self.peek_at(1), TokenKind::Of)
                && matches!(self.peek_at(2), TokenKind::Of | TokenKind::In))
        {
            Some(VarKind::Using)
        } else {
            None
        };
        if let Some(var_kind) = kind {
            self.advance();
            let pattern = self.parse_pattern()?;
            if matches!(var_kind, VarKind::Let | VarKind::Const) {
                let mut bound = Vec::new();
                collect_pattern_bound_names(&pattern, &mut bound);
                if bound.iter().any(|n| n == "let") {
                    return Err(EcmaError::SyntaxError(
                        "'let' is disallowed as a lexically bound name".into(),
                    ));
                }
            } else if matches!(var_kind, VarKind::Using | VarKind::AwaitUsing) {
                match &pattern {
                    Pattern::Ident(name) if name == "let" => {
                        return Err(EcmaError::SyntaxError(
                            "'let' is disallowed as a lexically bound name".into(),
                        ));
                    }
                    Pattern::Ident(_) => {}
                    _ => {
                        return Err(EcmaError::SyntaxError(
                            "Destructuring binding pattern is not allowed in using declaration"
                                .into(),
                        ));
                    }
                }
            }
            self.validate_pattern_bindings(&pattern)?;
            if self.eat(&TokenKind::Of) {
                let iterable = self.parse_assign_expr()?;
                self.expect(&TokenKind::RParen)?;
                let body = self.parse_loop_body()?;
                check_for_head_lex_bindings(var_kind, &pattern, &body)?;
                return Ok(Stmt::ForOf(Box::new(ForOfStmt {
                    kind: Some(var_kind),
                    pattern,
                    iterable,
                    body,
                    is_await,
                })));
            }
            if self.eat(&TokenKind::In) {
                if matches!(var_kind, VarKind::Using | VarKind::AwaitUsing) {
                    return Err(EcmaError::SyntaxError(
                        "using declaration is not allowed in for-in loop".into(),
                    ));
                }
                let object = self.parse_expr()?;
                self.expect(&TokenKind::RParen)?;
                let body = self.parse_loop_body()?;
                check_for_head_lex_bindings(var_kind, &pattern, &body)?;
                return Ok(Stmt::ForIn(Box::new(ForInStmt {
                    kind: Some(var_kind),
                    pattern,
                    object,
                    body,
                })));
            }
            let mut decls = Vec::new();
            let first_init = if self.eat(&TokenKind::Eq) {
                Some(self.with_allow_in(false, |p| p.parse_assign_expr())?)
            } else if var_kind == VarKind::Const {
                return Err(EcmaError::SyntaxError(
                    "Missing initializer in const declaration".into(),
                ));
            } else if matches!(var_kind, VarKind::Using | VarKind::AwaitUsing) {
                return Err(EcmaError::SyntaxError(
                    "Missing initializer in using declaration".into(),
                ));
            } else {
                None
            };
            decls.push((pattern, first_init));
            while self.eat(&TokenKind::Comma) {
                let next_pat = self.parse_pattern()?;
                if matches!(var_kind, VarKind::Let | VarKind::Const) {
                    let mut bound = Vec::new();
                    collect_pattern_bound_names(&next_pat, &mut bound);
                    if bound.iter().any(|n| n == "let") {
                        return Err(EcmaError::SyntaxError(
                            "'let' is disallowed as a lexically bound name".into(),
                        ));
                    }
                } else if matches!(var_kind, VarKind::Using | VarKind::AwaitUsing) {
                    match &next_pat {
                        Pattern::Ident(name) if name == "let" => {
                            return Err(EcmaError::SyntaxError(
                                "'let' is disallowed as a lexically bound name".into(),
                            ));
                        }
                        Pattern::Ident(_) => {}
                        _ => {
                            return Err(EcmaError::SyntaxError(
                                "Destructuring binding pattern is not allowed in using declaration"
                                    .into(),
                            ));
                        }
                    }
                }
                self.validate_pattern_bindings(&next_pat)?;
                let next_init = if self.eat(&TokenKind::Eq) {
                    Some(self.with_allow_in(false, |p| p.parse_assign_expr())?)
                } else if var_kind == VarKind::Const {
                    return Err(EcmaError::SyntaxError(
                        "Missing initializer in const declaration".into(),
                    ));
                } else if matches!(var_kind, VarKind::Using | VarKind::AwaitUsing) {
                    return Err(EcmaError::SyntaxError(
                        "Missing initializer in using declaration".into(),
                    ));
                } else {
                    None
                };
                decls.push((next_pat, next_init));
            }
            self.expect(&TokenKind::Semi)?;
            return self.parse_for_tail(Some(ForInit::Vars(var_kind, decls)));
        }
        if let TokenKind::Ident(_) = self.peek()
            && matches!(self.peek_at(1), TokenKind::Of | TokenKind::In)
        {
            let name = self.expect_ident()?;
            if self.eat(&TokenKind::Of) {
                let iterable = self.parse_assign_expr()?;
                self.expect(&TokenKind::RParen)?;
                let body = self.parse_loop_body()?;
                return Ok(Stmt::ForOf(Box::new(ForOfStmt {
                    kind: None,
                    pattern: Pattern::Ident(name),
                    iterable,
                    body,
                    is_await,
                })));
            }
            self.expect(&TokenKind::In)?;
            let object = self.parse_expr()?;
            self.expect(&TokenKind::RParen)?;
            let body = self.parse_loop_body()?;
            return Ok(Stmt::ForIn(Box::new(ForInStmt {
                kind: None,
                pattern: Pattern::Ident(name),
                object,
                body,
            })));
        }
        let lhs_start_tok = self.pos;
        let lhs_start_byte = self.current_byte_pos();
        let lhs_start_is_async = matches!(self.peek(), TokenKind::Async);
        let lhs_start_is_lparen = matches!(self.peek(), TokenKind::LParen);
        let init_expr = self.with_allow_in(false, |p| p.parse_expr())?;
        let lhs_end_tok = self.pos;
        let lhs_end_byte = self.current_byte_pos();
        if self.eat(&TokenKind::Of) {
            if !is_await
                && matches!(&init_expr, Expr::Ident(name) if name == "async")
                && lhs_end_tok == lhs_start_tok + 1
                && lhs_start_is_async
            {
                return Err(EcmaError::SyntaxError(
                    "The left-hand side of a for-of loop may not start with 'async'".into(),
                ));
            }
            if matches!(&init_expr, Expr::Object(_) | Expr::Array(_)) && lhs_start_is_lparen {
                return Err(EcmaError::SyntaxError(
                    "Invalid left-hand side in for-of loop".into(),
                ));
            }
            self.validate_assign_target(&init_expr)?;
            if lhs_start_is_lparen || matches!(&init_expr, Expr::Object(_) | Expr::Array(_)) {
                self.check_lhs_rest_trailing_comma(lhs_start_byte, lhs_end_byte)?;
            }
            let iterable = self.parse_assign_expr()?;
            self.expect(&TokenKind::RParen)?;
            let body = *self.parse_loop_body()?;
            return Ok(Self::finish_for_of_lhs(init_expr, iterable, body, is_await));
        }
        if self.eat(&TokenKind::In) {
            self.validate_assign_target(&init_expr)?;
            if lhs_start_is_lparen || matches!(&init_expr, Expr::Object(_) | Expr::Array(_)) {
                self.check_lhs_rest_trailing_comma(lhs_start_byte, lhs_end_byte)?;
            }
            let object = self.parse_expr()?;
            self.expect(&TokenKind::RParen)?;
            let body = *self.parse_loop_body()?;
            return Ok(Self::finish_for_in_lhs(init_expr, object, body));
        }
        self.expect(&TokenKind::Semi)?;
        self.parse_for_tail(Some(ForInit::Expr(init_expr)))
    }

    fn finish_for_of_lhs(lhs: Expr, iterable: Expr, body: Stmt, is_await: bool) -> Stmt {
        if let Expr::Ident(name) = lhs {
            return Stmt::ForOf(Box::new(ForOfStmt {
                kind: None,
                pattern: Pattern::Ident(name),
                iterable,
                body: Box::new(body),
                is_await,
            }));
        }
        let tmp = "\0for_lhs".to_string();
        let assign = Stmt::Expr(Expr::Assign {
            op: AssignOp::Assign,
            target: Box::new(lhs),
            value: Box::new(Expr::Ident(tmp.clone())),
        });
        Stmt::ForOf(Box::new(ForOfStmt {
            kind: Some(VarKind::Const),
            pattern: Pattern::Ident(tmp),
            iterable,
            body: Box::new(Stmt::Block(vec![assign, body])),
            is_await,
        }))
    }

    fn finish_for_in_lhs(lhs: Expr, object: Expr, body: Stmt) -> Stmt {
        if let Expr::Ident(name) = lhs {
            return Stmt::ForIn(Box::new(ForInStmt {
                kind: None,
                pattern: Pattern::Ident(name),
                object,
                body: Box::new(body),
            }));
        }
        let tmp = "\0for_lhs".to_string();
        let assign = Stmt::Expr(Expr::Assign {
            op: AssignOp::Assign,
            target: Box::new(lhs),
            value: Box::new(Expr::Ident(tmp.clone())),
        });
        Stmt::ForIn(Box::new(ForInStmt {
            kind: Some(VarKind::Const),
            pattern: Pattern::Ident(tmp),
            object,
            body: Box::new(Stmt::Block(vec![assign, body])),
        }))
    }

    fn parse_for_tail(&mut self, init: Option<ForInit>) -> EcmaResult<Stmt> {
        let cond = if self.eat(&TokenKind::Semi) {
            None
        } else {
            let e = self.parse_expr()?;
            self.expect(&TokenKind::Semi)?;
            Some(e)
        };
        let update = if self.eat(&TokenKind::RParen) {
            None
        } else {
            let e = self.parse_expr()?;
            self.expect(&TokenKind::RParen)?;
            Some(e)
        };
        let body = self.parse_loop_body()?;
        if let Some(ForInit::Vars(var_kind, decls)) = &init
            && matches!(
                var_kind,
                VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing
            )
        {
            let mut head_names = Vec::new();
            for (pat, _) in decls {
                collect_pattern_bound_names(pat, &mut head_names);
            }
            check_lex_head_names_vs_body(&head_names, &body)?;
        }
        Ok(Stmt::For(Box::new(ForStmt {
            init,
            cond,
            update,
            body,
        })))
    }

    fn parse_try(&mut self) -> EcmaResult<Stmt> {
        self.advance();
        let block = self.parse_block()?;
        validate_block_redeclarations(&block, self.is_strict)?;
        let (catch_param, catch_body) = if self.eat(&TokenKind::Catch) {
            let param_pat = if self.eat(&TokenKind::LParen) {
                let p = self.parse_pattern()?;
                self.validate_pattern_bindings(&p)?;
                self.expect(&TokenKind::RParen)?;
                Some(p)
            } else {
                None
            };
            let body = self.parse_block()?;
            let (param, body) = match param_pat {
                Some(Pattern::Ident(name)) => {
                    validate_catch_param_redeclarations(std::slice::from_ref(&name), &body)?;
                    validate_block_redeclarations(&body, self.is_strict)?;
                    (Some(name), body)
                }
                Some(pat) => {
                    static NEXT_CATCH_ID: std::sync::atomic::AtomicUsize =
                        std::sync::atomic::AtomicUsize::new(0);
                    let mut pat_names = Vec::new();
                    collect_pattern_bound_names(&pat, &mut pat_names);
                    let mut seen = HashSet::new();
                    for name in &pat_names {
                        if !seen.insert(name.as_str()) {
                            return Err(EcmaError::SyntaxError(format!(
                                "Duplicate binding '{name}' in catch parameter"
                            )));
                        }
                    }
                    validate_catch_param_redeclarations(&pat_names, &body)?;
                    validate_block_redeclarations(&body, self.is_strict)?;
                    let id = NEXT_CATCH_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let temp_name = format!("__ecmar_catch_{id}");
                    let wrapped = vec![
                        Stmt::VarDecl {
                            kind: VarKind::Let,
                            pattern: pat,
                            init: Some(Box::new(Expr::Ident(temp_name.clone()))),
                        },
                        Stmt::Block(body),
                    ];
                    (Some(temp_name), wrapped)
                }
                None => {
                    validate_block_redeclarations(&body, self.is_strict)?;
                    (None, body)
                }
            };
            (param, Some(body))
        } else {
            (None, None)
        };
        let finally_body = if self.eat(&TokenKind::Finally) {
            let body = self.parse_block()?;
            validate_block_redeclarations(&body, self.is_strict)?;
            Some(body)
        } else {
            None
        };
        if catch_body.is_none() && finally_body.is_none() {
            return Err(EcmaError::SyntaxError(
                "Missing catch or finally after try".into(),
            ));
        }
        Ok(Stmt::Try(Box::new(TryStmt {
            block,
            catch_param,
            catch_body,
            finally_body,
        })))
    }

    fn parse_with(&mut self) -> EcmaResult<Stmt> {
        if self.is_strict {
            return Err(EcmaError::SyntaxError(
                "Strict mode code may not include a with statement".into(),
            ));
        }
        self.advance();
        self.expect(&TokenKind::LParen)?;
        let object = self.parse_expr()?;
        self.expect(&TokenKind::RParen)?;
        self.with_depth += 1;
        let body_res = self.parse_substatement(false);
        self.with_depth -= 1;
        let body = Box::new(body_res?);
        Ok(Stmt::With { object, body })
    }

    fn eat_contextual(&mut self, word: &str) -> bool {
        if self.is_unescaped_ident(0, word) {
            self.advance();
            true
        } else {
            false
        }
    }

    fn expect_contextual(&mut self, word: &str) -> EcmaResult<()> {
        if self.eat_contextual(word) {
            Ok(())
        } else {
            Err(EcmaError::SyntaxError(format!(
                "Expected '{word}', got {:?}",
                self.peek()
            )))
        }
    }

    fn expect_string_lit(&mut self) -> EcmaResult<String> {
        match self.advance() {
            TokenKind::String(s) => Ok(s.as_ref().to_owned()),
            other => Err(EcmaError::SyntaxError(format!(
                "Expected string literal, got {other:?}"
            ))),
        }
    }

    fn parse_import_attributes(&mut self) -> EcmaResult<Option<String>> {
        if !self.eat(&TokenKind::With) {
            return Ok(None);
        }
        self.expect(&TokenKind::LBrace)?;
        let mut import_type = None;
        let mut seen_keys = HashSet::new();
        while !matches!(self.peek(), TokenKind::RBrace | TokenKind::Eof) {
            let key = self.expect_property_name()?;
            if !seen_keys.insert(key.clone()) {
                return Err(EcmaError::SyntaxError(format!(
                    "Duplicate import attribute key '{key}'"
                )));
            }
            self.expect(&TokenKind::Colon)?;
            let val = self.expect_string_lit()?;
            if key == "type" {
                import_type = Some(val);
            }
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RBrace)?;
        Ok(import_type)
    }

    fn parse_import_decl(&mut self) -> EcmaResult<Stmt> {
        self.advance();
        if let TokenKind::String(source) = self.peek() {
            let source = source.as_ref().to_owned();
            self.advance();
            let import_type = self.parse_import_attributes()?;
            self.eat_semi()?;
            return Ok(Stmt::Import(Box::new(ImportDecl {
                default_binding: None,
                namespace_binding: None,
                named: Vec::new(),
                source,
                import_type,
                deferred: false,
                source_phase: false,
            })));
        }
        let mut deferred = false;
        let mut source_phase = false;
        let mut default_binding = None;
        let mut namespace_binding = None;
        let mut named = Vec::new();
        let is_source_from_default =
            self.is_unescaped_ident(1, "from") && matches!(self.peek_at(2), TokenKind::String(_));
        if self.is_unescaped_ident(0, "defer")
            && matches!(self.peek_at(1), TokenKind::Star)
            && !self.has_newline_before_at(1)
        {
            deferred = true;
            self.advance();
            self.parse_import_clause_tail(&mut namespace_binding, &mut named)?;
        } else if self.is_unescaped_ident(0, "source")
            && self.is_using_binding_start(1)
            && !is_source_from_default
        {
            source_phase = true;
            self.advance();
            let name = self.expect_ident()?;
            self.validate_binding_name(&name)?;
            default_binding = Some(name);
        } else if matches!(self.peek(), TokenKind::Ident(_)) {
            let name = self.expect_ident()?;
            self.validate_binding_name(&name)?;
            default_binding = Some(name);
            if self.eat(&TokenKind::Comma) {
                self.parse_import_clause_tail(&mut namespace_binding, &mut named)?;
            }
        } else {
            self.parse_import_clause_tail(&mut namespace_binding, &mut named)?;
        }
        self.expect_contextual("from")?;
        let source = self.expect_string_lit()?;
        let import_type = self.parse_import_attributes()?;
        self.eat_semi()?;
        Ok(Stmt::Import(Box::new(ImportDecl {
            default_binding,
            namespace_binding,
            named,
            source,
            import_type,
            deferred,
            source_phase,
        })))
    }

    fn expect_module_export_name(&mut self) -> EcmaResult<String> {
        if matches!(self.peek(), TokenKind::String(_)) && self.current_has_lone_surrogate() {
            return Err(EcmaError::SyntaxError(
                "Module export name must be well-formed Unicode".into(),
            ));
        }
        self.expect_property_name()
    }

    fn parse_import_clause_tail(
        &mut self,
        namespace_binding: &mut Option<String>,
        named: &mut Vec<ImportSpec>,
    ) -> EcmaResult<()> {
        if self.eat(&TokenKind::Star) {
            self.expect_contextual("as")?;
            let name = self.expect_ident()?;
            self.validate_binding_name(&name)?;
            *namespace_binding = Some(name);
            return Ok(());
        }
        self.expect(&TokenKind::LBrace)?;
        while !matches!(self.peek(), TokenKind::RBrace | TokenKind::Eof) {
            let imported = self.expect_module_export_name()?;
            let local = if self.eat_contextual("as") {
                self.expect_ident()?
            } else {
                imported.clone()
            };
            self.validate_binding_name(&local)?;
            named.push(ImportSpec { imported, local });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RBrace)?;
        Ok(())
    }

    fn parse_export_decl(&mut self) -> EcmaResult<Stmt> {
        self.advance();
        if self.eat(&TokenKind::Default) {
            let expr = if matches!(self.peek(), TokenKind::Function) {
                crate::ast::Expr::Function(Box::new(self.parse_func_decl(false, false)?))
            } else if matches!(self.peek(), TokenKind::Async)
                && matches!(self.peek_at(1), TokenKind::Function)
                && !self.has_newline_before_at(1)
            {
                self.advance();
                crate::ast::Expr::Function(Box::new(self.parse_func_decl(true, false)?))
            } else if matches!(self.peek(), TokenKind::Class) {
                crate::ast::Expr::Class(Box::new(self.parse_class_decl(false)?))
            } else {
                let e = self.parse_assign_expr()?;
                self.eat_semi()?;
                e
            };
            return Ok(Stmt::Export(Box::new(ExportDecl::Default(Box::new(expr)))));
        }
        if self.eat(&TokenKind::Star) {
            let namespace = if self.eat_contextual("as") {
                Some(self.expect_module_export_name()?)
            } else {
                None
            };
            self.expect_contextual("from")?;
            let source = self.expect_string_lit()?;
            let import_type = self.parse_import_attributes()?;
            self.eat_semi()?;
            return Ok(Stmt::Export(Box::new(ExportDecl::All {
                namespace,
                source,
                import_type,
            })));
        }
        if self.eat(&TokenKind::LBrace) {
            let mut specs = Vec::new();
            let mut local_was_string = false;
            while !matches!(self.peek(), TokenKind::RBrace | TokenKind::Eof) {
                if matches!(self.peek(), TokenKind::String(_)) {
                    local_was_string = true;
                }
                let local = self.expect_module_export_name()?;
                let exported = if self.eat_contextual("as") {
                    self.expect_module_export_name()?
                } else {
                    local.clone()
                };
                specs.push(ExportSpec { local, exported });
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            self.expect(&TokenKind::RBrace)?;
            let (source, import_type) = if self.eat_contextual("from") {
                let s = self.expect_string_lit()?;
                let ty = self.parse_import_attributes()?;
                (Some(s), ty)
            } else {
                (None, None)
            };
            if source.is_none() && local_was_string {
                return Err(EcmaError::SyntaxError(
                    "A string literal cannot be used as a local export binding".into(),
                ));
            }
            self.eat_semi()?;
            return Ok(Stmt::Export(Box::new(ExportDecl::Named {
                specs,
                source,
                import_type,
            })));
        }
        let decl = self.parse_stmt()?;
        Ok(Stmt::Export(Box::new(ExportDecl::Decl(Box::new(decl)))))
    }
}

fn is_simple_params(params: &[Param]) -> bool {
    params
        .iter()
        .all(|p| !p.is_rest && p.default.is_none() && matches!(p.pattern, Pattern::Ident(_)))
}

fn is_reserved_word(name: &str) -> bool {
    matches!(
        name,
        "break"
            | "case"
            | "catch"
            | "class"
            | "const"
            | "continue"
            | "debugger"
            | "default"
            | "delete"
            | "do"
            | "else"
            | "enum"
            | "export"
            | "extends"
            | "false"
            | "finally"
            | "for"
            | "function"
            | "if"
            | "import"
            | "in"
            | "instanceof"
            | "new"
            | "null"
            | "return"
            | "super"
            | "switch"
            | "this"
            | "throw"
            | "true"
            | "try"
            | "typeof"
            | "var"
            | "void"
            | "while"
            | "with"
    )
}

fn is_strict_mode_reserved_word(name: &str) -> bool {
    matches!(
        name,
        "implements"
            | "interface"
            | "let"
            | "package"
            | "private"
            | "protected"
            | "public"
            | "static"
            | "yield"
    )
}

fn validate_binding_name(
    name: &str,
    in_async: bool,
    in_generator: bool,
    is_module: bool,
    strict: bool,
) -> EcmaResult<()> {
    if is_reserved_word(name) {
        return Err(EcmaError::SyntaxError(format!(
            "Unexpected reserved word '{name}'"
        )));
    }
    if (in_async || is_module) && name == "await" {
        return Err(EcmaError::SyntaxError(
            "Identifier 'await' may not be used as a binding identifier in this context".into(),
        ));
    }
    if (in_generator || strict) && name == "yield" {
        return Err(EcmaError::SyntaxError(
            "Identifier 'yield' may not be used as a binding identifier in this context".into(),
        ));
    }
    if strict && (name == "eval" || name == "arguments") {
        return Err(EcmaError::SyntaxError(format!(
            "Unexpected '{name}' in strict mode"
        )));
    }
    if strict && is_strict_mode_reserved_word(name) {
        return Err(EcmaError::SyntaxError(format!(
            "Unexpected strict mode reserved word '{name}'"
        )));
    }
    Ok(())
}

fn is_labelled_function(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Labeled { body, .. } => {
            matches!(body.as_ref(), Stmt::Function(_)) || is_labelled_function(body)
        }
        _ => false,
    }
}

fn check_lex_head_names_vs_body(head_names: &[String], body: &Stmt) -> EcmaResult<()> {
    let mut seen = HashSet::new();
    for name in head_names {
        if !seen.insert(name.as_str()) {
            return Err(EcmaError::SyntaxError(format!(
                "Identifier '{name}' has already been declared"
            )));
        }
    }
    let mut var_names = Vec::new();
    collect_var_declared_names(body, &mut var_names);
    for v in &var_names {
        if seen.contains(v.as_str()) {
            return Err(EcmaError::SyntaxError(format!(
                "Identifier '{v}' has already been declared"
            )));
        }
    }
    Ok(())
}

fn is_using_stmt(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::VarDecl {
            kind: VarKind::Using | VarKind::AwaitUsing,
            ..
        } => true,
        Stmt::VarDeclList(decls) => decls.iter().any(is_using_stmt),
        _ => false,
    }
}

fn check_for_head_lex_bindings(
    var_kind: VarKind,
    pattern: &Pattern,
    body: &Stmt,
) -> EcmaResult<()> {
    if !matches!(
        var_kind,
        VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing
    ) {
        return Ok(());
    }
    let mut head_names = Vec::new();
    collect_pattern_bound_names(pattern, &mut head_names);
    check_lex_head_names_vs_body(&head_names, body)
}

fn collect_pattern_bound_names(pat: &Pattern, out: &mut Vec<String>) {
    match pat {
        Pattern::Ident(name) => out.push(name.clone()),
        Pattern::Array(elems) => {
            for elem in elems {
                if let Some(p) = &elem.pattern {
                    collect_pattern_bound_names(p, out);
                }
            }
        }
        Pattern::Object(props) => {
            for prop in props {
                match prop {
                    ObjectPatProp::Key { pattern, .. } => {
                        collect_pattern_bound_names(pattern, out);
                    }
                    ObjectPatProp::Rest(name) => out.push(name.clone()),
                }
            }
        }
    }
}

fn collect_stmt_bound_names(stmt: &Stmt, out: &mut Vec<String>) {
    match stmt {
        Stmt::Function(f) => {
            if let Some(name) = &f.name {
                out.push(name.clone());
            }
        }
        Stmt::Class(c) => {
            if let Some(name) = &c.name {
                out.push(name.clone());
            }
        }
        Stmt::VarDecl { pattern, .. } => collect_pattern_bound_names(pattern, out),
        Stmt::VarDeclList(stmts) => {
            for s in stmts {
                collect_stmt_bound_names(s, out);
            }
        }
        _ => {}
    }
}

fn collect_top_level_lex_names(stmt: &Stmt, out: &mut Vec<String>) {
    match stmt {
        Stmt::VarDecl {
            kind: VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing,
            pattern,
            ..
        } => collect_pattern_bound_names(pattern, out),
        Stmt::VarDeclList(decls) => {
            for decl in decls {
                collect_top_level_lex_names(decl, out);
            }
        }
        Stmt::Class(c) => {
            if let Some(name) = &c.name {
                out.push(name.clone());
            }
        }
        _ => {}
    }
}

fn add_strict_lexical(
    name: String,
    strict_lexical: &mut HashSet<String>,
    plain_funcs: &HashSet<String>,
) -> EcmaResult<()> {
    if !strict_lexical.insert(name.clone()) || plain_funcs.contains(&name) {
        return Err(EcmaError::SyntaxError(format!(
            "Identifier '{name}' has already been declared"
        )));
    }
    Ok(())
}

fn collect_lexical_names(
    stmt: &Stmt,
    strict: bool,
    strict_lexical: &mut HashSet<String>,
    plain_funcs: &mut HashSet<String>,
    buf: &mut Vec<String>,
) -> EcmaResult<()> {
    match stmt {
        Stmt::VarDecl {
            kind: VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing,
            pattern,
            ..
        } => {
            buf.clear();
            collect_pattern_bound_names(pattern, buf);
            for name in buf.drain(..) {
                add_strict_lexical(name, strict_lexical, plain_funcs)?;
            }
        }
        Stmt::VarDeclList(decls) => {
            for decl in decls {
                collect_lexical_names(decl, strict, strict_lexical, plain_funcs, buf)?;
            }
        }
        Stmt::Class(c) => {
            if let Some(name) = &c.name {
                add_strict_lexical(name.clone(), strict_lexical, plain_funcs)?;
            }
        }
        Stmt::Function(f) => {
            if let Some(name) = &f.name {
                if strict || f.is_async || f.is_generator {
                    add_strict_lexical(name.clone(), strict_lexical, plain_funcs)?;
                } else {
                    if strict_lexical.contains(name) {
                        return Err(EcmaError::SyntaxError(format!(
                            "Identifier '{name}' has already been declared"
                        )));
                    }
                    plain_funcs.insert(name.clone());
                }
            }
        }
        _ => {}
    }
    Ok(())
}

fn collect_var_declared_names(stmt: &Stmt, out: &mut Vec<String>) {
    match stmt {
        Stmt::VarDecl {
            kind: VarKind::Var,
            pattern,
            ..
        } => collect_pattern_bound_names(pattern, out),
        Stmt::VarDeclList(decls) => {
            for d in decls {
                collect_var_declared_names(d, out);
            }
        }
        Stmt::Block(stmts) => {
            for s in stmts {
                collect_var_declared_names(s, out);
            }
        }
        Stmt::If {
            then_branch,
            else_branch,
            ..
        } => {
            collect_var_declared_names(then_branch, out);
            if let Some(b) = else_branch {
                collect_var_declared_names(b, out);
            }
        }
        Stmt::While { body, .. }
        | Stmt::DoWhile { body, .. }
        | Stmt::With { body, .. }
        | Stmt::Labeled { body, .. } => collect_var_declared_names(body, out),
        Stmt::For(f) => {
            if let Some(ForInit::Vars(VarKind::Var, decls)) = &f.init {
                for (pat, _) in decls {
                    collect_pattern_bound_names(pat, out);
                }
            }
            collect_var_declared_names(&f.body, out);
        }
        Stmt::ForIn(fi) => {
            if matches!(fi.kind, Some(VarKind::Var)) {
                collect_pattern_bound_names(&fi.pattern, out);
            }
            collect_var_declared_names(&fi.body, out);
        }
        Stmt::ForOf(fo) => {
            if matches!(fo.kind, Some(VarKind::Var)) {
                collect_pattern_bound_names(&fo.pattern, out);
            }
            collect_var_declared_names(&fo.body, out);
        }
        Stmt::Switch(sw) => {
            for case in &sw.cases {
                for s in &case.body {
                    collect_var_declared_names(s, out);
                }
            }
        }
        Stmt::Try(t) => {
            for s in &t.block {
                collect_var_declared_names(s, out);
            }
            if let Some(b) = &t.catch_body {
                for s in b {
                    collect_var_declared_names(s, out);
                }
            }
            if let Some(b) = &t.finally_body {
                for s in b {
                    collect_var_declared_names(s, out);
                }
            }
        }
        _ => {}
    }
}

fn validate_catch_param_redeclarations(param_names: &[String], body: &[Stmt]) -> EcmaResult<()> {
    let mut lex_names = Vec::new();
    for stmt in body {
        match stmt {
            Stmt::VarDecl {
                kind: VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing,
                pattern,
                ..
            } => collect_pattern_bound_names(pattern, &mut lex_names),
            Stmt::VarDeclList(decls) => {
                for decl in decls {
                    if let Stmt::VarDecl {
                        kind: VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing,
                        pattern,
                        ..
                    } = decl
                    {
                        collect_pattern_bound_names(pattern, &mut lex_names);
                    }
                }
            }
            Stmt::Class(class) => {
                if let Some(name) = &class.name {
                    lex_names.push(name.clone());
                }
            }
            Stmt::Function(func) => {
                if let Some(name) = &func.name {
                    lex_names.push(name.clone());
                }
            }
            _ => {}
        }
    }
    if lex_names.len() <= 16 {
        for name in param_names {
            if lex_names.contains(name) {
                return Err(EcmaError::SyntaxError(format!(
                    "Identifier '{name}' has already been declared"
                )));
            }
        }
    } else {
        let lex_set: FxHashSet<&str> = lex_names.iter().map(String::as_str).collect();
        for name in param_names {
            if lex_set.contains(name.as_str()) {
                return Err(EcmaError::SyntaxError(format!(
                    "Identifier '{name}' has already been declared"
                )));
            }
        }
    }
    Ok(())
}

fn validate_script_redeclarations(stmts: &[Stmt]) -> EcmaResult<()> {
    let mut lex_names = HashSet::new();
    let mut buf = Vec::new();
    for stmt in stmts {
        buf.clear();
        collect_top_level_lex_names(stmt, &mut buf);
        for name in buf.drain(..) {
            if !lex_names.insert(name.clone()) {
                return Err(EcmaError::SyntaxError(format!(
                    "Identifier '{name}' has already been declared"
                )));
            }
        }
    }
    if lex_names.is_empty() {
        return Ok(());
    }
    let mut var_names = Vec::new();
    for stmt in stmts {
        if let Stmt::Function(f) = stmt
            && let Some(name) = &f.name
            && lex_names.contains(name)
        {
            return Err(EcmaError::SyntaxError(format!(
                "Identifier '{name}' has already been declared"
            )));
        }
        collect_var_declared_names(stmt, &mut var_names);
    }
    for name in var_names {
        if lex_names.contains(&name) {
            return Err(EcmaError::SyntaxError(format!(
                "Identifier '{name}' has already been declared"
            )));
        }
    }
    Ok(())
}

fn validate_block_redeclarations(stmts: &[Stmt], strict: bool) -> EcmaResult<()> {
    validate_redeclarations(stmts.iter(), strict)
}

fn validate_switch_redeclarations(cases: &[SwitchCase], strict: bool) -> EcmaResult<()> {
    validate_redeclarations(cases.iter().flat_map(|c| c.body.iter()), strict)
}

fn validate_redeclarations<'a, I>(stmts: I, strict: bool) -> EcmaResult<()>
where
    I: Iterator<Item = &'a Stmt> + Clone,
{
    let mut strict_lexical = HashSet::new();
    let mut plain_funcs = HashSet::new();
    let mut buf = Vec::new();
    for stmt in stmts.clone() {
        collect_lexical_names(
            stmt,
            strict,
            &mut strict_lexical,
            &mut plain_funcs,
            &mut buf,
        )?;
    }
    if strict_lexical.is_empty() && plain_funcs.is_empty() {
        return Ok(());
    }
    let mut var_names = Vec::new();
    for stmt in stmts {
        collect_var_declared_names(stmt, &mut var_names);
    }
    for name in var_names {
        if strict_lexical.contains(&name) || plain_funcs.contains(&name) {
            return Err(EcmaError::SyntaxError(format!(
                "Identifier '{name}' has already been declared"
            )));
        }
    }
    Ok(())
}

fn validate_module_exports(body: &[Stmt]) -> EcmaResult<()> {
    let mut exported = HashSet::new();
    let mut add_export = |name: String| -> EcmaResult<()> {
        if !exported.insert(name.clone()) {
            return Err(EcmaError::SyntaxError(format!("Duplicate export '{name}'")));
        }
        Ok(())
    };
    let mut lex_names = HashSet::new();
    let mut plain_funcs = HashSet::new();
    let mut var_names = Vec::new();
    let mut buf = Vec::new();
    let mut local_export_refs = Vec::new();

    for stmt in body {
        match stmt {
            Stmt::Import(imp) => {
                if let Some(def) = &imp.default_binding {
                    add_strict_lexical(def.clone(), &mut lex_names, &plain_funcs)?;
                }
                if let Some(ns) = &imp.namespace_binding {
                    add_strict_lexical(ns.clone(), &mut lex_names, &plain_funcs)?;
                }
                for spec in &imp.named {
                    add_strict_lexical(spec.local.clone(), &mut lex_names, &plain_funcs)?;
                }
            }
            Stmt::Export(decl) => match decl.as_ref() {
                ExportDecl::Default(expr) => {
                    add_export("default".into())?;
                    match expr.as_ref() {
                        Expr::Function(f) => {
                            if let Some(name) = &f.name {
                                add_strict_lexical(name.clone(), &mut lex_names, &plain_funcs)?;
                            }
                        }
                        Expr::Class(c) => {
                            if let Some(name) = &c.name {
                                add_strict_lexical(name.clone(), &mut lex_names, &plain_funcs)?;
                            }
                        }
                        _ => {}
                    }
                }
                ExportDecl::All {
                    namespace: Some(ns),
                    ..
                } => add_export(ns.clone())?,
                ExportDecl::All {
                    namespace: None, ..
                } => {}
                ExportDecl::Named { specs, source, .. } => {
                    for spec in specs {
                        add_export(spec.exported.clone())?;
                        if source.is_none() {
                            local_export_refs.push(spec.local.as_str());
                        }
                    }
                }
                ExportDecl::Decl(inner) => {
                    collect_lexical_names(inner, true, &mut lex_names, &mut plain_funcs, &mut buf)?;
                    collect_var_declared_names(inner, &mut var_names);
                    let mut names = Vec::new();
                    collect_stmt_bound_names(inner, &mut names);
                    for name in names {
                        add_export(name)?;
                    }
                }
            },
            other => {
                collect_lexical_names(other, true, &mut lex_names, &mut plain_funcs, &mut buf)?;
                collect_var_declared_names(other, &mut var_names);
            }
        }
    }

    let mut var_set = HashSet::new();
    for name in var_names {
        if lex_names.contains(&name) {
            return Err(EcmaError::SyntaxError(format!(
                "Identifier '{name}' has already been declared"
            )));
        }
        var_set.insert(name);
    }

    for local in local_export_refs {
        if !lex_names.contains(local) && !var_set.contains(local) {
            return Err(EcmaError::SyntaxError(format!(
                "Export '{local}' is not defined"
            )));
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum InitCheck {
    Arguments,
    SuperCall,
    AwaitExpr,
    YieldExpr,
}

fn expr_contains_arguments(expr: &Expr) -> bool {
    expr_contains(expr, InitCheck::Arguments)
}

fn expr_contains_super_call(expr: &Expr) -> bool {
    expr_contains(expr, InitCheck::SuperCall)
}

fn expr_contains_await(expr: &Expr) -> bool {
    expr_contains(expr, InitCheck::AwaitExpr)
}

fn expr_contains_yield(expr: &Expr) -> bool {
    expr_contains(expr, InitCheck::YieldExpr)
}

fn pat_contains(pat: &Pattern, check: InitCheck) -> bool {
    match pat {
        Pattern::Ident(_) => false,
        Pattern::Array(elems) => elems.iter().any(|e| {
            e.pattern.as_ref().is_some_and(|p| pat_contains(p, check))
                || e.default.as_ref().is_some_and(|d| expr_contains(d, check))
        }),
        Pattern::Object(props) => props.iter().any(|prop| match prop {
            ObjectPatProp::Key {
                key,
                computed,
                pattern,
                default,
            } => {
                (*computed && expr_contains(key, check))
                    || pat_contains(pattern, check)
                    || default.as_ref().is_some_and(|d| expr_contains(d, check))
            }
            ObjectPatProp::Rest(_) => false,
        }),
    }
}

fn call_args_contain(args: &[CallArg], check: InitCheck) -> bool {
    args.iter().any(|arg| match arg {
        CallArg::Value(e) | CallArg::Spread(e) => expr_contains(e, check),
    })
}

fn expr_contains(expr: &Expr, check: InitCheck) -> bool {
    expr.any_along_spine(|node| node_contains(node, check))
}

fn node_contains(expr: &Expr, check: InitCheck) -> bool {
    match expr {
        Expr::Ident(name) => matches!(check, InitCheck::Arguments) && name == "arguments",
        Expr::Array(elems) => elems.iter().any(|e| match e {
            ArrayElem::Value(v) | ArrayElem::Spread(v) => expr_contains(v, check),
            ArrayElem::Hole => false,
        }),
        Expr::Object(props) => props.iter().any(|prop| match prop {
            ObjectProp::KeyValue {
                key,
                value,
                computed,
                ..
            } => (*computed && expr_contains(key, check)) || expr_contains(value, check),
            ObjectProp::Accessor { key, computed, .. } => *computed && expr_contains(key, check),
            ObjectProp::Spread(e) => expr_contains(e, check),
        }),
        Expr::Template(tpl) => tpl.exprs.iter().any(|e| expr_contains(e, check)),
        Expr::Function(f) if f.is_arrow => {
            let in_params = f.params.iter().any(|p| {
                pat_contains(&p.pattern, check)
                    || p.default.as_ref().is_some_and(|d| expr_contains(d, check))
            });
            if matches!(check, InitCheck::AwaitExpr | InitCheck::YieldExpr) {
                in_params
            } else {
                in_params || f.body.iter().any(|s| stmt_contains(s, check))
            }
        }
        Expr::Class(c) => class_contains(c, check),
        Expr::Await(arg) => matches!(check, InitCheck::AwaitExpr) || expr_contains(arg, check),
        Expr::Unary { arg, .. }
        | Expr::Update { target: arg, .. }
        | Expr::DynamicImport { spec: arg, .. } => expr_contains(arg, check),
        Expr::Yield { arg, .. } => {
            matches!(check, InitCheck::YieldExpr)
                || arg.as_ref().is_some_and(|a| expr_contains(a, check))
        }
        // Chain children are visited by the caller.
        Expr::Binary { right, .. } => expr_contains(right, check),
        Expr::Index { index, .. } => expr_contains(index, check),
        Expr::Assign { target, value, .. } => {
            expr_contains(target, check) || expr_contains(value, check)
        }
        Expr::HasPrivate { object, .. } => expr_contains(object, check),
        Expr::Conditional {
            cond,
            then_expr,
            else_expr,
        } => {
            expr_contains(cond, check)
                || expr_contains(then_expr, check)
                || expr_contains(else_expr, check)
        }
        Expr::Call { callee, args, .. } => {
            (matches!(check, InitCheck::SuperCall) && matches!(callee.as_ref(), Expr::Super))
                || call_args_contain(args, check)
        }
        Expr::New { args, .. } => call_args_contain(args, check),
        Expr::Sequence(exprs) => exprs.iter().any(|e| expr_contains(e, check)),
        _ => false,
    }
}

fn class_contains(c: &ClassDecl, check: InitCheck) -> bool {
    c.super_class
        .as_ref()
        .is_some_and(|sc| expr_contains(sc, check))
        || c.methods.iter().any(|m| {
            m.computed_key
                .as_ref()
                .is_some_and(|k| expr_contains(k, check))
        })
        || c.fields.iter().any(|f| {
            f.computed_key
                .as_ref()
                .is_some_and(|k| expr_contains(k, check))
        })
}

fn stmt_contains(stmt: &Stmt, check: InitCheck) -> bool {
    match stmt {
        Stmt::Expr(e) | Stmt::Throw(e) => expr_contains(e, check),
        Stmt::Return(e) => e.as_ref().is_some_and(|e| expr_contains(e, check)),
        Stmt::Block(stmts) | Stmt::VarDeclList(stmts) => {
            stmts.iter().any(|s| stmt_contains(s, check))
        }
        Stmt::VarDecl { pattern, init, .. } => {
            pat_contains(pattern, check) || init.as_deref().is_some_and(|i| expr_contains(i, check))
        }
        Stmt::Class(c) => class_contains(c, check),
        Stmt::Labeled { body, .. } => stmt_contains(body, check),
        Stmt::Switch(sw) => {
            expr_contains(&sw.discr, check)
                || sw.cases.iter().any(|c| {
                    c.test.as_ref().is_some_and(|t| expr_contains(t, check))
                        || c.body.iter().any(|s| stmt_contains(s, check))
                })
        }
        Stmt::If {
            cond,
            then_branch,
            else_branch,
        } => {
            expr_contains(cond, check)
                || stmt_contains(then_branch, check)
                || else_branch
                    .as_ref()
                    .is_some_and(|b| stmt_contains(b, check))
        }
        Stmt::While { cond, body } | Stmt::DoWhile { body, cond } => {
            expr_contains(cond, check) || stmt_contains(body, check)
        }
        Stmt::For(f) => {
            f.init.as_ref().is_some_and(|i| match i {
                ForInit::Expr(e) => expr_contains(e, check),
                ForInit::Vars(_, vars) => vars.iter().any(|(p, init)| {
                    pat_contains(p, check) || init.as_ref().is_some_and(|e| expr_contains(e, check))
                }),
            }) || f.cond.as_ref().is_some_and(|e| expr_contains(e, check))
                || f.update.as_ref().is_some_and(|e| expr_contains(e, check))
                || stmt_contains(&f.body, check)
        }
        Stmt::ForOf(fo) => {
            pat_contains(&fo.pattern, check)
                || expr_contains(&fo.iterable, check)
                || stmt_contains(&fo.body, check)
        }
        Stmt::ForIn(fi) => {
            pat_contains(&fi.pattern, check)
                || expr_contains(&fi.object, check)
                || stmt_contains(&fi.body, check)
        }
        Stmt::Try(t) => {
            t.block.iter().any(|s| stmt_contains(s, check))
                || t.catch_body
                    .as_ref()
                    .is_some_and(|b| b.iter().any(|s| stmt_contains(s, check)))
                || t.finally_body
                    .as_ref()
                    .is_some_and(|b| b.iter().any(|s| stmt_contains(s, check)))
        }
        Stmt::With { object, body } => expr_contains(object, check) || stmt_contains(body, check),
        _ => false,
    }
}

fn check_private_name_in_scope(name: &str, scopes: &[HashSet<&str>]) -> EcmaResult<()> {
    if scopes.iter().any(|s| s.contains(name)) {
        Ok(())
    } else {
        Err(EcmaError::SyntaxError(format!(
            "Private field '{name}' must be declared in an enclosing class"
        )))
    }
}

fn validate_private_names_stmts<'a>(
    stmts: &'a [Stmt],
    scopes: &mut Vec<HashSet<&'a str>>,
) -> EcmaResult<()> {
    for stmt in stmts {
        validate_private_names_stmt(stmt, scopes)?;
    }
    Ok(())
}

fn validate_private_names_stmt<'a>(
    stmt: &'a Stmt,
    scopes: &mut Vec<HashSet<&'a str>>,
) -> EcmaResult<()> {
    match stmt {
        Stmt::Empty | Stmt::Break(_) | Stmt::Continue(_) | Stmt::Import(_) => Ok(()),
        Stmt::Expr(e) | Stmt::Throw(e) => validate_private_names_expr(e, scopes),
        Stmt::Return(e) => {
            if let Some(expr) = e {
                validate_private_names_expr(expr, scopes)?;
            }
            Ok(())
        }
        Stmt::Block(stmts) | Stmt::VarDeclList(stmts) => {
            validate_private_names_stmts(stmts, scopes)
        }
        Stmt::VarDecl { pattern, init, .. } => {
            validate_private_names_pat(pattern, scopes)?;
            if let Some(expr) = init {
                validate_private_names_expr(expr, scopes)?;
            }
            Ok(())
        }
        Stmt::Function(f) => validate_private_names_func(f, scopes),
        Stmt::Class(c) => validate_private_names_class(c, scopes),
        Stmt::Labeled { body, .. } => validate_private_names_stmt(body, scopes),
        Stmt::Switch(sw) => {
            validate_private_names_expr(&sw.discr, scopes)?;
            for case in &sw.cases {
                if let Some(test) = &case.test {
                    validate_private_names_expr(test, scopes)?;
                }
                validate_private_names_stmts(&case.body, scopes)?;
            }
            Ok(())
        }
        Stmt::If {
            cond,
            then_branch,
            else_branch,
        } => {
            validate_private_names_expr(cond, scopes)?;
            validate_private_names_stmt(then_branch, scopes)?;
            if let Some(b) = else_branch {
                validate_private_names_stmt(b, scopes)?;
            }
            Ok(())
        }
        Stmt::While { cond, body } | Stmt::DoWhile { body, cond } => {
            validate_private_names_expr(cond, scopes)?;
            validate_private_names_stmt(body, scopes)
        }
        Stmt::For(f) => {
            if let Some(i) = &f.init {
                match i {
                    ForInit::Expr(e) => validate_private_names_expr(e, scopes)?,
                    ForInit::Vars(_, vars) => {
                        for (p, init_e) in vars {
                            validate_private_names_pat(p, scopes)?;
                            if let Some(e) = init_e {
                                validate_private_names_expr(e, scopes)?;
                            }
                        }
                    }
                }
            }
            if let Some(e) = &f.cond {
                validate_private_names_expr(e, scopes)?;
            }
            if let Some(e) = &f.update {
                validate_private_names_expr(e, scopes)?;
            }
            validate_private_names_stmt(&f.body, scopes)
        }
        Stmt::ForOf(fo) => {
            validate_private_names_pat(&fo.pattern, scopes)?;
            validate_private_names_expr(&fo.iterable, scopes)?;
            validate_private_names_stmt(&fo.body, scopes)
        }
        Stmt::ForIn(fi) => {
            validate_private_names_pat(&fi.pattern, scopes)?;
            validate_private_names_expr(&fi.object, scopes)?;
            validate_private_names_stmt(&fi.body, scopes)
        }
        Stmt::Try(t) => {
            validate_private_names_stmts(&t.block, scopes)?;
            if let Some(b) = &t.catch_body {
                validate_private_names_stmts(b, scopes)?;
            }
            if let Some(b) = &t.finally_body {
                validate_private_names_stmts(b, scopes)?;
            }
            Ok(())
        }
        Stmt::With { object, body } => {
            validate_private_names_expr(object, scopes)?;
            validate_private_names_stmt(body, scopes)
        }
        Stmt::Export(exp) => match exp.as_ref() {
            ExportDecl::Decl(inner) => validate_private_names_stmt(inner, scopes),
            _ => Ok(()),
        },
    }
}

fn validate_private_names_func<'a>(
    f: &'a FuncDecl,
    scopes: &mut Vec<HashSet<&'a str>>,
) -> EcmaResult<()> {
    for p in f.params.iter() {
        validate_private_names_pat(&p.pattern, scopes)?;
        if let Some(d) = &p.default {
            validate_private_names_expr(d, scopes)?;
        }
    }
    validate_private_names_stmts(&f.body, scopes)
}

fn validate_private_names_class<'a>(
    c: &'a ClassDecl,
    scopes: &mut Vec<HashSet<&'a str>>,
) -> EcmaResult<()> {
    if let Some(sc) = &c.super_class {
        validate_private_names_expr(sc, scopes)?;
    }
    let mut own: HashSet<&'a str> = HashSet::new();
    for m in &c.methods {
        if m.is_private {
            own.insert(m.name.as_str());
        }
    }
    for f in &c.fields {
        if f.is_private {
            own.insert(f.name.as_str());
        }
    }
    scopes.push(own);
    let res = (|| {
        for m in &c.methods {
            if let Some(k) = &m.computed_key {
                validate_private_names_expr(k, scopes)?;
            }
            validate_private_names_func(&m.func, scopes)?;
        }
        for f in &c.fields {
            if let Some(k) = &f.computed_key {
                validate_private_names_expr(k, scopes)?;
            }
            if let Some(init) = &f.init {
                validate_private_names_expr(init, scopes)?;
            }
        }
        for block in &c.static_blocks {
            validate_private_names_stmts(block, scopes)?;
        }
        Ok(())
    })();
    scopes.pop();
    res
}

fn validate_private_names_pat<'a>(
    pat: &'a Pattern,
    scopes: &mut Vec<HashSet<&'a str>>,
) -> EcmaResult<()> {
    match pat {
        Pattern::Ident(_) => Ok(()),
        Pattern::Array(elems) => {
            for elem in elems {
                if let Some(p) = &elem.pattern {
                    validate_private_names_pat(p, scopes)?;
                }
                if let Some(d) = &elem.default {
                    validate_private_names_expr(d, scopes)?;
                }
            }
            Ok(())
        }
        Pattern::Object(props) => {
            for prop in props {
                if let ObjectPatProp::Key {
                    key,
                    computed,
                    pattern,
                    default,
                } = prop
                {
                    if *computed {
                        validate_private_names_expr(key, scopes)?;
                    }
                    validate_private_names_pat(pattern, scopes)?;
                    if let Some(d) = default {
                        validate_private_names_expr(d, scopes)?;
                    }
                }
            }
            Ok(())
        }
    }
}

fn validate_private_names_expr<'a>(
    expr: &'a Expr,
    scopes: &mut Vec<HashSet<&'a str>>,
) -> EcmaResult<()> {
    let mut result = Ok(());
    expr.all_along_spine(|node| {
        result = validate_private_names_node(node, scopes);
        result.is_ok()
    });
    result
}

fn validate_private_names_node<'a>(
    expr: &'a Expr,
    scopes: &mut Vec<HashSet<&'a str>>,
) -> EcmaResult<()> {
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
        | Expr::ImportMeta => Ok(()),
        Expr::Array(elems) => {
            for elem in elems {
                if let ArrayElem::Value(e) | ArrayElem::Spread(e) = elem {
                    validate_private_names_expr(e, scopes)?;
                }
            }
            Ok(())
        }
        Expr::Object(props) => {
            for prop in props {
                match prop {
                    ObjectProp::KeyValue {
                        key,
                        value,
                        computed,
                        ..
                    } => {
                        if *computed {
                            validate_private_names_expr(key, scopes)?;
                        }
                        validate_private_names_expr(value, scopes)?;
                    }
                    ObjectProp::Accessor {
                        key,
                        computed,
                        func,
                        ..
                    } => {
                        if *computed {
                            validate_private_names_expr(key, scopes)?;
                        }
                        validate_private_names_func(func, scopes)?;
                    }
                    ObjectProp::Spread(e) => validate_private_names_expr(e, scopes)?,
                }
            }
            Ok(())
        }
        Expr::Template(tpl) => {
            for e in &tpl.exprs {
                validate_private_names_expr(e, scopes)?;
            }
            Ok(())
        }
        Expr::Sequence(exprs) => {
            for e in exprs {
                validate_private_names_expr(e, scopes)?;
            }
            Ok(())
        }
        Expr::Function(f) => validate_private_names_func(f, scopes),
        Expr::Class(c) => validate_private_names_class(c, scopes),
        Expr::Unary { arg, .. }
        | Expr::Update { target: arg, .. }
        | Expr::Await(arg)
        | Expr::DynamicImport { spec: arg, .. } => validate_private_names_expr(arg, scopes),
        Expr::Yield { arg, .. } => {
            if let Some(a) = arg {
                validate_private_names_expr(a, scopes)?;
            }
            Ok(())
        }
        // Chain children are visited by the caller.
        Expr::Binary { right, .. } => validate_private_names_expr(right, scopes),
        Expr::Index { index, .. } => validate_private_names_expr(index, scopes),
        Expr::Assign { target, value, .. } => {
            validate_private_names_expr(target, scopes)?;
            validate_private_names_expr(value, scopes)
        }
        Expr::HasPrivate { name, object } => {
            validate_private_names_expr(object, scopes)?;
            check_private_name_in_scope(name, scopes)
        }
        Expr::OptionalChain(_) => Ok(()),
        Expr::Member { property, .. } => {
            if property.starts_with('#') {
                check_private_name_in_scope(property, scopes)?;
            }
            Ok(())
        }
        Expr::Conditional {
            cond,
            then_expr,
            else_expr,
        } => {
            validate_private_names_expr(cond, scopes)?;
            validate_private_names_expr(then_expr, scopes)?;
            validate_private_names_expr(else_expr, scopes)
        }
        Expr::Call { args, .. } | Expr::New { args, .. } => {
            for a in args {
                match a {
                    CallArg::Value(e) | CallArg::Spread(e) => {
                        validate_private_names_expr(e, scopes)?;
                    }
                }
            }
            Ok(())
        }
    }
}

/// Returns `true` if `name` is a strict-mode reserved identifier disallowed as a binding or reference.
#[inline]
fn is_strict_reserved_ident(name: &str) -> bool {
    matches!(
        name,
        "implements"
            | "interface"
            | "let"
            | "package"
            | "private"
            | "protected"
            | "public"
            | "static"
            | "yield"
    )
}

/// Maximum nesting depth permitted inside the fast preparser before falling back to full parsing.
const MAX_PREPARSE_DEPTH: u32 = 64;
const PREPARSE_INLINE_STRS: usize = 16;
const PREPARSE_INLINE_LEX: usize = 8;

/// Saved lexer snapshot for zero-allocation preparser rollback.
enum SavedLexer<'a> {
    Checkpoint(crate::lexer::LexerCheckpoint),
    Cloned(Lexer<'a>),
}

impl<'a> SavedLexer<'a> {
    #[inline]
    fn restore(self, lexer: &mut Lexer<'a>) {
        match self {
            Self::Checkpoint(cp) => lexer.restore(cp),
            Self::Cloned(saved) => *lexer = saved,
        }
    }
}

/// Zero-allocation inline string set that spills to a `Vec` beyond `N` entries.
struct SmallStrSet<'a, const N: usize> {
    inline: [&'a str; N],
    len: usize,
    spill: Vec<&'a str>,
}

impl<'a, const N: usize> SmallStrSet<'a, N> {
    #[inline]
    fn new() -> Self {
        Self {
            inline: [""; N],
            len: 0,
            spill: Vec::new(),
        }
    }

    #[inline]
    fn contains(&self, name: &str) -> bool {
        self.inline[..self.len].contains(&name)
            || (!self.spill.is_empty() && self.spill.contains(&name))
    }

    #[inline]
    fn insert(&mut self, name: &'a str) {
        if self.contains(name) {
            return;
        }
        if self.len < N {
            self.inline[self.len] = name;
            self.len += 1;
        } else {
            self.spill.push(name);
        }
    }

    #[inline]
    fn iter(&self) -> impl Iterator<Item = &'a str> + '_ {
        self.inline[..self.len]
            .iter()
            .copied()
            .chain(self.spill.iter().copied())
    }
}

/// Zero-allocation inline lexical declaration stack that spills to a `Vec` beyond `N` entries.
struct SmallLexDecls<'a, const N: usize> {
    inline: [(&'a str, u32); N],
    inline_len: usize,
    spill: Vec<(&'a str, u32)>,
}

impl<'a, const N: usize> SmallLexDecls<'a, N> {
    #[inline]
    fn new() -> Self {
        Self {
            inline: [("", 0); N],
            inline_len: 0,
            spill: Vec::new(),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.inline_len + self.spill.len()
    }

    #[inline]
    fn push(&mut self, entry: (&'a str, u32)) {
        if self.inline_len < N {
            self.inline[self.inline_len] = entry;
            self.inline_len += 1;
        } else {
            self.spill.push(entry);
        }
    }

    #[inline]
    fn truncate(&mut self, len: usize) {
        if len < self.inline_len {
            self.inline_len = len;
            self.spill.clear();
        } else {
            self.spill.truncate(len - self.inline_len);
        }
    }

    #[inline]
    fn iter(&self) -> impl Iterator<Item = &(&'a str, u32)> {
        self.inline[..self.inline_len]
            .iter()
            .chain(self.spill.iter())
    }
}

/// Zero-AST-allocation streaming validator for simple function bodies.
struct Preparser<'p, 'a> {
    window: &'p VecDeque<Token<'a>>,
    win_idx: usize,
    lexer: &'p mut Lexer<'a>,
    lex_eof: bool,
    cur: Token<'a>,
    cur_from_window: bool,
    last_tok: Token<'a>,
    pos: usize,
    is_strict: bool,
    loop_depth: u32,
    block_depth: u32,
    depth: u32,
    stmt_count: u32,
    param_names: &'p [&'p str],
    var_decls: SmallStrSet<'a, PREPARSE_INLINE_STRS>,
    lex_decls: SmallLexDecls<'a, PREPARSE_INLINE_LEX>,
    used_idents: SmallStrSet<'a, PREPARSE_INLINE_STRS>,
}

impl<'p, 'a> Preparser<'p, 'a> {
    fn next_token(
        window: &'p VecDeque<Token<'a>>,
        win_idx: &mut usize,
        lexer: &mut Lexer<'a>,
        lex_eof: &mut bool,
    ) -> Option<(Token<'a>, bool)> {
        if *win_idx < window.len() {
            let tok = window[*win_idx].clone();
            *win_idx += 1;
            return Some((tok, true));
        }
        if *lex_eof {
            return Some((Token::eof(), false));
        }
        match lexer.next_token() {
            Ok(tok) => {
                if matches!(tok.kind, TokenKind::Eof) {
                    *lex_eof = true;
                }
                Some((tok, false))
            }
            Err(_) => None,
        }
    }

    fn advance(&mut self) -> Option<()> {
        let prev = std::mem::replace(&mut self.cur, Token::eof());
        let (next, from_win) = Self::next_token(
            self.window,
            &mut self.win_idx,
            self.lexer,
            &mut self.lex_eof,
        )?;
        self.last_tok = prev;
        self.cur = next;
        self.cur_from_window = from_win;
        self.pos += 1;
        Some(())
    }

    #[inline]
    fn eat(&mut self, kind: &TokenKind<'_>) -> Option<bool> {
        if &self.cur.kind == kind {
            self.advance()?;
            Some(true)
        } else {
            Some(false)
        }
    }

    #[inline]
    fn expect(&mut self, kind: &TokenKind<'_>) -> Option<()> {
        if &self.cur.kind == kind {
            self.advance()
        } else {
            None
        }
    }

    #[inline]
    fn eat_semi(&mut self) -> Option<()> {
        if matches!(self.cur.kind, TokenKind::Semi) {
            return self.advance();
        }
        if matches!(self.cur.kind, TokenKind::RBrace) || self.cur.had_line_terminator_before() {
            return Some(());
        }
        None
    }

    #[inline]
    fn borrowed_ident(&self) -> Option<&'a str> {
        if self.cur.has_escape() {
            return None;
        }
        match &self.cur.kind {
            TokenKind::Ident(Cow::Borrowed(s)) => {
                if *s == "eval"
                    || is_reserved_word(s)
                    || (self.is_strict && is_strict_reserved_ident(s))
                {
                    return None;
                }
                Some(*s)
            }
            _ => None,
        }
    }

    #[inline]
    fn check_depth<T>(&mut self, f: impl FnOnce(&mut Self) -> Option<T>) -> Option<T> {
        if self.depth >= MAX_PREPARSE_DEPTH {
            return None;
        }
        self.depth += 1;
        let res = f(self);
        self.depth -= 1;
        res
    }

    fn record_var_decl(&mut self, name: &'a str) -> Option<()> {
        if self.lex_decls.iter().any(|(n, _)| *n == name) {
            return None;
        }
        if self.is_strict && name == "arguments" {
            return None;
        }
        self.var_decls.insert(name);
        Some(())
    }

    fn record_lex_decl(&mut self, name: &'a str) -> Option<()> {
        if name == "let" || (self.is_strict && name == "arguments") {
            return None;
        }
        if self.block_depth == 0 && self.param_names.contains(&name) {
            return None;
        }
        if self.var_decls.contains(name) {
            return None;
        }
        if self
            .lex_decls
            .iter()
            .any(|(n, d)| *n == name && *d == self.block_depth)
        {
            return None;
        }
        self.lex_decls.push((name, self.block_depth));
        Some(())
    }

    fn parse_stmt(&mut self, single_stmt: bool) -> Option<()> {
        self.check_depth(|s| s.parse_stmt_inner(single_stmt))
    }

    fn parse_stmt_inner(&mut self, single_stmt: bool) -> Option<()> {
        if self.is_strict && self.cur.has_legacy_octal() {
            return None;
        }
        match &self.cur.kind {
            TokenKind::Semi => self.advance(),
            TokenKind::LBrace => {
                if self.cur.has_escape() {
                    return None;
                }
                self.advance()?;
                let lex_mark = self.lex_decls.len();
                self.block_depth += 1;
                while !matches!(self.cur.kind, TokenKind::RBrace | TokenKind::Eof) {
                    if self.parse_stmt(false).is_none() {
                        self.block_depth -= 1;
                        self.lex_decls.truncate(lex_mark);
                        return None;
                    }
                }
                self.block_depth -= 1;
                self.lex_decls.truncate(lex_mark);
                self.expect(&TokenKind::RBrace)
            }
            TokenKind::Var => self.parse_var_stmt(false, true),
            TokenKind::Let if !single_stmt => self.parse_var_stmt(true, true),
            TokenKind::Const if !single_stmt => self.parse_var_stmt(true, true),
            TokenKind::If => {
                self.advance()?;
                self.expect(&TokenKind::LParen)?;
                self.parse_expr(true)?;
                self.expect(&TokenKind::RParen)?;
                self.parse_stmt(true)?;
                if self.eat(&TokenKind::Else)? {
                    self.parse_stmt(true)?;
                }
                Some(())
            }
            TokenKind::While => {
                self.advance()?;
                self.expect(&TokenKind::LParen)?;
                self.parse_expr(true)?;
                self.expect(&TokenKind::RParen)?;
                self.loop_depth += 1;
                let res = self.parse_stmt(true);
                self.loop_depth -= 1;
                res
            }
            TokenKind::Do => {
                self.advance()?;
                self.loop_depth += 1;
                let res = self.parse_stmt(true);
                self.loop_depth -= 1;
                res?;
                self.expect(&TokenKind::While)?;
                self.expect(&TokenKind::LParen)?;
                self.parse_expr(true)?;
                self.expect(&TokenKind::RParen)?;
                if matches!(self.cur.kind, TokenKind::Semi) {
                    self.advance()?;
                }
                Some(())
            }
            TokenKind::For => self.parse_for_stmt(),
            TokenKind::Return => {
                self.advance()?;
                if matches!(self.cur.kind, TokenKind::Semi | TokenKind::RBrace)
                    || self.cur.had_line_terminator_before()
                {
                    self.eat_semi()
                } else {
                    self.parse_expr(true)?;
                    self.eat_semi()
                }
            }
            TokenKind::Break | TokenKind::Continue => {
                if self.loop_depth == 0 {
                    return None;
                }
                self.advance()?;
                // Bail on labeled break/continue.
                if !self.cur.had_line_terminator_before()
                    && !matches!(self.cur.kind, TokenKind::Semi | TokenKind::RBrace)
                {
                    return None;
                }
                self.eat_semi()
            }
            // Bail out on any construct outside the verified simple subset.
            TokenKind::Function
            | TokenKind::Async
            | TokenKind::Class
            | TokenKind::Try
            | TokenKind::Switch
            | TokenKind::With
            | TokenKind::Throw
            | TokenKind::Import
            | TokenKind::Export
            | TokenKind::Let
            | TokenKind::Const
            | TokenKind::Eof => None,
            TokenKind::Ident(_) => {
                let first_is_ident_expr = self.borrowed_ident()?;
                self.used_idents.insert(first_is_ident_expr);
                self.advance()?;
                // Bail on labeled statements (`label: stmt`).
                if matches!(self.cur.kind, TokenKind::Colon) {
                    return None;
                }
                let lhs_target = !(self.is_strict && first_is_ident_expr == "arguments");
                self.parse_expr_tail(lhs_target, true)?;
                self.eat_semi()
            }
            _ => {
                self.parse_expr(true)?;
                self.eat_semi()
            }
        }
    }

    fn parse_var_stmt(&mut self, is_lex: bool, consume_semi: bool) -> Option<()> {
        let is_const = matches!(self.cur.kind, TokenKind::Const);
        self.advance()?;
        loop {
            let name = self.borrowed_ident()?;
            if is_lex {
                self.record_lex_decl(name)?;
            } else {
                self.record_var_decl(name)?;
            }
            self.advance()?;
            if self.eat(&TokenKind::Eq)? {
                self.parse_assign_expr(consume_semi)?;
            } else if is_const {
                return None;
            }
            if !self.eat(&TokenKind::Comma)? {
                break;
            }
        }
        if consume_semi {
            self.eat_semi()
        } else {
            Some(())
        }
    }

    fn parse_for_stmt(&mut self) -> Option<()> {
        self.advance()?;
        self.expect(&TokenKind::LParen)?;
        match &self.cur.kind {
            TokenKind::Semi => {
                self.advance()?;
            }
            TokenKind::Var => {
                self.parse_var_stmt(false, false)?;
                self.expect(&TokenKind::Semi)?;
            }
            TokenKind::Let | TokenKind::Const => {
                let lex_mark = self.lex_decls.len();
                self.block_depth += 1;
                let init_res = self.parse_var_stmt(true, false);
                if init_res.is_none() || !self.eat(&TokenKind::Semi).unwrap_or(false) {
                    self.block_depth -= 1;
                    self.lex_decls.truncate(lex_mark);
                    return None;
                }
                if !matches!(self.cur.kind, TokenKind::Semi) && self.parse_expr(true).is_none() {
                    self.block_depth -= 1;
                    self.lex_decls.truncate(lex_mark);
                    return None;
                }
                if self.expect(&TokenKind::Semi).is_none() {
                    self.block_depth -= 1;
                    self.lex_decls.truncate(lex_mark);
                    return None;
                }
                if !matches!(self.cur.kind, TokenKind::RParen) && self.parse_expr(true).is_none() {
                    self.block_depth -= 1;
                    self.lex_decls.truncate(lex_mark);
                    return None;
                }
                if self.expect(&TokenKind::RParen).is_none() {
                    self.block_depth -= 1;
                    self.lex_decls.truncate(lex_mark);
                    return None;
                }
                self.loop_depth += 1;
                let body_res = self.parse_stmt(true);
                self.loop_depth -= 1;
                self.block_depth -= 1;
                self.lex_decls.truncate(lex_mark);
                return body_res;
            }
            _ => {
                self.parse_expr(false)?;
                self.expect(&TokenKind::Semi)?;
            }
        }
        if !matches!(self.cur.kind, TokenKind::Semi) {
            self.parse_expr(true)?;
        }
        self.expect(&TokenKind::Semi)?;
        if !matches!(self.cur.kind, TokenKind::RParen) {
            self.parse_expr(true)?;
        }
        self.expect(&TokenKind::RParen)?;
        self.loop_depth += 1;
        let res = self.parse_stmt(true);
        self.loop_depth -= 1;
        res
    }

    fn parse_expr(&mut self, allow_in: bool) -> Option<bool> {
        let mut target = self.parse_assign_expr(allow_in)?;
        while self.eat(&TokenKind::Comma)? {
            self.parse_assign_expr(allow_in)?;
            target = false;
        }
        Some(target)
    }

    fn parse_expr_tail(&mut self, first_target: bool, allow_in: bool) -> Option<bool> {
        let mut target = self.parse_postfix_tail(first_target)?;
        target = self.parse_binary_tail(target, 1, allow_in)?;
        target = self.parse_cond_tail(target, allow_in)?;
        target = self.parse_assign_tail(target, allow_in)?;
        while self.eat(&TokenKind::Comma)? {
            self.parse_assign_expr(allow_in)?;
            target = false;
        }
        Some(target)
    }

    fn parse_assign_expr(&mut self, allow_in: bool) -> Option<bool> {
        let lhs = self.parse_cond_expr(allow_in)?;
        self.parse_assign_tail(lhs, allow_in)
    }

    fn parse_assign_tail(&mut self, lhs: bool, allow_in: bool) -> Option<bool> {
        let is_assign = matches!(
            self.cur.kind,
            TokenKind::Eq
                | TokenKind::PlusEq
                | TokenKind::MinusEq
                | TokenKind::StarEq
                | TokenKind::SlashEq
                | TokenKind::PercentEq
                | TokenKind::StarStarEq
                | TokenKind::AmpEq
                | TokenKind::PipeEq
                | TokenKind::CaretEq
                | TokenKind::ShlEq
                | TokenKind::ShrEq
                | TokenKind::UShrEq
                | TokenKind::AndAndEq
                | TokenKind::OrOrEq
                | TokenKind::NullishEq
        );
        if is_assign {
            if !lhs {
                return None;
            }
            self.advance()?;
            self.parse_assign_expr(allow_in)?;
            return Some(false);
        }
        Some(lhs)
    }

    fn parse_cond_expr(&mut self, allow_in: bool) -> Option<bool> {
        let lhs = self.parse_binary(1, allow_in)?;
        self.parse_cond_tail(lhs, allow_in)
    }

    fn parse_cond_tail(&mut self, lhs: bool, allow_in: bool) -> Option<bool> {
        if self.eat(&TokenKind::Question)? {
            self.parse_assign_expr(true)?;
            self.expect(&TokenKind::Colon)?;
            self.parse_assign_expr(allow_in)?;
            return Some(false);
        }
        Some(lhs)
    }

    #[inline]
    fn binary_prec(&self, allow_in: bool) -> Option<(u8, bool)> {
        let (prec, right_assoc) = match self.cur.kind {
            TokenKind::OrOr => (2, false),
            TokenKind::AndAnd => (3, false),
            TokenKind::Pipe => (4, false),
            TokenKind::Caret => (5, false),
            TokenKind::Amp => (6, false),
            TokenKind::EqEq | TokenKind::BangEq | TokenKind::EqEqEq | TokenKind::BangEqEq => {
                (7, false)
            }
            TokenKind::Lt | TokenKind::LtEq | TokenKind::Gt | TokenKind::GtEq => (8, false),
            TokenKind::In if allow_in => (8, false),
            TokenKind::Instanceof => (8, false),
            TokenKind::Shl | TokenKind::Shr | TokenKind::UShr => (9, false),
            TokenKind::Plus | TokenKind::Minus => (10, false),
            TokenKind::Star | TokenKind::Slash | TokenKind::Percent => (11, false),
            TokenKind::StarStar => (12, true),
            _ => return None,
        };
        Some((prec, right_assoc))
    }

    fn parse_binary(&mut self, min_prec: u8, allow_in: bool) -> Option<bool> {
        let lhs = self.parse_unary()?;
        self.parse_binary_tail(lhs, min_prec, allow_in)
    }

    fn parse_binary_tail(&mut self, mut lhs: bool, min_prec: u8, allow_in: bool) -> Option<bool> {
        while let Some((prec, right_assoc)) = self.binary_prec(allow_in) {
            if prec < min_prec {
                break;
            }
            let is_pow = matches!(self.cur.kind, TokenKind::StarStar);
            if is_pow && !lhs && !self.last_tok_allows_pow_lhs() {
                return None;
            }
            self.advance()?;
            let next_min = if right_assoc { prec } else { prec + 1 };
            self.parse_binary(next_min, allow_in)?;
            lhs = false;
        }
        Some(lhs)
    }

    #[inline]
    fn last_tok_allows_pow_lhs(&self) -> bool {
        matches!(
            self.last_tok.kind,
            TokenKind::Ident(_)
                | TokenKind::Number(_)
                | TokenKind::BigInt(_)
                | TokenKind::String(_)
                | TokenKind::True
                | TokenKind::False
                | TokenKind::Null
                | TokenKind::This
                | TokenKind::RParen
                | TokenKind::RBracket
                | TokenKind::RBrace
        )
    }

    fn parse_unary(&mut self) -> Option<bool> {
        self.check_depth(|s| s.parse_unary_inner())
    }

    fn parse_unary_inner(&mut self) -> Option<bool> {
        match &self.cur.kind {
            TokenKind::Bang
            | TokenKind::Minus
            | TokenKind::Plus
            | TokenKind::Tilde
            | TokenKind::Typeof
            | TokenKind::Void => {
                self.advance()?;
                self.parse_unary()?;
                if matches!(self.cur.kind, TokenKind::StarStar) {
                    return None;
                }
                Some(false)
            }
            TokenKind::PlusPlus | TokenKind::MinusMinus => {
                self.advance()?;
                let target = self.parse_unary()?;
                if !target {
                    return None;
                }
                Some(false)
            }
            TokenKind::New => {
                self.advance()?;
                self.parse_primary()?;
                while matches!(self.cur.kind, TokenKind::Dot | TokenKind::LBracket) {
                    if self.eat(&TokenKind::Dot)? {
                        if !Self::is_prop_name_token(&self.cur.kind) {
                            return None;
                        }
                        self.advance()?;
                    } else if self.eat(&TokenKind::LBracket)? {
                        self.parse_expr(true)?;
                        self.expect(&TokenKind::RBracket)?;
                    }
                }
                if self.eat(&TokenKind::LParen)? {
                    self.parse_arg_list()?;
                }
                Some(false)
            }
            _ => self.parse_postfix(),
        }
    }

    #[inline]
    fn is_prop_name_token(kind: &TokenKind<'_>) -> bool {
        matches!(
            kind,
            TokenKind::Ident(_)
                | TokenKind::True
                | TokenKind::False
                | TokenKind::Null
                | TokenKind::Let
                | TokenKind::Const
                | TokenKind::Var
                | TokenKind::Function
                | TokenKind::Async
                | TokenKind::Await
                | TokenKind::Yield
                | TokenKind::Import
                | TokenKind::Export
                | TokenKind::Return
                | TokenKind::If
                | TokenKind::Else
                | TokenKind::While
                | TokenKind::Do
                | TokenKind::For
                | TokenKind::Of
                | TokenKind::In
                | TokenKind::Break
                | TokenKind::Continue
                | TokenKind::Switch
                | TokenKind::Case
                | TokenKind::Default
                | TokenKind::Class
                | TokenKind::Extends
                | TokenKind::Static
                | TokenKind::New
                | TokenKind::This
                | TokenKind::Super
                | TokenKind::Try
                | TokenKind::Catch
                | TokenKind::Finally
                | TokenKind::Throw
                | TokenKind::Typeof
                | TokenKind::Void
                | TokenKind::Delete
                | TokenKind::Instanceof
                | TokenKind::With
        )
    }

    fn parse_postfix(&mut self) -> Option<bool> {
        let target = self.parse_primary()?;
        self.parse_postfix_tail(target)
    }

    fn parse_postfix_tail(&mut self, mut target: bool) -> Option<bool> {
        loop {
            match &self.cur.kind {
                TokenKind::Dot => {
                    self.advance()?;
                    if !Self::is_prop_name_token(&self.cur.kind) {
                        return None;
                    }
                    self.advance()?;
                    target = true;
                }
                TokenKind::LBracket => {
                    self.advance()?;
                    self.parse_expr(true)?;
                    self.expect(&TokenKind::RBracket)?;
                    target = true;
                }
                TokenKind::LParen => {
                    self.advance()?;
                    self.parse_arg_list()?;
                    target = false;
                }
                TokenKind::PlusPlus | TokenKind::MinusMinus
                    if !self.cur.had_line_terminator_before() =>
                {
                    if !target {
                        return None;
                    }
                    self.advance()?;
                    target = false;
                }
                _ => break,
            }
        }
        Some(target)
    }

    fn parse_arg_list(&mut self) -> Option<()> {
        while !matches!(self.cur.kind, TokenKind::RParen | TokenKind::Eof) {
            if matches!(self.cur.kind, TokenKind::Ellipsis) {
                return None;
            }
            self.parse_assign_expr(true)?;
            if !self.eat(&TokenKind::Comma)? {
                break;
            }
        }
        self.expect(&TokenKind::RParen)
    }

    fn parse_primary(&mut self) -> Option<bool> {
        if self.is_strict && self.cur.has_legacy_octal() {
            return None;
        }
        match &self.cur.kind {
            TokenKind::Ident(_) => {
                let name = self.borrowed_ident()?;
                self.used_idents.insert(name);
                self.advance()?;
                Some(!(self.is_strict && name == "arguments"))
            }
            TokenKind::Number(_)
            | TokenKind::BigInt(_)
            | TokenKind::String(_)
            | TokenKind::True
            | TokenKind::False
            | TokenKind::Null
            | TokenKind::This => {
                self.advance()?;
                Some(false)
            }
            TokenKind::LParen => {
                self.advance()?;
                let inner = self.parse_expr(true)?;
                self.expect(&TokenKind::RParen)?;
                Some(inner)
            }
            TokenKind::LBracket => {
                self.advance()?;
                while !matches!(self.cur.kind, TokenKind::RBracket | TokenKind::Eof) {
                    if self.eat(&TokenKind::Comma)? {
                        continue;
                    }
                    if matches!(self.cur.kind, TokenKind::Ellipsis) {
                        return None;
                    }
                    self.parse_assign_expr(true)?;
                    if !self.eat(&TokenKind::Comma)? {
                        break;
                    }
                }
                self.expect(&TokenKind::RBracket)?;
                Some(false)
            }
            TokenKind::LBrace => {
                self.advance()?;
                while !matches!(self.cur.kind, TokenKind::RBrace | TokenKind::Eof) {
                    if self.is_strict && self.cur.has_legacy_octal() {
                        return None;
                    }
                    match &self.cur.kind {
                        TokenKind::Ident(Cow::Borrowed(k)) if *k != "__proto__" => {
                            self.advance()?;
                        }
                        TokenKind::String(s) if s.as_ref() != "__proto__" => {
                            self.advance()?;
                        }
                        TokenKind::Number(_) => {
                            self.advance()?;
                        }
                        _ => return None,
                    }
                    self.expect(&TokenKind::Colon)?;
                    self.parse_assign_expr(true)?;
                    if !self.eat(&TokenKind::Comma)? {
                        break;
                    }
                }
                self.expect(&TokenKind::RBrace)?;
                Some(false)
            }
            _ => None,
        }
    }
}

impl<'a> Parser<'a> {
    /// Attempts to validate a simple function body without allocating any AST nodes.
    ///
    /// Returns `Some(PreparsedBody)` when the body belongs to the verified fast subset and is
    /// non-empty. On any unsupported construct, directive prologue string, or syntax error,
    /// leaves parser state completely untouched and returns `None` so full parsing runs.
    fn try_preparse_simple_body(
        &mut self,
        param_names: &[&str],
        fn_name: Option<&str>,
    ) -> Option<PreparsedBody> {
        if self.pending_lex_error.is_some()
            || self.is_module
            || self.with_depth > 0
            || self.class_depth > 0
            || self.in_generator
            || self.in_async
            || self.in_method
            || self.in_derived_ctor
            || self.in_class_field_init
        {
            return None;
        }
        self.ensure_window(2);
        let lbrace_tok = self.window.front()?;
        if !matches!(lbrace_tok.kind, TokenKind::LBrace) {
            return None;
        }
        // Empty body `{}` or directive-prologue string: skip cloning the lexer.
        if matches!(
            self.window.get(1).map(|t| &t.kind),
            Some(TokenKind::RBrace | TokenKind::String(_))
        ) {
            return None;
        }
        let body_start = u32::try_from(lbrace_tok.byte_pos).ok()?;
        let saved_lexer = self
            .lexer
            .checkpoint()
            .map(SavedLexer::Checkpoint)
            .unwrap_or_else(|| SavedLexer::Cloned(self.lexer.clone()));
        let mut lex_eof = self.lex_eof;
        let mut win_idx = 0usize;
        let (first_tok, first_from_win) = match Preparser::next_token(
            &self.window,
            &mut win_idx,
            &mut self.lexer,
            &mut lex_eof,
        ) {
            Some(tok) => tok,
            None => {
                saved_lexer.restore(&mut self.lexer);
                return None;
            }
        };
        let mut pre = Preparser {
            window: &self.window,
            win_idx,
            lexer: &mut self.lexer,
            lex_eof,
            cur: first_tok,
            cur_from_window: first_from_win,
            last_tok: self.last_tok.clone(),
            pos: self.pos,
            is_strict: self.is_strict,
            loop_depth: 0,
            block_depth: 0,
            depth: 0,
            stmt_count: 0,
            param_names,
            var_decls: SmallStrSet::new(),
            lex_decls: SmallLexDecls::new(),
            used_idents: SmallStrSet::new(),
        };
        let Some(body_end) = (|| -> Option<u32> {
            pre.advance()?;
            // Empty body `{}` uses the normal parser + compiler empty-function fast path.
            if matches!(pre.cur.kind, TokenKind::RBrace) {
                return None;
            }
            // Bail if the directive prologue starts with a string literal (e.g. `"use strict"`).
            if matches!(pre.cur.kind, TokenKind::String(_)) {
                return None;
            }
            while !matches!(pre.cur.kind, TokenKind::RBrace | TokenKind::Eof) {
                pre.parse_stmt(false)?;
                pre.stmt_count += 1;
            }
            if !matches!(pre.cur.kind, TokenKind::RBrace) || pre.stmt_count == 0 {
                return None;
            }
            let body_end = u32::try_from(pre.cur.byte_pos.checked_add(1)?).ok()?;
            pre.advance()?;
            Some(body_end)
        })() else {
            drop(pre);
            saved_lexer.restore(&mut self.lexer);
            return None;
        };

        let _ = fn_name;
        let mut free_idents: Vec<String> = Vec::new();
        for name in pre.used_idents.iter() {
            if name == "arguments"
                || param_names.contains(&name)
                || pre.var_decls.contains(name)
                || pre.lex_decls.iter().any(|(n, d)| *n == name && *d == 0)
            {
                continue;
            }
            free_idents.push(name.to_owned());
        }
        let Preparser {
            win_idx,
            lex_eof,
            cur,
            cur_from_window,
            last_tok,
            pos,
            stmt_count,
            ..
        } = pre;
        self.lex_eof = lex_eof;
        self.last_tok = last_tok;
        self.pos = pos;
        if cur_from_window {
            let drop_count = win_idx.saturating_sub(1);
            self.window.drain(..drop_count);
        } else {
            self.window.clear();
            self.window.push_back(cur);
        }
        Some(PreparsedBody {
            body_start,
            body_end,
            free_idents: free_idents.into_boxed_slice(),
            stmt_count,
        })
    }
}
