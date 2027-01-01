//! Statement parser and core cursor helpers for [`Parser`].

use std::collections::{HashMap, HashSet};

use crate::fxhash::FxHashSet;
use crate::name::{NameId, NameTable};

use crate::ast::{
    ArrayElem, AssignOp, CallArg, ClassDecl, ClassField, ClassMethod, ExportDecl, ExportSpec, Expr,
    ForInStmt, ForInit, ForOfStmt, ForStmt, FuncDecl, ImportDecl, ImportSpec, MethodKind,
    ObjectPatProp, ObjectProp, PREPARSE_FLAG_HAS_DIRECT_EVAL, PREPARSE_FLAG_HAS_NESTED_FN_DECL,
    PREPARSE_FLAG_HAS_PRIVATE, PREPARSE_FLAG_HAS_WITH, PREPARSE_FLAG_USES_ARGUMENTS,
    PREPARSE_FLAG_USES_NEW_TARGET, PREPARSE_FLAG_USES_SUPER, PREPARSE_FLAG_USES_THIS, Param,
    Pattern, PreparsedBody, Program, Stmt, SwitchCase, SwitchStmt, TryStmt, VarKind,
};
use crate::bytecode::EvalPrivateName;
use crate::error::{EcmaError, EcmaResult};
use crate::lexer::{Lexer, Token, TokenKind};

/// Maximum nesting depth permitted by [`Parser`].
const MAX_PARSE_DEPTH: usize = 256;

/// Controls whether [`Parser`] constructs full AST nodes or only validates syntax and captures metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ParseMode {
    /// Normal mode: builds complete AST nodes.
    #[default]
    EmitAst,
    /// Syntax-only mode: runs the exact same grammar and early-error checks without allocating AST payloads.
    SyntaxOnly,
}

/// Cursor over sorted [`PreparsedBody`] entries used to skip already-preparsed inner functions in O(1).
#[derive(Debug, Clone, Default)]
pub struct SkipTable {
    entries: Box<[PreparsedBody]>,
    cursor: usize,
}

impl SkipTable {
    /// Creates a skip table from entries sorted by `body_start`.
    #[inline]
    pub fn new(entries: Box<[PreparsedBody]>) -> Self {
        Self { entries, cursor: 0 }
    }

    /// Returns and consumes the matching entry if its `body_start` equals `byte_pos`.
    #[inline]
    pub fn take_at(&mut self, byte_pos: u32) -> Option<PreparsedBody> {
        while let Some(entry) = self.entries.get(self.cursor) {
            if entry.body_start == byte_pos {
                self.cursor += 1;
                return Some(entry.clone());
            } else if entry.body_start < byte_pos {
                self.cursor += 1;
            } else {
                return None;
            }
        }
        None
    }

    /// Returns `true` when no remaining entries exist.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.cursor >= self.entries.len()
    }
}

/// Lightweight expression kind tracked in `SyntaxOnly` mode so assignment-target checks stay exact
/// without allocating `Expr` heap nodes.
pub(super) const SE_OTHER: u8 = 0;
pub(super) const SE_IDENT: u8 = 1;
pub(super) const SE_IDENT_EVAL: u8 = 2;
pub(super) const SE_IDENT_ARGS: u8 = 3;
pub(super) const SE_MEMBER: u8 = 4;
pub(super) const SE_INDEX: u8 = 5;
pub(super) const SE_CALL: u8 = 6;
pub(super) const SE_OPTIONAL: u8 = 7;
pub(super) const SE_ARRAY: u8 = 8;
pub(super) const SE_OBJECT: u8 = 9;
pub(super) const SE_THIS: u8 = 10;
pub(super) const SE_SUPER: u8 = 11;
pub(super) const SE_PRIVATE_MEMBER: u8 = 12;
pub(super) const SE_PRIVATE_OPTIONAL: u8 = 13;
pub(super) const SE_ASSIGN_VALID: u8 = 14;

/// Lightweight scope record maintained per function/arrow when `SyntaxOnly` mode is active.
#[derive(Debug, Clone)]
pub(super) struct SyntaxScope {
    #[allow(dead_code)]
    pub(super) is_arrow: bool,
    pub(super) is_strict: bool,
    /// Parameter binding name IDs (for param/body duplicate checks and free-var subtraction).
    pub(super) params: Vec<NameId>,
    /// Function-level `var` declaration IDs (hoisted to function scope).
    pub(super) var_decls: Vec<NameId>,
    /// Active block-level `var` declarations tagged with the block depth they currently sit in.
    /// Promoted upward when a block exits so `var` vs enclosing `let` conflicts are caught.
    pub(super) block_var_decls: Vec<(NameId, u32)>,
    /// Active block-level lexical declarations: `(name_id, block_depth)`.
    pub(super) lex_decls: Vec<(NameId, u32)>,
    /// Active catch parameters: `(name_id, block_depth, is_simple_ident)`.
    pub(super) catch_params: Vec<(NameId, u32, bool)>,
    /// Active `function` declarations: `(name_id, block_depth)`.
    pub(super) func_decls: Vec<(NameId, u32)>,
    /// Current block nesting depth inside this function (`0` = function body top-level).
    pub(super) block_depth: u32,
    /// Free/referenced identifier IDs seen inside this function (including propagated from inner functions).
    pub(super) used_idents: Vec<NameId>,
    /// Deduplication set for `used_idents`.
    pub(super) used_set: FxHashSet<NameId>,
    /// Packed `PREPARSE_FLAG_*` bits.
    pub(super) flags: u8,
    /// Number of top-level statements inside the body.
    pub(super) stmt_count: u32,
    /// Direct nested function metadata inside this body, sorted by `body_start`.
    pub(super) inner_functions: Vec<PreparsedBody>,
    /// Unresolved private identifier IDs referenced inside this body (or nested functions).
    pub(super) private_refs: Vec<NameId>,
    /// Whether directive prologue is still active for the function body.
    pub(super) in_directive_prologue: bool,
    /// Whether an unescaped `"use strict"` directive was seen in the prologue.
    pub(super) saw_use_strict: bool,
    /// Whether to track referenced identifiers/free-vars (false in pure `parse_source_syntax_only`).
    pub(super) track_idents: bool,
}

/// Returns `true` if a lookahead scanner should treat an immediately following
/// `/` or `/=` token as the start of a regular expression literal.
pub(super) fn lookahead_token_allows_regex(kind: &TokenKind<'_>) -> bool {
    matches!(
        kind,
        TokenKind::LParen
            | TokenKind::LBracket
            | TokenKind::LBrace
            | TokenKind::Comma
            | TokenKind::Semi
            | TokenKind::Colon
            | TokenKind::Question
            | TokenKind::Arrow
            | TokenKind::Ellipsis
            | TokenKind::Plus
            | TokenKind::Minus
            | TokenKind::Star
            | TokenKind::StarStar
            | TokenKind::Slash
            | TokenKind::Percent
            | TokenKind::Eq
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
            | TokenKind::EqEq
            | TokenKind::BangEq
            | TokenKind::EqEqEq
            | TokenKind::BangEqEq
            | TokenKind::Lt
            | TokenKind::LtEq
            | TokenKind::Gt
            | TokenKind::GtEq
            | TokenKind::Bang
            | TokenKind::AndAnd
            | TokenKind::OrOr
            | TokenKind::Nullish
            | TokenKind::Amp
            | TokenKind::Pipe
            | TokenKind::Caret
            | TokenKind::Tilde
            | TokenKind::Shl
            | TokenKind::Shr
            | TokenKind::UShr
            | TokenKind::Return
            | TokenKind::Throw
            | TokenKind::Case
            | TokenKind::In
            | TokenKind::Instanceof
            | TokenKind::Typeof
            | TokenKind::Void
            | TokenKind::Delete
            | TokenKind::New
            | TokenKind::Await
            | TokenKind::Yield
            | TokenKind::Else
            | TokenKind::Do
            | TokenKind::TemplateHead(_)
            | TokenKind::TemplateMiddle(_)
    )
}
impl SyntaxScope {
    pub(super) fn new(is_arrow: bool, is_strict: bool) -> Self {
        Self {
            is_arrow,
            is_strict,
            params: Vec::new(),
            var_decls: Vec::new(),
            block_var_decls: Vec::new(),
            lex_decls: Vec::new(),
            catch_params: Vec::new(),
            func_decls: Vec::new(),
            block_depth: 0,
            used_idents: Vec::new(),
            used_set: FxHashSet::default(),
            flags: 0,
            stmt_count: 0,
            inner_functions: Vec::new(),
            private_refs: Vec::new(),
            in_directive_prologue: true,
            saw_use_strict: false,
            track_idents: true,
        }
    }

    #[inline]
    pub(super) fn reset(&mut self, is_arrow: bool, is_strict: bool, track_idents: bool) {
        self.is_arrow = is_arrow;
        self.is_strict = is_strict;
        self.params.clear();
        self.var_decls.clear();
        self.block_var_decls.clear();
        self.lex_decls.clear();
        self.catch_params.clear();
        self.func_decls.clear();
        self.block_depth = 0;
        self.used_idents.clear();
        self.used_set.clear();
        self.flags = 0;
        self.stmt_count = 0;
        self.inner_functions.clear();
        self.private_refs.clear();
        self.in_directive_prologue = true;
        self.saw_use_strict = false;
        self.track_idents = track_idents;
    }

    #[inline(always)]
    pub(super) fn record_ident_id(&mut self, id: NameId) {
        if id == NameId::ARGUMENTS {
            self.flags |= PREPARSE_FLAG_USES_ARGUMENTS;
        }
        if self.used_set.insert(id) {
            self.used_idents.push(id);
        }
    }
}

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
    active_labels: Vec<(NameId, bool)>,
}

/// Recursive-descent and Pratt parser producing an AST [`Program`].
pub struct Parser<'a> {
    pub(super) lexer: Lexer<'a>,
    pub(super) cur: Token<'a>,
    pub(super) peeked: Option<Token<'a>>,
    #[allow(clippy::box_collection)]
    pub(super) extra_tokens: Option<Box<std::collections::VecDeque<Token<'a>>>>,
    pub(super) last_tok: Token<'a>,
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
    pub(super) mode: ParseMode,
    pub(super) eager_functions: bool,
    pub(super) skip_table: Option<SkipTable>,
    pub(super) name_table: NameTable,
    pub(super) syntax_scopes: Vec<SyntaxScope>,
    pub(super) syntax_scope_pool: Vec<SyntaxScope>,
    pub(super) syntax_private_scopes: Vec<(HashSet<String>, Vec<String>)>,
    pub(super) syntax_expr_kind: u8,
    pub(super) syntax_pattern_err: Option<&'static str>,
    pub(super) last_stmt_was_fn: bool,
    pub(super) last_stmt_was_labelled_fn: bool,
    pub(super) active_labels: Vec<(NameId, bool)>,
}

impl<'a> Parser<'a> {
    /// Creates a streaming parser backed by `lexer`.
    #[inline]
    pub fn from_lexer(lexer: Lexer<'a>) -> Self {
        Self::from_lexer_with_names(lexer, NameTable::new())
    }

    /// Creates a streaming parser backed by `lexer` reusing an existing [`NameTable`].
    pub fn from_lexer_with_names(mut lexer: Lexer<'a>, name_table: NameTable) -> Self {
        let mut lex_eof = false;
        let mut pending_lex_error = None;
        let cur = match lexer.next_token() {
            Ok(tok) => {
                if matches!(tok.kind, TokenKind::Eof) {
                    lex_eof = true;
                }
                tok
            }
            Err(e) => {
                pending_lex_error = Some(e);
                lex_eof = true;
                Token::eof()
            }
        };
        Self {
            lexer,
            cur,
            peeked: None,
            extra_tokens: None,
            last_tok: Token::eof(),
            lex_eof,
            pending_lex_error,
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
            mode: ParseMode::EmitAst,
            eager_functions: false,
            skip_table: None,
            name_table,
            syntax_scopes: Vec::new(),
            syntax_scope_pool: Vec::new(),
            syntax_private_scopes: Vec::new(),
            syntax_expr_kind: SE_OTHER,
            syntax_pattern_err: None,
            last_stmt_was_fn: false,
            last_stmt_was_labelled_fn: false,
            active_labels: Vec::new(),
        }
    }

    /// Takes ownership of the parser's [`NameTable`], leaving a fresh empty table in its place.
    #[inline]
    pub fn take_name_table(&mut self) -> NameTable {
        std::mem::take(&mut self.name_table)
    }

    pub(super) fn record_syntax_private_ref(&mut self, name: &str) -> EcmaResult<()> {
        if !self.is_syntax_only() {
            return Ok(());
        }
        if let Some(scope) = self.syntax_scopes.last_mut() {
            scope.flags |= PREPARSE_FLAG_HAS_PRIVATE;
        }
        if let Some((_, refs)) = self.syntax_private_scopes.last_mut() {
            refs.push(name.to_owned());
            Ok(())
        } else if self.class_depth > 0 {
            // Inside an EmitAst class whose method body or field-init function
            // is being preparsed; record so validate_private_names_func checks it.
            let id = self.name_table.intern(name);
            if let Some(scope) = self.syntax_scopes.last_mut()
                && !scope.private_refs.contains(&id)
            {
                scope.private_refs.push(id);
            }
            Ok(())
        } else {
            Err(EcmaError::SyntaxError(format!(
                "Private field '{name}' must be declared in an enclosing class"
            )))
        }
    }

    #[inline]
    pub(super) fn push_syntax_scope(
        &mut self,
        is_arrow: bool,
        is_strict: bool,
        track_idents: bool,
    ) {
        let scope = if let Some(mut s) = self.syntax_scope_pool.pop() {
            s.reset(is_arrow, is_strict, track_idents);
            s
        } else {
            let mut s = SyntaxScope::new(is_arrow, is_strict);
            s.track_idents = track_idents;
            s
        };
        self.syntax_scopes.push(scope);
    }

    #[inline]
    pub(super) fn recycle_syntax_scope(&mut self, mut scope: SyntaxScope) {
        if self.syntax_scope_pool.len() < 16 {
            scope.reset(false, false, false);
            self.syntax_scope_pool.push(scope);
        }
    }

    /// Returns `true` when the parser is running in [`ParseMode::SyntaxOnly`].
    #[inline]
    pub fn is_syntax_only(&self) -> bool {
        self.mode == ParseMode::SyntaxOnly
    }

    /// Configures the parser's [`ParseMode`].
    #[inline]
    pub fn set_mode(&mut self, mode: ParseMode) {
        self.mode = mode;
    }

    /// Installs a [`SkipTable`] cursor so already-preparsed inner functions are skipped in O(1).
    #[inline]
    pub fn set_skip_table(&mut self, table: SkipTable) {
        self.skip_table = Some(table);
    }

    /// Builder variant of [`Self::set_skip_table`].
    #[inline]
    pub fn with_skip_table(mut self, table: SkipTable) -> Self {
        self.skip_table = Some(table);
        self
    }

    /// Records a referenced identifier in the active `SyntaxScope` (no-op outside `SyntaxOnly` mode).
    #[inline]
    pub(super) fn record_syntax_ident(&mut self, name: &str) {
        if let Some(scope) = self.syntax_scopes.last()
            && !scope.track_idents
        {
            return;
        }
        if self.syntax_scopes.is_empty() {
            return;
        }
        let id = self.name_table.intern(name);
        if let Some(scope) = self.syntax_scopes.last_mut() {
            scope.record_ident_id(id);
        }
    }

    /// Records an already-interned referenced identifier ID.
    #[inline(always)]
    pub(super) fn record_syntax_ident_id(&mut self, id: NameId) {
        if let Some(scope) = self.syntax_scopes.last_mut()
            && scope.track_idents
        {
            scope.record_ident_id(id);
        }
    }

    /// Records a source-borrowed referenced identifier without allocating.
    #[inline(always)]
    pub(super) fn record_syntax_ident_borrowed(&mut self, name: &'a str) {
        if let Some(scope) = self.syntax_scopes.last()
            && !scope.track_idents
        {
            return;
        }
        if self.syntax_scopes.is_empty() {
            return;
        }
        let id = self.name_table.intern(name);
        if let Some(scope) = self.syntax_scopes.last_mut() {
            scope.record_ident_id(id);
        }
    }

    /// Records an owned (escaped) referenced identifier in the active `SyntaxScope`.
    #[inline]
    pub(super) fn record_syntax_ident_owned(&mut self, name: String) {
        self.record_syntax_ident(&name);
    }

    /// Records a `PREPARSE_FLAG_*` bit in the active `SyntaxScope` (no-op outside `SyntaxOnly` mode).
    #[inline]
    pub(super) fn record_syntax_flag(&mut self, flag: u8) {
        if let Some(scope) = self.syntax_scopes.last_mut() {
            scope.flags |= flag;
        }
    }

    /// Records a lexical binding in the active `SyntaxScope` and checks for early-error duplicates.
    pub(super) fn syntax_declare_lex(&mut self, name: &str) -> EcmaResult<()> {
        if self.syntax_scopes.is_empty() {
            return Ok(());
        }
        let id = self.name_table.intern(name);
        let Some(scope) = self.syntax_scopes.last_mut() else {
            return Ok(());
        };
        let depth = scope.block_depth;
        if scope.lex_decls.iter().any(|&(n, d)| d == depth && n == id)
            || scope.func_decls.iter().any(|&(n, d)| d == depth && n == id)
            || scope
                .block_var_decls
                .iter()
                .any(|&(n, d)| d == depth && n == id)
            || (depth > 0
                && scope
                    .catch_params
                    .iter()
                    .any(|&(n, d, _)| d == depth && n == id))
            || (depth == 0 && (scope.var_decls.contains(&id) || scope.params.contains(&id)))
        {
            return Err(EcmaError::SyntaxError(format!(
                "Identifier '{name}' has already been declared"
            )));
        }
        scope.lex_decls.push((id, depth));
        Ok(())
    }

    /// Records a `var` binding in the active `SyntaxScope` and checks against enclosing lexical bindings.
    pub(super) fn syntax_declare_var(&mut self, name: &str) -> EcmaResult<()> {
        if self.syntax_scopes.is_empty() {
            return Ok(());
        }
        let id = self.name_table.intern(name);
        let Some(scope) = self.syntax_scopes.last_mut() else {
            return Ok(());
        };
        let depth = scope.block_depth;
        if scope.lex_decls.iter().any(|&(n, _)| n == id)
            || scope.func_decls.iter().any(|&(n, d)| d > 0 && n == id)
            || scope
                .catch_params
                .iter()
                .any(|&(n, _, is_simple)| !is_simple && n == id)
        {
            return Err(EcmaError::SyntaxError(format!(
                "Identifier '{name}' has already been declared"
            )));
        }
        if depth == 0 {
            if !scope.var_decls.contains(&id) {
                scope.var_decls.push(id);
            }
        } else if !scope
            .block_var_decls
            .iter()
            .any(|&(n, d)| d == depth && n == id)
        {
            scope.block_var_decls.push((id, depth));
        }
        Ok(())
    }

    pub(super) fn syntax_declare_func_id(
        &mut self,
        id: NameId,
        is_lexical: bool,
    ) -> EcmaResult<()> {
        if self.syntax_scopes.is_empty() {
            return Ok(());
        }
        let strict = self.is_strict;
        let Some(scope) = self.syntax_scopes.last_mut() else {
            return Ok(());
        };
        scope.flags |= PREPARSE_FLAG_HAS_NESTED_FN_DECL;
        let depth = scope.block_depth;
        if depth == 0 {
            if scope.lex_decls.iter().any(|&(n, d)| d == 0 && n == id) {
                let name = self.name_table.resolve(id);
                return Err(EcmaError::SyntaxError(format!(
                    "Identifier '{name}' has already been declared"
                )));
            }
            if !scope.var_decls.contains(&id) {
                scope.var_decls.push(id);
            }
            if !scope.func_decls.iter().any(|&(n, d)| d == 0 && n == id) {
                scope.func_decls.push((id, 0));
            }
        } else if strict || is_lexical {
            if scope.lex_decls.iter().any(|&(n, d)| d == depth && n == id)
                || scope.func_decls.iter().any(|&(n, d)| d == depth && n == id)
                || scope
                    .block_var_decls
                    .iter()
                    .any(|&(n, d)| d == depth && n == id)
                || scope
                    .catch_params
                    .iter()
                    .any(|&(n, d, _)| d == depth && n == id)
            {
                let name = self.name_table.resolve(id);
                return Err(EcmaError::SyntaxError(format!(
                    "Identifier '{name}' has already been declared"
                )));
            }
            scope.lex_decls.push((id, depth));
        } else {
            if scope.lex_decls.iter().any(|&(n, d)| d == depth && n == id)
                || scope
                    .block_var_decls
                    .iter()
                    .any(|&(n, d)| d == depth && n == id)
                || scope
                    .catch_params
                    .iter()
                    .any(|&(n, d, _)| d == depth && n == id)
            {
                let name = self.name_table.resolve(id);
                return Err(EcmaError::SyntaxError(format!(
                    "Identifier '{name}' has already been declared"
                )));
            }
            scope.func_decls.push((id, depth));
        }
        Ok(())
    }

    /// Enters a block/switch/catch/for-head lexical scope in the active `SyntaxScope`.
    #[inline]
    pub(super) fn syntax_enter_block(&mut self) {
        if let Some(scope) = self.syntax_scopes.last_mut() {
            scope.block_depth += 1;
        }
    }

    /// Exits a block/switch/catch/for-head lexical scope in the active `SyntaxScope`,
    /// promoting inner `var` bindings to the enclosing depth and checking conflicts.
    pub(super) fn syntax_exit_block(&mut self) -> EcmaResult<()> {
        let Some(scope) = self.syntax_scopes.last_mut() else {
            return Ok(());
        };
        let depth = scope.block_depth;
        if depth == 0 {
            return Ok(());
        }
        let parent_depth = depth - 1;
        // Drop block-local lexical, catch, and function declarations.
        scope.lex_decls.retain(|(_, d)| *d < depth);
        scope.catch_params.retain(|(_, d, _)| *d < depth);
        scope.func_decls.retain(|(_, d)| *d < depth);
        // Fast path: no `var` declarations to promote at this depth (common case).
        if !scope.block_var_decls.iter().any(|&(_, d)| d == depth) {
            scope.block_depth = parent_depth;
            return Ok(());
        }
        // Promote `var` declarations from `depth` to `parent_depth`.
        let mut promoted: Vec<NameId> = Vec::new();
        scope.block_var_decls.retain(|&(n, d)| {
            if d == depth {
                promoted.push(n);
                false
            } else {
                true
            }
        });
        for id in promoted {
            if scope.lex_decls.iter().any(|&(n, _)| n == id)
                || scope.func_decls.iter().any(|&(n, d)| d > 0 && n == id)
                || scope
                    .catch_params
                    .iter()
                    .any(|&(n, _, is_simple)| !is_simple && n == id)
            {
                let name = self.name_table.resolve(id);
                return Err(EcmaError::SyntaxError(format!(
                    "Identifier '{name}' has already been declared"
                )));
            }
            if parent_depth == 0 {
                if !scope.var_decls.contains(&id) {
                    scope.var_decls.push(id);
                }
            } else if !scope
                .block_var_decls
                .iter()
                .any(|&(n, d)| d == parent_depth && n == id)
            {
                scope.block_var_decls.push((id, parent_depth));
            }
        }
        scope.block_depth = parent_depth;
        Ok(())
    }

    /// Captures the current token's `(byte_pos, line, col)` for a body opening `{`.
    #[inline]
    pub(super) fn current_pos_triplet(&self) -> (u32, u32, u32) {
        if !matches!(self.cur.kind, TokenKind::Eof) {
            (
                u32::try_from(self.cur.byte_pos).unwrap_or(u32::MAX),
                self.cur.span.line,
                self.cur.span.col,
            )
        } else {
            (
                u32::try_from(self.lexer.src().len()).unwrap_or(u32::MAX),
                self.lexer.line(),
                self.lexer.col(),
            )
        }
    }

    /// Returns `(byte_pos, line, col)` immediately after the last consumed token.
    #[inline]
    pub(super) fn last_end_pos_triplet(&self) -> (u32, u32, u32) {
        let end_byte = self.last_tok_end_byte_pos();
        // Estimate end line/col from last_tok span + length of last consumed token.
        let src = self.lexer.src();
        let start = self.last_tok.byte_pos.min(src.len());
        let end = (end_byte as usize).min(src.len()).max(start);
        let mut line = self.last_tok.span.line.max(1);
        let mut col = self.last_tok.span.col.max(1);
        for b in src.as_bytes()[start..end].iter().copied() {
            if b == b'\n' {
                line += 1;
                col = 1;
            } else {
                col += 1;
            }
        }
        (end_byte, line, col)
    }

    /// If a `SkipTable` is installed and its next entry matches the current `{` byte position,
    /// advances the lexer directly past the closing `}` and returns the cached [`PreparsedBody`].
    pub(super) fn try_skip_preparsed_body(&mut self) -> Option<PreparsedBody> {
        if self.mode != ParseMode::EmitAst {
            return None;
        }
        let table = self.skip_table.as_mut()?;
        if table.is_empty() {
            return None;
        }
        if !matches!(self.cur.kind, TokenKind::LBrace) {
            return None;
        }
        let byte_pos = u32::try_from(self.cur.byte_pos).unwrap_or(u32::MAX);
        let entry = self.skip_table.as_mut()?.take_at(byte_pos)?;
        self.peeked = None;
        self.lex_eof = false;
        self.pending_lex_error = None;
        self.lexer.seek_after_skipped_body(
            entry.body_end as usize,
            entry.body_end_line,
            entry.body_end_col,
        );
        self.cur = self.next_from_lexer();
        self.last_tok = Token {
            kind: TokenKind::RBrace,
            span: crate::lexer::Span {
                line: entry.body_end_line,
                col: entry.body_end_col.saturating_sub(1).max(1),
            },
            byte_pos: (entry.body_end as usize).saturating_sub(1),
            flags: 0,
        };
        Some(entry)
    }

    /// Parses a function/method/arrow `{ ... }` body in `SyntaxOnly` mode using the exact same
    /// grammar and early-error checks as `EmitAst`, returning a [`PreparsedBody`].
    #[allow(clippy::too_many_arguments)]
    pub(super) fn preparse_function_body_unified(
        &mut self,
        is_arrow: bool,
        outer_strict: bool,
        fn_name: Option<&str>,
        params: &[Param],
        is_async: bool,
        is_generator: bool,
        is_method: bool,
    ) -> EcmaResult<PreparsedBody> {
        let (body_start, body_start_line, body_start_col) = self.current_pos_triplet();
        let prev_mode = self.mode;
        self.mode = ParseMode::SyntaxOnly;
        let track_idents = prev_mode != ParseMode::SyntaxOnly
            || self.syntax_scopes.last().is_some_and(|s| s.track_idents);
        self.push_syntax_scope(is_arrow, outer_strict, track_idents);
        if !params.is_empty() && !self.syntax_scopes.is_empty() {
            let mut param_ids = Vec::new();
            for p in params {
                collect_pattern_bound_ids(&p.pattern, &mut param_ids);
            }
            if let Some(scope) = self.syntax_scopes.last_mut() {
                scope.params.extend(param_ids);
            }
        }
        let parse_res = self.parse_function_body();
        let popped = self.syntax_scopes.pop();
        self.mode = prev_mode;
        if let Err(err) = parse_res {
            if let Some(scope) = popped {
                self.recycle_syntax_scope(scope);
            }
            return Err(err);
        }
        let (body_end, body_end_line, body_end_col) = self.last_end_pos_triplet();
        let Some(mut scope) = popped else {
            return Err(EcmaError::SyntaxError("Missing syntax scope".into()));
        };
        let strict = outer_strict || scope.saw_use_strict;
        if scope.saw_use_strict && !is_simple_params(params) {
            self.recycle_syntax_scope(scope);
            return Err(EcmaError::SyntaxError(
                "Illegal 'use strict' directive in function with non-simple parameter list".into(),
            ));
        }
        if strict
            && !outer_strict
            && let Some(n) = fn_name
            && let Err(err) = validate_binding_name(
                n,
                is_async || self.is_module,
                is_generator,
                self.is_module,
                true,
            )
        {
            self.recycle_syntax_scope(scope);
            return Err(err);
        }
        if let Err(err) =
            self.validate_params(params, is_async, is_generator, is_arrow, is_method, strict)
        {
            self.recycle_syntax_scope(scope);
            return Err(err);
        }
        if !track_idents {
            self.recycle_syntax_scope(scope);
            return Ok(PreparsedBody {
                body_start,
                body_end,
                body_start_line,
                body_start_col,
                body_end_line,
                body_end_col,
                is_strict: strict,
                flags: 0,
                declared_names: Box::new([]),
                free_idents: Box::new([]),
                inner_functions: Box::new([]),
                private_refs: Box::new([]),
                stmt_count: 0,
            });
        }
        scope.is_strict = strict;
        let mut declared_ids: Vec<NameId> = Vec::new();
        for &id in &scope.var_decls {
            if !declared_ids.contains(&id) {
                declared_ids.push(id);
            }
        }
        for &(id, d) in &scope.lex_decls {
            if d == 0 && !declared_ids.contains(&id) {
                declared_ids.push(id);
            }
        }
        for &(id, d) in &scope.func_decls {
            if d == 0 && !declared_ids.contains(&id) {
                declared_ids.push(id);
            }
        }
        let mut free_ids: Vec<NameId> = Vec::new();
        for id in scope.used_idents.drain(..) {
            if scope.params.contains(&id)
                || scope.var_decls.contains(&id)
                || scope.lex_decls.iter().any(|&(l, d)| d == 0 && l == id)
                || scope.func_decls.iter().any(|&(f, d)| d == 0 && f == id)
            {
                continue;
            }
            free_ids.push(id);
        }
        scope.inner_functions.sort_unstable_by_key(|f| f.body_start);
        let inner_functions = std::mem::take(&mut scope.inner_functions);
        let private_ids: Vec<NameId> = std::mem::take(&mut scope.private_refs);
        let flags = scope.flags;
        let stmt_count = scope.stmt_count;
        self.recycle_syntax_scope(scope);
        let preparsed = PreparsedBody {
            body_start,
            body_end,
            body_start_line,
            body_start_col,
            body_end_line,
            body_end_col,
            is_strict: strict,
            flags,
            declared_names: declared_ids.into_boxed_slice(),
            free_idents: free_ids.clone().into_boxed_slice(),
            inner_functions: inner_functions.into_boxed_slice(),
            private_refs: private_ids.clone().into_boxed_slice(),
            stmt_count,
        };
        // Propagate captures and dynamic flags into parent SyntaxScope when nested inside SyntaxOnly.
        if let Some(parent) = self.syntax_scopes.last_mut() {
            for id in free_ids {
                parent.record_ident_id(id);
            }
            for id in private_ids {
                if !parent.private_refs.contains(&id) {
                    parent.private_refs.push(id);
                }
            }
            let prop_mask = if is_arrow {
                PREPARSE_FLAG_HAS_DIRECT_EVAL
                    | PREPARSE_FLAG_HAS_WITH
                    | PREPARSE_FLAG_USES_ARGUMENTS
                    | PREPARSE_FLAG_USES_THIS
                    | PREPARSE_FLAG_USES_SUPER
                    | PREPARSE_FLAG_USES_NEW_TARGET
                    | PREPARSE_FLAG_HAS_PRIVATE
            } else {
                PREPARSE_FLAG_HAS_DIRECT_EVAL | PREPARSE_FLAG_HAS_WITH | PREPARSE_FLAG_HAS_PRIVATE
            };
            parent.flags |= preparsed.flags & prop_mask;
            parent.inner_functions.push(preparsed.clone());
        }
        Ok(preparsed)
    }

    /// Creates a parser from a pre-tokenized stream.
    pub fn new(tokens: Vec<Token<'a>>) -> Self {
        let mut iter = tokens.into_iter();
        let mut p = Self::from_lexer(Lexer::new(""));
        p.cur = iter.next().unwrap_or_else(Token::eof);
        p.peeked = iter.next();
        let rest: std::collections::VecDeque<Token<'a>> = iter.collect();
        if !rest.is_empty() {
            p.extra_tokens = Some(Box::new(rest));
        }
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

    pub(crate) fn set_is_module(&mut self, is_module: bool) {
        self.is_module = is_module;
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn set_body_ctx(
        &mut self,
        is_async: bool,
        is_generator: bool,
        allow_super_property: bool,
        allow_super_call: bool,
        allow_new_target: bool,
        in_class_field_init: bool,
    ) {
        self.in_async = is_async;
        self.in_generator = is_generator;
        self.in_method = allow_super_property;
        self.in_derived_ctor = allow_super_call;
        self.in_new_target = allow_new_target;
        self.in_class_field_init = in_class_field_init;
    }

    #[cold]
    #[inline(never)]
    fn next_from_lexer_extra(&mut self) -> Option<Token<'a>> {
        if let Some(extra) = self.extra_tokens.as_mut() {
            if let Some(tok) = extra.pop_front() {
                return Some(tok);
            }
            self.extra_tokens = None;
        }
        None
    }

    #[cold]
    #[inline(never)]
    fn handle_lex_error(&mut self, e: EcmaError) -> Token<'a> {
        if self.pending_lex_error.is_none() {
            self.pending_lex_error = Some(e);
        }
        self.lex_eof = true;
        Token::eof()
    }

    #[inline(always)]
    pub(super) fn next_from_lexer(&mut self) -> Token<'a> {
        if self.extra_tokens.is_some()
            && let Some(tok) = self.next_from_lexer_extra()
        {
            return tok;
        }
        if self.lex_eof {
            return Token::eof();
        }
        match self.lexer.next_token() {
            Ok(tok) => {
                if matches!(tok.kind, TokenKind::Eof) {
                    self.lex_eof = true;
                }
                tok
            }
            Err(e) => self.handle_lex_error(e),
        }
    }

    #[inline]
    pub(super) fn peek_tok_at(&mut self, offset: usize) -> Token<'a> {
        if offset == 0 {
            return self.cur;
        }
        if offset == 1 {
            if let Some(t) = self.peeked {
                return t;
            }
            let t = self.next_from_lexer();
            self.peeked = Some(t);
            return t;
        }
        if self.peeked.is_none() {
            let t = self.next_from_lexer();
            self.peeked = Some(t);
        }
        let mut scan_lex = self.lexer.fork_for_lookahead();
        let mut tok = Token::eof();
        for _ in 1..offset {
            match scan_lex.next_token() {
                Ok(t) => {
                    if matches!(t.kind, TokenKind::Eof) {
                        return Token::eof();
                    }
                    tok = t;
                }
                Err(_) => return Token::eof(),
            }
        }
        tok
    }

    #[inline]
    pub(super) fn take_lex_error(&mut self) -> EcmaResult<()> {
        if let Some(err) = self.pending_lex_error.take() {
            Err(err)
        } else {
            Ok(())
        }
    }

    /// Re-scans the current `/` or `/=` token as a regular expression literal,
    /// discarding any lookahead token.
    pub(super) fn rescan_regex_at_current(&mut self) -> EcmaResult<()> {
        let (byte_pos, span, flags) = (self.cur.byte_pos, self.cur.span, self.cur.flags);
        self.peeked = None;
        self.lex_eof = false;
        self.pending_lex_error = None;
        let tok = self.lexer.rescan_regex(byte_pos, span, flags)?;
        self.cur = tok;
        Ok(())
    }

    /// Re-scans the current `}` token as a template literal continuation
    /// (`TemplateMiddle` or `TemplateTail`), discarding any lookahead token.
    pub(super) fn rescan_template_tail_at_current(&mut self) -> EcmaResult<()> {
        if !matches!(self.cur.kind, TokenKind::RBrace) {
            return Err(EcmaError::SyntaxError(
                "Expected '}' in template literal".into(),
            ));
        }
        let (byte_pos, span, flags) = (self.cur.byte_pos, self.cur.span, self.cur.flags);
        self.peeked = None;
        self.lex_eof = false;
        self.pending_lex_error = None;
        let tok = self.lexer.rescan_template_tail(byte_pos, span, flags)?;
        self.cur = tok;
        Ok(())
    }

    #[inline(always)]
    pub(super) fn current_byte_pos(&self) -> usize {
        if matches!(self.cur.kind, TokenKind::Eof) {
            self.lexer.src().len()
        } else {
            self.cur.byte_pos
        }
    }

    #[inline(always)]
    pub(super) fn current_has_escape(&self) -> bool {
        self.cur.has_escape()
    }

    #[inline(always)]
    pub(super) fn current_has_lone_surrogate(&self) -> bool {
        self.cur.has_lone_surrogate()
    }

    #[inline]
    pub(super) fn prev_has_escape(&self) -> bool {
        self.last_tok.has_escape()
    }

    /// Determines whether the `(` at `offset` starts an arrow parameter list, using a
    /// single-pass lexical scan that caches the result for every nested `(` it visits.
    pub(super) fn is_paren_arrow(&mut self, offset: usize) -> bool {
        let lparen = self.peek_tok_at(offset);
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
                | TokenKind::IdentEsc(_)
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
        let mut scan_lex = Lexer::new_at_with_pos(
            self.lexer.src(),
            lparen_byte + 1,
            lparen.span.line,
            lparen.span.col + 1,
            self.lexer.is_module(),
        );
        let mut scan_eof = false;
        let mut tpl_brace_stack: Vec<usize> = Vec::new();
        let mut brace_depth = 0usize;
        let mut regex_allowed = true;
        let mut pending: Option<(TokenKind<'a>, usize, u32)> = None;

        let mut next_item = |pending: &mut Option<(TokenKind<'a>, usize, u32)>|
         -> Option<(TokenKind<'a>, usize, u32)> {
            if let Some(p) = pending.take() {
                return Some(p);
            }
            if scan_eof {
                return None;
            }
            let (mut tok_kind, byte_pos, span, flags) = match scan_lex.next_token() {
                Ok(t) => {
                    if matches!(t.kind, TokenKind::Eof) {
                        scan_eof = true;
                        return None;
                    }
                    (t.kind, t.byte_pos, t.span, t.flags)
                }
                Err(_) => {
                    scan_eof = true;
                    return None;
                }
            };
            if matches!(tok_kind, TokenKind::Slash | TokenKind::SlashEq) && regex_allowed {
                match scan_lex.rescan_regex(byte_pos, span, flags) {
                    Ok(t) => tok_kind = t.kind,
                    Err(_) => {
                        scan_eof = true;
                        return None;
                    }
                }
            } else if matches!(tok_kind, TokenKind::RBrace)
                && tpl_brace_stack.last() == Some(&brace_depth)
            {
                tpl_brace_stack.pop();
                match scan_lex.rescan_template_tail(byte_pos, span, flags) {
                    Ok(t) => {
                        if matches!(t.kind, TokenKind::TemplateMiddle(_)) {
                            tpl_brace_stack.push(brace_depth);
                        }
                        tok_kind = t.kind;
                    }
                    Err(_) => {
                        scan_eof = true;
                        return None;
                    }
                }
            } else if matches!(tok_kind, TokenKind::LBrace) {
                brace_depth += 1;
            } else if matches!(tok_kind, TokenKind::RBrace) {
                brace_depth = brace_depth.saturating_sub(1);
            } else if matches!(tok_kind, TokenKind::TemplateHead(_)) {
                tpl_brace_stack.push(brace_depth);
            }
            regex_allowed = lookahead_token_allows_regex(&tok_kind);
            Some((tok_kind, byte_pos, span.line))
        };

        while let Some((kind, byte_pos, line)) = next_item(&mut pending) {
            match kind {
                TokenKind::LParen => stack.push(byte_pos),
                TokenKind::RParen => {
                    if let Some(open_byte) = stack.pop() {
                        let after = next_item(&mut pending);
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
        if (self.in_class_field_init || self.in_static_block) && name == "arguments" {
            return Err(EcmaError::SyntaxError(
                "'arguments' is not allowed in class field initializer or static block".into(),
            ));
        }
        self.validate_label_ident(name)
    }

    #[inline]
    pub(super) fn validate_label_ident_id(&self, id: NameId) -> EcmaResult<()> {
        self.validate_label_ident(self.name_table.resolve(id))
    }

    pub(super) fn validate_label_ident(&self, name: &str) -> EcmaResult<()> {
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
                TokenKind::Ident(_) | TokenKind::IdentEsc(_) | TokenKind::Await | TokenKind::Yield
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

    pub(super) fn check_use_strict_params(params: &[Param], body: &[Stmt]) -> EcmaResult<()> {
        if Self::body_has_use_strict(body) && !is_simple_params(params) {
            return Err(EcmaError::SyntaxError(
                "Illegal 'use strict' directive in function with non-simple parameter list".into(),
            ));
        }
        Ok(())
    }

    pub(super) fn check_params_body_lex_duplicates(
        &self,
        params: &[Param],
        body: &[Stmt],
    ) -> EcmaResult<()> {
        if body.is_empty() {
            return Ok(());
        }
        let mut lex_names = Vec::new();
        for stmt in body {
            collect_top_level_lex_names(stmt, &self.name_table, &mut lex_names);
        }
        if lex_names.is_empty() {
            return Ok(());
        }
        validate_script_redeclarations(body, &self.name_table)?;
        if params.is_empty() {
            return Ok(());
        }
        let mut param_names = Vec::new();
        for p in params {
            collect_pattern_bound_names(&p.pattern, &self.name_table, &mut param_names);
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
        let mut ids = Vec::new();
        collect_pattern_bound_ids(pat, &mut ids);
        for id in ids {
            self.validate_binding_name(self.name_table.resolve(id))?;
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
            collect_pattern_bound_names(&p.pattern, &self.name_table, &mut names);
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

    /// Validates ECMAScript syntax and early errors in [`ParseMode::SyntaxOnly`] without building AST payloads.
    pub fn parse_source_syntax_only(source: &'a str) -> EcmaResult<()> {
        let mut parser = Self::from_lexer(Lexer::new(source));
        parser.mode = ParseMode::SyntaxOnly;
        let mut scope = SyntaxScope::new(false, false);
        scope.track_idents = false;
        parser.syntax_scopes.push(scope);
        let res = parser.parse_program(false);
        parser.syntax_scopes.pop();
        res.map(|_| ())
    }

    /// Parses an ECMAScript source string eagerly in [`ParseMode::EmitAst`] with function preparsing disabled.
    pub fn parse_source_no_preparse(source: &'a str) -> EcmaResult<Program> {
        let mut parser = Self::from_lexer(Lexer::new(source));
        parser.eager_functions = true;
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
        conflict_names: &[String],
        private_names: &[EvalPrivateName],
    ) -> EcmaResult<Program> {
        let mut parser = Self::from_lexer(Lexer::new(source));
        parser.eager_functions = true;
        parser.in_method = allow_super_property;
        parser.in_derived_ctor = allow_super_call;
        parser.in_new_target = allow_new_target;
        parser.in_class_field_init = in_class_field_init;
        let program = parser.parse_program_with_initial_strict(false, strict, private_names)?;
        if !conflict_names.is_empty() {
            let mut var_names = Vec::new();
            for stmt in &program.body {
                if let Stmt::Function(f) = stmt
                    && let Some(id) = f.name
                {
                    var_names.push(program.names.resolve(id).to_owned());
                }
                collect_var_declared_names(stmt, &program.names, &mut var_names);
            }
            if conflict_names.len() <= 16 {
                for name in &var_names {
                    if conflict_names.contains(name) {
                        return Err(EcmaError::SyntaxError(format!(
                            "Identifier '{name}' has already been declared"
                        )));
                    }
                }
            } else {
                let conflicts: FxHashSet<&str> =
                    conflict_names.iter().map(String::as_str).collect();
                for name in &var_names {
                    if conflicts.contains(name.as_str()) {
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
            Stmt::Expr(Expr::String(s), _) if s == "use strict" => {
                if is_string_tok && !has_escape {
                    self.is_strict = true;
                    for idx in escaped_directive_indices.drain(..) {
                        if let Some(slot) = stmts.get_mut(idx) {
                            *slot = Stmt::Expr(Expr::String(String::new()), u32::MAX);
                        }
                    }
                } else {
                    if is_string_tok {
                        escaped_directive_indices.push(stmts.len());
                    } else {
                        *in_directive_prologue = false;
                    }
                    let inner = std::mem::take(s);
                    *stmt = Stmt::Expr(Expr::Sequence(vec![Expr::String(inner)]), u32::MAX);
                }
            }
            Stmt::Expr(Expr::String(_), _) => {}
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
        let syntax_only = self.is_syntax_only();
        let mut body = Vec::new();
        let mut in_directive_prologue = true;
        let mut escaped_directive_indices = Vec::new();
        while !self.is_eof() {
            self.take_lex_error()?;
            let start_is_string =
                matches!(self.peek(), TokenKind::String(_) | TokenKind::StringEsc(_));
            let start_has_escape = self.current_has_escape();
            let start_string_is_use_strict = if syntax_only && in_directive_prologue {
                matches!(self.peek(), TokenKind::String(s) if *s == "use strict")
            } else {
                false
            };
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
                let is_using_ahead =
                    syntax_only && (self.is_using_decl_ahead() || self.is_await_using_decl_ahead());
                let s = self.parse_stmt()?;
                if is_using_stmt(&s) || is_using_ahead {
                    return Err(EcmaError::SyntaxError(
                        "using declaration cannot appear at the top level of a script".into(),
                    ));
                }
                s
            };
            if syntax_only {
                if in_directive_prologue {
                    if start_is_string
                        && matches!(
                            self.last_tok.kind,
                            TokenKind::String(_) | TokenKind::StringEsc(_) | TokenKind::Semi
                        )
                    {
                        if start_string_is_use_strict && !start_has_escape {
                            if !self.is_strict {
                                self.check_legacy_octal_in_range(0, self.pos)?;
                            }
                            self.is_strict = true;
                            if let Some(scope) = self.syntax_scopes.last_mut() {
                                scope.saw_use_strict = true;
                            }
                        }
                    } else {
                        in_directive_prologue = false;
                        if let Some(scope) = self.syntax_scopes.last_mut() {
                            scope.in_directive_prologue = false;
                        }
                    }
                }
            } else {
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
        }
        self.take_lex_error()?;
        if self.is_strict {
            self.check_legacy_octal_in_range(0, self.pos)?;
        }
        if is_module {
            validate_module_exports(&body, &self.name_table)?;
        } else {
            validate_script_redeclarations(&body, &self.name_table)?;
        }
        if !body.is_empty() && self.lexer.src().as_bytes().contains(&b'#') {
            let mut private_scopes = Vec::new();
            if !outer_private_names.is_empty() {
                private_scopes.push(
                    outer_private_names
                        .iter()
                        .map(|p| p.name.as_str())
                        .collect(),
                );
            }
            validate_private_names_stmts(&body, &mut private_scopes, &self.name_table)?;
        }
        Ok(Program {
            body,
            is_module,
            names: std::mem::take(&mut self.name_table),
        })
    }

    #[inline(always)]
    pub(super) fn peek(&self) -> &TokenKind<'a> {
        &self.cur.kind
    }

    #[inline(always)]
    pub(super) fn peek_at(&mut self, offset: usize) -> TokenKind<'a> {
        self.peek_tok_at(offset).kind
    }

    #[inline(always)]
    pub(super) fn is_eof(&self) -> bool {
        matches!(self.cur.kind, TokenKind::Eof)
    }

    /// Returns the starting byte offset of the current lookahead token.
    #[inline(always)]
    pub(super) fn peek_byte_pos(&self) -> u32 {
        if matches!(self.cur.kind, TokenKind::Eof) {
            u32::try_from(self.lexer.src().len()).unwrap_or(u32::MAX)
        } else {
            u32::try_from(self.cur.byte_pos).unwrap_or(u32::MAX)
        }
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
                Some(start.saturating_add(s.len()))
            }
            TokenKind::True | TokenKind::Null | TokenKind::This => Some(start.saturating_add(4)),
            TokenKind::False => Some(start.saturating_add(5)),
            TokenKind::RegExp {
                pat_len, flags_len, ..
            } => Some(start.saturating_add(2 + *pat_len as usize + *flags_len as usize)),
            TokenKind::String(_) | TokenKind::StringEsc(_) => bytes.get(start).and_then(|&quote| {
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
            TokenKind::TemplateNoSub(_) | TokenKind::TemplateTail(_) => {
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
        let bound = if matches!(self.cur.kind, TokenKind::Eof) {
            src.len()
        } else {
            self.cur.byte_pos.min(src.len())
        };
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

    #[cold]
    #[inline(never)]
    fn take_peeked(&mut self) -> Token<'a> {
        self.peeked.take().unwrap_or_else(|| self.next_from_lexer())
    }

    #[inline(always)]
    pub(super) fn advance(&mut self) -> &TokenKind<'a> {
        self.step_count += 1;
        let tok = self.cur;
        self.cur = if self.peeked.is_some() {
            self.take_peeked()
        } else {
            self.next_from_lexer()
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

    #[inline(always)]
    pub(super) fn eat(&mut self, expected: &TokenKind<'_>) -> bool {
        if self.peek() == expected {
            self.advance();
            true
        } else {
            false
        }
    }

    #[inline(always)]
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
                | TokenKind::IdentEsc(_)
                | TokenKind::Of
                | TokenKind::Async
                | TokenKind::Static
                | TokenKind::Await
                | TokenKind::Yield
                | TokenKind::Let
        )
    }

    pub(super) fn expect_ident(&mut self) -> EcmaResult<String> {
        match *self.advance() {
            TokenKind::Ident(s) => Ok(s.to_owned()),
            TokenKind::IdentEsc(idx) => Ok(self.lexer.get_str(idx).to_owned()),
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

    #[inline]
    pub(super) fn expect_ident_id(&mut self) -> EcmaResult<NameId> {
        match *self.advance() {
            TokenKind::Ident(s) => Ok(self.name_table.intern(s)),
            TokenKind::IdentEsc(idx) => {
                let s = self.lexer.get_str(idx);
                Ok(self.name_table.intern(s))
            }
            TokenKind::Of => Ok(self.name_table.intern("of")),
            TokenKind::Async => Ok(NameId::ASYNC),
            TokenKind::Static => Ok(self.name_table.intern("static")),
            TokenKind::Await => Ok(NameId::AWAIT),
            TokenKind::Yield => Ok(NameId::YIELD),
            TokenKind::Let => Ok(self.name_table.intern("let")),
            other => {
                let msg = format!("Expected identifier, got {other:?}");
                self.take_lex_error()?;
                Err(EcmaError::SyntaxError(msg))
            }
        }
    }

    #[inline(always)]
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

    #[inline(always)]
    pub(super) fn has_newline_before_current(&self) -> bool {
        self.cur.had_line_terminator_before()
    }

    #[inline(always)]
    pub(super) fn has_newline_before_at(&mut self, offset: usize) -> bool {
        self.peek_tok_at(offset).had_line_terminator_before()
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
        validate_script_redeclarations(&body, &p.name_table)?;
        p.expect(&TokenKind::Eof)?;
        Ok(())
    }

    pub(super) fn is_unescaped_ident(&mut self, offset: usize, name: &str) -> bool {
        let t = self.peek_tok_at(offset);
        !t.has_escape() && matches!(t.kind, TokenKind::Ident(s) if s == name)
    }

    fn is_using_binding_start(&mut self, offset: usize) -> bool {
        matches!(
            self.peek_at(offset),
            TokenKind::Ident(_)
                | TokenKind::IdentEsc(_)
                | TokenKind::Let
                | TokenKind::Of
                | TokenKind::Async
                | TokenKind::Static
                | TokenKind::Await
                | TokenKind::Yield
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
                | TokenKind::IdentEsc(_)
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
            let start = self.peek_byte_pos();
            let expr = self.parse_expr()?;
            self.eat_semi()?;
            return Ok(Stmt::Expr(expr, start));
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
        let is_labelled_fn = if self.is_syntax_only() {
            self.last_stmt_was_labelled_fn
        } else {
            is_labelled_function(&stmt)
        };
        if !allow_sloppy_func && is_labelled_fn {
            return Err(EcmaError::SyntaxError(
                "Function declaration cannot appear in a single-statement context".into(),
            ));
        }
        Ok(stmt)
    }

    fn parse_stmt_inner(&mut self) -> EcmaResult<Stmt> {
        self.last_stmt_was_fn = false;
        self.last_stmt_was_labelled_fn = false;
        if matches!(self.peek(), TokenKind::Let) && self.is_let_decl_ahead() {
            return self.parse_var_stmt(VarKind::Let);
        }
        if matches!(self.peek(), TokenKind::Await) && self.is_await_using_decl_ahead() {
            self.advance();
            return self.parse_var_stmt(VarKind::AwaitUsing);
        }
        if matches!(self.peek(), TokenKind::Ident(_) | TokenKind::IdentEsc(_))
            && self.is_using_decl_ahead()
        {
            return self.parse_var_stmt(VarKind::Using);
        }
        if matches!(self.peek(), TokenKind::Async)
            && matches!(self.peek_at(1), TokenKind::Function)
            && !self.has_newline_before_at(1)
        {
            self.advance();
            let func = self.parse_func_decl(true, true)?;
            if self.is_syntax_only() {
                if let Some(n) = func.name {
                    self.syntax_declare_func_id(n, true)?;
                }
                return Ok(Stmt::Empty);
            }
            return Ok(Stmt::Function(Box::new(func)));
        }
        if matches!(
            self.peek(),
            TokenKind::Ident(_) | TokenKind::IdentEsc(_) | TokenKind::Await | TokenKind::Yield
        ) && matches!(self.peek_at(1), TokenKind::Colon)
        {
            let label = match *self.advance() {
                TokenKind::Ident(s) => self.name_table.intern(s),
                TokenKind::IdentEsc(idx) => {
                    let s = self.lexer.get_str(idx);
                    self.name_table.intern(s)
                }
                TokenKind::Await => NameId::AWAIT,
                _ => NameId::YIELD,
            };
            self.validate_label_ident_id(label)?;
            if self.active_labels.iter().any(|&(l, _)| l == label) {
                return Err(EcmaError::SyntaxError(format!(
                    "Label '{}' has already been declared",
                    self.name_table.resolve(label)
                )));
            }
            self.expect(&TokenKind::Colon)?;
            let is_iter = self.is_iteration_stmt_ahead();
            self.active_labels.push((label, is_iter));
            let syntax_only = self.is_syntax_only();
            if syntax_only {
                self.syntax_enter_block();
            }
            let body_res = self.parse_substatement(true);
            let was_labelled_fn = self.last_stmt_was_fn || self.last_stmt_was_labelled_fn;
            let exit_res = if syntax_only {
                self.syntax_exit_block()
            } else {
                Ok(())
            };
            self.active_labels.pop();
            let body = Box::new(body_res?);
            exit_res?;
            if syntax_only {
                self.last_stmt_was_labelled_fn = was_labelled_fn;
                self.last_stmt_was_fn = false;
            }
            return Ok(Stmt::Labeled { label, body });
        }
        match self.peek() {
            TokenKind::Semi => {
                self.advance();
                Ok(Stmt::Empty)
            }
            TokenKind::LBrace => {
                if self.is_syntax_only() {
                    self.syntax_enter_block();
                    let block_res = self.parse_block();
                    let exit_res = self.syntax_exit_block();
                    block_res?;
                    exit_res?;
                    return Ok(Stmt::Empty);
                }
                let stmts = self.parse_block()?;
                validate_block_redeclarations(&stmts, self.is_strict, &self.name_table)?;
                Ok(Stmt::Block(stmts))
            }
            TokenKind::Const => self.parse_var_stmt(VarKind::Const),
            TokenKind::Var => self.parse_var_stmt(VarKind::Var),
            TokenKind::Function => {
                let func = self.parse_func_decl(false, true)?;
                if self.is_syntax_only() {
                    if let Some(n) = func.name {
                        self.syntax_declare_func_id(n, func.is_generator)?;
                    }
                    self.last_stmt_was_fn = !func.is_generator;
                    return Ok(Stmt::Empty);
                }
                Ok(Stmt::Function(Box::new(func)))
            }
            TokenKind::Class => {
                let class = self.parse_class_decl(true)?;
                if self.is_syntax_only() {
                    if let Some(n) = &class.name {
                        self.syntax_declare_lex(n)?;
                    }
                    return Ok(Stmt::Empty);
                }
                Ok(Stmt::Class(Box::new(class)))
            }
            TokenKind::Return => self.parse_return(),
            TokenKind::Throw => self.parse_throw(),
            TokenKind::Break => {
                self.advance();
                let label = if matches!(self.peek(), TokenKind::Ident(_) | TokenKind::IdentEsc(_))
                    && !self.has_newline_before_current()
                {
                    let id = self.expect_ident_id()?;
                    self.validate_label_ident_id(id)?;
                    Some(id)
                } else {
                    None
                };
                match label {
                    None => {
                        if self.loop_depth == 0 && self.switch_depth == 0 {
                            return Err(EcmaError::SyntaxError("Illegal break statement".into()));
                        }
                    }
                    Some(id) => {
                        if !self.active_labels.iter().any(|&(l, _)| l == id) {
                            return Err(EcmaError::SyntaxError(format!(
                                "Undefined label '{}'",
                                self.name_table.resolve(id)
                            )));
                        }
                    }
                }
                self.eat_semi()?;
                Ok(Stmt::Break(label))
            }
            TokenKind::Continue => {
                self.advance();
                let label = if matches!(self.peek(), TokenKind::Ident(_) | TokenKind::IdentEsc(_))
                    && !self.has_newline_before_current()
                {
                    let id = self.expect_ident_id()?;
                    self.validate_label_ident_id(id)?;
                    Some(id)
                } else {
                    None
                };
                match label {
                    None => {
                        if self.loop_depth == 0 {
                            return Err(EcmaError::SyntaxError(
                                "Illegal continue statement: no surrounding iteration statement"
                                    .into(),
                            ));
                        }
                    }
                    Some(id) => {
                        if !self
                            .active_labels
                            .iter()
                            .any(|&(l, is_iter)| l == id && is_iter)
                        {
                            return Err(EcmaError::SyntaxError(format!(
                                "Undefined or non-iteration label '{}'",
                                self.name_table.resolve(id)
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
            TokenKind::Ident(s) if *s == "debugger" => {
                self.advance();
                self.eat_semi()?;
                Ok(Stmt::Empty)
            }
            _ => {
                let start = self.peek_byte_pos();
                let expr = self.parse_expr()?;
                self.eat_semi()?;
                Ok(Stmt::Expr(expr, start))
            }
        }
    }

    pub(super) fn parse_block(&mut self) -> EcmaResult<Vec<Stmt>> {
        self.with_depth(|p| {
            p.expect(&TokenKind::LBrace)?;
            let syntax_only = p.is_syntax_only();
            let mut stmts = Vec::new();
            while !matches!(p.peek(), TokenKind::RBrace | TokenKind::Eof) {
                let stmt = p.parse_stmt()?;
                if !syntax_only {
                    stmts.push(stmt);
                }
            }
            p.expect(&TokenKind::RBrace)?;
            Ok(stmts)
        })
    }

    pub(crate) fn parse_function_body(&mut self) -> EcmaResult<Vec<Stmt>> {
        self.with_depth(|p| {
            p.expect(&TokenKind::LBrace)?;
            let body_start = p.pos;
            let syntax_only = p.is_syntax_only();
            let mut stmts = Vec::new();
            let mut in_directive_prologue = true;
            let mut escaped_directive_indices = Vec::new();
            while !matches!(p.peek(), TokenKind::RBrace | TokenKind::Eof) {
                p.take_lex_error()?;
                let start_is_string =
                    matches!(p.peek(), TokenKind::String(_) | TokenKind::StringEsc(_));
                let start_has_escape = p.current_has_escape();
                let start_string_is_use_strict = if syntax_only && in_directive_prologue {
                    matches!(p.peek(), TokenKind::String(s) if *s == "use strict")
                } else {
                    false
                };
                let mut stmt = p.parse_stmt()?;
                if syntax_only {
                    if let Some(scope) = p.syntax_scopes.last_mut() {
                        scope.stmt_count = scope.stmt_count.saturating_add(1);
                    }
                    if in_directive_prologue {
                        if start_is_string
                            && matches!(
                                p.last_tok.kind,
                                TokenKind::String(_) | TokenKind::StringEsc(_) | TokenKind::Semi
                            )
                        {
                            if start_string_is_use_strict && !start_has_escape {
                                if !p.is_strict {
                                    p.check_legacy_octal_in_range(body_start, p.pos)?;
                                }
                                p.is_strict = true;
                                if let Some(scope) = p.syntax_scopes.last_mut() {
                                    scope.saw_use_strict = true;
                                }
                            }
                        } else {
                            in_directive_prologue = false;
                            if let Some(scope) = p.syntax_scopes.last_mut() {
                                scope.in_directive_prologue = false;
                            }
                        }
                    }
                } else {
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
                collect_pattern_bound_names(&pattern, &self.name_table, &mut bound);
                if bound.iter().any(|n| n == "let") {
                    return Err(EcmaError::SyntaxError(
                        "'let' is disallowed as a lexically bound name".into(),
                    ));
                }
            } else if matches!(kind, VarKind::Using | VarKind::AwaitUsing) {
                match &pattern {
                    Pattern::Ident(id) if self.name_table.resolve(*id) == "let" => {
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
            let (init, init_offset) = if self.eat(&TokenKind::Eq) {
                let off = self.peek_byte_pos();
                (Some(self.parse_assign_expr()?), off)
            } else if kind == VarKind::Const {
                return Err(EcmaError::SyntaxError(
                    "Missing initializer in const declaration".into(),
                ));
            } else if matches!(kind, VarKind::Using | VarKind::AwaitUsing) {
                return Err(EcmaError::SyntaxError(
                    "Missing initializer in using declaration".into(),
                ));
            } else {
                (None, u32::MAX)
            };
            if self.is_syntax_only() {
                let mut bound = Vec::new();
                collect_pattern_bound_names(&pattern, &self.name_table, &mut bound);
                for name in &bound {
                    if kind == VarKind::Var {
                        self.syntax_declare_var(name)?;
                    } else {
                        self.syntax_declare_lex(name)?;
                    }
                }
            } else {
                decls.push(Stmt::VarDecl {
                    kind,
                    pattern,
                    init: init.map(Box::new),
                    init_offset,
                });
            }
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.eat_semi()?;
        if self.is_syntax_only() {
            Ok(Stmt::Empty)
        } else if decls.len() == 1 {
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
            Some(self.expect_ident_id()?)
        } else if require_name {
            return Err(EcmaError::SyntaxError("Expected function name".into()));
        } else {
            None
        };
        if let Some(id) = name {
            let n = self.name_table.resolve(id);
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
        let is_iife_candidate = self.paren_depth > 0;
        let should_preparse =
            self.is_syntax_only() || (!self.eager_functions && !is_iife_candidate);
        self.loop_depth = 0;
        self.switch_depth = 0;
        self.paren_depth = 0;
        self.active_labels.clear();
        let outer_strict = self.is_strict;
        let res = (|| {
            let params = self.parse_params()?;
            self.in_async_params = false;
            if let Some(pre) = self.try_skip_preparsed_body() {
                self.validate_params(&params, is_async, is_generator, false, false, pre.is_strict)?;
                let src_end = self.last_tok_end_byte_pos();
                return Ok(FuncDecl {
                    name,
                    params: std::sync::Arc::from(params),
                    body: std::sync::Arc::from([]),
                    is_async,
                    is_generator,
                    is_arrow: false,
                    is_method: false,
                    source_span: (src_start, src_end),
                    preparsed: Some(Box::new(pre)),
                });
            }
            if should_preparse {
                let pre = self.preparse_function_body_unified(
                    false,
                    outer_strict,
                    name.map(|id| self.name_table.resolve(id).to_owned())
                        .as_deref(),
                    &params,
                    is_async,
                    is_generator,
                    false,
                )?;
                let src_end = self.last_tok_end_byte_pos();
                return Ok(FuncDecl {
                    name,
                    params: std::sync::Arc::from(params),
                    body: std::sync::Arc::from([]),
                    is_async,
                    is_generator,
                    is_arrow: false,
                    is_method: false,
                    source_span: (src_start, src_end),
                    preparsed: Some(Box::new(pre)),
                });
            }
            let body = self.parse_function_body()?;
            Self::check_use_strict_params(&params, &body)?;
            self.check_params_body_lex_duplicates(&params, &body)?;
            let strict = outer_strict || Self::body_has_use_strict(&body);
            if strict
                && !outer_strict
                && let Some(id) = name
            {
                validate_binding_name(
                    self.name_table.resolve(id),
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
            self.class_depth += 1;
            let mut methods = Vec::new();
            let mut fields = Vec::new();
            let mut static_blocks = Vec::new();
            let mut static_order = Vec::new();
            let mut has_constructor = false;
            let mut private_decls: HashMap<String, (u8, bool)> = HashMap::new();
            let pushed_private_scope = self.is_syntax_only();
            if pushed_private_scope {
                self.syntax_private_scopes
                    .push((HashSet::new(), Vec::new()));
            }
            let body_res: EcmaResult<()> = (|| {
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
                        let syntax_only = self.is_syntax_only();
                        if syntax_only {
                            self.syntax_enter_block();
                        }
                        let block_res = self.parse_block();
                        let exit_res = if syntax_only {
                            self.syntax_exit_block()
                        } else {
                            Ok(())
                        };
                        self.restore_ctx(saved);
                        let block_stmts = block_res?;
                        exit_res?;
                        if !syntax_only {
                            validate_block_redeclarations(&block_stmts, true, &self.name_table)?;
                            if block_stmts
                                .iter()
                                .any(|s| stmt_contains(s, InitCheck::Arguments))
                            {
                                return Err(EcmaError::SyntaxError(
                                    "'arguments' is not allowed in class static block".into(),
                                ));
                            }
                            static_blocks.push(block_stmts);
                        }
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
                            TokenKind::Ident(s) if *s == "get" => {
                                self.advance();
                                MethodKind::Getter
                            }
                            TokenKind::Ident(s) if *s == "set" => {
                                self.advance();
                                MethodKind::Setter
                            }
                            _ => MethodKind::Normal,
                        }
                    } else {
                        MethodKind::Normal
                    };
                    let (member_name, computed_key, is_private) = if self.eat(&TokenKind::LBracket)
                    {
                        let expr = self.parse_assign_expr()?;
                        self.expect(&TokenKind::RBracket)?;
                        (String::new(), Some(expr), false)
                    } else {
                        match self.peek() {
                            TokenKind::PrivateIdent(s) => {
                                let s = (*s).to_owned();
                                self.advance();
                                (s, None, true)
                            }
                            TokenKind::PrivateIdentEsc(idx) => {
                                let idx = *idx;
                                let s = self.lexer.get_str(idx).to_owned();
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
                        if pushed_private_scope
                            && let Some((declared, _)) = self.syntax_private_scopes.last_mut()
                        {
                            declared.insert(member_name.clone());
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
                                    "Classes may not have a static property named 'prototype'"
                                        .into(),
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
                            if let Some(pre) = self.try_skip_preparsed_body() {
                                self.validate_params(
                                    &params,
                                    is_async,
                                    is_generator,
                                    false,
                                    true,
                                    true,
                                )?;
                                return Ok((params, Vec::new(), Some(Box::new(pre))));
                            }
                            if self.is_syntax_only()
                                || (!self.eager_functions && self.paren_depth == 0)
                            {
                                let pre = self.preparse_function_body_unified(
                                    false,
                                    true,
                                    None,
                                    &params,
                                    is_async,
                                    is_generator,
                                    true,
                                )?;
                                return Ok((params, Vec::new(), Some(Box::new(pre))));
                            }
                            let body = self.parse_block()?;
                            Self::check_use_strict_params(&params, &body)?;
                            self.check_params_body_lex_duplicates(&params, &body)?;
                            self.validate_params(
                                &params,
                                is_async,
                                is_generator,
                                false,
                                true,
                                true,
                            )?;
                            Ok((params, body, None))
                        })();
                        self.restore_ctx(saved);
                        let (params, body, preparsed) = m_res?;
                        let fn_name = if computed_key.is_some() {
                            None
                        } else {
                            match kind {
                                MethodKind::Getter => {
                                    let s = format!("get {member_name}");
                                    Some(self.name_table.intern(&s))
                                }
                                MethodKind::Setter => {
                                    let s = format!("set {member_name}");
                                    Some(self.name_table.intern(&s))
                                }
                                MethodKind::Normal => Some(self.name_table.intern(&member_name)),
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
                                preparsed,
                            },
                            is_static,
                            is_private,
                            kind,
                        });
                    } else {
                        if !is_private && computed_key.is_none() {
                            if is_static && member_name == "prototype" {
                                return Err(EcmaError::SyntaxError(
                                    "Classes may not have a static property named 'prototype'"
                                        .into(),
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
                            self.in_class_field_init = true;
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
                Ok(())
            })();
            let popped_private_scope = if pushed_private_scope {
                self.syntax_private_scopes.pop()
            } else {
                None
            };
            body_res?;
            if let Some((declared, refs)) = popped_private_scope {
                for r in refs {
                    if !declared.contains(&r) {
                        if let Some((_, parent_refs)) = self.syntax_private_scopes.last_mut() {
                            parent_refs.push(r);
                        } else if class_saved.class_depth > 0 && !self.syntax_scopes.is_empty() {
                            let id = self.name_table.intern(&r);
                            if let Some(scope) = self.syntax_scopes.last_mut()
                                && !scope.private_refs.contains(&id)
                            {
                                scope.private_refs.push(id);
                            }
                        } else {
                            return Err(EcmaError::SyntaxError(format!(
                                "Private field '{r}' must be declared in an enclosing class"
                            )));
                        }
                    }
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
        let syntax_only = self.is_syntax_only();
        if syntax_only {
            self.syntax_enter_block();
        }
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
                    let is_using_ahead =
                        self.is_using_decl_ahead() || self.is_await_using_decl_ahead();
                    let stmt = self.parse_stmt()?;
                    if is_using_stmt(&stmt) || (syntax_only && is_using_ahead) {
                        return Err(EcmaError::SyntaxError(
                            "using declaration cannot appear directly in a switch case clause"
                                .into(),
                        ));
                    }
                    if !syntax_only {
                        body.push(stmt);
                    }
                }
                if !syntax_only {
                    cases.push(SwitchCase { test, body });
                }
            }
            self.expect(&TokenKind::RBrace)?;
            Ok(())
        })();
        self.switch_depth -= 1;
        let exit_res = if syntax_only {
            self.syntax_exit_block()
        } else {
            Ok(())
        };
        switch_res?;
        exit_res?;
        if syntax_only {
            return Ok(Stmt::Empty);
        }
        validate_switch_redeclarations(&cases, self.is_strict, &self.name_table)?;
        Ok(Stmt::Switch(Box::new(SwitchStmt { discr, cases })))
    }

    fn parse_return(&mut self) -> EcmaResult<Stmt> {
        if !self.in_function {
            return Err(EcmaError::SyntaxError("Illegal return statement".into()));
        }
        let kw_pos = self.peek_byte_pos();
        self.advance();
        if matches!(
            self.peek(),
            TokenKind::Semi | TokenKind::RBrace | TokenKind::Eof
        ) || self.has_newline_before_current()
        {
            self.eat_semi()?;
            return Ok(Stmt::Return(None, kw_pos));
        }
        let expr = self.parse_expr()?;
        self.eat_semi()?;
        Ok(Stmt::Return(Some(expr), kw_pos))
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
        let syntax_only = self.is_syntax_only();
        if syntax_only {
            self.syntax_enter_block();
        }
        let then_res = self.parse_substatement(true);
        let then_labelled_fn = self.last_stmt_was_labelled_fn;
        let then_exit = if syntax_only {
            self.syntax_exit_block()
        } else {
            Ok(())
        };
        let then_branch = Box::new(then_res?);
        then_exit?;
        if if syntax_only {
            then_labelled_fn
        } else {
            is_labelled_function(&then_branch)
        } {
            return Err(EcmaError::SyntaxError(
                "Function declaration cannot appear in a single-statement context".into(),
            ));
        }
        let else_branch = if self.eat(&TokenKind::Else) {
            if syntax_only {
                self.syntax_enter_block();
            }
            let else_res = self.parse_substatement(true);
            let else_labelled_fn = self.last_stmt_was_labelled_fn;
            let else_exit = if syntax_only {
                self.syntax_exit_block()
            } else {
                Ok(())
            };
            let b = Box::new(else_res?);
            else_exit?;
            if if syntax_only {
                else_labelled_fn
            } else {
                is_labelled_function(&b)
            } {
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
            let binding_offset = self.peek_byte_pos();
            let pattern = self.parse_pattern()?;
            if matches!(var_kind, VarKind::Let | VarKind::Const) {
                let mut bound = Vec::new();
                collect_pattern_bound_names(&pattern, &self.name_table, &mut bound);
                if bound.iter().any(|n| n == "let") {
                    return Err(EcmaError::SyntaxError(
                        "'let' is disallowed as a lexically bound name".into(),
                    ));
                }
            } else if matches!(var_kind, VarKind::Using | VarKind::AwaitUsing) {
                match &pattern {
                    Pattern::Ident(id) if self.name_table.resolve(*id) == "let" => {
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
            let syntax_only = self.is_syntax_only();
            if self.eat(&TokenKind::Of) {
                if syntax_only {
                    let mut bound = Vec::new();
                    collect_pattern_bound_names(&pattern, &self.name_table, &mut bound);
                    if var_kind == VarKind::Var {
                        for name in &bound {
                            self.syntax_declare_var(name)?;
                        }
                        self.parse_assign_expr()?;
                        self.expect(&TokenKind::RParen)?;
                        self.parse_loop_body()?;
                    } else {
                        self.syntax_enter_block();
                        let res: EcmaResult<()> = (|| {
                            for name in &bound {
                                self.syntax_declare_lex(name)?;
                            }
                            self.parse_assign_expr()?;
                            self.expect(&TokenKind::RParen)?;
                            self.parse_loop_body()?;
                            Ok(())
                        })();
                        let exit_res = self.syntax_exit_block();
                        res?;
                        exit_res?;
                    }
                    return Ok(Stmt::Empty);
                }
                let iterable_offset = self.peek_byte_pos();
                let iterable = self.parse_assign_expr()?;
                self.expect(&TokenKind::RParen)?;
                let body = self.parse_loop_body()?;
                check_for_head_lex_bindings(var_kind, &pattern, &body, &self.name_table)?;
                return Ok(Stmt::ForOf(Box::new(ForOfStmt {
                    kind: Some(var_kind),
                    pattern,
                    iterable,
                    body,
                    is_await,
                    iterable_offset,
                    binding_offset,
                })));
            }
            if self.eat(&TokenKind::In) {
                if matches!(var_kind, VarKind::Using | VarKind::AwaitUsing) {
                    return Err(EcmaError::SyntaxError(
                        "using declaration is not allowed in for-in loop".into(),
                    ));
                }
                if syntax_only {
                    let mut bound = Vec::new();
                    collect_pattern_bound_names(&pattern, &self.name_table, &mut bound);
                    if var_kind == VarKind::Var {
                        for name in &bound {
                            self.syntax_declare_var(name)?;
                        }
                        self.parse_expr()?;
                        self.expect(&TokenKind::RParen)?;
                        self.parse_loop_body()?;
                    } else {
                        self.syntax_enter_block();
                        let res: EcmaResult<()> = (|| {
                            for name in &bound {
                                self.syntax_declare_lex(name)?;
                            }
                            self.parse_expr()?;
                            self.expect(&TokenKind::RParen)?;
                            self.parse_loop_body()?;
                            Ok(())
                        })();
                        let exit_res = self.syntax_exit_block();
                        res?;
                        exit_res?;
                    }
                    return Ok(Stmt::Empty);
                }
                let object = self.parse_expr()?;
                self.expect(&TokenKind::RParen)?;
                let body = self.parse_loop_body()?;
                check_for_head_lex_bindings(var_kind, &pattern, &body, &self.name_table)?;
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
            if syntax_only && var_kind != VarKind::Var {
                self.syntax_enter_block();
            }
            let c_for_res = (|| {
                if syntax_only {
                    let mut bound = Vec::new();
                    collect_pattern_bound_names(&pattern, &self.name_table, &mut bound);
                    for name in &bound {
                        if var_kind == VarKind::Var {
                            self.syntax_declare_var(name)?;
                        } else {
                            self.syntax_declare_lex(name)?;
                        }
                    }
                } else {
                    decls.push((pattern, first_init));
                }
                while self.eat(&TokenKind::Comma) {
                    let next_pat = self.parse_pattern()?;
                    if matches!(var_kind, VarKind::Let | VarKind::Const) {
                        let mut bound = Vec::new();
                        collect_pattern_bound_names(&next_pat, &self.name_table, &mut bound);
                        if bound.iter().any(|n| n == "let") {
                            return Err(EcmaError::SyntaxError(
                                "'let' is disallowed as a lexically bound name".into(),
                            ));
                        }
                    } else if matches!(var_kind, VarKind::Using | VarKind::AwaitUsing) {
                        match &next_pat {
                            Pattern::Ident(id) if self.name_table.resolve(*id) == "let" => {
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
                    if syntax_only {
                        let mut bound = Vec::new();
                        collect_pattern_bound_names(&next_pat, &self.name_table, &mut bound);
                        for name in &bound {
                            if var_kind == VarKind::Var {
                                self.syntax_declare_var(name)?;
                            } else {
                                self.syntax_declare_lex(name)?;
                            }
                        }
                    } else {
                        decls.push((next_pat, next_init));
                    }
                }
                self.expect(&TokenKind::Semi)?;
                if syntax_only {
                    self.parse_for_tail(None)
                } else {
                    self.parse_for_tail(Some(ForInit::Vars(var_kind, decls)))
                }
            })();
            let exit_res = if syntax_only && var_kind != VarKind::Var {
                self.syntax_exit_block()
            } else {
                Ok(())
            };
            let stmt = c_for_res?;
            exit_res?;
            return Ok(stmt);
        }
        if matches!(self.peek(), TokenKind::Ident(_) | TokenKind::IdentEsc(_))
            && matches!(self.peek_at(1), TokenKind::Of | TokenKind::In)
        {
            let binding_offset = self.peek_byte_pos();
            let name = self.expect_ident_id()?;
            if self.is_syntax_only() {
                self.record_syntax_ident_id(name);
            }
            if self.eat(&TokenKind::Of) {
                let iterable_offset = self.peek_byte_pos();
                let iterable = self.parse_assign_expr()?;
                self.expect(&TokenKind::RParen)?;
                let body = self.parse_loop_body()?;
                return Ok(Stmt::ForOf(Box::new(ForOfStmt {
                    kind: None,
                    pattern: Pattern::Ident(name),
                    iterable,
                    body,
                    is_await,
                    iterable_offset,
                    binding_offset,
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
        let syntax_only = self.is_syntax_only();
        let init_expr = self.with_allow_in(false, |p| p.parse_expr())?;
        let lhs_end_tok = self.pos;
        let lhs_end_byte = self.current_byte_pos();
        let lhs_is_pattern = if syntax_only {
            matches!(self.syntax_expr_kind, SE_OBJECT | SE_ARRAY)
        } else {
            matches!(&init_expr, Expr::Object(_) | Expr::Array(_))
        };
        if self.eat(&TokenKind::Of) {
            let lhs_is_async_ident = if syntax_only {
                self.syntax_expr_kind == SE_IDENT
            } else {
                matches!(&init_expr, Expr::Ident(id) if *id == NameId::ASYNC)
            };
            if !is_await
                && lhs_is_async_ident
                && lhs_end_tok == lhs_start_tok + 1
                && lhs_start_is_async
            {
                return Err(EcmaError::SyntaxError(
                    "The left-hand side of a for-of loop may not start with 'async'".into(),
                ));
            }
            if lhs_is_pattern && lhs_start_is_lparen {
                return Err(EcmaError::SyntaxError(
                    "Invalid left-hand side in for-of loop".into(),
                ));
            }
            self.validate_assign_target(&init_expr)?;
            if lhs_start_is_lparen || lhs_is_pattern {
                self.check_lhs_rest_trailing_comma(lhs_start_byte, lhs_end_byte)?;
            }
            let iterable = self.parse_assign_expr()?;
            self.expect(&TokenKind::RParen)?;
            let body = *self.parse_loop_body()?;
            return Ok(self.finish_for_of_lhs(init_expr, iterable, body, is_await));
        }
        if self.eat(&TokenKind::In) {
            self.validate_assign_target(&init_expr)?;
            if lhs_start_is_lparen || lhs_is_pattern {
                self.check_lhs_rest_trailing_comma(lhs_start_byte, lhs_end_byte)?;
            }
            let object = self.parse_expr()?;
            self.expect(&TokenKind::RParen)?;
            let body = *self.parse_loop_body()?;
            return Ok(self.finish_for_in_lhs(init_expr, object, body));
        }
        self.expect(&TokenKind::Semi)?;
        self.parse_for_tail(Some(ForInit::Expr(init_expr)))
    }

    fn finish_for_of_lhs(&mut self, lhs: Expr, iterable: Expr, body: Stmt, is_await: bool) -> Stmt {
        if let Expr::Ident(name) = lhs {
            return Stmt::ForOf(Box::new(ForOfStmt {
                kind: None,
                pattern: Pattern::Ident(name),
                iterable,
                body: Box::new(body),
                is_await,
                iterable_offset: u32::MAX,
                binding_offset: u32::MAX,
            }));
        }
        let tmp = self.name_table.intern("\0for_lhs");
        let assign = Stmt::Expr(
            Expr::Assign {
                op: AssignOp::Assign,
                target: Box::new(lhs),
                value: Box::new(Expr::Ident(tmp)),
                offset: u32::MAX,
            },
            u32::MAX,
        );
        Stmt::ForOf(Box::new(ForOfStmt {
            kind: Some(VarKind::Const),
            pattern: Pattern::Ident(tmp),
            iterable,
            body: Box::new(Stmt::Block(vec![assign, body])),
            is_await,
            iterable_offset: u32::MAX,
            binding_offset: u32::MAX,
        }))
    }

    fn finish_for_in_lhs(&mut self, lhs: Expr, object: Expr, body: Stmt) -> Stmt {
        if let Expr::Ident(name) = lhs {
            return Stmt::ForIn(Box::new(ForInStmt {
                kind: None,
                pattern: Pattern::Ident(name),
                object,
                body: Box::new(body),
            }));
        }
        let tmp = self.name_table.intern("\0for_lhs");
        let assign = Stmt::Expr(
            Expr::Assign {
                op: AssignOp::Assign,
                target: Box::new(lhs),
                value: Box::new(Expr::Ident(tmp)),
                offset: u32::MAX,
            },
            u32::MAX,
        );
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
                collect_pattern_bound_names(pat, &self.name_table, &mut head_names);
            }
            check_lex_head_names_vs_body(&head_names, &body, &self.name_table)?;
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
        let syntax_only = self.is_syntax_only();
        if syntax_only {
            self.syntax_enter_block();
            let block_res = self.parse_block();
            let exit_res = self.syntax_exit_block();
            block_res?;
            exit_res?;
            let has_catch = if self.eat(&TokenKind::Catch) {
                self.syntax_enter_block();
                let catch_res = (|| {
                    if self.eat(&TokenKind::LParen) {
                        let p = self.parse_pattern()?;
                        self.validate_pattern_bindings(&p)?;
                        let is_simple = matches!(p, Pattern::Ident(_));
                        let mut pat_ids = Vec::new();
                        collect_pattern_bound_ids(&p, &mut pat_ids);
                        if !is_simple {
                            let mut seen = HashSet::new();
                            for &id in &pat_ids {
                                if !seen.insert(id) {
                                    let name = self.name_table.resolve(id);
                                    return Err(EcmaError::SyntaxError(format!(
                                        "Duplicate binding '{name}' in catch parameter"
                                    )));
                                }
                            }
                        }
                        if !pat_ids.is_empty()
                            && let Some(scope) = self.syntax_scopes.last_mut()
                        {
                            let depth = scope.block_depth;
                            for id in pat_ids {
                                scope.catch_params.push((id, depth, is_simple));
                            }
                        }
                        self.expect(&TokenKind::RParen)?;
                    }
                    self.parse_block()?;
                    Ok(())
                })();
                let exit_res = self.syntax_exit_block();
                catch_res?;
                exit_res?;
                true
            } else {
                false
            };
            let has_finally = if self.eat(&TokenKind::Finally) {
                self.syntax_enter_block();
                let fin_res = self.parse_block();
                let exit_res = self.syntax_exit_block();
                fin_res?;
                exit_res?;
                true
            } else {
                false
            };
            if !has_catch && !has_finally {
                return Err(EcmaError::SyntaxError(
                    "Missing catch or finally after try".into(),
                ));
            }
            return Ok(Stmt::Empty);
        }
        let block = self.parse_block()?;
        validate_block_redeclarations(&block, self.is_strict, &self.name_table)?;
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
                Some(Pattern::Ident(id)) => {
                    let name = self.name_table.resolve(id).to_owned();
                    validate_catch_param_redeclarations(
                        std::slice::from_ref(&name),
                        &body,
                        &self.name_table,
                    )?;
                    validate_block_redeclarations(&body, self.is_strict, &self.name_table)?;
                    (Some(name), body)
                }
                Some(pat) => {
                    static NEXT_CATCH_ID: std::sync::atomic::AtomicUsize =
                        std::sync::atomic::AtomicUsize::new(0);
                    let mut pat_names = Vec::new();
                    collect_pattern_bound_names(&pat, &self.name_table, &mut pat_names);
                    let mut seen = HashSet::new();
                    for name in &pat_names {
                        if !seen.insert(name.as_str()) {
                            return Err(EcmaError::SyntaxError(format!(
                                "Duplicate binding '{name}' in catch parameter"
                            )));
                        }
                    }
                    validate_catch_param_redeclarations(&pat_names, &body, &self.name_table)?;
                    validate_block_redeclarations(&body, self.is_strict, &self.name_table)?;
                    let id = NEXT_CATCH_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let temp_name = format!("__ecmar_catch_{id}");
                    let temp_id = self.name_table.intern(&temp_name);
                    let wrapped = vec![
                        Stmt::VarDecl {
                            kind: VarKind::Let,
                            pattern: pat,
                            init: Some(Box::new(Expr::Ident(temp_id))),
                            init_offset: u32::MAX,
                        },
                        Stmt::Block(body),
                    ];
                    (Some(temp_name), wrapped)
                }
                None => {
                    validate_block_redeclarations(&body, self.is_strict, &self.name_table)?;
                    (None, body)
                }
            };
            (param, Some(body))
        } else {
            (None, None)
        };
        let finally_body = if self.eat(&TokenKind::Finally) {
            let body = self.parse_block()?;
            validate_block_redeclarations(&body, self.is_strict, &self.name_table)?;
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
        self.record_syntax_flag(PREPARSE_FLAG_HAS_WITH);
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
        match *self.advance() {
            TokenKind::String(s) => Ok(s.to_owned()),
            TokenKind::StringEsc(idx) => Ok(self.lexer.get_str(idx).to_owned()),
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
        if let Some(source) = match *self.peek() {
            TokenKind::String(s) => Some(s.to_owned()),
            TokenKind::StringEsc(idx) => Some(self.lexer.get_str(idx).to_owned()),
            _ => None,
        } {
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
        let is_source_from_default = self.is_unescaped_ident(1, "from")
            && matches!(
                self.peek_at(2),
                TokenKind::String(_) | TokenKind::StringEsc(_)
            );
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
        } else if matches!(self.peek(), TokenKind::Ident(_) | TokenKind::IdentEsc(_)) {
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
        if matches!(self.peek(), TokenKind::String(_) | TokenKind::StringEsc(_))
            && self.current_has_lone_surrogate()
        {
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
                if matches!(self.peek(), TokenKind::String(_) | TokenKind::StringEsc(_)) {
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

fn check_lex_head_names_vs_body(
    head_names: &[String],
    body: &Stmt,
    names: &NameTable,
) -> EcmaResult<()> {
    let mut seen = HashSet::new();
    for name in head_names {
        if !seen.insert(name.as_str()) {
            return Err(EcmaError::SyntaxError(format!(
                "Identifier '{name}' has already been declared"
            )));
        }
    }
    let mut var_names = Vec::new();
    collect_var_declared_names(body, names, &mut var_names);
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
    names: &NameTable,
) -> EcmaResult<()> {
    if !matches!(
        var_kind,
        VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing
    ) {
        return Ok(());
    }
    let mut head_names = Vec::new();
    collect_pattern_bound_names(pattern, names, &mut head_names);
    check_lex_head_names_vs_body(&head_names, body, names)
}

fn collect_pattern_bound_ids(pat: &Pattern, out: &mut Vec<NameId>) {
    match pat {
        Pattern::Ident(id) => out.push(*id),
        Pattern::Array(elems) => {
            for elem in elems {
                if let Some(p) = &elem.pattern {
                    collect_pattern_bound_ids(p, out);
                }
            }
        }
        Pattern::Object(props) => {
            for prop in props {
                match prop {
                    ObjectPatProp::Key { pattern, .. } => {
                        collect_pattern_bound_ids(pattern, out);
                    }
                    ObjectPatProp::Rest(id) => out.push(*id),
                }
            }
        }
    }
}

fn collect_pattern_bound_names(pat: &Pattern, names: &NameTable, out: &mut Vec<String>) {
    match pat {
        Pattern::Ident(id) => out.push(names.resolve(*id).to_owned()),
        Pattern::Array(elems) => {
            for elem in elems {
                if let Some(p) = &elem.pattern {
                    collect_pattern_bound_names(p, names, out);
                }
            }
        }
        Pattern::Object(props) => {
            for prop in props {
                match prop {
                    ObjectPatProp::Key { pattern, .. } => {
                        collect_pattern_bound_names(pattern, names, out);
                    }
                    ObjectPatProp::Rest(id) => out.push(names.resolve(*id).to_owned()),
                }
            }
        }
    }
}

fn collect_stmt_bound_names(stmt: &Stmt, names: &NameTable, out: &mut Vec<String>) {
    match stmt {
        Stmt::Function(f) => {
            if let Some(id) = f.name {
                out.push(names.resolve(id).to_owned());
            }
        }
        Stmt::Class(c) => {
            if let Some(name) = &c.name {
                out.push(name.clone());
            }
        }
        Stmt::VarDecl { pattern, .. } => collect_pattern_bound_names(pattern, names, out),
        Stmt::VarDeclList(stmts) => {
            for s in stmts {
                collect_stmt_bound_names(s, names, out);
            }
        }
        _ => {}
    }
}

fn collect_top_level_lex_names(stmt: &Stmt, names: &NameTable, out: &mut Vec<String>) {
    match stmt {
        Stmt::VarDecl {
            kind: VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing,
            pattern,
            ..
        } => collect_pattern_bound_names(pattern, names, out),
        Stmt::VarDeclList(decls) => {
            for decl in decls {
                collect_top_level_lex_names(decl, names, out);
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
    names: &NameTable,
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
            collect_pattern_bound_names(pattern, names, buf);
            for name in buf.drain(..) {
                add_strict_lexical(name, strict_lexical, plain_funcs)?;
            }
        }
        Stmt::VarDeclList(decls) => {
            for decl in decls {
                collect_lexical_names(decl, strict, names, strict_lexical, plain_funcs, buf)?;
            }
        }
        Stmt::Class(c) => {
            if let Some(name) = &c.name {
                add_strict_lexical(name.clone(), strict_lexical, plain_funcs)?;
            }
        }
        Stmt::Function(f) => {
            if let Some(id) = f.name {
                let name = names.resolve(id);
                if strict || f.is_async || f.is_generator {
                    add_strict_lexical(name.to_owned(), strict_lexical, plain_funcs)?;
                } else {
                    if strict_lexical.contains(name) {
                        return Err(EcmaError::SyntaxError(format!(
                            "Identifier '{name}' has already been declared"
                        )));
                    }
                    plain_funcs.insert(name.to_owned());
                }
            }
        }
        _ => {}
    }
    Ok(())
}

fn collect_var_declared_names(stmt: &Stmt, names: &NameTable, out: &mut Vec<String>) {
    match stmt {
        Stmt::VarDecl {
            kind: VarKind::Var,
            pattern,
            ..
        } => collect_pattern_bound_names(pattern, names, out),
        Stmt::VarDeclList(decls) => {
            for d in decls {
                collect_var_declared_names(d, names, out);
            }
        }
        Stmt::Block(stmts) => {
            for s in stmts {
                collect_var_declared_names(s, names, out);
            }
        }
        Stmt::If {
            then_branch,
            else_branch,
            ..
        } => {
            collect_var_declared_names(then_branch, names, out);
            if let Some(b) = else_branch {
                collect_var_declared_names(b, names, out);
            }
        }
        Stmt::While { body, .. }
        | Stmt::DoWhile { body, .. }
        | Stmt::With { body, .. }
        | Stmt::Labeled { body, .. } => collect_var_declared_names(body, names, out),
        Stmt::For(f) => {
            if let Some(ForInit::Vars(VarKind::Var, decls)) = &f.init {
                for (pat, _) in decls {
                    collect_pattern_bound_names(pat, names, out);
                }
            }
            collect_var_declared_names(&f.body, names, out);
        }
        Stmt::ForIn(fi) => {
            if matches!(fi.kind, Some(VarKind::Var)) {
                collect_pattern_bound_names(&fi.pattern, names, out);
            }
            collect_var_declared_names(&fi.body, names, out);
        }
        Stmt::ForOf(fo) => {
            if matches!(fo.kind, Some(VarKind::Var)) {
                collect_pattern_bound_names(&fo.pattern, names, out);
            }
            collect_var_declared_names(&fo.body, names, out);
        }
        Stmt::Switch(sw) => {
            for case in &sw.cases {
                for s in &case.body {
                    collect_var_declared_names(s, names, out);
                }
            }
        }
        Stmt::Try(t) => {
            for s in &t.block {
                collect_var_declared_names(s, names, out);
            }
            if let Some(b) = &t.catch_body {
                for s in b {
                    collect_var_declared_names(s, names, out);
                }
            }
            if let Some(b) = &t.finally_body {
                for s in b {
                    collect_var_declared_names(s, names, out);
                }
            }
        }
        _ => {}
    }
}

fn validate_catch_param_redeclarations(
    param_names: &[String],
    body: &[Stmt],
    names: &NameTable,
) -> EcmaResult<()> {
    let mut lex_names = Vec::new();
    for stmt in body {
        match stmt {
            Stmt::VarDecl {
                kind: VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing,
                pattern,
                ..
            } => collect_pattern_bound_names(pattern, names, &mut lex_names),
            Stmt::VarDeclList(decls) => {
                for decl in decls {
                    if let Stmt::VarDecl {
                        kind: VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing,
                        pattern,
                        ..
                    } = decl
                    {
                        collect_pattern_bound_names(pattern, names, &mut lex_names);
                    }
                }
            }
            Stmt::Class(class) => {
                if let Some(name) = &class.name {
                    lex_names.push(name.clone());
                }
            }
            Stmt::Function(func) => {
                if let Some(id) = func.name {
                    lex_names.push(names.resolve(id).to_owned());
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

fn validate_script_redeclarations(stmts: &[Stmt], names: &NameTable) -> EcmaResult<()> {
    let mut lex_names = HashSet::new();
    let mut buf = Vec::new();
    for stmt in stmts {
        buf.clear();
        collect_top_level_lex_names(stmt, names, &mut buf);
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
            && let Some(id) = f.name
        {
            let name = names.resolve(id);
            if lex_names.contains(name) {
                return Err(EcmaError::SyntaxError(format!(
                    "Identifier '{name}' has already been declared"
                )));
            }
        }
        collect_var_declared_names(stmt, names, &mut var_names);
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

fn validate_block_redeclarations(
    stmts: &[Stmt],
    strict: bool,
    names: &NameTable,
) -> EcmaResult<()> {
    validate_redeclarations(stmts.iter(), strict, names)
}

fn validate_switch_redeclarations(
    cases: &[SwitchCase],
    strict: bool,
    names: &NameTable,
) -> EcmaResult<()> {
    validate_redeclarations(cases.iter().flat_map(|c| c.body.iter()), strict, names)
}

fn validate_redeclarations<'a, I>(stmts: I, strict: bool, names: &NameTable) -> EcmaResult<()>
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
            names,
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
        collect_var_declared_names(stmt, names, &mut var_names);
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

fn validate_module_exports(body: &[Stmt], names: &NameTable) -> EcmaResult<()> {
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
                            if let Some(id) = f.name {
                                add_strict_lexical(
                                    names.resolve(id).to_owned(),
                                    &mut lex_names,
                                    &plain_funcs,
                                )?;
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
                    collect_lexical_names(
                        inner,
                        true,
                        names,
                        &mut lex_names,
                        &mut plain_funcs,
                        &mut buf,
                    )?;
                    collect_var_declared_names(inner, names, &mut var_names);
                    let mut bound = Vec::new();
                    collect_stmt_bound_names(inner, names, &mut bound);
                    for name in bound {
                        add_export(name)?;
                    }
                }
            },
            other => {
                collect_lexical_names(
                    other,
                    true,
                    names,
                    &mut lex_names,
                    &mut plain_funcs,
                    &mut buf,
                )?;
                collect_var_declared_names(other, names, &mut var_names);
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
                ..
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
        Expr::Ident(id) => matches!(check, InitCheck::Arguments) && *id == NameId::ARGUMENTS,
        Expr::Array(elems) => elems.iter().any(|e| match e {
            ArrayElem::Value(v) | ArrayElem::Spread(v, _) => expr_contains(v, check),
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
        Expr::Await { arg, .. } => {
            matches!(check, InitCheck::AwaitExpr) || expr_contains(arg, check)
        }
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
        Stmt::Expr(e, _) | Stmt::Throw(e) => expr_contains(e, check),
        Stmt::Return(e, _) => e.as_ref().is_some_and(|e| expr_contains(e, check)),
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
    names: &'a NameTable,
) -> EcmaResult<()> {
    for stmt in stmts {
        validate_private_names_stmt(stmt, scopes, names)?;
    }
    Ok(())
}

fn validate_private_names_stmt<'a>(
    stmt: &'a Stmt,
    scopes: &mut Vec<HashSet<&'a str>>,
    names: &'a NameTable,
) -> EcmaResult<()> {
    match stmt {
        Stmt::Empty | Stmt::Break(_) | Stmt::Continue(_) | Stmt::Import(_) => Ok(()),
        Stmt::Expr(e, _) | Stmt::Throw(e) => validate_private_names_expr(e, scopes, names),
        Stmt::Return(e, _) => {
            if let Some(expr) = e {
                validate_private_names_expr(expr, scopes, names)?;
            }
            Ok(())
        }
        Stmt::Block(stmts) | Stmt::VarDeclList(stmts) => {
            validate_private_names_stmts(stmts, scopes, names)
        }
        Stmt::VarDecl { pattern, init, .. } => {
            validate_private_names_pat(pattern, scopes, names)?;
            if let Some(expr) = init {
                validate_private_names_expr(expr, scopes, names)?;
            }
            Ok(())
        }
        Stmt::Function(f) => validate_private_names_func(f, scopes, names),
        Stmt::Class(c) => validate_private_names_class(c, scopes, names),
        Stmt::Labeled { body, .. } => validate_private_names_stmt(body, scopes, names),
        Stmt::Switch(sw) => {
            validate_private_names_expr(&sw.discr, scopes, names)?;
            for case in &sw.cases {
                if let Some(test) = &case.test {
                    validate_private_names_expr(test, scopes, names)?;
                }
                validate_private_names_stmts(&case.body, scopes, names)?;
            }
            Ok(())
        }
        Stmt::If {
            cond,
            then_branch,
            else_branch,
        } => {
            validate_private_names_expr(cond, scopes, names)?;
            validate_private_names_stmt(then_branch, scopes, names)?;
            if let Some(b) = else_branch {
                validate_private_names_stmt(b, scopes, names)?;
            }
            Ok(())
        }
        Stmt::While { cond, body } | Stmt::DoWhile { body, cond } => {
            validate_private_names_expr(cond, scopes, names)?;
            validate_private_names_stmt(body, scopes, names)
        }
        Stmt::For(f) => {
            if let Some(i) = &f.init {
                match i {
                    ForInit::Expr(e) => validate_private_names_expr(e, scopes, names)?,
                    ForInit::Vars(_, vars) => {
                        for (p, init_e) in vars {
                            validate_private_names_pat(p, scopes, names)?;
                            if let Some(e) = init_e {
                                validate_private_names_expr(e, scopes, names)?;
                            }
                        }
                    }
                }
            }
            if let Some(e) = &f.cond {
                validate_private_names_expr(e, scopes, names)?;
            }
            if let Some(e) = &f.update {
                validate_private_names_expr(e, scopes, names)?;
            }
            validate_private_names_stmt(&f.body, scopes, names)
        }
        Stmt::ForOf(fo) => {
            validate_private_names_pat(&fo.pattern, scopes, names)?;
            validate_private_names_expr(&fo.iterable, scopes, names)?;
            validate_private_names_stmt(&fo.body, scopes, names)
        }
        Stmt::ForIn(fi) => {
            validate_private_names_pat(&fi.pattern, scopes, names)?;
            validate_private_names_expr(&fi.object, scopes, names)?;
            validate_private_names_stmt(&fi.body, scopes, names)
        }
        Stmt::Try(t) => {
            validate_private_names_stmts(&t.block, scopes, names)?;
            if let Some(b) = &t.catch_body {
                validate_private_names_stmts(b, scopes, names)?;
            }
            if let Some(b) = &t.finally_body {
                validate_private_names_stmts(b, scopes, names)?;
            }
            Ok(())
        }
        Stmt::With { object, body } => {
            validate_private_names_expr(object, scopes, names)?;
            validate_private_names_stmt(body, scopes, names)
        }
        Stmt::Export(exp) => match exp.as_ref() {
            ExportDecl::Decl(inner) => validate_private_names_stmt(inner, scopes, names),
            _ => Ok(()),
        },
    }
}

fn validate_private_names_func<'a>(
    f: &'a FuncDecl,
    scopes: &mut Vec<HashSet<&'a str>>,
    names: &'a NameTable,
) -> EcmaResult<()> {
    for p in f.params.iter() {
        validate_private_names_pat(&p.pattern, scopes, names)?;
        if let Some(d) = &p.default {
            validate_private_names_expr(d, scopes, names)?;
        }
    }
    if let Some(pre) = &f.preparsed {
        for &id in pre.private_refs.iter() {
            check_private_name_in_scope(names.resolve(id), scopes)?;
        }
    }
    validate_private_names_stmts(&f.body, scopes, names)
}

fn validate_private_names_class<'a>(
    c: &'a ClassDecl,
    scopes: &mut Vec<HashSet<&'a str>>,
    names: &'a NameTable,
) -> EcmaResult<()> {
    if let Some(sc) = &c.super_class {
        validate_private_names_expr(sc, scopes, names)?;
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
                validate_private_names_expr(k, scopes, names)?;
            }
            validate_private_names_func(&m.func, scopes, names)?;
        }
        for f in &c.fields {
            if let Some(k) = &f.computed_key {
                validate_private_names_expr(k, scopes, names)?;
            }
            if let Some(init) = &f.init {
                validate_private_names_expr(init, scopes, names)?;
            }
        }
        for block in &c.static_blocks {
            validate_private_names_stmts(block, scopes, names)?;
        }
        Ok(())
    })();
    scopes.pop();
    res
}

fn validate_private_names_pat<'a>(
    pat: &'a Pattern,
    scopes: &mut Vec<HashSet<&'a str>>,
    names: &'a NameTable,
) -> EcmaResult<()> {
    match pat {
        Pattern::Ident(_) => Ok(()),
        Pattern::Array(elems) => {
            for elem in elems {
                if let Some(p) = &elem.pattern {
                    validate_private_names_pat(p, scopes, names)?;
                }
                if let Some(d) = &elem.default {
                    validate_private_names_expr(d, scopes, names)?;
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
                    ..
                } = prop
                {
                    if *computed {
                        validate_private_names_expr(key, scopes, names)?;
                    }
                    validate_private_names_pat(pattern, scopes, names)?;
                    if let Some(d) = default {
                        validate_private_names_expr(d, scopes, names)?;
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
    names: &'a NameTable,
) -> EcmaResult<()> {
    let mut result = Ok(());
    expr.all_along_spine(|node| {
        result = validate_private_names_node(node, scopes, names);
        result.is_ok()
    });
    result
}

fn validate_private_names_node<'a>(
    expr: &'a Expr,
    scopes: &mut Vec<HashSet<&'a str>>,
    names: &'a NameTable,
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
                if let ArrayElem::Value(e) | ArrayElem::Spread(e, _) = elem {
                    validate_private_names_expr(e, scopes, names)?;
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
                            validate_private_names_expr(key, scopes, names)?;
                        }
                        validate_private_names_expr(value, scopes, names)?;
                    }
                    ObjectProp::Accessor {
                        key,
                        computed,
                        func,
                        ..
                    } => {
                        if *computed {
                            validate_private_names_expr(key, scopes, names)?;
                        }
                        validate_private_names_func(func, scopes, names)?;
                    }
                    ObjectProp::Spread(e) => validate_private_names_expr(e, scopes, names)?,
                }
            }
            Ok(())
        }
        Expr::Template(tpl) => {
            for e in &tpl.exprs {
                validate_private_names_expr(e, scopes, names)?;
            }
            Ok(())
        }
        Expr::Sequence(exprs) => {
            for e in exprs {
                validate_private_names_expr(e, scopes, names)?;
            }
            Ok(())
        }
        Expr::Function(f) => validate_private_names_func(f, scopes, names),
        Expr::Class(c) => validate_private_names_class(c, scopes, names),
        Expr::Unary { arg, .. }
        | Expr::Update { target: arg, .. }
        | Expr::Await { arg, .. }
        | Expr::DynamicImport { spec: arg, .. } => validate_private_names_expr(arg, scopes, names),
        Expr::Yield { arg, .. } => {
            if let Some(a) = arg {
                validate_private_names_expr(a, scopes, names)?;
            }
            Ok(())
        }
        // Chain children are visited by the caller.
        Expr::Binary { right, .. } => validate_private_names_expr(right, scopes, names),
        Expr::Index { index, .. } => validate_private_names_expr(index, scopes, names),
        Expr::Assign { target, value, .. } => {
            validate_private_names_expr(target, scopes, names)?;
            validate_private_names_expr(value, scopes, names)
        }
        Expr::HasPrivate { name, object } => {
            validate_private_names_expr(object, scopes, names)?;
            check_private_name_in_scope(name, scopes)
        }
        Expr::OptionalChain(_) => Ok(()),
        Expr::Member { property, .. } => {
            let prop_str = names.resolve(*property);
            if prop_str.starts_with('#') {
                check_private_name_in_scope(prop_str, scopes)?;
            }
            Ok(())
        }
        Expr::Conditional {
            cond,
            then_expr,
            else_expr,
        } => {
            validate_private_names_expr(cond, scopes, names)?;
            validate_private_names_expr(then_expr, scopes, names)?;
            validate_private_names_expr(else_expr, scopes, names)
        }
        Expr::Call { args, .. } | Expr::New { args, .. } => {
            for a in args {
                match a {
                    CallArg::Value(e) | CallArg::Spread(e) => {
                        validate_private_names_expr(e, scopes, names)?;
                    }
                }
            }
            Ok(())
        }
    }
}
