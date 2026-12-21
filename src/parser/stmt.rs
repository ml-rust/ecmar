//! Statement parser and core cursor helpers for [`Parser`].

use crate::ast::{
    ClassDecl, ClassField, ClassMethod, ExportDecl, ExportSpec, ForInit, FuncDecl, ImportDecl,
    ImportSpec, MethodKind, Param, Pattern, Program, Stmt, SwitchCase, TryStmt, VarKind,
};
use crate::error::{EcmaError, EcmaResult};
use crate::lexer::{Lexer, Token, TokenKind};

/// Maximum nesting depth permitted by [`Parser`].
const MAX_PARSE_DEPTH: usize = 128;

/// Recursive-descent and Pratt parser producing an AST [`Program`].
pub struct Parser {
    pub(super) tokens: Vec<Token>,
    pub(super) pos: usize,
    pub(super) depth: usize,
    pub(super) is_module: bool,
}

impl Parser {
    /// Creates a parser from a pre-tokenized stream.
    pub fn new(tokens: Vec<Token>) -> Self {
        Self {
            tokens,
            pos: 0,
            depth: 0,
            is_module: false,
        }
    }

    pub(super) fn with_depth<T>(
        &mut self,
        f: impl FnOnce(&mut Self) -> EcmaResult<T>,
    ) -> EcmaResult<T> {
        if self.depth >= MAX_PARSE_DEPTH {
            return Err(EcmaError::SyntaxError(
                "Maximum parser nesting depth exceeded".into(),
            ));
        }
        self.depth += 1;
        let res = f(self);
        self.depth -= 1;
        res
    }

    /// Lexes and parses an ECMAScript source string into a [`Program`].
    pub fn parse_source(source: &str) -> EcmaResult<Program> {
        let tokens = Lexer::new(source).tokenize()?;
        let mut parser = Self::new(tokens);
        parser.parse_program(false)
    }

    /// Lexes and parses an ES module source string into a [`Program`].
    pub fn parse_module_source(source: &str) -> EcmaResult<Program> {
        let tokens = Lexer::new_module(source).tokenize()?;
        let mut parser = Self::new(tokens);
        parser.parse_program(true)
    }

    /// Parses a complete program until EOF.
    pub fn parse_program(&mut self, is_module: bool) -> EcmaResult<Program> {
        self.is_module = is_module;
        let mut body = Vec::new();
        while !self.is_eof() {
            body.push(self.parse_stmt()?);
        }
        Ok(Program { body, is_module })
    }

    pub(super) fn peek(&self) -> &TokenKind {
        self.tokens
            .get(self.pos)
            .map(|t| &t.kind)
            .unwrap_or(&TokenKind::Eof)
    }

    pub(super) fn peek_at(&self, offset: usize) -> &TokenKind {
        self.tokens
            .get(self.pos + offset)
            .map(|t| &t.kind)
            .unwrap_or(&TokenKind::Eof)
    }

    pub(super) fn is_eof(&self) -> bool {
        matches!(self.peek(), TokenKind::Eof)
    }

    pub(super) fn advance(&mut self) -> TokenKind {
        let tok = self
            .tokens
            .get(self.pos)
            .map(|t| t.kind.clone())
            .unwrap_or(TokenKind::Eof);
        if self.pos < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    pub(super) fn eat(&mut self, expected: &TokenKind) -> bool {
        if self.peek() == expected {
            self.advance();
            true
        } else {
            false
        }
    }

    pub(super) fn expect(&mut self, expected: &TokenKind) -> EcmaResult<()> {
        if self.eat(expected) {
            Ok(())
        } else {
            Err(EcmaError::SyntaxError(format!(
                "Expected {expected:?}, got {:?}",
                self.peek()
            )))
        }
    }

    pub(super) fn is_contextual_ident(tok: &TokenKind) -> bool {
        matches!(
            tok,
            TokenKind::Ident(_)
                | TokenKind::Of
                | TokenKind::Async
                | TokenKind::Static
                | TokenKind::Await
                | TokenKind::Yield
        )
    }

    pub(super) fn expect_ident(&mut self) -> EcmaResult<String> {
        match self.advance() {
            TokenKind::Ident(s) => Ok(s),
            TokenKind::Of => Ok("of".into()),
            TokenKind::Async => Ok("async".into()),
            TokenKind::Static => Ok("static".into()),
            TokenKind::Await => Ok("await".into()),
            TokenKind::Yield => Ok("yield".into()),
            other => Err(EcmaError::SyntaxError(format!(
                "Expected identifier, got {other:?}"
            ))),
        }
    }

    pub(super) fn eat_semi(&mut self) {
        self.eat(&TokenKind::Semi);
    }

    fn current_line(&self) -> u32 {
        self.tokens.get(self.pos).map_or(0, |t| t.span.line)
    }

    fn prev_line(&self) -> u32 {
        if self.pos == 0 {
            0
        } else {
            self.tokens.get(self.pos - 1).map_or(0, |t| t.span.line)
        }
    }

    pub(super) fn parse_stmt(&mut self) -> EcmaResult<Stmt> {
        self.with_depth(|p| p.parse_stmt_inner())
    }

    fn parse_stmt_inner(&mut self) -> EcmaResult<Stmt> {
        match self.peek() {
            TokenKind::Semi => {
                self.advance();
                Ok(Stmt::Empty)
            }
            TokenKind::LBrace => Ok(Stmt::Block(self.parse_block()?)),
            TokenKind::Let => self.parse_var_stmt(VarKind::Let),
            TokenKind::Const => self.parse_var_stmt(VarKind::Const),
            TokenKind::Var => self.parse_var_stmt(VarKind::Var),
            TokenKind::Import if !matches!(self.peek_at(1), TokenKind::Dot | TokenKind::LParen) => {
                self.parse_import_decl()
            }
            TokenKind::Export => self.parse_export_decl(),
            TokenKind::Function => Ok(Stmt::Function(self.parse_func_decl(false, true)?)),
            TokenKind::Async if matches!(self.peek_at(1), TokenKind::Function) => {
                self.advance();
                Ok(Stmt::Function(self.parse_func_decl(true, true)?))
            }
            TokenKind::Class => Ok(Stmt::Class(self.parse_class_decl(true)?)),
            TokenKind::Return => self.parse_return(),
            TokenKind::Throw => self.parse_throw(),
            TokenKind::Break => {
                self.advance();
                let label = if matches!(self.peek(), TokenKind::Ident(_))
                    && self.current_line() == self.prev_line()
                {
                    Some(self.expect_ident()?)
                } else {
                    None
                };
                self.eat_semi();
                Ok(Stmt::Break(label))
            }
            TokenKind::Continue => {
                self.advance();
                let label = if matches!(self.peek(), TokenKind::Ident(_))
                    && self.current_line() == self.prev_line()
                {
                    Some(self.expect_ident()?)
                } else {
                    None
                };
                self.eat_semi();
                Ok(Stmt::Continue(label))
            }
            TokenKind::Switch => self.parse_switch(),
            TokenKind::If => self.parse_if(),
            TokenKind::While => self.parse_while(),
            TokenKind::Do => self.parse_do_while(),
            TokenKind::For => self.parse_for(),
            TokenKind::Try => self.parse_try(),
            TokenKind::With => self.parse_with(),
            TokenKind::Ident(_) if matches!(self.peek_at(1), TokenKind::Colon) => {
                let label = self.expect_ident()?;
                self.expect(&TokenKind::Colon)?;
                let body = Box::new(self.parse_stmt()?);
                Ok(Stmt::Labeled { label, body })
            }
            _ => {
                let expr = self.parse_expr()?;
                self.eat_semi();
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

    fn parse_var_stmt(&mut self, kind: VarKind) -> EcmaResult<Stmt> {
        self.advance();
        let mut decls = Vec::new();
        loop {
            let pattern = self.parse_pattern()?;
            let init = if self.eat(&TokenKind::Eq) {
                Some(self.parse_assign_expr()?)
            } else {
                None
            };
            decls.push(Stmt::VarDecl {
                kind,
                pattern,
                init,
            });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.eat_semi();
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
        self.expect(&TokenKind::Function)?;
        let is_generator = self.eat(&TokenKind::Star);
        let name = if let TokenKind::Ident(_) = self.peek() {
            Some(self.expect_ident()?)
        } else if require_name {
            return Err(EcmaError::SyntaxError("Expected function name".into()));
        } else {
            None
        };
        let params = self.parse_params()?;
        let body = self.parse_block()?;
        Ok(FuncDecl {
            name,
            params,
            body,
            is_async,
            is_generator,
            is_arrow: false,
        })
    }

    pub(super) fn parse_class_decl(&mut self, require_name: bool) -> EcmaResult<ClassDecl> {
        self.expect(&TokenKind::Class)?;
        let name = if let TokenKind::Ident(_) = self.peek() {
            Some(self.expect_ident()?)
        } else if require_name {
            return Err(EcmaError::SyntaxError("Expected class name".into()));
        } else {
            None
        };
        let super_class = if self.eat(&TokenKind::Extends) {
            Some(Box::new(self.parse_left_hand_expr()?))
        } else {
            None
        };
        self.expect(&TokenKind::LBrace)?;
        let mut methods = Vec::new();
        let mut fields = Vec::new();
        let mut static_blocks = Vec::new();
        while !matches!(self.peek(), TokenKind::RBrace | TokenKind::Eof) {
            if self.eat(&TokenKind::Semi) {
                continue;
            }
            let is_static = self.eat(&TokenKind::Static);
            if is_static && matches!(self.peek(), TokenKind::LBrace) {
                static_blocks.push(self.parse_block()?);
                continue;
            }
            let is_async = matches!(self.peek(), TokenKind::Async)
                && !matches!(
                    self.peek_at(1),
                    TokenKind::LParen | TokenKind::Eq | TokenKind::Semi | TokenKind::RBrace
                );
            if is_async {
                self.advance();
            }
            let is_generator = self.eat(&TokenKind::Star);
            let kind = if !is_async && !is_generator {
                match self.peek() {
                    TokenKind::Ident(s)
                        if s == "get"
                            && !matches!(
                                self.peek_at(1),
                                TokenKind::LParen
                                    | TokenKind::Eq
                                    | TokenKind::Semi
                                    | TokenKind::RBrace
                            ) =>
                    {
                        self.advance();
                        MethodKind::Getter
                    }
                    TokenKind::Ident(s)
                        if s == "set"
                            && !matches!(
                                self.peek_at(1),
                                TokenKind::LParen
                                    | TokenKind::Eq
                                    | TokenKind::Semi
                                    | TokenKind::RBrace
                            ) =>
                    {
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
                match self.peek().clone() {
                    TokenKind::PrivateIdent(s) => {
                        self.advance();
                        (s, None, true)
                    }
                    _ => (self.expect_property_name()?, None, false),
                }
            };
            if is_async || is_generator || matches!(self.peek(), TokenKind::LParen) {
                let params = self.parse_params()?;
                let body = self.parse_block()?;
                let fn_name = if computed_key.is_some() {
                    None
                } else {
                    Some(member_name.clone())
                };
                methods.push(ClassMethod {
                    name: member_name,
                    computed_key,
                    func: FuncDecl {
                        name: fn_name,
                        params,
                        body,
                        is_async,
                        is_generator,
                        is_arrow: false,
                    },
                    is_static,
                    is_private,
                    kind,
                });
            } else if computed_key.is_some() {
                return Err(EcmaError::SyntaxError(
                    "Expected '(' for computed class method".into(),
                ));
            } else {
                let init = if self.eat(&TokenKind::Eq) {
                    Some(self.parse_assign_expr()?)
                } else {
                    None
                };
                self.eat_semi();
                fields.push(ClassField {
                    name: member_name,
                    init,
                    is_static,
                    is_private,
                });
            }
        }
        self.expect(&TokenKind::RBrace)?;
        Ok(ClassDecl {
            name,
            super_class,
            methods,
            fields,
            static_blocks,
        })
    }

    fn parse_switch(&mut self) -> EcmaResult<Stmt> {
        self.advance();
        self.expect(&TokenKind::LParen)?;
        let discr = self.parse_expr()?;
        self.expect(&TokenKind::RParen)?;
        self.expect(&TokenKind::LBrace)?;
        let mut cases = Vec::new();
        while !matches!(self.peek(), TokenKind::RBrace | TokenKind::Eof) {
            let test = if self.eat(&TokenKind::Case) {
                let expr = self.parse_expr()?;
                self.expect(&TokenKind::Colon)?;
                Some(expr)
            } else if self.eat(&TokenKind::Default) {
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
                body.push(self.parse_stmt()?);
            }
            cases.push(SwitchCase { test, body });
        }
        self.expect(&TokenKind::RBrace)?;
        Ok(Stmt::Switch { discr, cases })
    }

    fn parse_return(&mut self) -> EcmaResult<Stmt> {
        self.advance();
        if matches!(
            self.peek(),
            TokenKind::Semi | TokenKind::RBrace | TokenKind::Eof
        ) {
            self.eat_semi();
            return Ok(Stmt::Return(None));
        }
        let expr = self.parse_expr()?;
        self.eat_semi();
        Ok(Stmt::Return(Some(expr)))
    }

    fn parse_throw(&mut self) -> EcmaResult<Stmt> {
        self.advance();
        let expr = self.parse_expr()?;
        self.eat_semi();
        Ok(Stmt::Throw(expr))
    }

    fn parse_if(&mut self) -> EcmaResult<Stmt> {
        self.advance();
        self.expect(&TokenKind::LParen)?;
        let cond = self.parse_expr()?;
        self.expect(&TokenKind::RParen)?;
        let then_branch = Box::new(self.parse_stmt()?);
        let else_branch = if self.eat(&TokenKind::Else) {
            Some(Box::new(self.parse_stmt()?))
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
        let body = Box::new(self.parse_stmt()?);
        Ok(Stmt::While { cond, body })
    }

    fn parse_do_while(&mut self) -> EcmaResult<Stmt> {
        self.advance();
        let body = Box::new(self.parse_stmt()?);
        self.expect(&TokenKind::While)?;
        self.expect(&TokenKind::LParen)?;
        let cond = self.parse_expr()?;
        self.expect(&TokenKind::RParen)?;
        self.eat_semi();
        Ok(Stmt::DoWhile { body, cond })
    }

    fn parse_for(&mut self) -> EcmaResult<Stmt> {
        self.advance();
        let is_await = self.eat(&TokenKind::Await);
        self.expect(&TokenKind::LParen)?;
        if self.eat(&TokenKind::Semi) {
            return self.parse_for_tail(None);
        }
        let kind = match self.peek() {
            TokenKind::Let => Some(VarKind::Let),
            TokenKind::Const => Some(VarKind::Const),
            TokenKind::Var => Some(VarKind::Var),
            _ => None,
        };
        if let Some(var_kind) = kind {
            self.advance();
            let pattern = self.parse_pattern()?;
            if self.eat(&TokenKind::Of) {
                let iterable = self.parse_expr()?;
                self.expect(&TokenKind::RParen)?;
                let body = Box::new(self.parse_stmt()?);
                return Ok(Stmt::ForOf {
                    kind: Some(var_kind),
                    pattern,
                    iterable,
                    body,
                    is_await,
                });
            }
            if self.eat(&TokenKind::In) {
                let object = self.parse_expr()?;
                self.expect(&TokenKind::RParen)?;
                let body = Box::new(self.parse_stmt()?);
                return Ok(Stmt::ForIn {
                    kind: Some(var_kind),
                    pattern,
                    object,
                    body,
                });
            }
            let mut decls = Vec::new();
            let first_init = if self.eat(&TokenKind::Eq) {
                Some(self.parse_assign_expr()?)
            } else {
                None
            };
            decls.push((pattern, first_init));
            while self.eat(&TokenKind::Comma) {
                let next_pat = self.parse_pattern()?;
                let next_init = if self.eat(&TokenKind::Eq) {
                    Some(self.parse_assign_expr()?)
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
                let iterable = self.parse_expr()?;
                self.expect(&TokenKind::RParen)?;
                let body = Box::new(self.parse_stmt()?);
                return Ok(Stmt::ForOf {
                    kind: None,
                    pattern: Pattern::Ident(name),
                    iterable,
                    body,
                    is_await,
                });
            }
            self.expect(&TokenKind::In)?;
            let object = self.parse_expr()?;
            self.expect(&TokenKind::RParen)?;
            let body = Box::new(self.parse_stmt()?);
            return Ok(Stmt::ForIn {
                kind: None,
                pattern: Pattern::Ident(name),
                object,
                body,
            });
        }
        let init_expr = self.parse_expr()?;
        self.expect(&TokenKind::Semi)?;
        self.parse_for_tail(Some(ForInit::Expr(init_expr)))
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
        let body = Box::new(self.parse_stmt()?);
        Ok(Stmt::For {
            init,
            cond,
            update,
            body,
        })
    }

    fn parse_try(&mut self) -> EcmaResult<Stmt> {
        self.advance();
        let block = self.parse_block()?;
        let (catch_param, catch_body) = if self.eat(&TokenKind::Catch) {
            let param = if self.eat(&TokenKind::LParen) {
                let p = self.expect_ident()?;
                self.expect(&TokenKind::RParen)?;
                Some(p)
            } else {
                None
            };
            (param, Some(self.parse_block()?))
        } else {
            (None, None)
        };
        let finally_body = if self.eat(&TokenKind::Finally) {
            Some(self.parse_block()?)
        } else {
            None
        };
        Ok(Stmt::Try(TryStmt {
            block,
            catch_param,
            catch_body,
            finally_body,
        }))
    }

    fn parse_with(&mut self) -> EcmaResult<Stmt> {
        if self.is_module {
            return Err(EcmaError::SyntaxError(
                "Strict mode code may not include a with statement".into(),
            ));
        }
        self.advance();
        self.expect(&TokenKind::LParen)?;
        let object = self.parse_expr()?;
        self.expect(&TokenKind::RParen)?;
        let body = Box::new(self.parse_stmt()?);
        Ok(Stmt::With { object, body })
    }

    fn eat_contextual(&mut self, word: &str) -> bool {
        if matches!(self.peek(), TokenKind::Ident(s) if s == word) {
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
            TokenKind::String(s) => Ok(s),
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
        while !matches!(self.peek(), TokenKind::RBrace | TokenKind::Eof) {
            let key = self.expect_property_name()?;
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
        if let TokenKind::String(source) = self.peek().clone() {
            self.advance();
            let import_type = self.parse_import_attributes()?;
            self.eat_semi();
            return Ok(Stmt::Import(ImportDecl {
                default_binding: None,
                namespace_binding: None,
                named: Vec::new(),
                source,
                import_type,
            }));
        }
        let mut default_binding = None;
        let mut namespace_binding = None;
        let mut named = Vec::new();
        if matches!(self.peek(), TokenKind::Ident(_)) {
            default_binding = Some(self.expect_ident()?);
            if self.eat(&TokenKind::Comma) {
                self.parse_import_clause_tail(&mut namespace_binding, &mut named)?;
            }
        } else {
            self.parse_import_clause_tail(&mut namespace_binding, &mut named)?;
        }
        self.expect_contextual("from")?;
        let source = self.expect_string_lit()?;
        let import_type = self.parse_import_attributes()?;
        self.eat_semi();
        Ok(Stmt::Import(ImportDecl {
            default_binding,
            namespace_binding,
            named,
            source,
            import_type,
        }))
    }

    fn parse_import_clause_tail(
        &mut self,
        namespace_binding: &mut Option<String>,
        named: &mut Vec<ImportSpec>,
    ) -> EcmaResult<()> {
        if self.eat(&TokenKind::Star) {
            self.expect_contextual("as")?;
            *namespace_binding = Some(self.expect_ident()?);
            return Ok(());
        }
        self.expect(&TokenKind::LBrace)?;
        while !matches!(self.peek(), TokenKind::RBrace | TokenKind::Eof) {
            let imported = self.expect_property_name()?;
            let local = if self.eat_contextual("as") {
                self.expect_ident()?
            } else {
                imported.clone()
            };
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
            let expr = match self.peek() {
                TokenKind::Function => {
                    crate::ast::Expr::Function(self.parse_func_decl(false, false)?)
                }
                TokenKind::Async if matches!(self.peek_at(1), TokenKind::Function) => {
                    self.advance();
                    crate::ast::Expr::Function(self.parse_func_decl(true, false)?)
                }
                TokenKind::Class => crate::ast::Expr::Class(self.parse_class_decl(false)?),
                _ => {
                    let e = self.parse_assign_expr()?;
                    self.eat_semi();
                    e
                }
            };
            return Ok(Stmt::Export(ExportDecl::Default(Box::new(expr))));
        }
        if self.eat(&TokenKind::Star) {
            let namespace = if self.eat_contextual("as") {
                Some(self.expect_ident()?)
            } else {
                None
            };
            self.expect_contextual("from")?;
            let source = self.expect_string_lit()?;
            let import_type = self.parse_import_attributes()?;
            self.eat_semi();
            return Ok(Stmt::Export(ExportDecl::All {
                namespace,
                source,
                import_type,
            }));
        }
        if self.eat(&TokenKind::LBrace) {
            let mut specs = Vec::new();
            while !matches!(self.peek(), TokenKind::RBrace | TokenKind::Eof) {
                let local = self.expect_property_name()?;
                let exported = if self.eat_contextual("as") {
                    self.expect_property_name()?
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
            self.eat_semi();
            return Ok(Stmt::Export(ExportDecl::Named {
                specs,
                source,
                import_type,
            }));
        }
        let decl = self.parse_stmt()?;
        Ok(Stmt::Export(ExportDecl::Decl(Box::new(decl))))
    }
}
