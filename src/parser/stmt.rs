//! Statement parser and core cursor helpers for [`Parser`].

use crate::ast::{
    ClassDecl, ClassMethod, ForInit, FuncDecl, Param, Program, Stmt, TryStmt, VarKind,
};
use crate::error::{EcmaError, EcmaResult};
use crate::lexer::{Lexer, Token, TokenKind};

/// Maximum nesting depth permitted by [`Parser`].
const MAX_PARSE_DEPTH: usize = 256;

/// Recursive-descent and Pratt parser producing an AST [`Program`].
pub struct Parser {
    pub(super) tokens: Vec<Token>,
    pub(super) pos: usize,
    pub(super) depth: usize,
}

impl Parser {
    /// Creates a parser from a pre-tokenized stream.
    pub fn new(tokens: Vec<Token>) -> Self {
        Self {
            tokens,
            pos: 0,
            depth: 0,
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
        parser.parse_program()
    }

    /// Parses a complete program until EOF.
    pub fn parse_program(&mut self) -> EcmaResult<Program> {
        let mut body = Vec::new();
        while !self.is_eof() {
            body.push(self.parse_stmt()?);
        }
        Ok(Program { body })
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

    pub(super) fn expect_ident(&mut self) -> EcmaResult<String> {
        match self.advance() {
            TokenKind::Ident(s) => Ok(s),
            other => Err(EcmaError::SyntaxError(format!(
                "Expected identifier, got {other:?}"
            ))),
        }
    }

    pub(super) fn eat_semi(&mut self) {
        self.eat(&TokenKind::Semi);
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
                self.eat_semi();
                Ok(Stmt::Break)
            }
            TokenKind::Continue => {
                self.advance();
                self.eat_semi();
                Ok(Stmt::Continue)
            }
            TokenKind::If => self.parse_if(),
            TokenKind::While => self.parse_while(),
            TokenKind::Do => self.parse_do_while(),
            TokenKind::For => self.parse_for(),
            TokenKind::Try => self.parse_try(),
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
            let name = self.expect_ident()?;
            let init = if self.eat(&TokenKind::Eq) {
                Some(self.parse_assign_expr()?)
            } else {
                None
            };
            decls.push(Stmt::VarDecl { kind, name, init });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.eat_semi();
        if decls.len() == 1 {
            Ok(decls.pop().unwrap_or(Stmt::Empty))
        } else {
            Ok(Stmt::Block(decls))
        }
    }

    pub(super) fn parse_params(&mut self) -> EcmaResult<Vec<Param>> {
        self.expect(&TokenKind::LParen)?;
        let mut params = Vec::new();
        while !matches!(self.peek(), TokenKind::RParen | TokenKind::Eof) {
            let is_rest = self.eat(&TokenKind::Ellipsis);
            let name = self.expect_ident()?;
            let default = if !is_rest && self.eat(&TokenKind::Eq) {
                Some(self.parse_assign_expr()?)
            } else {
                None
            };
            params.push(Param {
                name,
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
        while !matches!(self.peek(), TokenKind::RBrace | TokenKind::Eof) {
            if self.eat(&TokenKind::Semi) {
                continue;
            }
            let is_static = self.eat(&TokenKind::Static);
            let is_async = matches!(self.peek(), TokenKind::Async)
                && !matches!(self.peek_at(1), TokenKind::LParen);
            if is_async {
                self.advance();
            }
            let method_name = self.expect_property_name()?;
            let params = self.parse_params()?;
            let body = self.parse_block()?;
            methods.push(ClassMethod {
                name: method_name.clone(),
                func: FuncDecl {
                    name: Some(method_name),
                    params,
                    body,
                    is_async,
                    is_arrow: false,
                },
                is_static,
            });
        }
        self.expect(&TokenKind::RBrace)?;
        Ok(ClassDecl {
            name,
            super_class,
            methods,
        })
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
            let name = self.expect_ident()?;
            if self.eat(&TokenKind::Of) {
                let iterable = self.parse_expr()?;
                self.expect(&TokenKind::RParen)?;
                let body = Box::new(self.parse_stmt()?);
                return Ok(Stmt::ForOf {
                    kind: Some(var_kind),
                    name,
                    iterable,
                    body,
                });
            }
            if self.eat(&TokenKind::In) {
                let object = self.parse_expr()?;
                self.expect(&TokenKind::RParen)?;
                let body = Box::new(self.parse_stmt()?);
                return Ok(Stmt::ForIn {
                    kind: Some(var_kind),
                    name,
                    object,
                    body,
                });
            }
            let init = if self.eat(&TokenKind::Eq) {
                Some(self.parse_assign_expr()?)
            } else {
                None
            };
            self.expect(&TokenKind::Semi)?;
            return self.parse_for_tail(Some(ForInit::Var(var_kind, name, init)));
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
                    name,
                    iterable,
                    body,
                });
            }
            self.expect(&TokenKind::In)?;
            let object = self.parse_expr()?;
            self.expect(&TokenKind::RParen)?;
            let body = Box::new(self.parse_stmt()?);
            return Ok(Stmt::ForIn {
                kind: None,
                name,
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
}
