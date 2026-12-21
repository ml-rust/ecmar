//! Expression parser implementing ECMAScript precedence, arrow functions, and literals.

use crate::ast::{
    ArrayElem, AssignOp, BinOp, CallArg, Expr, FuncDecl, ObjectProp, Param, Pattern, Stmt, UnaryOp,
};
use crate::error::{EcmaError, EcmaResult};
use crate::lexer::TokenKind;
use crate::parser::Parser;

impl Parser {
    pub(super) fn parse_expr(&mut self) -> EcmaResult<Expr> {
        let first = self.parse_assign_expr()?;
        if !self.eat(&TokenKind::Comma) {
            return Ok(first);
        }
        let mut exprs = vec![first];
        loop {
            exprs.push(self.parse_assign_expr()?);
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        Ok(Expr::Sequence(exprs))
    }

    pub(super) fn parse_assign_expr(&mut self) -> EcmaResult<Expr> {
        self.with_depth(|p| p.parse_assign_expr_inner())
    }

    fn parse_assign_expr_inner(&mut self) -> EcmaResult<Expr> {
        if let Some(arrow) = self.try_parse_arrow()? {
            return Ok(arrow);
        }
        let left = self.parse_conditional()?;
        let op = match self.peek() {
            TokenKind::Eq => Some(AssignOp::Assign),
            TokenKind::PlusEq => Some(AssignOp::Add),
            TokenKind::MinusEq => Some(AssignOp::Sub),
            TokenKind::StarEq => Some(AssignOp::Mul),
            TokenKind::SlashEq => Some(AssignOp::Div),
            TokenKind::PercentEq => Some(AssignOp::Mod),
            TokenKind::StarStarEq => Some(AssignOp::Pow),
            TokenKind::AmpEq => Some(AssignOp::BitAnd),
            TokenKind::PipeEq => Some(AssignOp::BitOr),
            TokenKind::CaretEq => Some(AssignOp::BitXor),
            TokenKind::ShlEq => Some(AssignOp::Shl),
            TokenKind::ShrEq => Some(AssignOp::Shr),
            TokenKind::UShrEq => Some(AssignOp::UShr),
            TokenKind::AndAndEq => Some(AssignOp::And),
            TokenKind::OrOrEq => Some(AssignOp::Or),
            TokenKind::NullishEq => Some(AssignOp::Nullish),
            _ => None,
        };
        if let Some(assign_op) = op {
            self.advance();
            let value = self.parse_assign_expr()?;
            return Ok(Expr::Assign {
                op: assign_op,
                target: Box::new(left),
                value: Box::new(value),
            });
        }
        Ok(left)
    }

    #[inline(never)]
    fn try_parse_arrow(&mut self) -> EcmaResult<Option<Expr>> {
        let save = self.pos;
        let is_async = if matches!(self.peek(), TokenKind::Async)
            && matches!(self.peek_at(1), TokenKind::LParen | TokenKind::Ident(_))
        {
            self.advance();
            true
        } else {
            false
        };

        let params_opt = match self.peek() {
            tok if Parser::is_contextual_ident(tok)
                && matches!(self.peek_at(1), TokenKind::Arrow) =>
            {
                let name = self.expect_ident()?;
                Some(vec![Param {
                    pattern: Pattern::Ident(name),
                    default: None,
                    is_rest: false,
                }])
            }
            TokenKind::LParen => match self.parse_params() {
                Ok(p) if matches!(self.peek(), TokenKind::Arrow) => Some(p),
                _ => None,
            },
            _ => None,
        };

        if let Some(params) = params_opt
            && self.eat(&TokenKind::Arrow)
        {
            let body = if matches!(self.peek(), TokenKind::LBrace) {
                self.parse_block()?
            } else {
                let expr = self.parse_assign_expr()?;
                vec![Stmt::Return(Some(expr))]
            };
            return Ok(Some(Expr::Function(FuncDecl {
                name: None,
                params,
                body,
                is_async,
                is_generator: false,
                is_arrow: true,
            })));
        }

        self.pos = save;
        Ok(None)
    }

    fn parse_conditional(&mut self) -> EcmaResult<Expr> {
        let cond = self.parse_binary(1)?;
        if !self.eat(&TokenKind::Question) {
            return Ok(cond);
        }
        let then_expr = self.parse_assign_expr()?;
        self.expect(&TokenKind::Colon)?;
        let else_expr = self.parse_assign_expr()?;
        Ok(Expr::Conditional {
            cond: Box::new(cond),
            then_expr: Box::new(then_expr),
            else_expr: Box::new(else_expr),
        })
    }

    fn binary_bp(kind: &TokenKind) -> Option<(u8, u8, BinOp)> {
        let (l_bp, r_bp, op) = match kind {
            TokenKind::Nullish => (2, 3, BinOp::Nullish),
            TokenKind::OrOr => (2, 3, BinOp::Or),
            TokenKind::AndAnd => (4, 5, BinOp::And),
            TokenKind::Pipe => (6, 7, BinOp::BitOr),
            TokenKind::Caret => (8, 9, BinOp::BitXor),
            TokenKind::Amp => (10, 11, BinOp::BitAnd),
            TokenKind::EqEq => (12, 13, BinOp::EqEq),
            TokenKind::BangEq => (12, 13, BinOp::BangEq),
            TokenKind::EqEqEq => (12, 13, BinOp::StrictEq),
            TokenKind::BangEqEq => (12, 13, BinOp::StrictNe),
            TokenKind::Lt => (14, 15, BinOp::Lt),
            TokenKind::LtEq => (14, 15, BinOp::LtEq),
            TokenKind::Gt => (14, 15, BinOp::Gt),
            TokenKind::GtEq => (14, 15, BinOp::GtEq),
            TokenKind::In => (14, 15, BinOp::In),
            TokenKind::Instanceof => (14, 15, BinOp::Instanceof),
            TokenKind::Shl => (16, 17, BinOp::Shl),
            TokenKind::Shr => (16, 17, BinOp::Shr),
            TokenKind::UShr => (16, 17, BinOp::UShr),
            TokenKind::Plus => (18, 19, BinOp::Add),
            TokenKind::Minus => (18, 19, BinOp::Sub),
            TokenKind::Star => (20, 21, BinOp::Mul),
            TokenKind::Slash => (20, 21, BinOp::Div),
            TokenKind::Percent => (20, 21, BinOp::Mod),
            TokenKind::StarStar => (23, 22, BinOp::Pow),
            _ => return None,
        };
        Some((l_bp, r_bp, op))
    }

    fn parse_binary(&mut self, min_bp: u8) -> EcmaResult<Expr> {
        let mut left = if min_bp <= 14
            && matches!(self.peek_at(1), TokenKind::In)
            && let TokenKind::PrivateIdent(name) = self.peek().clone()
        {
            self.advance();
            self.advance();
            let object = self.parse_binary(15)?;
            Expr::HasPrivate {
                name,
                object: Box::new(object),
            }
        } else {
            self.parse_unary()?
        };
        while let Some((l_bp, r_bp, op)) = Self::binary_bp(self.peek()) {
            if l_bp < min_bp {
                break;
            }
            self.advance();
            let right = self.parse_binary(r_bp)?;
            left = Expr::Binary {
                op,
                left: Box::new(left),
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    fn parse_unary(&mut self) -> EcmaResult<Expr> {
        self.with_depth(|p| p.parse_unary_inner())
    }

    fn parse_unary_inner(&mut self) -> EcmaResult<Expr> {
        match self.peek() {
            TokenKind::Await => {
                self.advance();
                Ok(Expr::Await(Box::new(self.parse_unary()?)))
            }
            TokenKind::Yield => {
                self.advance();
                let delegate = self.eat(&TokenKind::Star);
                let arg = if matches!(
                    self.peek(),
                    TokenKind::Semi
                        | TokenKind::RBrace
                        | TokenKind::RParen
                        | TokenKind::RBracket
                        | TokenKind::Comma
                        | TokenKind::Colon
                        | TokenKind::Eof
                ) && !delegate
                {
                    None
                } else {
                    Some(Box::new(self.parse_assign_expr()?))
                };
                Ok(Expr::Yield { arg, delegate })
            }
            TokenKind::PlusPlus => {
                self.advance();
                Ok(Expr::Update {
                    target: Box::new(self.parse_unary()?),
                    increment: true,
                    prefix: true,
                })
            }
            TokenKind::MinusMinus => {
                self.advance();
                Ok(Expr::Update {
                    target: Box::new(self.parse_unary()?),
                    increment: false,
                    prefix: true,
                })
            }
            TokenKind::Minus => {
                self.advance();
                Ok(Expr::Unary {
                    op: UnaryOp::Neg,
                    arg: Box::new(self.parse_unary()?),
                })
            }
            TokenKind::Plus => {
                self.advance();
                Ok(Expr::Unary {
                    op: UnaryOp::Pos,
                    arg: Box::new(self.parse_unary()?),
                })
            }
            TokenKind::Bang => {
                self.advance();
                Ok(Expr::Unary {
                    op: UnaryOp::Not,
                    arg: Box::new(self.parse_unary()?),
                })
            }
            TokenKind::Tilde => {
                self.advance();
                Ok(Expr::Unary {
                    op: UnaryOp::BitNot,
                    arg: Box::new(self.parse_unary()?),
                })
            }
            TokenKind::Typeof => {
                self.advance();
                Ok(Expr::Unary {
                    op: UnaryOp::Typeof,
                    arg: Box::new(self.parse_unary()?),
                })
            }
            TokenKind::Void => {
                self.advance();
                Ok(Expr::Unary {
                    op: UnaryOp::Void,
                    arg: Box::new(self.parse_unary()?),
                })
            }
            TokenKind::Delete => {
                self.advance();
                Ok(Expr::Unary {
                    op: UnaryOp::Delete,
                    arg: Box::new(self.parse_unary()?),
                })
            }
            _ => self.parse_postfix(),
        }
    }

    fn parse_postfix(&mut self) -> EcmaResult<Expr> {
        let mut expr = self.parse_left_hand_expr()?;
        if self.eat(&TokenKind::PlusPlus) {
            expr = Expr::Update {
                target: Box::new(expr),
                increment: true,
                prefix: false,
            };
        } else if self.eat(&TokenKind::MinusMinus) {
            expr = Expr::Update {
                target: Box::new(expr),
                increment: false,
                prefix: false,
            };
        }
        Ok(expr)
    }

    pub(super) fn parse_left_hand_expr(&mut self) -> EcmaResult<Expr> {
        let mut expr = if self.eat(&TokenKind::New) {
            if self.eat(&TokenKind::Dot) {
                let prop = self.expect_ident()?;
                if prop != "target" {
                    return Err(EcmaError::SyntaxError(format!(
                        "Expected 'target' after 'new.', got '{prop}'"
                    )));
                }
                Expr::Ident("undefined".into())
            } else {
                let callee = self.parse_member_base()?;
                let args = if matches!(self.peek(), TokenKind::LParen) {
                    self.parse_arg_list()?
                } else {
                    Vec::new()
                };
                Expr::New {
                    callee: Box::new(callee),
                    args,
                }
            }
        } else {
            self.parse_primary()?
        };

        loop {
            match self.peek().clone() {
                TokenKind::TemplateNoSub { cooked, raw } => {
                    self.advance();
                    let args =
                        Self::build_tagged_template_args(vec![cooked], vec![raw], Vec::new());
                    expr = Expr::Call {
                        callee: Box::new(expr),
                        args,
                        optional: false,
                    };
                }
                TokenKind::TemplateHead { cooked, raw } => {
                    let (parts, raw_parts, exprs) = self.parse_template_parts(cooked, raw)?;
                    let args = Self::build_tagged_template_args(parts, raw_parts, exprs);
                    expr = Expr::Call {
                        callee: Box::new(expr),
                        args,
                        optional: false,
                    };
                }
                TokenKind::Dot => {
                    self.advance();
                    let property = match self.peek().clone() {
                        TokenKind::PrivateIdent(s) => {
                            self.advance();
                            s
                        }
                        _ => self.expect_property_name()?,
                    };
                    expr = Expr::Member {
                        object: Box::new(expr),
                        property,
                        optional: false,
                    };
                }
                TokenKind::LBracket => {
                    self.advance();
                    let index = self.parse_expr()?;
                    self.expect(&TokenKind::RBracket)?;
                    expr = Expr::Index {
                        object: Box::new(expr),
                        index: Box::new(index),
                        optional: false,
                    };
                }
                TokenKind::LParen => {
                    let args = self.parse_arg_list()?;
                    expr = Expr::Call {
                        callee: Box::new(expr),
                        args,
                        optional: false,
                    };
                }
                TokenKind::QuestionDot => {
                    self.advance();
                    if matches!(self.peek(), TokenKind::LBracket) {
                        self.advance();
                        let index = self.parse_expr()?;
                        self.expect(&TokenKind::RBracket)?;
                        expr = Expr::Index {
                            object: Box::new(expr),
                            index: Box::new(index),
                            optional: true,
                        };
                    } else if matches!(self.peek(), TokenKind::LParen) {
                        let args = self.parse_arg_list()?;
                        expr = Expr::Call {
                            callee: Box::new(expr),
                            args,
                            optional: true,
                        };
                    } else {
                        let property = match self.peek().clone() {
                            TokenKind::PrivateIdent(s) => {
                                self.advance();
                                s
                            }
                            _ => self.expect_property_name()?,
                        };
                        expr = Expr::Member {
                            object: Box::new(expr),
                            property,
                            optional: true,
                        };
                    }
                }
                _ => break,
            }
        }
        Ok(expr)
    }

    fn parse_member_base(&mut self) -> EcmaResult<Expr> {
        let mut expr = self.parse_primary()?;
        loop {
            match self.peek() {
                TokenKind::Dot => {
                    self.advance();
                    let property = match self.peek().clone() {
                        TokenKind::PrivateIdent(s) => {
                            self.advance();
                            s
                        }
                        _ => self.expect_property_name()?,
                    };
                    expr = Expr::Member {
                        object: Box::new(expr),
                        property,
                        optional: false,
                    };
                }
                TokenKind::LBracket => {
                    self.advance();
                    let index = self.parse_expr()?;
                    self.expect(&TokenKind::RBracket)?;
                    expr = Expr::Index {
                        object: Box::new(expr),
                        index: Box::new(index),
                        optional: false,
                    };
                }
                _ => break,
            }
        }
        Ok(expr)
    }

    fn parse_arg_list(&mut self) -> EcmaResult<Vec<CallArg>> {
        self.expect(&TokenKind::LParen)?;
        let mut args = Vec::new();
        while !matches!(self.peek(), TokenKind::RParen | TokenKind::Eof) {
            if self.eat(&TokenKind::Ellipsis) {
                args.push(CallArg::Spread(self.parse_assign_expr()?));
            } else {
                args.push(CallArg::Value(self.parse_assign_expr()?));
            }
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RParen)?;
        Ok(args)
    }

    pub(super) fn expect_property_name(&mut self) -> EcmaResult<String> {
        match self.advance() {
            TokenKind::Ident(s) => Ok(s),
            TokenKind::String(s) => Ok(s),
            TokenKind::Number(n) => Ok(n.to_string()),
            TokenKind::True => Ok("true".into()),
            TokenKind::False => Ok("false".into()),
            TokenKind::Null => Ok("null".into()),
            TokenKind::Let => Ok("let".into()),
            TokenKind::Const => Ok("const".into()),
            TokenKind::Var => Ok("var".into()),
            TokenKind::Function => Ok("function".into()),
            TokenKind::Async => Ok("async".into()),
            TokenKind::Await => Ok("await".into()),
            TokenKind::Yield => Ok("yield".into()),
            TokenKind::Import => Ok("import".into()),
            TokenKind::Export => Ok("export".into()),
            TokenKind::Return => Ok("return".into()),
            TokenKind::If => Ok("if".into()),
            TokenKind::Else => Ok("else".into()),
            TokenKind::While => Ok("while".into()),
            TokenKind::Do => Ok("do".into()),
            TokenKind::For => Ok("for".into()),
            TokenKind::Of => Ok("of".into()),
            TokenKind::In => Ok("in".into()),
            TokenKind::Break => Ok("break".into()),
            TokenKind::Continue => Ok("continue".into()),
            TokenKind::Switch => Ok("switch".into()),
            TokenKind::Case => Ok("case".into()),
            TokenKind::Default => Ok("default".into()),
            TokenKind::Class => Ok("class".into()),
            TokenKind::Extends => Ok("extends".into()),
            TokenKind::Static => Ok("static".into()),
            TokenKind::New => Ok("new".into()),
            TokenKind::This => Ok("this".into()),
            TokenKind::Super => Ok("super".into()),
            TokenKind::Try => Ok("try".into()),
            TokenKind::Catch => Ok("catch".into()),
            TokenKind::Finally => Ok("finally".into()),
            TokenKind::Throw => Ok("throw".into()),
            TokenKind::Typeof => Ok("typeof".into()),
            TokenKind::Void => Ok("void".into()),
            TokenKind::Delete => Ok("delete".into()),
            TokenKind::Instanceof => Ok("instanceof".into()),
            TokenKind::With => Ok("with".into()),
            other => Err(EcmaError::SyntaxError(format!(
                "Expected property name, got {other:?}"
            ))),
        }
    }

    fn parse_primary(&mut self) -> EcmaResult<Expr> {
        self.with_depth(|p| p.parse_primary_inner())
    }

    fn parse_primary_inner(&mut self) -> EcmaResult<Expr> {
        match self.peek().clone() {
            TokenKind::Number(n) => {
                self.advance();
                Ok(Expr::Number(n))
            }
            TokenKind::BigInt(n) => {
                self.advance();
                Ok(Expr::BigInt(n))
            }
            TokenKind::String(s) => {
                self.advance();
                Ok(Expr::String(s))
            }
            TokenKind::RegExp { pattern, flags } => {
                self.advance();
                Ok(Expr::RegExp { pattern, flags })
            }
            TokenKind::TemplateNoSub { cooked, .. } => {
                self.advance();
                Ok(Expr::Template {
                    parts: vec![cooked],
                    exprs: Vec::new(),
                })
            }
            TokenKind::TemplateHead { cooked, raw } => {
                let (parts, _, exprs) = self.parse_template_parts(cooked, raw)?;
                Ok(Expr::Template { parts, exprs })
            }
            TokenKind::True => {
                self.advance();
                Ok(Expr::Bool(true))
            }
            TokenKind::False => {
                self.advance();
                Ok(Expr::Bool(false))
            }
            TokenKind::Null => {
                self.advance();
                Ok(Expr::Null)
            }
            TokenKind::This => {
                self.advance();
                Ok(Expr::This)
            }
            TokenKind::Super => {
                self.advance();
                Ok(Expr::Super)
            }
            TokenKind::Import if matches!(self.peek_at(1), TokenKind::Dot) => {
                self.advance();
                self.advance();
                let prop = self.expect_ident()?;
                if prop != "meta" {
                    return Err(EcmaError::SyntaxError(format!(
                        "Expected 'meta' after 'import.', got '{prop}'"
                    )));
                }
                Ok(Expr::ImportMeta)
            }
            TokenKind::Import if matches!(self.peek_at(1), TokenKind::LParen) => {
                self.advance();
                self.expect(&TokenKind::LParen)?;
                let spec = self.parse_assign_expr()?;
                self.expect(&TokenKind::RParen)?;
                Ok(Expr::DynamicImport(Box::new(spec)))
            }
            TokenKind::Ident(s) => {
                self.advance();
                Ok(Expr::Ident(s))
            }
            TokenKind::Of => {
                self.advance();
                Ok(Expr::Ident("of".into()))
            }
            TokenKind::Static => {
                self.advance();
                Ok(Expr::Ident("static".into()))
            }
            TokenKind::LParen => {
                self.advance();
                let expr = self.parse_expr()?;
                self.expect(&TokenKind::RParen)?;
                Ok(expr)
            }
            TokenKind::LBracket => self.parse_array_literal(),
            TokenKind::LBrace => self.parse_object_literal(),
            TokenKind::Function => Ok(Expr::Function(self.parse_func_decl(false, false)?)),
            TokenKind::Async if matches!(self.peek_at(1), TokenKind::Function) => {
                self.advance();
                Ok(Expr::Function(self.parse_func_decl(true, false)?))
            }
            TokenKind::Async => {
                self.advance();
                Ok(Expr::Ident("async".into()))
            }
            TokenKind::Class => Ok(Expr::Class(self.parse_class_decl(false)?)),
            other => Err(EcmaError::SyntaxError(format!(
                "Unexpected token in expression: {other:?}"
            ))),
        }
    }

    fn parse_template_parts(
        &mut self,
        head_cooked: String,
        head_raw: String,
    ) -> EcmaResult<(Vec<String>, Vec<String>, Vec<Expr>)> {
        self.advance();
        let mut parts = vec![head_cooked];
        let mut raw_parts = vec![head_raw];
        let mut exprs = Vec::new();
        loop {
            exprs.push(self.parse_expr()?);
            match self.advance() {
                TokenKind::TemplateMiddle { cooked, raw } => {
                    parts.push(cooked);
                    raw_parts.push(raw);
                }
                TokenKind::TemplateTail { cooked, raw } => {
                    parts.push(cooked);
                    raw_parts.push(raw);
                    break;
                }
                other => {
                    return Err(EcmaError::SyntaxError(format!(
                        "Expected template continuation, got {other:?}"
                    )));
                }
            }
        }
        Ok((parts, raw_parts, exprs))
    }

    fn build_tagged_template_args(
        parts: Vec<String>,
        raw_parts: Vec<String>,
        exprs: Vec<Expr>,
    ) -> Vec<CallArg> {
        let cooked_arr = Expr::Array(
            parts
                .into_iter()
                .map(|s| ArrayElem::Value(Expr::String(s)))
                .collect(),
        );
        let raw_arr = Expr::Array(
            raw_parts
                .into_iter()
                .map(|s| ArrayElem::Value(Expr::String(s)))
                .collect(),
        );
        let param_name = "__tpl".to_string();
        let helper = Expr::Function(FuncDecl {
            name: None,
            params: vec![Param {
                pattern: Pattern::Ident(param_name.clone()),
                default: None,
                is_rest: false,
            }],
            body: vec![
                Stmt::Expr(Expr::Assign {
                    op: AssignOp::Assign,
                    target: Box::new(Expr::Member {
                        object: Box::new(Expr::Ident(param_name.clone())),
                        property: "raw".into(),
                        optional: false,
                    }),
                    value: Box::new(raw_arr),
                }),
                Stmt::Return(Some(Expr::Ident(param_name))),
            ],
            is_async: false,
            is_generator: false,
            is_arrow: true,
        });
        let template_obj = Expr::Call {
            callee: Box::new(helper),
            args: vec![CallArg::Value(cooked_arr)],
            optional: false,
        };
        let mut args = Vec::with_capacity(1 + exprs.len());
        args.push(CallArg::Value(template_obj));
        for e in exprs {
            args.push(CallArg::Value(e));
        }
        args
    }

    fn parse_array_literal(&mut self) -> EcmaResult<Expr> {
        self.expect(&TokenKind::LBracket)?;
        let mut elems = Vec::new();
        while !matches!(self.peek(), TokenKind::RBracket | TokenKind::Eof) {
            if self.eat(&TokenKind::Comma) {
                elems.push(ArrayElem::Value(Expr::Ident("undefined".into())));
                continue;
            }
            if self.eat(&TokenKind::Ellipsis) {
                elems.push(ArrayElem::Spread(self.parse_assign_expr()?));
            } else {
                elems.push(ArrayElem::Value(self.parse_assign_expr()?));
            }
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RBracket)?;
        Ok(Expr::Array(elems))
    }

    fn parse_object_literal(&mut self) -> EcmaResult<Expr> {
        self.expect(&TokenKind::LBrace)?;
        let mut props = Vec::new();
        while !matches!(self.peek(), TokenKind::RBrace | TokenKind::Eof) {
            if self.eat(&TokenKind::Ellipsis) {
                props.push(ObjectProp::Spread(self.parse_assign_expr()?));
            } else {
                props.push(self.parse_object_prop()?);
            }
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RBrace)?;
        Ok(Expr::Object(props))
    }

    fn parse_object_prop(&mut self) -> EcmaResult<ObjectProp> {
        let is_non_modifier_next = |tok: &TokenKind| {
            matches!(
                tok,
                TokenKind::Colon
                    | TokenKind::Comma
                    | TokenKind::RBrace
                    | TokenKind::LParen
                    | TokenKind::Eq
            )
        };
        let is_async =
            matches!(self.peek(), TokenKind::Async) && !is_non_modifier_next(self.peek_at(1));
        if is_async {
            self.advance();
        }
        let is_generator = self.eat(&TokenKind::Star);
        let accessor_is_setter = if !is_async && !is_generator {
            match self.peek() {
                TokenKind::Ident(s) if s == "get" && !is_non_modifier_next(self.peek_at(1)) => {
                    self.advance();
                    Some(false)
                }
                TokenKind::Ident(s) if s == "set" && !is_non_modifier_next(self.peek_at(1)) => {
                    self.advance();
                    Some(true)
                }
                _ => None,
            }
        } else {
            None
        };

        let (key, computed, fn_name) = if self.eat(&TokenKind::LBracket) {
            let expr = self.parse_assign_expr()?;
            self.expect(&TokenKind::RBracket)?;
            (expr, true, None)
        } else {
            let name = self.expect_property_name()?;
            (Expr::String(name.clone()), false, Some(name))
        };

        if let Some(is_setter) = accessor_is_setter {
            let params = self.parse_params()?;
            let body = self.parse_block()?;
            return Ok(ObjectProp::Accessor {
                key,
                computed,
                func: FuncDecl {
                    name: fn_name,
                    params,
                    body,
                    is_async: false,
                    is_generator: false,
                    is_arrow: false,
                },
                is_setter,
            });
        }

        if is_async || is_generator || matches!(self.peek(), TokenKind::LParen) {
            let params = self.parse_params()?;
            let body = self.parse_block()?;
            return Ok(ObjectProp::KeyValue {
                key,
                value: Expr::Function(FuncDecl {
                    name: None,
                    params,
                    body,
                    is_async,
                    is_generator,
                    is_arrow: false,
                }),
                computed,
            });
        }

        if computed {
            self.expect(&TokenKind::Colon)?;
            let value = self.parse_assign_expr()?;
            return Ok(ObjectProp::KeyValue {
                key,
                value,
                computed: true,
            });
        }

        if self.eat(&TokenKind::Colon) {
            let value = self.parse_assign_expr()?;
            Ok(ObjectProp::KeyValue {
                key,
                value,
                computed: false,
            })
        } else if self.eat(&TokenKind::Eq) {
            let name = fn_name.unwrap_or_default();
            let default = self.parse_assign_expr()?;
            Ok(ObjectProp::KeyValue {
                key,
                value: Expr::Assign {
                    op: AssignOp::Assign,
                    target: Box::new(Expr::Ident(name)),
                    value: Box::new(default),
                },
                computed: false,
            })
        } else {
            let name = fn_name.unwrap_or_default();
            Ok(ObjectProp::KeyValue {
                key,
                value: Expr::Ident(name),
                computed: false,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::runtime::Realm;

    #[test]
    fn object_literal_methods_and_accessors() -> crate::EcmaResult<()> {
        let mut realm = Realm::new()?;
        let val = realm.eval(
            r#"
            const k = "dyn";
            const obj = {
                _x: 10,
                async f() { return 1; },
                *g() { yield 2; },
                async *ag() { yield 5; },
                get x() { return this._x; },
                set x(v) { this._x = v; },
                [k]() { return 3; },
                async [k + "A"]() { return 6; },
                *[k + "G"]() { yield 7; },
            };
            obj.x = 42;
            const gVal = obj.g().next().value;
            const cgVal = obj.dynG().next().value;
            obj.x + gVal + obj.dyn() + cgVal;
            "#,
        )?;
        assert_eq!(val.as_number(), Some(54.0));
        Ok(())
    }

    #[test]
    fn object_literal_keyword_property_names() -> crate::EcmaResult<()> {
        let _ = crate::parser::Parser::parse_source("({ async, get, set })")?;
        let mut realm = Realm::new()?;
        let val = realm.eval(
            r#"
            const o1 = { async: 1, get: 2, set: 3 };
            const get = 5;
            const set = 6;
            const o2 = { get, set };
            const o3 = { async() { return 7; }, get() { return 8; }, set() { return 9; } };
            o1.async + o1.get + o1.set + o2.get + o2.set + o3.async() + o3.get() + o3.set();
            "#,
        )?;
        assert_eq!(val.as_number(), Some(41.0));
        Ok(())
    }

    #[test]
    fn class_async_generator_and_computed_methods() -> crate::EcmaResult<()> {
        let mut realm = Realm::new()?;
        let val = realm.eval(
            r#"
            const k = "cm";
            class C {
                async f() { return 10; }
                *g() { yield 1; yield 2; }
                async *ag() { yield 3; }
                [k]() { return 4; }
            }
            const c = new C();
            const gen = c.g();
            gen.next().value + gen.next().value + c.cm();
            "#,
        )?;
        assert_eq!(val.as_number(), Some(7.0));
        Ok(())
    }
}
