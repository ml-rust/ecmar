//! Expression parser implementing ECMAScript precedence, arrow functions, and literals.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::ast::{
    ArrayElem, AssignOp, BinOp, CallArg, Expr, FuncDecl, ImportPhase, Link, ObjectProp, Param,
    Pattern, Stmt, UnaryOp,
};
use crate::error::{EcmaError, EcmaResult};
use crate::lexer::{Token, TokenKind};
use crate::parser::Parser;

static NEXT_TEMPLATE_SITE_ID: AtomicU64 = AtomicU64::new(0);

fn format_js_number_key(f: f64) -> String {
    if f.is_nan() {
        return "NaN".into();
    }
    if f.is_infinite() {
        return if f.is_sign_positive() {
            "Infinity".into()
        } else {
            "-Infinity".into()
        };
    }
    if f == 0.0 {
        return "0".into();
    }
    let abs = f.abs();
    if !(1e-6..1e21).contains(&abs) {
        let s = format!("{f:e}");
        if let Some((mant, exp_str)) = s.split_once('e')
            && let Ok(exp) = exp_str.parse::<i32>()
        {
            return if exp >= 0 {
                format!("{mant}e+{exp}")
            } else {
                format!("{mant}e{exp}")
            };
        }
        return s;
    }
    format!("{f}")
}

fn skip_expr_until(tokens: &[Token], i: &mut usize, stop_at_comma: bool, close: &TokenKind) {
    let mut depth_paren = 0usize;
    let mut depth_brack = 0usize;
    let mut depth_brace = 0usize;
    while *i < tokens.len() {
        let kind = &tokens[*i].kind;
        if depth_paren == 0
            && depth_brack == 0
            && depth_brace == 0
            && (kind == close || (stop_at_comma && matches!(kind, TokenKind::Comma)))
        {
            break;
        }
        match kind {
            TokenKind::LParen => depth_paren += 1,
            TokenKind::RParen => depth_paren = depth_paren.saturating_sub(1),
            TokenKind::LBracket => depth_brack += 1,
            TokenKind::RBracket => depth_brack = depth_brack.saturating_sub(1),
            TokenKind::LBrace => depth_brace += 1,
            TokenKind::RBrace => depth_brace = depth_brace.saturating_sub(1),
            _ => {}
        }
        *i += 1;
    }
}

fn scan_pattern_tokens(tokens: &[Token], i: &mut usize) -> EcmaResult<()> {
    let Some(tok) = tokens.get(*i) else {
        return Ok(());
    };
    match &tok.kind {
        TokenKind::LBracket => {
            *i += 1;
            while *i < tokens.len() && !matches!(tokens[*i].kind, TokenKind::RBracket) {
                if matches!(tokens[*i].kind, TokenKind::Comma) {
                    *i += 1;
                    continue;
                }
                if matches!(tokens[*i].kind, TokenKind::Ellipsis) {
                    *i += 1;
                    scan_pattern_tokens(tokens, i)?;
                    skip_expr_until(tokens, i, true, &TokenKind::RBracket);
                    if *i < tokens.len() && matches!(tokens[*i].kind, TokenKind::Comma) {
                        return Err(EcmaError::SyntaxError(
                            "Rest element must not have a trailing comma".into(),
                        ));
                    }
                    break;
                }
                scan_pattern_tokens(tokens, i)?;
                skip_expr_until(tokens, i, true, &TokenKind::RBracket);
                if *i < tokens.len() && matches!(tokens[*i].kind, TokenKind::Comma) {
                    *i += 1;
                }
            }
            if *i < tokens.len() && matches!(tokens[*i].kind, TokenKind::RBracket) {
                *i += 1;
            }
        }
        TokenKind::LBrace => {
            *i += 1;
            while *i < tokens.len() && !matches!(tokens[*i].kind, TokenKind::RBrace) {
                if matches!(tokens[*i].kind, TokenKind::Comma) {
                    *i += 1;
                    continue;
                }
                if matches!(tokens[*i].kind, TokenKind::Ellipsis) {
                    *i += 1;
                    skip_expr_until(tokens, i, true, &TokenKind::RBrace);
                    if *i < tokens.len() && matches!(tokens[*i].kind, TokenKind::Comma) {
                        return Err(EcmaError::SyntaxError(
                            "Rest element must not have a trailing comma".into(),
                        ));
                    }
                    break;
                }
                if matches!(tokens[*i].kind, TokenKind::LBracket) {
                    *i += 1;
                    skip_expr_until(tokens, i, false, &TokenKind::RBracket);
                    if *i < tokens.len() && matches!(tokens[*i].kind, TokenKind::RBracket) {
                        *i += 1;
                    }
                } else {
                    *i += 1;
                }
                if *i < tokens.len() && matches!(tokens[*i].kind, TokenKind::Colon) {
                    *i += 1;
                    scan_pattern_tokens(tokens, i)?;
                }
                skip_expr_until(tokens, i, true, &TokenKind::RBrace);
                if *i < tokens.len() && matches!(tokens[*i].kind, TokenKind::Comma) {
                    *i += 1;
                }
            }
            if *i < tokens.len() && matches!(tokens[*i].kind, TokenKind::RBrace) {
                *i += 1;
            }
        }
        TokenKind::LParen => {
            *i += 1;
            if let Some(first) = tokens.get(*i) {
                let is_pattern_open = matches!(first.kind, TokenKind::LBrace | TokenKind::LBracket);
                let mut j = *i;
                let mut depth_paren = 0usize;
                let mut depth_brack = 0usize;
                let mut depth_brace = 0usize;
                let mut first_eq = false;
                while j < tokens.len() {
                    let kind = &tokens[j].kind;
                    if depth_paren == 0 && depth_brack == 0 && depth_brace == 0 {
                        if matches!(kind, TokenKind::RParen) {
                            break;
                        }
                        if matches!(kind, TokenKind::Eq) {
                            first_eq = true;
                        }
                    }
                    match kind {
                        TokenKind::LParen => depth_paren += 1,
                        TokenKind::RParen => depth_paren = depth_paren.saturating_sub(1),
                        TokenKind::LBracket => depth_brack += 1,
                        TokenKind::RBracket => depth_brack = depth_brack.saturating_sub(1),
                        TokenKind::LBrace => depth_brace += 1,
                        TokenKind::RBrace => depth_brace = depth_brace.saturating_sub(1),
                        _ => {}
                    }
                    j += 1;
                }
                let is_member_or_call_base = tokens.get(j + 1).is_some_and(|next| {
                    matches!(
                        next.kind,
                        TokenKind::Dot
                            | TokenKind::LBracket
                            | TokenKind::LParen
                            | TokenKind::TemplateNoSub { .. }
                            | TokenKind::TemplateHead { .. }
                    )
                });
                if is_member_or_call_base {
                    *i = j;
                    if *i < tokens.len() && matches!(tokens[*i].kind, TokenKind::RParen) {
                        *i += 1;
                    }
                    return Ok(());
                }
                if first_eq {
                    return Err(EcmaError::SyntaxError(
                        "Invalid left-hand side in assignment".into(),
                    ));
                }
                if is_pattern_open {
                    let open_tok = &first.kind;
                    let mut k = *i + 1;
                    let mut dp = 0usize;
                    let mut db = 0usize;
                    let mut dc = 0usize;
                    while k < j {
                        match &tokens[k].kind {
                            TokenKind::LParen => dp += 1,
                            TokenKind::RParen => dp = dp.saturating_sub(1),
                            TokenKind::LBracket => db += 1,
                            TokenKind::RBracket => {
                                if matches!(open_tok, TokenKind::LBracket)
                                    && dp == 0
                                    && db == 0
                                    && dc == 0
                                {
                                    break;
                                }
                                db = db.saturating_sub(1);
                            }
                            TokenKind::LBrace => dc += 1,
                            TokenKind::RBrace => {
                                if matches!(open_tok, TokenKind::LBrace)
                                    && dp == 0
                                    && db == 0
                                    && dc == 0
                                {
                                    break;
                                }
                                dc = dc.saturating_sub(1);
                            }
                            _ => {}
                        }
                        k += 1;
                    }
                    if k + 1 == j {
                        return Err(EcmaError::SyntaxError(
                            "Invalid destructuring assignment target".into(),
                        ));
                    }
                }
                *i = j;
            }
            if *i < tokens.len() && matches!(tokens[*i].kind, TokenKind::RParen) {
                *i += 1;
            }
        }
        _ => {}
    }
    Ok(())
}

impl Parser {
    pub(super) fn parse_expr(&mut self) -> EcmaResult<Expr> {
        let first = self.parse_assign_expr()?;
        if !self.eat(&TokenKind::Comma) {
            return Ok(first);
        }
        self.parse_sequence_tail(first)
    }

    #[inline(never)]
    fn parse_sequence_tail(&mut self, first: Expr) -> EcmaResult<Expr> {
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
        if self.in_generator && matches!(self.peek(), TokenKind::Yield) {
            return self.parse_yield_expr();
        }
        let lhs_start = self.pos;
        let left = self.parse_conditional()?;
        // The rest lives in a helper so nested expressions keep a small stack frame.
        match Self::assign_op(self.peek()) {
            None => Ok(left),
            Some(op) => self.finish_assign(op, left, lhs_start),
        }
    }

    fn assign_op(kind: &TokenKind) -> Option<AssignOp> {
        match kind {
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
        }
    }

    /// Parses the right side of an assignment whose target `left` starts at `lhs_start`.
    /// The current token is the assignment operator.
    #[inline(never)]
    fn finish_assign(&mut self, op: AssignOp, left: Expr, lhs_start: usize) -> EcmaResult<Expr> {
        if matches!(&left, Expr::Object(_) | Expr::Array(_))
            && matches!(
                self.tokens.get(lhs_start).map(|t| &t.kind),
                Some(TokenKind::LParen)
            )
        {
            return Err(EcmaError::SyntaxError(
                "Invalid left-hand side in assignment".into(),
            ));
        }
        self.validate_assign_target(&left)?;
        Self::check_lhs_rest_trailing_comma(&self.tokens[lhs_start..self.pos])?;
        self.advance();
        let target = Box::new(left);
        let value = Box::new(self.parse_assign_expr()?);
        Ok(Expr::Assign { op, target, value })
    }

    fn is_optional_chain(expr: &Expr) -> bool {
        matches!(expr, Expr::OptionalChain(_))
    }

    /// Reject trailing commas immediately after rest elements (`[...x,]`, `{...x,}`)
    /// in destructuring assignment target token slices while ignoring default
    /// value initializers and computed property keys.
    pub(super) fn check_lhs_rest_trailing_comma(tokens: &[Token]) -> EcmaResult<()> {
        let mut i = 0;
        scan_pattern_tokens(tokens, &mut i)
    }

    pub(super) fn validate_assign_target(&self, expr: &Expr) -> EcmaResult<()> {
        self.validate_assign_target_inner(expr, false)
    }

    fn validate_assign_target_inner(&self, expr: &Expr, in_pattern: bool) -> EcmaResult<()> {
        match expr {
            _ if Self::is_optional_chain(expr) => {
                return Err(EcmaError::SyntaxError(
                    "Invalid left-hand side in assignment".into(),
                ));
            }
            Expr::Array(elems) => {
                let len = elems.len();
                for (i, elem) in elems.iter().enumerate() {
                    if let ArrayElem::Spread(_) = elem
                        && i + 1 != len
                    {
                        return Err(EcmaError::SyntaxError(
                            "Rest element must be last element".into(),
                        ));
                    }
                    if let ArrayElem::Value(e) | ArrayElem::Spread(e) = elem {
                        self.validate_assign_target_inner(e, true)?;
                    }
                }
                return Ok(());
            }
            Expr::Object(props) => {
                let len = props.len();
                for (i, prop) in props.iter().enumerate() {
                    if let ObjectProp::Spread(_) = prop
                        && i + 1 != len
                    {
                        return Err(EcmaError::SyntaxError(
                            "Rest element must be last element".into(),
                        ));
                    }
                    if let ObjectProp::KeyValue { value, .. } | ObjectProp::Spread(value) = prop {
                        self.validate_assign_target_inner(value, true)?;
                    }
                }
                return Ok(());
            }
            Expr::Assign { target, .. } => {
                return self.validate_assign_target_inner(target, in_pattern);
            }
            Expr::Call { .. } | Expr::New { .. } if in_pattern => {
                return Err(EcmaError::SyntaxError(
                    "Invalid left-hand side in assignment".into(),
                ));
            }
            Expr::Conditional { .. } | Expr::Yield { .. } => {
                return Err(EcmaError::SyntaxError(
                    "Invalid left-hand side in assignment".into(),
                ));
            }
            _ => {}
        }
        if !self.is_strict {
            return Ok(());
        }
        match expr {
            Expr::Ident(name) if name == "eval" || name == "arguments" => Err(
                EcmaError::SyntaxError(format!("Unexpected '{name}' in strict mode")),
            ),
            _ => Ok(()),
        }
    }

    #[inline(never)]
    fn try_parse_arrow(&mut self) -> EcmaResult<Option<Expr>> {
        let save = self.pos;
        let is_async = if matches!(self.peek(), TokenKind::Async)
            && self.peek_line_at(1) == self.current_line()
            && (matches!(self.peek_at(1), TokenKind::LParen)
                || Parser::is_contextual_ident(self.peek_at(1)))
        {
            self.advance();
            true
        } else {
            false
        };

        let enclosing_async = self.in_async;
        let enclosing_generator = self.in_generator;
        let enclosing_static_block = self.in_static_block;
        let saved_param_async = self.in_async;
        let saved_param_async_params = self.in_async_params;
        if is_async {
            self.in_async = true;
            self.in_async_params = true;
        }
        let params_opt = match self.peek() {
            tok if Parser::is_contextual_ident(tok)
                && matches!(self.peek_at(1), TokenKind::Arrow)
                && self.peek_line_at(1) == self.current_line() =>
            {
                let name = self.expect_ident()?;
                Some(vec![Param {
                    pattern: Pattern::Ident(name),
                    default: None,
                    is_rest: false,
                }])
            }
            TokenKind::LParen => match self.parse_params() {
                Ok(p)
                    if matches!(self.peek(), TokenKind::Arrow)
                        && self.current_line() == self.prev_line() =>
                {
                    Some(p)
                }
                _ => None,
            },
            _ => None,
        };
        self.in_async = saved_param_async;
        self.in_async_params = saved_param_async_params;

        if let Some(params) = params_opt
            && self.eat(&TokenKind::Arrow)
        {
            let saved = self.save_ctx();
            self.allow_in = true;
            self.in_async = is_async;
            self.in_async_params = false;
            self.in_generator = false;
            self.in_static_block = false;
            self.in_function = true;
            self.loop_depth = 0;
            self.switch_depth = 0;
            self.active_labels.clear();
            let res = (|| {
                let body = if matches!(self.peek(), TokenKind::LBrace) {
                    self.parse_function_body()?
                } else {
                    let expr = self.parse_assign_expr()?;
                    vec![Stmt::Return(Some(expr))]
                };
                Self::check_use_strict_params(&params, &body)?;
                Self::check_params_body_lex_duplicates(&params, &body)?;
                let strict = self.is_strict || Self::body_has_use_strict(&body);
                self.validate_params(
                    &params,
                    is_async || enclosing_async || enclosing_static_block,
                    enclosing_generator,
                    true,
                    false,
                    strict,
                )?;
                Ok(Expr::Function(FuncDecl {
                    name: None,
                    params: std::sync::Arc::from(params),
                    body: std::sync::Arc::from(body),
                    is_async,
                    is_generator: false,
                    is_arrow: true,
                }))
            })();
            self.restore_ctx(saved);
            return res.map(Some);
        }

        self.pos = save;
        Ok(None)
    }

    fn parse_conditional(&mut self) -> EcmaResult<Expr> {
        let cond = self.parse_binary(1)?;
        if !self.eat(&TokenKind::Question) {
            return Ok(cond);
        }
        self.finish_conditional(cond)
    }

    #[inline(never)]
    fn finish_conditional(&mut self, cond: Expr) -> EcmaResult<Expr> {
        let then_expr = self.with_allow_in(true, |p| p.parse_assign_expr())?;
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
        let left_is_unary = matches!(
            self.peek(),
            TokenKind::Bang
                | TokenKind::Tilde
                | TokenKind::Plus
                | TokenKind::Minus
                | TokenKind::Typeof
                | TokenKind::Void
                | TokenKind::Delete
        ) || (matches!(self.peek(), TokenKind::Await) && self.in_async);
        let left = if min_bp <= 14
            && self.allow_in
            && matches!(self.peek_at(1), TokenKind::In)
            && matches!(self.peek(), TokenKind::PrivateIdent(_))
        {
            self.parse_has_private()?
        } else {
            self.parse_unary()?
        };
        // Without an operator the operator loop stays off the stack.
        match Self::binary_bp(self.peek()) {
            Some((l_bp, _, _)) if l_bp >= min_bp => {
                self.parse_binary_tail(left, min_bp, left_is_unary)
            }
            _ => Ok(left),
        }
    }

    #[inline(never)]
    fn parse_has_private(&mut self) -> EcmaResult<Expr> {
        let TokenKind::PrivateIdent(name) = self.advance() else {
            return Err(EcmaError::SyntaxError("Expected private name".into()));
        };
        let name = name.clone();
        self.advance();
        let object = Box::new(self.parse_binary(15)?);
        Ok(Expr::HasPrivate { name, object })
    }

    #[inline(never)]
    fn parse_binary_tail(
        &mut self,
        mut left: Expr,
        min_bp: u8,
        left_is_unary: bool,
    ) -> EcmaResult<Expr> {
        let mut saw_logical = false;
        let mut saw_nullish = false;
        while let Some((l_bp, r_bp, op)) = Self::binary_bp(self.peek()) {
            if l_bp < min_bp || (op == BinOp::In && !self.allow_in) {
                break;
            }
            if op == BinOp::Pow && left_is_unary {
                return Err(EcmaError::SyntaxError(
                    "Unary operator used immediately before exponentiation expression".into(),
                ));
            }
            let right = if op == BinOp::Nullish {
                if saw_logical {
                    return Err(EcmaError::SyntaxError(
                        "Cannot mix '??' with '&&' or '||' without parentheses".into(),
                    ));
                }
                self.advance();
                let r = self.parse_binary(6)?;
                if matches!(self.peek(), TokenKind::AndAnd | TokenKind::OrOr) {
                    return Err(EcmaError::SyntaxError(
                        "Cannot mix '??' with '&&' or '||' without parentheses".into(),
                    ));
                }
                saw_nullish = true;
                r
            } else {
                if matches!(op, BinOp::And | BinOp::Or) {
                    if saw_nullish {
                        return Err(EcmaError::SyntaxError(
                            "Cannot mix '??' with '&&' or '||' without parentheses".into(),
                        ));
                    }
                    saw_logical = true;
                }
                self.advance();
                if op == BinOp::Pow {
                    // Right-associative: every `**` nests one level.
                    self.with_depth(|p| p.parse_binary(r_bp))?
                } else {
                    self.parse_binary(r_bp)?
                }
            };
            left = Expr::Binary {
                op,
                left: Link::new(left),
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    fn parse_unary(&mut self) -> EcmaResult<Expr> {
        self.with_depth(|p| p.parse_unary_inner())
    }

    fn parse_yield_expr(&mut self) -> EcmaResult<Expr> {
        self.advance();
        let same_line = self.current_line() == self.prev_line();
        let delegate = same_line && self.eat(&TokenKind::Star);
        let arg = if !same_line
            || matches!(
                self.peek(),
                TokenKind::Semi
                    | TokenKind::RBrace
                    | TokenKind::RParen
                    | TokenKind::RBracket
                    | TokenKind::Comma
                    | TokenKind::Colon
                    | TokenKind::TemplateMiddle { .. }
                    | TokenKind::TemplateTail { .. }
                    | TokenKind::Eof
            ) {
            if delegate {
                return Err(EcmaError::SyntaxError(
                    "Expected expression after 'yield*'".into(),
                ));
            }
            None
        } else {
            Some(Box::new(self.parse_assign_expr()?))
        };
        Ok(Expr::Yield { arg, delegate })
    }

    fn parse_unary_inner(&mut self) -> EcmaResult<Expr> {
        let is_prefix = match self.peek() {
            TokenKind::Await => self.in_async,
            TokenKind::PlusPlus
            | TokenKind::MinusMinus
            | TokenKind::Minus
            | TokenKind::Plus
            | TokenKind::Bang
            | TokenKind::Tilde
            | TokenKind::Typeof
            | TokenKind::Void
            | TokenKind::Delete => true,
            _ => false,
        };
        if is_prefix {
            self.parse_prefix_operator()
        } else {
            self.parse_postfix()
        }
    }

    #[inline(never)]
    fn parse_prefix_operator(&mut self) -> EcmaResult<Expr> {
        match self.peek() {
            TokenKind::Await if self.in_async => {
                if self.in_async_params {
                    return Err(EcmaError::SyntaxError(
                        "'await' expression is not allowed in formal parameters".into(),
                    ));
                }
                self.advance();
                Ok(Expr::Await(Box::new(self.parse_unary()?)))
            }
            TokenKind::PlusPlus => {
                self.advance();
                let target = self.parse_unary()?;
                self.validate_assign_target(&target)?;
                Ok(Expr::Update {
                    target: Box::new(target),
                    increment: true,
                    prefix: true,
                })
            }
            TokenKind::MinusMinus => {
                self.advance();
                let target = self.parse_unary()?;
                self.validate_assign_target(&target)?;
                Ok(Expr::Update {
                    target: Box::new(target),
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
                let arg = self.parse_unary()?;
                if self.is_strict && matches!(&arg, Expr::Ident(_)) {
                    return Err(EcmaError::SyntaxError(
                        "Delete of an unqualified identifier in strict mode".into(),
                    ));
                }
                let is_private_member = match &arg {
                    Expr::Member { property, .. } => property.starts_with('#'),
                    Expr::OptionalChain(inner) => {
                        matches!(inner.as_ref(), Expr::Member { property, .. } if property.starts_with('#'))
                    }
                    _ => false,
                };
                if is_private_member {
                    return Err(EcmaError::SyntaxError(
                        "Private fields can not be deleted".into(),
                    ));
                }
                Ok(Expr::Unary {
                    op: UnaryOp::Delete,
                    arg: Box::new(arg),
                })
            }
            _ => self.parse_postfix(),
        }
    }

    fn parse_postfix(&mut self) -> EcmaResult<Expr> {
        let expr = self.parse_left_hand_expr()?;
        if self.current_line() == self.prev_line()
            && matches!(self.peek(), TokenKind::PlusPlus | TokenKind::MinusMinus)
        {
            return self.finish_postfix(expr);
        }
        Ok(expr)
    }

    #[inline(never)]
    fn finish_postfix(&mut self, mut expr: Expr) -> EcmaResult<Expr> {
        if self.current_line() == self.prev_line() {
            if self.eat(&TokenKind::PlusPlus) {
                self.validate_assign_target(&expr)?;
                expr = Expr::Update {
                    target: Box::new(expr),
                    increment: true,
                    prefix: false,
                };
            } else if self.eat(&TokenKind::MinusMinus) {
                self.validate_assign_target(&expr)?;
                expr = Expr::Update {
                    target: Box::new(expr),
                    increment: false,
                    prefix: false,
                };
            }
        }
        Ok(expr)
    }

    fn parse_new_expr(&mut self) -> EcmaResult<Expr> {
        if self.eat(&TokenKind::New) {
            if self.eat(&TokenKind::Dot) {
                let prop = self.expect_ident()?;
                let prop_has_escape = self
                    .tokens
                    .get(self.pos.saturating_sub(1))
                    .is_some_and(|t| t.has_escape);
                if prop != "target" || prop_has_escape {
                    return Err(EcmaError::SyntaxError(format!(
                        "Expected 'target' after 'new.', got '{prop}'"
                    )));
                }
                if !self.in_new_target {
                    return Err(EcmaError::SyntaxError(
                        "'new.target' expression is not allowed here".into(),
                    ));
                }
                return Ok(Expr::NewTarget);
            }
            if matches!(self.peek(), TokenKind::Import)
                && (matches!(self.peek_at(1), TokenKind::LParen)
                    || (matches!(self.peek_at(1), TokenKind::Dot)
                        && (self.is_unescaped_ident(2, "source")
                            || self.is_unescaped_ident(2, "defer"))))
            {
                return Err(EcmaError::SyntaxError(
                    "Cannot use new with import()".into(),
                ));
            }
            let callee = self.with_depth(|p| p.parse_new_expr())?;
            let args = if matches!(self.peek(), TokenKind::LParen) {
                self.parse_arg_list()?
            } else {
                Vec::new()
            };
            Ok(Expr::New {
                callee: Link::new(callee),
                args,
            })
        } else {
            self.parse_member_base()
        }
    }

    pub(super) fn parse_left_hand_expr(&mut self) -> EcmaResult<Expr> {
        let expr = if matches!(self.peek(), TokenKind::New) {
            self.parse_new_expr()?
        } else {
            self.parse_primary()?
        };
        if matches!(
            self.peek(),
            TokenKind::Dot
                | TokenKind::LBracket
                | TokenKind::LParen
                | TokenKind::QuestionDot
                | TokenKind::TemplateNoSub { .. }
                | TokenKind::TemplateHead { .. }
        ) {
            return self.parse_suffixes(expr);
        }
        Ok(expr)
    }

    /// Parses a chain of suffixes in a loop: it does not count toward the depth limit.
    #[inline(never)]
    fn parse_suffixes(&mut self, mut expr: Expr) -> EcmaResult<Expr> {
        let mut is_optional = false;
        loop {
            match self.peek() {
                TokenKind::TemplateNoSub { cooked, raw } => {
                    if is_optional {
                        return Err(EcmaError::SyntaxError(
                            "Invalid tagged template on optional chain".into(),
                        ));
                    }
                    let (cooked, raw) = (cooked.clone(), raw.clone());
                    self.advance();
                    let args =
                        Self::build_tagged_template_args(vec![cooked], vec![raw], Vec::new());
                    expr = Expr::Call {
                        callee: Link::new(expr),
                        args,
                        optional: false,
                    };
                }
                TokenKind::TemplateHead { cooked, raw } => {
                    if is_optional {
                        return Err(EcmaError::SyntaxError(
                            "Invalid tagged template on optional chain".into(),
                        ));
                    }
                    let (cooked, raw) = (cooked.clone(), raw.clone());
                    let (parts, raw_parts, exprs) = self.parse_template_parts(cooked, raw)?;
                    let args = Self::build_tagged_template_args(parts, raw_parts, exprs);
                    expr = Expr::Call {
                        callee: Link::new(expr),
                        args,
                        optional: false,
                    };
                }
                TokenKind::Dot => {
                    self.advance();
                    let property = match self.peek() {
                        TokenKind::PrivateIdent(s) => {
                            if matches!(expr, Expr::Super) {
                                return Err(EcmaError::SyntaxError(
                                    "Private fields cannot be accessed on super".into(),
                                ));
                            }
                            let s = s.clone();
                            self.advance();
                            s
                        }
                        _ => self.expect_ident_name()?,
                    };
                    expr = Expr::Member {
                        object: Link::new(expr),
                        property,
                        optional: false,
                    };
                }
                TokenKind::LBracket => {
                    self.advance();
                    let index = self.with_allow_in(true, |p| p.parse_expr())?;
                    self.expect(&TokenKind::RBracket)?;
                    expr = Expr::Index {
                        object: Link::new(expr),
                        index: Box::new(index),
                        optional: false,
                    };
                }
                TokenKind::LParen => {
                    let args = self.parse_arg_list()?;
                    expr = Expr::Call {
                        callee: Link::new(expr),
                        args,
                        optional: false,
                    };
                }
                TokenKind::QuestionDot => {
                    is_optional = true;
                    self.advance();
                    if matches!(self.peek(), TokenKind::LBracket) {
                        self.advance();
                        let index = self.with_allow_in(true, |p| p.parse_expr())?;
                        self.expect(&TokenKind::RBracket)?;
                        expr = Expr::Index {
                            object: Link::new(expr),
                            index: Box::new(index),
                            optional: true,
                        };
                    } else if matches!(self.peek(), TokenKind::LParen) {
                        let args = self.parse_arg_list()?;
                        expr = Expr::Call {
                            callee: Link::new(expr),
                            args,
                            optional: true,
                        };
                    } else {
                        let property = match self.peek() {
                            TokenKind::PrivateIdent(s) => {
                                let s = s.clone();
                                self.advance();
                                s
                            }
                            _ => self.expect_ident_name()?,
                        };
                        expr = Expr::Member {
                            object: Link::new(expr),
                            property,
                            optional: true,
                        };
                    }
                }
                _ => break,
            }
        }
        if is_optional {
            Ok(Expr::OptionalChain(Link::new(expr)))
        } else {
            Ok(expr)
        }
    }

    fn parse_member_base(&mut self) -> EcmaResult<Expr> {
        let expr = self.parse_primary()?;
        if !matches!(self.peek(), TokenKind::Dot | TokenKind::LBracket) {
            return Ok(expr);
        }
        self.parse_member_chain(expr)
    }

    #[inline(never)]
    fn parse_member_chain(&mut self, mut expr: Expr) -> EcmaResult<Expr> {
        loop {
            match self.peek() {
                TokenKind::Dot => {
                    self.advance();
                    let property = match self.peek() {
                        TokenKind::PrivateIdent(s) => {
                            if matches!(expr, Expr::Super) {
                                return Err(EcmaError::SyntaxError(
                                    "Private fields cannot be accessed on super".into(),
                                ));
                            }
                            let s = s.clone();
                            self.advance();
                            s
                        }
                        _ => self.expect_ident_name()?,
                    };
                    expr = Expr::Member {
                        object: Link::new(expr),
                        property,
                        optional: false,
                    };
                }
                TokenKind::LBracket => {
                    self.advance();
                    let index = self.with_allow_in(true, |p| p.parse_expr())?;
                    self.expect(&TokenKind::RBracket)?;
                    expr = Expr::Index {
                        object: Link::new(expr),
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
        let args = self.with_allow_in(true, |p| {
            let mut args = Vec::new();
            while !matches!(p.peek(), TokenKind::RParen | TokenKind::Eof) {
                if p.eat(&TokenKind::Ellipsis) {
                    args.push(CallArg::Spread(p.parse_assign_expr()?));
                } else {
                    args.push(CallArg::Value(p.parse_assign_expr()?));
                }
                if !p.eat(&TokenKind::Comma) {
                    break;
                }
            }
            Ok(args)
        })?;
        self.expect(&TokenKind::RParen)?;
        Ok(args)
    }

    pub(super) fn expect_ident_name(&mut self) -> EcmaResult<String> {
        if matches!(
            self.peek(),
            TokenKind::String(_) | TokenKind::Number(_) | TokenKind::BigInt(_)
        ) {
            return Err(EcmaError::SyntaxError(format!(
                "Expected identifier name, got {:?}",
                self.peek()
            )));
        }
        self.expect_property_name()
    }

    pub(super) fn expect_property_name(&mut self) -> EcmaResult<String> {
        match self.advance() {
            TokenKind::Ident(s) => Ok(s.clone()),
            TokenKind::String(s) => Ok(s.clone()),
            TokenKind::Number(n) => Ok(format_js_number_key(*n)),
            TokenKind::BigInt(n) => Ok(n.to_string()),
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
        // Only the nesting forms stay on the recursive path: every level keeps this frame.
        match self.peek() {
            TokenKind::LParen => self.parse_parenthesized(),
            TokenKind::LBracket => self.parse_array_literal(),
            TokenKind::LBrace => self.parse_object_literal(),
            _ => self.parse_primary_token(),
        }
    }

    #[inline(never)]
    fn parse_parenthesized(&mut self) -> EcmaResult<Expr> {
        self.advance();
        let expr = self.with_allow_in(true, |p| p.parse_expr())?;
        self.expect(&TokenKind::RParen)?;
        Ok(expr)
    }

    #[inline(never)]
    fn parse_primary_token(&mut self) -> EcmaResult<Expr> {
        match self.peek() {
            TokenKind::Number(n) => {
                let n = *n;
                self.advance();
                Ok(Expr::Number(n))
            }
            TokenKind::BigInt(n) => {
                let n = n.clone();
                self.advance();
                Ok(Expr::BigInt(n))
            }
            TokenKind::String(s) => {
                let s = s.clone();
                self.advance();
                Ok(Expr::String(s))
            }
            TokenKind::RegExp { pattern, flags } => {
                let (pattern, flags) = (pattern.clone(), flags.clone());
                self.advance();
                Ok(Expr::RegExp { pattern, flags })
            }
            TokenKind::TemplateNoSub { cooked, .. } => {
                let cooked = cooked.clone();
                self.advance();
                Ok(Expr::Template {
                    parts: vec![cooked],
                    exprs: Vec::new(),
                })
            }
            TokenKind::TemplateHead { cooked, raw } => {
                let (cooked, raw) = (cooked.clone(), raw.clone());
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
                match self.peek_at(1) {
                    TokenKind::LParen => {
                        if !self.in_derived_ctor {
                            return Err(EcmaError::SyntaxError(
                                "'super()' call is only valid in derived class constructors".into(),
                            ));
                        }
                    }
                    TokenKind::Dot | TokenKind::LBracket => {
                        if !self.in_method {
                            return Err(EcmaError::SyntaxError(
                                "'super' property access is only valid inside methods or classes"
                                    .into(),
                            ));
                        }
                    }
                    _ => {
                        return Err(EcmaError::SyntaxError(
                            "'super' keyword unexpected here".into(),
                        ));
                    }
                }
                self.advance();
                Ok(Expr::Super)
            }
            TokenKind::Import if matches!(self.peek_at(1), TokenKind::Dot) => {
                self.advance();
                self.advance();
                let prop = self.expect_ident()?;
                let prop_has_escape = self
                    .tokens
                    .get(self.pos.saturating_sub(1))
                    .is_some_and(|t| t.has_escape);
                if (prop == "source" || prop == "defer") && !prop_has_escape {
                    if !matches!(self.peek(), TokenKind::LParen) {
                        return Err(EcmaError::SyntaxError(format!(
                            "Expected '(' after 'import.{prop}'"
                        )));
                    }
                    let phase = if prop == "source" {
                        ImportPhase::Source
                    } else {
                        ImportPhase::Defer
                    };
                    return self.parse_import_call_args(phase);
                }
                if prop != "meta" || prop_has_escape {
                    return Err(EcmaError::SyntaxError(format!(
                        "Expected 'meta' after 'import.', got '{prop}'"
                    )));
                }
                if !self.is_module {
                    return Err(EcmaError::SyntaxError(
                        "'import.meta' may only appear in a module".into(),
                    ));
                }
                Ok(Expr::ImportMeta)
            }
            TokenKind::Import if matches!(self.peek_at(1), TokenKind::LParen) => {
                self.advance();
                self.parse_import_call_args(ImportPhase::Evaluation)
            }
            TokenKind::Ident(s) => {
                let s = s.clone();
                self.validate_ident_ref(&s)?;
                self.advance();
                Ok(Expr::Ident(s))
            }
            TokenKind::Await => {
                self.validate_ident_ref("await")?;
                self.advance();
                Ok(Expr::Ident("await".into()))
            }
            TokenKind::Yield => {
                self.validate_ident_ref("yield")?;
                self.advance();
                Ok(Expr::Ident("yield".into()))
            }
            TokenKind::Of => {
                self.advance();
                Ok(Expr::Ident("of".into()))
            }
            TokenKind::Static => {
                self.validate_ident_ref("static")?;
                self.advance();
                Ok(Expr::Ident("static".into()))
            }
            TokenKind::Let if !self.is_strict => {
                self.advance();
                Ok(Expr::Ident("let".into()))
            }
            TokenKind::Function => Ok(Expr::Function(self.parse_func_decl(false, false)?)),
            TokenKind::Async
                if matches!(self.peek_at(1), TokenKind::Function)
                    && self.peek_line_at(1) == self.current_line() =>
            {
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
            exprs.push(self.with_allow_in(true, |p| p.parse_expr())?);
            match self.advance() {
                TokenKind::TemplateMiddle { cooked, raw } => {
                    parts.push(cooked.clone());
                    raw_parts.push(raw.clone());
                }
                TokenKind::TemplateTail { cooked, raw } => {
                    parts.push(cooked.clone());
                    raw_parts.push(raw.clone());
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
        let site_id = NEXT_TEMPLATE_SITE_ID.fetch_add(1, Ordering::Relaxed);
        let template_obj = Expr::TemplateObject {
            site_id,
            cooked: parts,
            raw: raw_parts,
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
        let elems = self.with_allow_in(true, |p| {
            let mut elems = Vec::new();
            while !matches!(p.peek(), TokenKind::RBracket | TokenKind::Eof) {
                if p.eat(&TokenKind::Comma) {
                    elems.push(ArrayElem::Hole);
                    continue;
                }
                if p.eat(&TokenKind::Ellipsis) {
                    elems.push(ArrayElem::Spread(p.parse_assign_expr()?));
                } else {
                    elems.push(ArrayElem::Value(p.parse_assign_expr()?));
                }
                if !p.eat(&TokenKind::Comma) {
                    break;
                }
            }
            Ok(elems)
        })?;
        self.expect(&TokenKind::RBracket)?;
        Ok(Expr::Array(elems))
    }

    fn parse_object_literal(&mut self) -> EcmaResult<Expr> {
        self.expect(&TokenKind::LBrace)?;
        let mut proto_data_count: u8 = 0;
        let props = self.with_allow_in(true, |p| {
            let mut props = Vec::new();
            while !matches!(p.peek(), TokenKind::RBrace | TokenKind::Eof) {
                if p.eat(&TokenKind::Ellipsis) {
                    props.push(ObjectProp::Spread(p.parse_assign_expr()?));
                } else {
                    props.push(p.parse_object_prop(&mut proto_data_count)?);
                }
                if !p.eat(&TokenKind::Comma) {
                    break;
                }
            }
            Ok(props)
        })?;
        self.expect(&TokenKind::RBrace)?;
        if proto_data_count > 1 {
            let mut look = 0usize;
            while matches!(self.peek_at(look), TokenKind::RParen) {
                look += 1;
            }
            if !matches!(
                self.peek_at(look),
                TokenKind::Eq | TokenKind::Of | TokenKind::In
            ) {
                return Err(EcmaError::SyntaxError(
                    "Duplicate __proto__ fields are not allowed in object literals".into(),
                ));
            }
        }
        Ok(Expr::Object(props))
    }

    fn parse_object_prop(&mut self, proto_data_count: &mut u8) -> EcmaResult<ObjectProp> {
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
        let cur_has_escape = self.tokens.get(self.pos).is_some_and(|t| t.has_escape);
        let is_async = matches!(self.peek(), TokenKind::Async)
            && !cur_has_escape
            && self.peek_line_at(1) == self.current_line()
            && !is_non_modifier_next(self.peek_at(1));
        if is_async {
            self.advance();
        }
        let is_generator = self.eat(&TokenKind::Star);
        let accessor_is_setter = if !is_async && !is_generator && !cur_has_escape {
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

        let (key, computed, fn_name, is_ident_key) = if self.eat(&TokenKind::LBracket) {
            let expr = self.parse_assign_expr()?;
            self.expect(&TokenKind::RBracket)?;
            (expr, true, None, false)
        } else {
            let is_ident = Self::is_contextual_ident(self.peek());
            let name = self.expect_property_name()?;
            (Expr::String(name.clone()), false, Some(name), is_ident)
        };

        if let Some(is_setter) = accessor_is_setter {
            let saved = self.save_ctx();
            self.allow_in = true;
            self.in_async = false;
            self.in_async_params = false;
            self.in_static_block = false;
            self.in_generator = false;
            self.in_method = true;
            self.in_derived_ctor = false;
            self.in_function = true;
            self.in_new_target = true;
            self.in_class_field_init = false;
            self.loop_depth = 0;
            self.switch_depth = 0;
            self.active_labels.clear();
            let m_res = (|| {
                let params = self.parse_params()?;
                if !is_setter && !params.is_empty() {
                    return Err(EcmaError::SyntaxError(
                        "Getter must not have any formal parameters".into(),
                    ));
                }
                if is_setter && (params.len() != 1 || params.first().is_some_and(|p| p.is_rest)) {
                    return Err(EcmaError::SyntaxError(
                        "Setter must have exactly one formal parameter".into(),
                    ));
                }
                let body = self.parse_function_body()?;
                Self::check_use_strict_params(&params, &body)?;
                Self::check_params_body_lex_duplicates(&params, &body)?;
                let strict = self.is_strict || Self::body_has_use_strict(&body);
                self.validate_params(&params, false, false, false, true, strict)?;
                Ok((params, body))
            })();
            self.restore_ctx(saved);
            let (params, body) = m_res?;
            let prefix = if is_setter { "set " } else { "get " };
            return Ok(ObjectProp::Accessor {
                key,
                computed,
                func: FuncDecl {
                    name: fn_name.map(|n| format!("{prefix}{n}")),
                    params: std::sync::Arc::from(params),
                    body: std::sync::Arc::from(body),
                    is_async: false,
                    is_generator: false,
                    is_arrow: false,
                },
                is_setter,
            });
        }

        if is_async || is_generator || matches!(self.peek(), TokenKind::LParen) {
            let saved = self.save_ctx();
            self.allow_in = true;
            self.in_async = is_async;
            self.in_async_params = is_async;
            self.in_static_block = false;
            self.in_generator = is_generator;
            self.in_method = true;
            self.in_derived_ctor = false;
            self.in_function = true;
            self.in_new_target = true;
            self.in_class_field_init = false;
            self.loop_depth = 0;
            self.switch_depth = 0;
            self.active_labels.clear();
            let m_res: EcmaResult<_> = (|| {
                let params = self.parse_params()?;
                self.in_async_params = false;
                let body = self.parse_function_body()?;
                Self::check_use_strict_params(&params, &body)?;
                Self::check_params_body_lex_duplicates(&params, &body)?;
                let strict = self.is_strict || Self::body_has_use_strict(&body);
                self.validate_params(&params, is_async, is_generator, false, true, strict)?;
                Ok((params, body))
            })();
            self.restore_ctx(saved);
            let (params, body) = m_res?;
            return Ok(ObjectProp::KeyValue {
                key,
                value: Expr::Function(FuncDecl {
                    name: None,
                    params: std::sync::Arc::from(params),
                    body: std::sync::Arc::from(body),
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
            if matches!(&fn_name, Some(n) if n == "__proto__") {
                *proto_data_count = proto_data_count.saturating_add(1);
            }
            let value = self.parse_assign_expr()?;
            Ok(ObjectProp::KeyValue {
                key,
                value,
                computed: false,
            })
        } else if self.eat(&TokenKind::Eq) {
            if !is_ident_key || !Self::cover_init_is_assign_target(&self.tokens, self.pos) {
                return Err(EcmaError::SyntaxError(
                    "Invalid shorthand property initializer".into(),
                ));
            }
            let name = fn_name.unwrap_or_default();
            self.validate_ident_ref(&name)?;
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
            if !is_ident_key {
                return Err(EcmaError::SyntaxError(
                    "Invalid shorthand property name".into(),
                ));
            }
            let name = fn_name.unwrap_or_default();
            self.validate_ident_ref(&name)?;
            Ok(ObjectProp::KeyValue {
                key,
                value: Expr::Ident(name),
                computed: false,
            })
        }
    }

    fn parse_import_call_args(&mut self, phase: ImportPhase) -> EcmaResult<Expr> {
        self.expect(&TokenKind::LParen)?;
        if matches!(self.peek(), TokenKind::RParen) {
            return Err(EcmaError::SyntaxError(
                "import() requires a specifier".into(),
            ));
        }
        if matches!(self.peek(), TokenKind::Ellipsis) {
            return Err(EcmaError::SyntaxError(
                "import() does not allow spread arguments".into(),
            ));
        }
        let spec = self.with_allow_in(true, |p| p.parse_assign_expr())?;
        let mut options = None;
        if self.eat(&TokenKind::Comma) && !matches!(self.peek(), TokenKind::RParen) {
            if matches!(self.peek(), TokenKind::Ellipsis) {
                return Err(EcmaError::SyntaxError(
                    "import() does not allow spread arguments".into(),
                ));
            }
            options = Some(Box::new(
                self.with_allow_in(true, |p| p.parse_assign_expr())?,
            ));
            let _ = self.eat(&TokenKind::Comma);
        }
        self.expect(&TokenKind::RParen)?;
        Ok(Expr::DynamicImport {
            spec: Box::new(spec),
            options,
            phase,
        })
    }

    /// Returns `true` if a `CoverInitializedName` (`{ a = ... }`) inside the current object
    /// literal is followed (at the current or enclosing `{`/`[` level) by `=`, `in`, or `of`.
    fn cover_init_is_assign_target(tokens: &[Token], start: usize) -> bool {
        let mut i = start;
        let mut inner_paren = 0usize;
        let mut inner_bracket = 0usize;
        let mut inner_brace = 1usize;
        while i < tokens.len() && inner_brace > 0 {
            match tokens[i].kind {
                TokenKind::LParen => inner_paren += 1,
                TokenKind::RParen => {
                    if inner_paren == 0 {
                        return false;
                    }
                    inner_paren -= 1;
                }
                TokenKind::LBracket => inner_bracket += 1,
                TokenKind::RBracket => {
                    if inner_bracket == 0 {
                        return false;
                    }
                    inner_bracket -= 1;
                }
                TokenKind::LBrace => inner_brace += 1,
                TokenKind::RBrace => inner_brace -= 1,
                _ => {}
            }
            i += 1;
        }
        if inner_brace != 0 {
            return false;
        }
        while i < tokens.len() {
            match tokens[i].kind {
                TokenKind::Eq | TokenKind::In | TokenKind::Of => return true,
                TokenKind::RBracket | TokenKind::RBrace => {
                    i += 1;
                }
                TokenKind::Comma => {
                    i += 1;
                    let mut p = 0usize;
                    let mut b = 0usize;
                    let mut c = 0usize;
                    while i < tokens.len() {
                        match tokens[i].kind {
                            TokenKind::LParen => p += 1,
                            TokenKind::RParen => {
                                if p == 0 {
                                    return false;
                                }
                                p -= 1;
                            }
                            TokenKind::LBracket => b += 1,
                            TokenKind::RBracket => {
                                if b == 0 {
                                    break;
                                }
                                b -= 1;
                            }
                            TokenKind::LBrace => c += 1,
                            TokenKind::RBrace => {
                                if c == 0 {
                                    break;
                                }
                                c -= 1;
                            }
                            TokenKind::Semi | TokenKind::Eof if p == 0 && b == 0 && c == 0 => {
                                return false;
                            }
                            _ => {}
                        }
                        i += 1;
                    }
                }
                _ => return false,
            }
        }
        false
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
