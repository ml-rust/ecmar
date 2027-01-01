//! Expression parser implementing ECMAScript precedence, arrow functions, and literals.

use std::borrow::Cow;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::ast::{
    ArrayElem, AssignOp, BinOp, CallArg, Expr, FuncDecl, ImportPhase, Link, ObjectProp,
    PREPARSE_FLAG_HAS_DIRECT_EVAL, PREPARSE_FLAG_USES_NEW_TARGET, PREPARSE_FLAG_USES_SUPER,
    PREPARSE_FLAG_USES_THIS, Param, Pattern, Stmt, UnaryOp,
};
use crate::error::{EcmaError, EcmaResult};
use crate::lexer::{Lexer, TokenKind};
use crate::name::NameId;
use crate::parser::Parser;
use crate::parser::stmt::{
    SE_ARRAY, SE_ASSIGN_VALID, SE_CALL, SE_IDENT, SE_IDENT_ARGS, SE_IDENT_EVAL, SE_INDEX,
    SE_MEMBER, SE_OBJECT, SE_OPTIONAL, SE_OTHER, SE_PRIVATE_MEMBER, SE_PRIVATE_OPTIONAL, SE_SUPER,
    SE_THIS,
};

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

fn skip_expr_until(
    tokens: &[TokenKind<'_>],
    matching_delim: &[u32],
    i: &mut usize,
    end: usize,
    stop_at_comma: bool,
    close: &TokenKind<'_>,
) {
    while *i < end {
        let kind = &tokens[*i];
        if kind == close || (stop_at_comma && matches!(kind, TokenKind::Comma)) {
            break;
        }
        match kind {
            TokenKind::LParen
            | TokenKind::LBracket
            | TokenKind::LBrace
            | TokenKind::TemplateHead(_)
            | TokenKind::TemplateMiddle(_) => {
                let m = matching_delim[*i];
                if m != u32::MAX && (m as usize) < end {
                    *i = m as usize + 1;
                } else {
                    *i = end;
                }
            }
            _ => *i += 1,
        }
    }
}

fn scan_pattern_tokens(
    tokens: &[TokenKind<'_>],
    matching_delim: &[u32],
    i: &mut usize,
    end: usize,
) -> EcmaResult<()> {
    if *i >= end {
        return Ok(());
    }
    match &tokens[*i] {
        TokenKind::LBracket => {
            *i += 1;
            while *i < end && !matches!(tokens[*i], TokenKind::RBracket) {
                if matches!(tokens[*i], TokenKind::Comma) {
                    *i += 1;
                    continue;
                }
                if matches!(tokens[*i], TokenKind::Ellipsis) {
                    *i += 1;
                    scan_pattern_tokens(tokens, matching_delim, i, end)?;
                    skip_expr_until(tokens, matching_delim, i, end, true, &TokenKind::RBracket);
                    if *i < end && matches!(tokens[*i], TokenKind::Comma) {
                        return Err(EcmaError::SyntaxError(
                            "Rest element must not have a trailing comma".into(),
                        ));
                    }
                    break;
                }
                scan_pattern_tokens(tokens, matching_delim, i, end)?;
                skip_expr_until(tokens, matching_delim, i, end, true, &TokenKind::RBracket);
                if *i < end && matches!(tokens[*i], TokenKind::Comma) {
                    *i += 1;
                }
            }
            if *i < end && matches!(tokens[*i], TokenKind::RBracket) {
                *i += 1;
            }
        }
        TokenKind::LBrace => {
            *i += 1;
            while *i < end && !matches!(tokens[*i], TokenKind::RBrace) {
                if matches!(tokens[*i], TokenKind::Comma) {
                    *i += 1;
                    continue;
                }
                if matches!(tokens[*i], TokenKind::Ellipsis) {
                    *i += 1;
                    skip_expr_until(tokens, matching_delim, i, end, true, &TokenKind::RBrace);
                    if *i < end && matches!(tokens[*i], TokenKind::Comma) {
                        return Err(EcmaError::SyntaxError(
                            "Rest element must not have a trailing comma".into(),
                        ));
                    }
                    break;
                }
                if matches!(tokens[*i], TokenKind::LBracket) {
                    *i += 1;
                    skip_expr_until(tokens, matching_delim, i, end, false, &TokenKind::RBracket);
                    if *i < end && matches!(tokens[*i], TokenKind::RBracket) {
                        *i += 1;
                    }
                } else {
                    *i += 1;
                }
                if *i < end && matches!(tokens[*i], TokenKind::Colon) {
                    *i += 1;
                    scan_pattern_tokens(tokens, matching_delim, i, end)?;
                }
                skip_expr_until(tokens, matching_delim, i, end, true, &TokenKind::RBrace);
                if *i < end && matches!(tokens[*i], TokenKind::Comma) {
                    *i += 1;
                }
            }
            if *i < end && matches!(tokens[*i], TokenKind::RBrace) {
                *i += 1;
            }
        }
        TokenKind::LParen => {
            let lparen = *i;
            *i += 1;
            if *i < end {
                let first = &tokens[*i];
                let is_pattern_open = matches!(first, TokenKind::LBrace | TokenKind::LBracket);
                let rparen = matching_delim[lparen];
                let j = if rparen != u32::MAX && (rparen as usize) < end {
                    rparen as usize
                } else {
                    end
                };
                let is_member_or_call_base = j + 1 < end
                    && matches!(
                        tokens[j + 1],
                        TokenKind::Dot
                            | TokenKind::LBracket
                            | TokenKind::LParen
                            | TokenKind::TemplateNoSub(_)
                            | TokenKind::TemplateHead(_)
                    );
                if is_member_or_call_base {
                    *i = j;
                    if *i < end && matches!(tokens[*i], TokenKind::RParen) {
                        *i += 1;
                    }
                    return Ok(());
                }
                let mut first_eq = false;
                let mut k = *i;
                while k < j {
                    match &tokens[k] {
                        TokenKind::Eq => {
                            first_eq = true;
                            break;
                        }
                        TokenKind::LParen
                        | TokenKind::LBracket
                        | TokenKind::LBrace
                        | TokenKind::TemplateHead(_)
                        | TokenKind::TemplateMiddle(_) => {
                            let m = matching_delim[k];
                            if m != u32::MAX && (m as usize) < j {
                                k = m as usize + 1;
                            } else {
                                break;
                            }
                        }
                        _ => k += 1,
                    }
                }
                if first_eq {
                    return Err(EcmaError::SyntaxError(
                        "Invalid left-hand side in assignment".into(),
                    ));
                }
                if is_pattern_open {
                    let m = matching_delim[*i];
                    if m != u32::MAX && (m as usize) + 1 == j {
                        return Err(EcmaError::SyntaxError(
                            "Invalid destructuring assignment target".into(),
                        ));
                    }
                }
                *i = j;
            }
            if *i < end && matches!(tokens[*i], TokenKind::RParen) {
                *i += 1;
            }
        }
        _ => {}
    }
    Ok(())
}

impl<'a> Parser<'a> {
    pub(super) fn parse_expr(&mut self) -> EcmaResult<Expr> {
        let first = self.parse_assign_expr()?;
        if !self.eat(&TokenKind::Comma) {
            return Ok(first);
        }
        self.parse_sequence_tail(first)
    }

    #[inline(never)]
    fn parse_sequence_tail(&mut self, first: Expr) -> EcmaResult<Expr> {
        if self.is_syntax_only() {
            loop {
                self.parse_assign_expr()?;
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            self.syntax_expr_kind = SE_OTHER;
            return Ok(Expr::Null);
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
        if self.in_generator && matches!(self.peek(), TokenKind::Yield) {
            return self.parse_yield_expr();
        }
        let lhs_start_byte = self.current_byte_pos();
        let lhs_start_is_lparen = matches!(self.peek(), TokenKind::LParen);
        let left = self.parse_conditional()?;
        // The rest lives in a helper so nested expressions keep a small stack frame.
        match Self::assign_op(self.peek()) {
            None => Ok(left),
            Some(op) => self.finish_assign(op, left, lhs_start_byte, lhs_start_is_lparen),
        }
    }

    fn assign_op(kind: &TokenKind<'_>) -> Option<AssignOp> {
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
    fn finish_assign(
        &mut self,
        op: AssignOp,
        left: Expr,
        lhs_start_byte: usize,
        lhs_start_is_lparen: bool,
    ) -> EcmaResult<Expr> {
        if self.is_syntax_only() {
            let kind = self.syntax_expr_kind;
            if matches!(kind, SE_OBJECT | SE_ARRAY) && lhs_start_is_lparen {
                return Err(EcmaError::SyntaxError(
                    "Invalid left-hand side in assignment".into(),
                ));
            }
            self.validate_assign_target(&left)?;
            if matches!(op, AssignOp::And | AssignOp::Or | AssignOp::Nullish) && kind == SE_CALL {
                return Err(EcmaError::SyntaxError(
                    "Invalid left-hand side in assignment".into(),
                ));
            }
            if lhs_start_is_lparen || matches!(kind, SE_OBJECT | SE_ARRAY) {
                let lhs_end_byte = self.current_byte_pos();
                self.check_lhs_rest_trailing_comma(lhs_start_byte, lhs_end_byte)?;
            }
            self.advance();
            self.parse_assign_expr()?;
            self.syntax_expr_kind = if kind == SE_CALL {
                SE_OTHER
            } else {
                SE_ASSIGN_VALID
            };
            return Ok(Expr::Null);
        }
        if matches!(&left, Expr::Object(_) | Expr::Array(_)) && lhs_start_is_lparen {
            return Err(EcmaError::SyntaxError(
                "Invalid left-hand side in assignment".into(),
            ));
        }
        self.validate_assign_target(&left)?;
        if matches!(op, AssignOp::And | AssignOp::Or | AssignOp::Nullish)
            && matches!(&left, Expr::Call { .. })
        {
            return Err(EcmaError::SyntaxError(
                "Invalid left-hand side in assignment".into(),
            ));
        }
        if lhs_start_is_lparen || matches!(&left, Expr::Object(_) | Expr::Array(_)) {
            let lhs_end_byte = self.current_byte_pos();
            self.check_lhs_rest_trailing_comma(lhs_start_byte, lhs_end_byte)?;
        }
        let op_offset = self.peek_byte_pos();
        self.advance();
        let mut value = Box::new(self.parse_assign_expr()?);
        if lhs_start_is_lparen && matches!(&left, Expr::Ident(_)) {
            match value.as_mut() {
                Expr::Function(func) if func.name.is_none() => {
                    func.name = Some(NameId::EMPTY);
                }
                Expr::Class(class) if class.name.is_none() => {
                    class.name = Some(String::new());
                }
                _ => {}
            }
        }
        let target = Box::new(left);
        let assign_offset = if op == AssignOp::Assign {
            op_offset
        } else {
            u32::try_from(lhs_start_byte).unwrap_or(u32::MAX)
        };
        Ok(Expr::Assign {
            op,
            target,
            value,
            offset: assign_offset,
        })
    }

    /// Reject trailing commas immediately after rest elements (`[...x,]`, `{...x,}`)
    /// in destructuring assignment target token slices while ignoring default
    /// value initializers and computed property keys.
    pub(super) fn check_lhs_rest_trailing_comma(
        &self,
        start_byte: usize,
        end_byte: usize,
    ) -> EcmaResult<()> {
        if start_byte >= end_byte {
            return Ok(());
        }
        let mut lex = Lexer::new_expr_at(self.lexer.src(), start_byte, self.lexer.is_module());
        let mut kinds: Vec<TokenKind<'_>> = Vec::new();
        let mut tpl_braces: Vec<usize> = Vec::new();
        let mut brace_depth = 0usize;
        let mut regex_allowed = true;
        while let Ok(mut tok) = lex.next_token() {
            if matches!(tok.kind, TokenKind::Eof) || tok.byte_pos >= end_byte {
                break;
            }
            if matches!(tok.kind, TokenKind::Slash | TokenKind::SlashEq) && regex_allowed {
                match lex.rescan_regex(tok.byte_pos, tok.span, tok.flags) {
                    Ok(rescanned) => tok = rescanned,
                    Err(_) => break,
                }
            } else if matches!(tok.kind, TokenKind::RBrace)
                && tpl_braces.last() == Some(&brace_depth)
            {
                tpl_braces.pop();
                match lex.rescan_template_tail(tok.byte_pos, tok.span, tok.flags) {
                    Ok(rescanned) => {
                        if matches!(rescanned.kind, TokenKind::TemplateMiddle(_)) {
                            tpl_braces.push(brace_depth);
                        }
                        tok = rescanned;
                    }
                    Err(_) => break,
                }
            } else if matches!(tok.kind, TokenKind::LBrace) {
                brace_depth += 1;
            } else if matches!(tok.kind, TokenKind::RBrace) {
                brace_depth = brace_depth.saturating_sub(1);
            } else if matches!(tok.kind, TokenKind::TemplateHead(_)) {
                tpl_braces.push(brace_depth);
            }
            regex_allowed = super::stmt::lookahead_token_allows_regex(&tok.kind);
            kinds.push(tok.kind);
        }
        let n = kinds.len();
        if n == 0 {
            return Ok(());
        }
        let mut matching_delim = vec![u32::MAX; n];
        let mut stack: Vec<(usize, u8)> = Vec::new();
        for (i, kind) in kinds.iter().enumerate() {
            match kind {
                TokenKind::LParen => stack.push((i, 0)),
                TokenKind::LBracket => stack.push((i, 1)),
                TokenKind::LBrace => stack.push((i, 2)),
                TokenKind::TemplateHead(_) => stack.push((i, 3)),
                TokenKind::RParen => {
                    if let Some(&(open, 0)) = stack.last() {
                        stack.pop();
                        matching_delim[open] = i as u32;
                        matching_delim[i] = open as u32;
                    }
                }
                TokenKind::RBracket => {
                    if let Some(&(open, 1)) = stack.last() {
                        stack.pop();
                        matching_delim[open] = i as u32;
                        matching_delim[i] = open as u32;
                    }
                }
                TokenKind::RBrace => {
                    if let Some(&(open, 2)) = stack.last() {
                        stack.pop();
                        matching_delim[open] = i as u32;
                        matching_delim[i] = open as u32;
                    }
                }
                TokenKind::TemplateMiddle(_) => {
                    if let Some(&(open, 3)) = stack.last() {
                        stack.pop();
                        matching_delim[open] = i as u32;
                        matching_delim[i] = open as u32;
                        stack.push((i, 3));
                    }
                }
                TokenKind::TemplateTail(_) => {
                    if let Some(&(open, 3)) = stack.last() {
                        stack.pop();
                        matching_delim[open] = i as u32;
                        matching_delim[i] = open as u32;
                    }
                }
                _ => {}
            }
        }
        let mut i = 0;
        scan_pattern_tokens(&kinds, &matching_delim, &mut i, n)
    }

    pub(super) fn validate_assign_target(&self, expr: &Expr) -> EcmaResult<()> {
        if self.is_syntax_only() {
            return match self.syntax_expr_kind {
                SE_IDENT | SE_MEMBER | SE_PRIVATE_MEMBER | SE_INDEX => Ok(()),
                SE_ARRAY | SE_OBJECT => {
                    if let Some(msg) = self.syntax_pattern_err {
                        Err(EcmaError::SyntaxError(msg.into()))
                    } else {
                        Ok(())
                    }
                }
                SE_CALL => {
                    if self.is_strict {
                        Err(EcmaError::SyntaxError(
                            "Invalid left-hand side in assignment".into(),
                        ))
                    } else {
                        Ok(())
                    }
                }
                SE_IDENT_EVAL => {
                    if self.is_strict {
                        Err(EcmaError::SyntaxError(
                            "Unexpected 'eval' in strict mode".into(),
                        ))
                    } else {
                        Ok(())
                    }
                }
                SE_IDENT_ARGS => {
                    if self.is_strict {
                        Err(EcmaError::SyntaxError(
                            "Unexpected 'arguments' in strict mode".into(),
                        ))
                    } else {
                        Ok(())
                    }
                }
                _ => Err(EcmaError::SyntaxError(
                    "Invalid left-hand side in assignment".into(),
                )),
            };
        }
        self.validate_assign_target_inner(expr, false)
    }

    #[inline]
    fn syntax_pattern_elem_err(&self) -> Option<&'static str> {
        match self.syntax_expr_kind {
            SE_IDENT | SE_MEMBER | SE_PRIVATE_MEMBER | SE_INDEX | SE_ASSIGN_VALID => None,
            SE_ARRAY | SE_OBJECT => self.syntax_pattern_err,
            SE_IDENT_EVAL => self.is_strict.then_some("Unexpected 'eval' in strict mode"),
            SE_IDENT_ARGS => self
                .is_strict
                .then_some("Unexpected 'arguments' in strict mode"),
            _ => Some("Invalid left-hand side in assignment"),
        }
    }

    fn validate_assign_target_inner(&self, expr: &Expr, in_pattern: bool) -> EcmaResult<()> {
        match expr {
            Expr::Ident(id) => {
                if self.is_strict && (*id == NameId::EVAL || *id == NameId::ARGUMENTS) {
                    return Err(EcmaError::SyntaxError(format!(
                        "Unexpected '{}' in strict mode",
                        self.name_table.resolve(*id)
                    )));
                }
                Ok(())
            }
            Expr::Member {
                optional: false, ..
            }
            | Expr::Index {
                optional: false, ..
            } => Ok(()),
            Expr::Array(elems) => {
                let len = elems.len();
                for (i, elem) in elems.iter().enumerate() {
                    if let ArrayElem::Spread(..) = elem
                        && i + 1 != len
                    {
                        return Err(EcmaError::SyntaxError(
                            "Rest element must be last element".into(),
                        ));
                    }
                    if let ArrayElem::Value(e) | ArrayElem::Spread(e, _) = elem {
                        self.validate_assign_target_inner(e, true)?;
                    }
                }
                Ok(())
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
                    match prop {
                        ObjectProp::KeyValue { value, .. } | ObjectProp::Spread(value) => {
                            self.validate_assign_target_inner(value, true)?;
                        }
                        ObjectProp::Accessor { .. } => {
                            return Err(EcmaError::SyntaxError(
                                "Invalid left-hand side in assignment".into(),
                            ));
                        }
                    }
                }
                Ok(())
            }
            Expr::Assign { target, .. } if in_pattern => {
                self.validate_assign_target_inner(target, in_pattern)
            }
            // Web-compat: a sloppy call target parses and throws a ReferenceError at runtime.
            Expr::Call {
                optional: false,
                callee,
                args,
                ..
            } if !in_pattern
                && !self.is_strict
                && !matches!(callee.as_ref(), Expr::Super)
                && !matches!(args.first(), Some(CallArg::Value(Expr::TemplateObject(_)))) =>
            {
                Ok(())
            }
            _ => Err(EcmaError::SyntaxError(
                "Invalid left-hand side in assignment".into(),
            )),
        }
    }

    #[inline(never)]
    fn try_parse_arrow(&mut self) -> EcmaResult<Option<Expr>> {
        let (is_async, is_single_ident, _is_paren_arrow) =
            if matches!(self.peek(), TokenKind::Async) && !self.has_newline_before_at(1) {
                if Parser::is_contextual_ident(&self.peek_at(1))
                    && matches!(self.peek_at(2), TokenKind::Arrow)
                    && !self.has_newline_before_at(2)
                {
                    (true, true, false)
                } else if matches!(self.peek_at(1), TokenKind::LParen) && self.is_paren_arrow(1) {
                    (true, false, true)
                } else {
                    return Ok(None);
                }
            } else if Parser::is_contextual_ident(self.peek())
                && matches!(self.peek_at(1), TokenKind::Arrow)
                && !self.has_newline_before_at(1)
            {
                (false, true, false)
            } else if matches!(self.peek(), TokenKind::LParen) && self.is_paren_arrow(0) {
                (false, false, true)
            } else {
                return Ok(None);
            };

        let src_start = self.peek_byte_pos();
        if is_async {
            self.advance();
        }

        let enclosing_async = self.in_async;
        let enclosing_generator = self.in_generator;
        let enclosing_static_block = self.in_static_block;
        let saved_param_async = self.in_async;
        let saved_param_async_params = self.in_async_params;
        if is_async {
            self.in_async = true;
            self.in_async_params = true;
        }
        let params_res = if is_single_ident {
            let name = self.expect_ident_id()?;
            Ok(vec![Param {
                pattern: Pattern::Ident(name),
                default: None,
                is_rest: false,
            }])
        } else {
            self.parse_params()
        };
        self.in_async = saved_param_async;
        self.in_async_params = saved_param_async_params;

        let params = params_res?;
        if !self.eat(&TokenKind::Arrow) {
            return Err(EcmaError::SyntaxError("Expected '=>'".into()));
        }
        let saved = self.save_ctx();
        self.allow_in = true;
        self.in_async = is_async;
        self.in_async_params = false;
        self.in_generator = false;
        self.in_static_block = false;
        if enclosing_static_block {
            self.in_class_field_init = true;
        }
        self.in_function = true;
        self.loop_depth = 0;
        self.switch_depth = 0;
        self.active_labels.clear();
        let res = (|| {
            let is_block_body = matches!(self.peek(), TokenKind::LBrace);
            let effective_async = is_async || enclosing_async || enclosing_static_block;
            if is_block_body {
                if let Some(pre) = self.try_skip_preparsed_body() {
                    self.validate_params(
                        &params,
                        effective_async,
                        enclosing_generator,
                        true,
                        false,
                        pre.is_strict,
                    )?;
                    self.syntax_expr_kind = SE_OTHER;
                    if self.is_syntax_only() {
                        return Ok(Expr::Null);
                    }
                    let src_end = self.last_tok_end_byte_pos();
                    return Ok(Expr::Function(Box::new(FuncDecl {
                        name: None,
                        params: std::sync::Arc::from(params),
                        body: std::sync::Arc::from([]),
                        is_async,
                        is_generator: false,
                        is_arrow: true,
                        is_method: false,
                        source_span: (src_start, src_end),
                        preparsed: Some(Box::new(pre)),
                    })));
                }
                if self.is_syntax_only() || (!self.eager_functions && self.paren_depth == 0) {
                    let pre = self.preparse_function_body_unified(
                        true,
                        self.is_strict,
                        None,
                        &params,
                        effective_async,
                        enclosing_generator,
                        false,
                    )?;
                    self.syntax_expr_kind = SE_OTHER;
                    if self.is_syntax_only() {
                        return Ok(Expr::Null);
                    }
                    let src_end = self.last_tok_end_byte_pos();
                    return Ok(Expr::Function(Box::new(FuncDecl {
                        name: None,
                        params: std::sync::Arc::from(params),
                        body: std::sync::Arc::from([]),
                        is_async,
                        is_generator: false,
                        is_arrow: true,
                        is_method: false,
                        source_span: (src_start, src_end),
                        preparsed: Some(Box::new(pre)),
                    })));
                }
            }
            let body = if is_block_body {
                self.parse_function_body()?
            } else {
                let expr = self.parse_assign_expr()?;
                if self.is_syntax_only() {
                    Vec::new()
                } else {
                    vec![Stmt::Return(Some(expr), u32::MAX)]
                }
            };
            Self::check_use_strict_params(&params, &body)?;
            self.check_params_body_lex_duplicates(&params, &body)?;
            let strict = self.is_strict || Self::body_has_use_strict(&body);
            self.validate_params(
                &params,
                effective_async,
                enclosing_generator,
                true,
                false,
                strict,
            )?;
            if self.is_syntax_only() {
                return Ok(Expr::Null);
            }
            let src_end = self.last_tok_end_byte_pos();
            Ok(Expr::Function(Box::new(FuncDecl {
                name: None,
                params: std::sync::Arc::from(params),
                body: std::sync::Arc::from(body),
                is_async,
                is_generator: false,
                is_arrow: true,
                is_method: false,
                source_span: (src_start, src_end),
                preparsed: None,
            })))
        })();
        self.restore_ctx(saved);
        if res.is_ok() {
            self.syntax_expr_kind = SE_OTHER;
        }
        res.map(Some)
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
        if self.is_syntax_only() {
            self.syntax_expr_kind = SE_OTHER;
            return Ok(Expr::Null);
        }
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
            && matches!(
                self.peek(),
                TokenKind::PrivateIdent(_) | TokenKind::PrivateIdentEsc(_)
            )
            && matches!(self.peek_at(1), TokenKind::In)
        {
            self.parse_has_private()?
        } else {
            self.parse_unary()?
        };
        // Without an operator the operator loop stays off the stack.
        match Self::binary_bp(self.peek()) {
            Some((l_bp, _, op)) if l_bp >= min_bp && (op != BinOp::In || self.allow_in) => {
                let res = self.parse_binary_tail(left, min_bp, left_is_unary);
                if self.is_syntax_only() {
                    self.syntax_expr_kind = SE_OTHER;
                }
                res
            }
            _ => {
                if left_is_unary && self.is_syntax_only() {
                    self.syntax_expr_kind = SE_OTHER;
                }
                Ok(left)
            }
        }
    }

    #[inline(never)]
    fn parse_has_private(&mut self) -> EcmaResult<Expr> {
        if self.is_syntax_only() {
            match *self.advance() {
                TokenKind::PrivateIdent(s) => {
                    self.record_syntax_private_ref(s)?;
                }
                TokenKind::PrivateIdentEsc(idx) => {
                    let s = self.lexer.get_str(idx).to_owned();
                    self.record_syntax_private_ref(&s)?;
                }
                _ => {
                    return Err(EcmaError::SyntaxError("Expected private name".into()));
                }
            }
            self.advance();
            self.parse_binary(15)?;
            self.syntax_expr_kind = SE_OTHER;
            return Ok(Expr::Null);
        }
        let name = match *self.advance() {
            TokenKind::PrivateIdent(s) => s.to_owned(),
            TokenKind::PrivateIdentEsc(idx) => self.lexer.get_str(idx).to_owned(),
            _ => {
                return Err(EcmaError::SyntaxError("Expected private name".into()));
            }
        };
        self.record_syntax_private_ref(&name)?;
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
            let op_offset = self.peek_byte_pos();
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
            if !self.is_syntax_only() {
                left = Expr::Binary {
                    op,
                    left: Link::new(left),
                    right: Box::new(right),
                    offset: op_offset,
                };
            }
        }
        Ok(left)
    }

    fn parse_unary(&mut self) -> EcmaResult<Expr> {
        self.with_depth(|p| p.parse_unary_inner())
    }

    fn parse_yield_expr(&mut self) -> EcmaResult<Expr> {
        self.advance();
        let same_line = !self.has_newline_before_current();
        let delegate = same_line && self.eat(&TokenKind::Star);
        let has_arg = !(!same_line
            || matches!(
                self.peek(),
                TokenKind::Semi
                    | TokenKind::RBrace
                    | TokenKind::RParen
                    | TokenKind::RBracket
                    | TokenKind::Comma
                    | TokenKind::Colon
                    | TokenKind::TemplateMiddle(_)
                    | TokenKind::TemplateTail(_)
                    | TokenKind::Eof
            ));
        if !has_arg && delegate {
            return Err(EcmaError::SyntaxError(
                "Expected expression after 'yield*'".into(),
            ));
        }
        if self.is_syntax_only() {
            if has_arg {
                self.parse_assign_expr()?;
            }
            self.syntax_expr_kind = SE_OTHER;
            return Ok(Expr::Yield {
                arg: None,
                delegate,
            });
        }
        let arg = if has_arg {
            Some(Box::new(self.parse_assign_expr()?))
        } else {
            None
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
            let res = self.parse_prefix_operator();
            if self.is_syntax_only() {
                self.syntax_expr_kind = SE_OTHER;
            }
            res
        } else {
            self.parse_postfix()
        }
    }

    #[inline(never)]
    fn parse_prefix_operator(&mut self) -> EcmaResult<Expr> {
        let in_async = self.in_async;
        let syntax_only = self.is_syntax_only();
        match self.peek() {
            TokenKind::Await if in_async => {
                if self.in_async_params {
                    return Err(EcmaError::SyntaxError(
                        "'await' expression is not allowed in formal parameters".into(),
                    ));
                }
                let kw_offset = self.peek_byte_pos();
                self.advance();
                let arg = self.parse_unary()?;
                if syntax_only {
                    Ok(Expr::Await {
                        arg: Box::new(Expr::Null),
                        offset: kw_offset,
                    })
                } else {
                    Ok(Expr::Await {
                        arg: Box::new(arg),
                        offset: kw_offset,
                    })
                }
            }
            TokenKind::PlusPlus => {
                let op_offset = self.peek_byte_pos();
                self.advance();
                let target = self.parse_unary()?;
                self.validate_assign_target(&target)?;
                if syntax_only {
                    Ok(Expr::Null)
                } else {
                    Ok(Expr::Update {
                        target: Box::new(target),
                        increment: true,
                        prefix: true,
                        offset: op_offset,
                    })
                }
            }
            TokenKind::MinusMinus => {
                let op_offset = self.peek_byte_pos();
                self.advance();
                let target = self.parse_unary()?;
                self.validate_assign_target(&target)?;
                if syntax_only {
                    Ok(Expr::Null)
                } else {
                    Ok(Expr::Update {
                        target: Box::new(target),
                        increment: false,
                        prefix: true,
                        offset: op_offset,
                    })
                }
            }
            TokenKind::Minus => {
                let op_offset = self.peek_byte_pos();
                self.advance();
                let arg = self.parse_unary()?;
                if syntax_only {
                    Ok(Expr::Null)
                } else {
                    Ok(Expr::Unary {
                        op: UnaryOp::Neg,
                        arg: Box::new(arg),
                        offset: op_offset,
                    })
                }
            }
            TokenKind::Plus => {
                let op_offset = self.peek_byte_pos();
                self.advance();
                let arg = self.parse_unary()?;
                if syntax_only {
                    Ok(Expr::Null)
                } else {
                    Ok(Expr::Unary {
                        op: UnaryOp::Pos,
                        arg: Box::new(arg),
                        offset: op_offset,
                    })
                }
            }
            TokenKind::Bang => {
                let op_offset = self.peek_byte_pos();
                self.advance();
                let arg = self.parse_unary()?;
                if syntax_only {
                    Ok(Expr::Null)
                } else {
                    Ok(Expr::Unary {
                        op: UnaryOp::Not,
                        arg: Box::new(arg),
                        offset: op_offset,
                    })
                }
            }
            TokenKind::Tilde => {
                let op_offset = self.peek_byte_pos();
                self.advance();
                let arg = self.parse_unary()?;
                if syntax_only {
                    Ok(Expr::Null)
                } else {
                    Ok(Expr::Unary {
                        op: UnaryOp::BitNot,
                        arg: Box::new(arg),
                        offset: op_offset,
                    })
                }
            }
            TokenKind::Typeof => {
                let op_offset = self.peek_byte_pos();
                self.advance();
                let arg = self.parse_unary()?;
                if syntax_only {
                    Ok(Expr::Null)
                } else {
                    Ok(Expr::Unary {
                        op: UnaryOp::Typeof,
                        arg: Box::new(arg),
                        offset: op_offset,
                    })
                }
            }
            TokenKind::Void => {
                let op_offset = self.peek_byte_pos();
                self.advance();
                let arg = self.parse_unary()?;
                if syntax_only {
                    Ok(Expr::Null)
                } else {
                    Ok(Expr::Unary {
                        op: UnaryOp::Void,
                        arg: Box::new(arg),
                        offset: op_offset,
                    })
                }
            }
            TokenKind::Delete => {
                let op_offset = self.peek_byte_pos();
                self.advance();
                let arg = self.parse_unary()?;
                let (is_ident, is_private_member) = if syntax_only {
                    (
                        matches!(
                            self.syntax_expr_kind,
                            SE_IDENT | SE_IDENT_EVAL | SE_IDENT_ARGS
                        ),
                        matches!(
                            self.syntax_expr_kind,
                            SE_PRIVATE_MEMBER | SE_PRIVATE_OPTIONAL
                        ),
                    )
                } else {
                    (
                        matches!(&arg, Expr::Ident(_)),
                        match &arg {
                            Expr::Member { property, .. } => {
                                self.name_table.resolve(*property).starts_with('#')
                            }
                            Expr::OptionalChain(inner) => {
                                matches!(inner.as_ref(), Expr::Member { property, .. } if self.name_table.resolve(*property).starts_with('#'))
                            }
                            _ => false,
                        },
                    )
                };
                if self.is_strict && is_ident {
                    return Err(EcmaError::SyntaxError(
                        "Delete of an unqualified identifier in strict mode".into(),
                    ));
                }
                if is_private_member {
                    return Err(EcmaError::SyntaxError(
                        "Private fields can not be deleted".into(),
                    ));
                }
                if syntax_only {
                    Ok(Expr::Null)
                } else {
                    Ok(Expr::Unary {
                        op: UnaryOp::Delete,
                        arg: Box::new(arg),
                        offset: op_offset,
                    })
                }
            }
            _ => self.parse_postfix(),
        }
    }

    fn parse_postfix(&mut self) -> EcmaResult<Expr> {
        let expr_start = self.peek_byte_pos();
        let expr = self.parse_left_hand_expr()?;
        if !self.has_newline_before_current()
            && matches!(self.peek(), TokenKind::PlusPlus | TokenKind::MinusMinus)
        {
            return self.finish_postfix(expr, expr_start);
        }
        Ok(expr)
    }

    #[inline(never)]
    fn finish_postfix(&mut self, mut expr: Expr, expr_start: u32) -> EcmaResult<Expr> {
        if !self.has_newline_before_current() {
            if self.eat(&TokenKind::PlusPlus) {
                self.validate_assign_target(&expr)?;
                self.syntax_expr_kind = SE_OTHER;
                expr = if self.is_syntax_only() {
                    Expr::Null
                } else {
                    Expr::Update {
                        target: Box::new(expr),
                        increment: true,
                        prefix: false,
                        offset: expr_start,
                    }
                };
            } else if self.eat(&TokenKind::MinusMinus) {
                self.validate_assign_target(&expr)?;
                self.syntax_expr_kind = SE_OTHER;
                expr = if self.is_syntax_only() {
                    Expr::Null
                } else {
                    Expr::Update {
                        target: Box::new(expr),
                        increment: false,
                        prefix: false,
                        offset: expr_start,
                    }
                };
            }
        }
        Ok(expr)
    }

    fn parse_new_expr(&mut self) -> EcmaResult<Expr> {
        let new_pos = self.peek_byte_pos();
        if self.eat(&TokenKind::New) {
            if self.eat(&TokenKind::Dot) {
                let prop = self.expect_ident()?;
                let prop_has_escape = self.prev_has_escape();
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
                self.record_syntax_flag(PREPARSE_FLAG_USES_NEW_TARGET);
                self.syntax_expr_kind = SE_OTHER;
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
            self.syntax_expr_kind = SE_OTHER;
            if self.is_syntax_only() {
                Ok(Expr::Null)
            } else {
                Ok(Expr::New {
                    callee: Link::new(callee),
                    args,
                    offset: new_pos,
                })
            }
        } else {
            self.parse_member_base()
        }
    }

    pub(super) fn parse_left_hand_expr(&mut self) -> EcmaResult<Expr> {
        let expr_start = self.peek_byte_pos();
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
                | TokenKind::TemplateNoSub(_)
                | TokenKind::TemplateHead(_)
        ) {
            return self.parse_suffixes(expr, expr_start);
        }
        Ok(expr)
    }

    /// Parses a chain of suffixes in a loop: it does not count toward the depth limit.
    #[inline(never)]
    fn parse_suffixes(&mut self, mut expr: Expr, expr_start: u32) -> EcmaResult<Expr> {
        let mut is_optional = false;
        loop {
            match *self.peek() {
                TokenKind::TemplateNoSub(idx) => {
                    if is_optional {
                        return Err(EcmaError::SyntaxError(
                            "Invalid tagged template on optional chain".into(),
                        ));
                    }
                    if self.is_syntax_only() {
                        self.advance();
                        self.syntax_expr_kind = SE_OTHER;
                        expr = Expr::Null;
                    } else {
                        let tick_pos = self.peek_byte_pos();
                        let (cooked, raw) = match self.lexer.get_template(idx) {
                            Some(chunk) => (
                                chunk.cooked.as_deref().map(str::to_owned),
                                chunk.raw.as_ref().to_owned(),
                            ),
                            None => (None, String::new()),
                        };
                        self.advance();
                        let args =
                            Self::build_tagged_template_args(vec![cooked], vec![raw], Vec::new());
                        expr = Expr::Call {
                            callee: Link::new(expr),
                            args,
                            optional: false,
                            offset: tick_pos,
                        };
                    }
                }
                TokenKind::TemplateHead(idx) => {
                    if is_optional {
                        return Err(EcmaError::SyntaxError(
                            "Invalid tagged template on optional chain".into(),
                        ));
                    }
                    if self.is_syntax_only() {
                        self.parse_template_parts(None, String::new())?;
                        self.syntax_expr_kind = SE_OTHER;
                        expr = Expr::Null;
                    } else {
                        let tick_pos = self.peek_byte_pos();
                        let (cooked, raw) = match self.lexer.get_template(idx) {
                            Some(chunk) => (
                                chunk.cooked.as_deref().map(str::to_owned),
                                chunk.raw.as_ref().to_owned(),
                            ),
                            None => (None, String::new()),
                        };
                        let (parts, raw_parts, exprs) = self.parse_template_parts(cooked, raw)?;
                        let args = Self::build_tagged_template_args(parts, raw_parts, exprs);
                        expr = Expr::Call {
                            callee: Link::new(expr),
                            args,
                            optional: false,
                            offset: tick_pos,
                        };
                    }
                }
                TokenKind::Dot => {
                    self.advance();
                    let prop_pos = self.peek_byte_pos();
                    let syntax_only = self.is_syntax_only();
                    let is_super = matches!(expr, Expr::Super)
                        || (syntax_only && self.syntax_expr_kind == SE_SUPER);
                    if syntax_only {
                        let is_private_prop = match *self.peek() {
                            TokenKind::PrivateIdent(s) => {
                                if is_super {
                                    return Err(EcmaError::SyntaxError(
                                        "Private fields cannot be accessed on super".into(),
                                    ));
                                }
                                self.record_syntax_private_ref(s)?;
                                self.advance();
                                true
                            }
                            TokenKind::PrivateIdentEsc(idx) => {
                                if is_super {
                                    return Err(EcmaError::SyntaxError(
                                        "Private fields cannot be accessed on super".into(),
                                    ));
                                }
                                let s = self.lexer.get_str(idx).to_owned();
                                self.record_syntax_private_ref(&s)?;
                                self.advance();
                                true
                            }
                            _ => {
                                self.skip_ident_name()?;
                                false
                            }
                        };
                        self.syntax_expr_kind = match (is_optional, is_private_prop) {
                            (true, true) => SE_PRIVATE_OPTIONAL,
                            (true, false) => SE_OPTIONAL,
                            (false, true) => SE_PRIVATE_MEMBER,
                            (false, false) => SE_MEMBER,
                        };
                    } else {
                        let property = match self.peek() {
                            TokenKind::PrivateIdent(s) => {
                                if is_super {
                                    return Err(EcmaError::SyntaxError(
                                        "Private fields cannot be accessed on super".into(),
                                    ));
                                }
                                let s = *s;
                                self.record_syntax_private_ref(s)?;
                                let id = self.name_table.intern(s);
                                self.advance();
                                id
                            }
                            TokenKind::PrivateIdentEsc(idx) => {
                                if is_super {
                                    return Err(EcmaError::SyntaxError(
                                        "Private fields cannot be accessed on super".into(),
                                    ));
                                }
                                let s = self.lexer.get_str(*idx).to_owned();
                                self.record_syntax_private_ref(&s)?;
                                let id = self.name_table.intern(&s);
                                self.advance();
                                id
                            }
                            _ => self.expect_ident_name_id()?,
                        };
                        expr = Expr::Member {
                            object: Link::new(expr),
                            property,
                            optional: false,
                            offset: prop_pos,
                        };
                    }
                }
                TokenKind::LBracket => {
                    let bracket_pos = self.peek_byte_pos();
                    self.advance();
                    let index = self.with_allow_in(true, |p| p.parse_expr())?;
                    self.expect(&TokenKind::RBracket)?;
                    if self.is_syntax_only() {
                        self.syntax_expr_kind = if is_optional { SE_OPTIONAL } else { SE_INDEX };
                    } else {
                        expr = Expr::Index {
                            object: Link::new(expr),
                            index: Box::new(index),
                            optional: false,
                            offset: bracket_pos,
                        };
                    }
                }
                TokenKind::LParen => {
                    if !is_optional
                        && self.is_syntax_only()
                        && self.syntax_expr_kind == SE_IDENT_EVAL
                    {
                        self.record_syntax_flag(PREPARSE_FLAG_HAS_DIRECT_EVAL);
                    }
                    let lparen_pos = self.peek_byte_pos();
                    let is_super_call = !is_optional && self.syntax_expr_kind == SE_SUPER;
                    let args = self.parse_arg_list()?;
                    if self.is_syntax_only() {
                        self.syntax_expr_kind = if is_optional {
                            SE_OPTIONAL
                        } else if is_super_call {
                            SE_OTHER
                        } else {
                            SE_CALL
                        };
                    } else {
                        let call_offset = match &expr {
                            Expr::Member {
                                property, offset, ..
                            } if !self.name_table.resolve(*property).starts_with('#')
                                && *offset != u32::MAX =>
                            {
                                *offset
                            }
                            Expr::Ident(_) | Expr::Super => expr_start,
                            _ => lparen_pos,
                        };
                        expr = Expr::Call {
                            callee: Link::new(expr),
                            args,
                            optional: false,
                            offset: call_offset,
                        };
                    }
                }
                TokenKind::QuestionDot => {
                    is_optional = true;
                    let qdot_pos = self.peek_byte_pos();
                    self.advance();
                    if matches!(self.peek(), TokenKind::LBracket) {
                        self.advance();
                        let index = self.with_allow_in(true, |p| p.parse_expr())?;
                        self.expect(&TokenKind::RBracket)?;
                        if self.is_syntax_only() {
                            self.syntax_expr_kind = SE_OPTIONAL;
                        } else {
                            expr = Expr::Index {
                                object: Link::new(expr),
                                index: Box::new(index),
                                optional: true,
                                offset: qdot_pos,
                            };
                        }
                    } else if matches!(self.peek(), TokenKind::LParen) {
                        let lparen_pos = self.peek_byte_pos();
                        let args = self.parse_arg_list()?;
                        if self.is_syntax_only() {
                            self.syntax_expr_kind = SE_OPTIONAL;
                        } else {
                            let call_offset = match &expr {
                                Expr::Member { offset, .. } if *offset != u32::MAX => *offset,
                                Expr::Ident(_) | Expr::Super => expr_start,
                                _ => lparen_pos,
                            };
                            expr = Expr::Call {
                                callee: Link::new(expr),
                                args,
                                optional: true,
                                offset: call_offset,
                            };
                        }
                    } else if self.is_syntax_only() {
                        let is_private_prop = match *self.peek() {
                            TokenKind::PrivateIdent(s) => {
                                self.record_syntax_private_ref(s)?;
                                self.advance();
                                true
                            }
                            TokenKind::PrivateIdentEsc(idx) => {
                                let s = self.lexer.get_str(idx).to_owned();
                                self.record_syntax_private_ref(&s)?;
                                self.advance();
                                true
                            }
                            _ => {
                                self.skip_ident_name()?;
                                false
                            }
                        };
                        self.syntax_expr_kind = if is_private_prop {
                            SE_PRIVATE_OPTIONAL
                        } else {
                            SE_OPTIONAL
                        };
                    } else {
                        let prop_pos = self.peek_byte_pos();
                        let property = match self.peek() {
                            TokenKind::PrivateIdent(s) => {
                                let s = *s;
                                self.record_syntax_private_ref(s)?;
                                let id = self.name_table.intern(s);
                                self.advance();
                                id
                            }
                            TokenKind::PrivateIdentEsc(idx) => {
                                let s = self.lexer.get_str(*idx).to_owned();
                                self.record_syntax_private_ref(&s)?;
                                let id = self.name_table.intern(&s);
                                self.advance();
                                id
                            }
                            _ => self.expect_ident_name_id()?,
                        };
                        expr = Expr::Member {
                            object: Link::new(expr),
                            property,
                            optional: true,
                            offset: prop_pos,
                        };
                    }
                }
                _ => break,
            }
        }
        if is_optional && !self.is_syntax_only() {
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
                    let prop_pos = self.peek_byte_pos();
                    let syntax_only = self.is_syntax_only();
                    let is_super = matches!(expr, Expr::Super)
                        || (syntax_only && self.syntax_expr_kind == SE_SUPER);
                    if syntax_only {
                        let is_private_prop = match *self.peek() {
                            TokenKind::PrivateIdent(s) => {
                                if is_super {
                                    return Err(EcmaError::SyntaxError(
                                        "Private fields cannot be accessed on super".into(),
                                    ));
                                }
                                self.record_syntax_private_ref(s)?;
                                self.advance();
                                true
                            }
                            TokenKind::PrivateIdentEsc(idx) => {
                                if is_super {
                                    return Err(EcmaError::SyntaxError(
                                        "Private fields cannot be accessed on super".into(),
                                    ));
                                }
                                let s = self.lexer.get_str(idx).to_owned();
                                self.record_syntax_private_ref(&s)?;
                                self.advance();
                                true
                            }
                            _ => {
                                self.skip_ident_name()?;
                                false
                            }
                        };
                        self.syntax_expr_kind = if is_private_prop {
                            SE_PRIVATE_MEMBER
                        } else {
                            SE_MEMBER
                        };
                    } else {
                        let property = match self.peek() {
                            TokenKind::PrivateIdent(s) => {
                                if is_super {
                                    return Err(EcmaError::SyntaxError(
                                        "Private fields cannot be accessed on super".into(),
                                    ));
                                }
                                let s = *s;
                                self.record_syntax_private_ref(s)?;
                                let id = self.name_table.intern(s);
                                self.advance();
                                id
                            }
                            TokenKind::PrivateIdentEsc(idx) => {
                                if is_super {
                                    return Err(EcmaError::SyntaxError(
                                        "Private fields cannot be accessed on super".into(),
                                    ));
                                }
                                let s = self.lexer.get_str(*idx).to_owned();
                                self.record_syntax_private_ref(&s)?;
                                let id = self.name_table.intern(&s);
                                self.advance();
                                id
                            }
                            _ => self.expect_ident_name_id()?,
                        };
                        expr = Expr::Member {
                            object: Link::new(expr),
                            property,
                            optional: false,
                            offset: prop_pos,
                        };
                    }
                }
                TokenKind::LBracket => {
                    let bracket_pos = self.peek_byte_pos();
                    self.advance();
                    let index = self.with_allow_in(true, |p| p.parse_expr())?;
                    self.expect(&TokenKind::RBracket)?;
                    if self.is_syntax_only() {
                        self.syntax_expr_kind = SE_INDEX;
                    } else {
                        expr = Expr::Index {
                            object: Link::new(expr),
                            index: Box::new(index),
                            optional: false,
                            offset: bracket_pos,
                        };
                    }
                }
                _ => break,
            }
        }
        Ok(expr)
    }

    fn parse_arg_list(&mut self) -> EcmaResult<Vec<CallArg>> {
        self.expect(&TokenKind::LParen)?;
        let syntax_only = self.is_syntax_only();
        let args = self.with_allow_in(true, |p| {
            let mut args = Vec::new();
            while !matches!(p.peek(), TokenKind::RParen | TokenKind::Eof) {
                let is_spread = p.eat(&TokenKind::Ellipsis);
                let arg = p.parse_assign_expr()?;
                if !syntax_only {
                    args.push(if is_spread {
                        CallArg::Spread(arg)
                    } else {
                        CallArg::Value(arg)
                    });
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

    #[inline]
    pub(super) fn skip_ident_name(&mut self) -> EcmaResult<()> {
        match *self.peek() {
            TokenKind::Ident(_)
            | TokenKind::IdentEsc(_)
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
            | TokenKind::With => {
                self.advance();
                Ok(())
            }
            other => Err(EcmaError::SyntaxError(format!(
                "Expected identifier name, got {other:?}"
            ))),
        }
    }

    #[inline]
    pub(super) fn expect_ident_name_id(&mut self) -> EcmaResult<NameId> {
        if matches!(
            self.peek(),
            TokenKind::String(_)
                | TokenKind::StringEsc(_)
                | TokenKind::Number(_)
                | TokenKind::BigInt(_)
        ) {
            return Err(EcmaError::SyntaxError(format!(
                "Expected identifier name, got {:?}",
                self.peek()
            )));
        }
        let cow = self.expect_property_name_cow()?;
        Ok(self.name_table.intern(&cow))
    }

    #[inline]
    pub(super) fn expect_property_name(&mut self) -> EcmaResult<String> {
        self.expect_property_name_cow().map(Cow::into_owned)
    }

    pub(super) fn expect_property_name_cow(&mut self) -> EcmaResult<Cow<'a, str>> {
        match *self.advance() {
            TokenKind::Ident(s) => Ok(Cow::Borrowed(s)),
            TokenKind::IdentEsc(idx) => Ok(Cow::Owned(self.lexer.get_str(idx).to_owned())),
            TokenKind::String(s) => Ok(Cow::Borrowed(s)),
            TokenKind::StringEsc(idx) => Ok(Cow::Owned(self.lexer.get_str(idx).to_owned())),
            TokenKind::Number(n) => Ok(Cow::Owned(format_js_number_key(n))),
            TokenKind::BigInt(idx) => Ok(Cow::Owned(
                self.lexer
                    .get_bigint(idx)
                    .map_or_else(|| "0".to_owned(), ToString::to_string),
            )),
            TokenKind::True => Ok(Cow::Borrowed("true")),
            TokenKind::False => Ok(Cow::Borrowed("false")),
            TokenKind::Null => Ok(Cow::Borrowed("null")),
            TokenKind::Let => Ok(Cow::Borrowed("let")),
            TokenKind::Const => Ok(Cow::Borrowed("const")),
            TokenKind::Var => Ok(Cow::Borrowed("var")),
            TokenKind::Function => Ok(Cow::Borrowed("function")),
            TokenKind::Async => Ok(Cow::Borrowed("async")),
            TokenKind::Await => Ok(Cow::Borrowed("await")),
            TokenKind::Yield => Ok(Cow::Borrowed("yield")),
            TokenKind::Import => Ok(Cow::Borrowed("import")),
            TokenKind::Export => Ok(Cow::Borrowed("export")),
            TokenKind::Return => Ok(Cow::Borrowed("return")),
            TokenKind::If => Ok(Cow::Borrowed("if")),
            TokenKind::Else => Ok(Cow::Borrowed("else")),
            TokenKind::While => Ok(Cow::Borrowed("while")),
            TokenKind::Do => Ok(Cow::Borrowed("do")),
            TokenKind::For => Ok(Cow::Borrowed("for")),
            TokenKind::Of => Ok(Cow::Borrowed("of")),
            TokenKind::In => Ok(Cow::Borrowed("in")),
            TokenKind::Break => Ok(Cow::Borrowed("break")),
            TokenKind::Continue => Ok(Cow::Borrowed("continue")),
            TokenKind::Switch => Ok(Cow::Borrowed("switch")),
            TokenKind::Case => Ok(Cow::Borrowed("case")),
            TokenKind::Default => Ok(Cow::Borrowed("default")),
            TokenKind::Class => Ok(Cow::Borrowed("class")),
            TokenKind::Extends => Ok(Cow::Borrowed("extends")),
            TokenKind::Static => Ok(Cow::Borrowed("static")),
            TokenKind::New => Ok(Cow::Borrowed("new")),
            TokenKind::This => Ok(Cow::Borrowed("this")),
            TokenKind::Super => Ok(Cow::Borrowed("super")),
            TokenKind::Try => Ok(Cow::Borrowed("try")),
            TokenKind::Catch => Ok(Cow::Borrowed("catch")),
            TokenKind::Finally => Ok(Cow::Borrowed("finally")),
            TokenKind::Throw => Ok(Cow::Borrowed("throw")),
            TokenKind::Typeof => Ok(Cow::Borrowed("typeof")),
            TokenKind::Void => Ok(Cow::Borrowed("void")),
            TokenKind::Delete => Ok(Cow::Borrowed("delete")),
            TokenKind::Instanceof => Ok(Cow::Borrowed("instanceof")),
            TokenKind::With => Ok(Cow::Borrowed("with")),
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
        self.paren_depth += 1;
        let expr = self.with_allow_in(true, |p| p.parse_expr());
        self.paren_depth -= 1;
        let expr = expr?;
        self.expect(&TokenKind::RParen)?;
        Ok(expr)
    }

    #[inline(never)]
    fn parse_primary_token(&mut self) -> EcmaResult<Expr> {
        let is_strict = self.is_strict;
        let syntax_only = self.is_syntax_only();
        if matches!(self.peek(), TokenKind::Slash | TokenKind::SlashEq) {
            self.rescan_regex_at_current()?;
        }
        match *self.peek() {
            TokenKind::Number(n) => {
                self.advance();
                self.syntax_expr_kind = SE_OTHER;
                if self.is_syntax_only() {
                    Ok(Expr::Null)
                } else {
                    Ok(Expr::Number(n))
                }
            }
            TokenKind::BigInt(idx) => {
                if syntax_only {
                    self.advance();
                    self.syntax_expr_kind = SE_OTHER;
                    return Ok(Expr::Null);
                }
                let n =
                    self.lexer.get_bigint(idx).cloned().ok_or_else(|| {
                        EcmaError::SyntaxError("Missing BigInt pool entry".into())
                    })?;
                self.advance();
                Ok(Expr::BigInt(Box::new(n)))
            }
            TokenKind::String(s) => {
                if syntax_only {
                    self.advance();
                    self.syntax_expr_kind = SE_OTHER;
                    return Ok(Expr::Null);
                }
                let s = s.to_owned();
                self.advance();
                Ok(Expr::String(s))
            }
            TokenKind::StringEsc(idx) => {
                if syntax_only {
                    self.advance();
                    self.syntax_expr_kind = SE_OTHER;
                    return Ok(Expr::Null);
                }
                let s = self.lexer.get_str(idx).to_owned();
                self.advance();
                Ok(Expr::String(s))
            }
            TokenKind::RegExp {
                start,
                pat_len,
                flags_len,
            } => {
                if syntax_only {
                    self.advance();
                    self.syntax_expr_kind = SE_OTHER;
                    return Ok(Expr::Null);
                }
                let (pattern, flags) = self.lexer.regexp_parts(start, pat_len, flags_len);
                let (pattern, flags) = (pattern.to_owned(), flags.to_owned());
                self.advance();
                Ok(Expr::RegExp(Box::new(crate::ast::RegExpLit {
                    pattern,
                    flags,
                })))
            }
            TokenKind::TemplateNoSub(idx) => {
                let chunk = self.lexer.get_template(idx);
                let cooked = chunk.and_then(|c| c.cooked.as_deref());
                let Some(cooked) = cooked else {
                    return Err(EcmaError::SyntaxError(
                        "Invalid escape sequence in template literal".into(),
                    ));
                };
                if syntax_only {
                    self.advance();
                    self.syntax_expr_kind = SE_OTHER;
                    return Ok(Expr::Null);
                }
                let cooked = cooked.to_owned();
                self.advance();
                Ok(Expr::Template(Box::new(crate::ast::TemplateLit {
                    parts: vec![cooked],
                    exprs: Vec::new(),
                })))
            }
            TokenKind::TemplateHead(idx) => {
                let chunk = self.lexer.get_template(idx);
                if chunk.is_none_or(|c| c.cooked.is_none()) {
                    return Err(EcmaError::SyntaxError(
                        "Invalid escape sequence in template literal".into(),
                    ));
                }
                let cooked_owned = if syntax_only {
                    None
                } else {
                    chunk.and_then(|c| c.cooked.as_deref().map(str::to_owned))
                };
                let raw = if syntax_only {
                    String::new()
                } else {
                    chunk.map_or_else(String::new, |c| c.raw.as_ref().to_owned())
                };
                let (raw_cooked, _, exprs) = self.parse_template_parts(cooked_owned, raw)?;
                if self.is_syntax_only() {
                    self.syntax_expr_kind = SE_OTHER;
                    return Ok(Expr::Null);
                }
                let mut parts = Vec::with_capacity(raw_cooked.len());
                for p in raw_cooked {
                    let Some(s) = p else {
                        return Err(EcmaError::SyntaxError(
                            "Invalid escape sequence in template literal".into(),
                        ));
                    };
                    parts.push(s);
                }
                Ok(Expr::Template(Box::new(crate::ast::TemplateLit {
                    parts,
                    exprs,
                })))
            }
            TokenKind::True => {
                self.advance();
                self.syntax_expr_kind = SE_OTHER;
                Ok(Expr::Bool(true))
            }
            TokenKind::False => {
                self.advance();
                self.syntax_expr_kind = SE_OTHER;
                Ok(Expr::Bool(false))
            }
            TokenKind::Null => {
                self.advance();
                self.syntax_expr_kind = SE_OTHER;
                Ok(Expr::Null)
            }
            TokenKind::This => {
                self.advance();
                self.record_syntax_flag(PREPARSE_FLAG_USES_THIS);
                self.syntax_expr_kind = SE_THIS;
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
                self.record_syntax_flag(PREPARSE_FLAG_USES_SUPER);
                self.syntax_expr_kind = SE_SUPER;
                Ok(Expr::Super)
            }
            TokenKind::Import => {
                if matches!(self.peek_at(1), TokenKind::Dot) {
                    self.advance();
                    self.advance();
                    let prop = self.expect_ident()?;
                    let prop_has_escape = self.prev_has_escape();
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
                } else if matches!(self.peek_at(1), TokenKind::LParen) {
                    self.advance();
                    self.parse_import_call_args(ImportPhase::Evaluation)
                } else {
                    Err(EcmaError::SyntaxError(format!(
                        "Unexpected token in expression: {:?}",
                        self.peek()
                    )))
                }
            }
            TokenKind::Ident(s) if syntax_only => {
                self.advance();
                let kind = if s == "eval" {
                    SE_IDENT_EVAL
                } else if s == "arguments" {
                    SE_IDENT_ARGS
                } else {
                    SE_IDENT
                };
                self.validate_ident_ref(s)?;
                self.record_syntax_ident_borrowed(s);
                self.syntax_expr_kind = kind;
                Ok(Expr::Null)
            }
            TokenKind::IdentEsc(idx) if syntax_only => {
                self.advance();
                let name = self.lexer.get_str(idx).to_owned();
                let kind = if name == "eval" {
                    SE_IDENT_EVAL
                } else if name == "arguments" {
                    SE_IDENT_ARGS
                } else {
                    SE_IDENT
                };
                self.validate_ident_ref(&name)?;
                self.record_syntax_ident_owned(name);
                self.syntax_expr_kind = kind;
                Ok(Expr::Null)
            }
            TokenKind::Ident(s) => {
                self.validate_ident_ref(s)?;
                let id = self.name_table.intern(s);
                self.advance();
                Ok(Expr::Ident(id))
            }
            TokenKind::IdentEsc(idx) => {
                let s = self.lexer.get_str(idx).to_owned();
                self.validate_ident_ref(&s)?;
                let id = self.name_table.intern(&s);
                self.advance();
                Ok(Expr::Ident(id))
            }
            TokenKind::Await => {
                self.validate_ident_ref("await")?;
                self.record_syntax_ident_id(NameId::AWAIT);
                self.advance();
                self.syntax_expr_kind = SE_IDENT;
                if self.is_syntax_only() {
                    Ok(Expr::Null)
                } else {
                    Ok(Expr::Ident(NameId::AWAIT))
                }
            }
            TokenKind::Yield => {
                self.validate_ident_ref("yield")?;
                self.record_syntax_ident_id(NameId::YIELD);
                self.advance();
                self.syntax_expr_kind = SE_IDENT;
                if self.is_syntax_only() {
                    Ok(Expr::Null)
                } else {
                    Ok(Expr::Ident(NameId::YIELD))
                }
            }
            TokenKind::Of => {
                let id = self.name_table.intern("of");
                self.record_syntax_ident_id(id);
                self.advance();
                self.syntax_expr_kind = SE_IDENT;
                if self.is_syntax_only() {
                    Ok(Expr::Null)
                } else {
                    Ok(Expr::Ident(id))
                }
            }
            TokenKind::Static => {
                self.validate_ident_ref("static")?;
                let id = self.name_table.intern("static");
                self.record_syntax_ident_id(id);
                self.advance();
                self.syntax_expr_kind = SE_IDENT;
                if self.is_syntax_only() {
                    Ok(Expr::Null)
                } else {
                    Ok(Expr::Ident(id))
                }
            }
            TokenKind::Let if !is_strict => {
                let id = self.name_table.intern("let");
                self.record_syntax_ident_id(id);
                self.advance();
                self.syntax_expr_kind = SE_IDENT;
                if self.is_syntax_only() {
                    Ok(Expr::Null)
                } else {
                    Ok(Expr::Ident(id))
                }
            }
            TokenKind::Function => {
                let func = self.parse_func_decl(false, false)?;
                self.syntax_expr_kind = SE_OTHER;
                if syntax_only {
                    Ok(Expr::Null)
                } else {
                    Ok(Expr::Function(Box::new(func)))
                }
            }
            TokenKind::Async => {
                if matches!(self.peek_at(1), TokenKind::Function) && !self.has_newline_before_at(1)
                {
                    self.advance();
                    let func = self.parse_func_decl(true, false)?;
                    self.syntax_expr_kind = SE_OTHER;
                    if syntax_only {
                        Ok(Expr::Null)
                    } else {
                        Ok(Expr::Function(Box::new(func)))
                    }
                } else {
                    self.record_syntax_ident_id(NameId::ASYNC);
                    self.advance();
                    self.syntax_expr_kind = SE_IDENT;
                    if syntax_only {
                        Ok(Expr::Null)
                    } else {
                        Ok(Expr::Ident(NameId::ASYNC))
                    }
                }
            }
            TokenKind::Class => {
                let class = self.parse_class_decl(false)?;
                self.syntax_expr_kind = SE_OTHER;
                if syntax_only {
                    Ok(Expr::Null)
                } else {
                    Ok(Expr::Class(Box::new(class)))
                }
            }
            other => Err(EcmaError::SyntaxError(format!(
                "Unexpected token in expression: {other:?}"
            ))),
        }
    }

    #[allow(clippy::type_complexity)]
    fn parse_template_parts(
        &mut self,
        head_cooked: Option<String>,
        head_raw: String,
    ) -> EcmaResult<(Vec<Option<String>>, Vec<String>, Vec<Expr>)> {
        self.advance();
        let syntax_only = self.is_syntax_only();
        let mut parts = if syntax_only {
            Vec::new()
        } else {
            vec![head_cooked]
        };
        let mut raw_parts = if syntax_only {
            Vec::new()
        } else {
            vec![head_raw]
        };
        let mut exprs = Vec::new();
        loop {
            let expr = self.with_allow_in(true, |p| p.parse_expr())?;
            if !syntax_only {
                exprs.push(expr);
            }
            self.rescan_template_tail_at_current()?;
            match *self.advance() {
                TokenKind::TemplateMiddle(idx) => {
                    if !syntax_only && let Some(chunk) = self.lexer.get_template(idx) {
                        parts.push(chunk.cooked.as_deref().map(str::to_owned));
                        raw_parts.push(chunk.raw.as_ref().to_owned());
                    }
                }
                TokenKind::TemplateTail(idx) => {
                    if !syntax_only && let Some(chunk) = self.lexer.get_template(idx) {
                        parts.push(chunk.cooked.as_deref().map(str::to_owned));
                        raw_parts.push(chunk.raw.as_ref().to_owned());
                    }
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
        parts: Vec<Option<String>>,
        raw_parts: Vec<String>,
        exprs: Vec<Expr>,
    ) -> Vec<CallArg> {
        let site_id = NEXT_TEMPLATE_SITE_ID.fetch_add(1, Ordering::Relaxed);
        let template_obj = Expr::TemplateObject(Box::new(crate::ast::TemplateObjectLit {
            site_id,
            cooked: parts,
            raw: raw_parts,
        }));
        let mut args = Vec::with_capacity(1 + exprs.len());
        args.push(CallArg::Value(template_obj));
        for e in exprs {
            args.push(CallArg::Value(e));
        }
        args
    }

    fn parse_array_literal(&mut self) -> EcmaResult<Expr> {
        self.expect(&TokenKind::LBracket)?;
        let syntax_only = self.is_syntax_only();
        let mut my_pat_err: Option<&'static str> = None;
        if syntax_only {
            self.with_allow_in(true, |p| {
                while !matches!(p.peek(), TokenKind::RBracket | TokenKind::Eof) {
                    if p.eat(&TokenKind::Comma) {
                        continue;
                    }
                    let is_spread = p.eat(&TokenKind::Ellipsis);
                    let _ = p.parse_assign_expr()?;
                    if my_pat_err.is_none() {
                        my_pat_err = p.syntax_pattern_elem_err();
                    }
                    if !p.eat(&TokenKind::Comma) {
                        break;
                    }
                    if is_spread
                        && my_pat_err.is_none()
                        && !matches!(p.peek(), TokenKind::RBracket | TokenKind::Eof)
                    {
                        my_pat_err = Some("Rest element must be last element");
                    }
                }
                Ok(())
            })?;
            self.expect(&TokenKind::RBracket)?;
            self.syntax_pattern_err = my_pat_err;
            self.syntax_expr_kind = SE_ARRAY;
            return Ok(Expr::Null);
        }
        let elems = self.with_allow_in(true, |p| {
            let mut elems = Vec::new();
            while !matches!(p.peek(), TokenKind::RBracket | TokenKind::Eof) {
                if p.eat(&TokenKind::Comma) {
                    elems.push(ArrayElem::Hole);
                    continue;
                }
                let is_spread = p.eat(&TokenKind::Ellipsis);
                let val_offset = p.peek_byte_pos();
                let val = p.parse_assign_expr()?;
                elems.push(if is_spread {
                    ArrayElem::Spread(val, val_offset)
                } else {
                    ArrayElem::Value(val)
                });
                if !p.eat(&TokenKind::Comma) {
                    break;
                }
            }
            Ok(elems)
        })?;
        self.expect(&TokenKind::RBracket)?;
        self.syntax_pattern_err = None;
        self.syntax_expr_kind = SE_ARRAY;
        Ok(Expr::Array(elems))
    }

    fn parse_object_literal(&mut self) -> EcmaResult<Expr> {
        let lbrace_byte = self.current_byte_pos();
        self.expect(&TokenKind::LBrace)?;
        let mut proto_data_count: u8 = 0;
        let syntax_only = self.is_syntax_only();
        let mut my_pat_err: Option<&'static str> = None;
        let props = if syntax_only {
            self.with_allow_in(true, |p| {
                while !matches!(p.peek(), TokenKind::RBrace | TokenKind::Eof) {
                    let is_spread = p.eat(&TokenKind::Ellipsis);
                    if is_spread {
                        let _ = p.parse_assign_expr()?;
                        if my_pat_err.is_none() {
                            my_pat_err = p.syntax_pattern_elem_err();
                        }
                    } else {
                        p.parse_object_prop_syntax(&mut proto_data_count, lbrace_byte)?;
                        if my_pat_err.is_none() {
                            my_pat_err = p.syntax_pattern_elem_err();
                        }
                    }
                    if !p.eat(&TokenKind::Comma) {
                        break;
                    }
                    if is_spread
                        && my_pat_err.is_none()
                        && !matches!(p.peek(), TokenKind::RBrace | TokenKind::Eof)
                    {
                        my_pat_err = Some("Rest element must be last element");
                    }
                }
                Ok(())
            })?;
            Vec::new()
        } else {
            self.with_allow_in(true, |p| {
                let mut props = Vec::new();
                while !matches!(p.peek(), TokenKind::RBrace | TokenKind::Eof) {
                    let is_spread = p.eat(&TokenKind::Ellipsis);
                    if is_spread {
                        let spread = p.parse_assign_expr()?;
                        props.push(ObjectProp::Spread(spread));
                    } else {
                        let prop = p.parse_object_prop(&mut proto_data_count, lbrace_byte)?;
                        props.push(prop);
                    }
                    if !p.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                Ok(props)
            })?
        };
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
        self.syntax_pattern_err = my_pat_err;
        self.syntax_expr_kind = SE_OBJECT;
        if syntax_only {
            Ok(Expr::Null)
        } else {
            Ok(Expr::Object(props))
        }
    }

    fn parse_object_prop_syntax(
        &mut self,
        proto_data_count: &mut u8,
        lbrace_pos: usize,
    ) -> EcmaResult<()> {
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
        let cur_has_escape = self.current_has_escape();
        let is_async = matches!(self.peek(), TokenKind::Async)
            && !cur_has_escape
            && !self.has_newline_before_at(1)
            && !is_non_modifier_next(&self.peek_at(1));
        if is_async {
            self.advance();
        }
        let is_generator = self.eat(&TokenKind::Star);
        let accessor_is_setter = if !is_async
            && !is_generator
            && !cur_has_escape
            && !is_non_modifier_next(&self.peek_at(1))
        {
            match self.peek() {
                TokenKind::Ident(s) if *s == "get" => {
                    self.advance();
                    Some(false)
                }
                TokenKind::Ident(s) if *s == "set" => {
                    self.advance();
                    Some(true)
                }
                _ => None,
            }
        } else {
            None
        };

        let (computed, fn_name, is_ident_key) = if self.eat(&TokenKind::LBracket) {
            let _ = self.parse_assign_expr()?;
            self.expect(&TokenKind::RBracket)?;
            (true, None, false)
        } else {
            let is_ident = Self::is_contextual_ident(self.peek());
            let name = self.expect_property_name_cow()?;
            (false, Some(name), is_ident)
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
                let _ = self.preparse_function_body_unified(
                    false,
                    self.is_strict,
                    None,
                    &params,
                    false,
                    false,
                    true,
                )?;
                Ok(())
            })();
            self.restore_ctx(saved);
            m_res?;
            self.syntax_expr_kind = SE_OTHER;
            return Ok(());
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
            let m_res: EcmaResult<()> = (|| {
                let params = self.parse_params()?;
                self.in_async_params = false;
                let _ = self.preparse_function_body_unified(
                    false,
                    self.is_strict,
                    None,
                    &params,
                    is_async,
                    is_generator,
                    true,
                )?;
                Ok(())
            })();
            self.restore_ctx(saved);
            m_res?;
            self.syntax_expr_kind = SE_OTHER;
            return Ok(());
        }

        if computed {
            self.expect(&TokenKind::Colon)?;
            let _ = self.parse_assign_expr()?;
            return Ok(());
        }

        if self.eat(&TokenKind::Colon) {
            if matches!(fn_name.as_deref(), Some("__proto__")) {
                *proto_data_count = proto_data_count.saturating_add(1);
            }
            let _ = self.parse_assign_expr()?;
            Ok(())
        } else if self.eat(&TokenKind::Eq) {
            if !is_ident_key || !self.cover_init_is_assign_target(lbrace_pos) {
                return Err(EcmaError::SyntaxError(
                    "Invalid shorthand property initializer".into(),
                ));
            }
            let name = fn_name.unwrap_or(Cow::Borrowed(""));
            self.validate_ident_ref(&name)?;
            match name {
                Cow::Borrowed(s) => {
                    self.syntax_expr_kind = if s == "eval" {
                        SE_IDENT_EVAL
                    } else if s == "arguments" {
                        SE_IDENT_ARGS
                    } else {
                        SE_IDENT
                    };
                    self.record_syntax_ident_borrowed(s);
                }
                Cow::Owned(s) => {
                    self.syntax_expr_kind = if s == "eval" {
                        SE_IDENT_EVAL
                    } else if s == "arguments" {
                        SE_IDENT_ARGS
                    } else {
                        SE_IDENT
                    };
                    self.record_syntax_ident_owned(s);
                }
            }
            let lhs_kind = self.syntax_expr_kind;
            let _ = self.parse_assign_expr()?;
            self.syntax_expr_kind = lhs_kind;
            self.syntax_pattern_err = None;
            Ok(())
        } else {
            if !is_ident_key {
                return Err(EcmaError::SyntaxError(
                    "Invalid shorthand property name".into(),
                ));
            }
            let name = fn_name.unwrap_or(Cow::Borrowed(""));
            self.validate_ident_ref(&name)?;
            match name {
                Cow::Borrowed(s) => {
                    self.syntax_expr_kind = if s == "eval" {
                        SE_IDENT_EVAL
                    } else if s == "arguments" {
                        SE_IDENT_ARGS
                    } else {
                        SE_IDENT
                    };
                    self.record_syntax_ident_borrowed(s);
                }
                Cow::Owned(s) => {
                    self.syntax_expr_kind = if s == "eval" {
                        SE_IDENT_EVAL
                    } else if s == "arguments" {
                        SE_IDENT_ARGS
                    } else {
                        SE_IDENT
                    };
                    self.record_syntax_ident_owned(s);
                }
            }
            Ok(())
        }
    }

    fn parse_object_prop(
        &mut self,
        proto_data_count: &mut u8,
        lbrace_pos: usize,
    ) -> EcmaResult<ObjectProp> {
        let prop_src_start = self.peek_byte_pos();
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
        let cur_has_escape = self.current_has_escape();
        let is_async = matches!(self.peek(), TokenKind::Async)
            && !cur_has_escape
            && !self.has_newline_before_at(1)
            && !is_non_modifier_next(&self.peek_at(1));
        if is_async {
            self.advance();
        }
        let is_generator = self.eat(&TokenKind::Star);
        let accessor_is_setter = if !is_async
            && !is_generator
            && !cur_has_escape
            && !is_non_modifier_next(&self.peek_at(1))
        {
            match self.peek() {
                TokenKind::Ident(s) if *s == "get" => {
                    self.advance();
                    Some(false)
                }
                TokenKind::Ident(s) if *s == "set" => {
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
                if let Some(pre) = self.try_skip_preparsed_body() {
                    self.validate_params(&params, false, false, false, true, pre.is_strict)?;
                    return Ok((params, Vec::new(), Some(Box::new(pre))));
                }
                if self.is_syntax_only() || (!self.eager_functions && self.paren_depth == 0) {
                    let pre = self.preparse_function_body_unified(
                        false,
                        self.is_strict,
                        None,
                        &params,
                        false,
                        false,
                        true,
                    )?;
                    return Ok((params, Vec::new(), Some(Box::new(pre))));
                }
                let body = self.parse_function_body()?;
                Self::check_use_strict_params(&params, &body)?;
                self.check_params_body_lex_duplicates(&params, &body)?;
                let strict = self.is_strict || Self::body_has_use_strict(&body);
                self.validate_params(&params, false, false, false, true, strict)?;
                Ok((params, body, None))
            })();
            self.restore_ctx(saved);
            let (params, body, preparsed) = m_res?;
            self.syntax_expr_kind = SE_OTHER;
            let prefix = if is_setter { "set " } else { "get " };
            let prop_src_end = self.last_tok_end_byte_pos();
            return Ok(ObjectProp::Accessor {
                key,
                computed,
                func: FuncDecl {
                    name: fn_name.map(|n| {
                        let s = format!("{prefix}{n}");
                        self.name_table.intern(&s)
                    }),
                    params: std::sync::Arc::from(params),
                    body: std::sync::Arc::from(body),
                    is_async: false,
                    is_generator: false,
                    is_arrow: false,
                    is_method: true,
                    source_span: (prop_src_start, prop_src_end),
                    preparsed,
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
                if let Some(pre) = self.try_skip_preparsed_body() {
                    self.validate_params(
                        &params,
                        is_async,
                        is_generator,
                        false,
                        true,
                        pre.is_strict,
                    )?;
                    return Ok((params, Vec::new(), Some(Box::new(pre))));
                }
                if self.is_syntax_only() || (!self.eager_functions && self.paren_depth == 0) {
                    let pre = self.preparse_function_body_unified(
                        false,
                        self.is_strict,
                        None,
                        &params,
                        is_async,
                        is_generator,
                        true,
                    )?;
                    return Ok((params, Vec::new(), Some(Box::new(pre))));
                }
                let body = self.parse_function_body()?;
                Self::check_use_strict_params(&params, &body)?;
                self.check_params_body_lex_duplicates(&params, &body)?;
                let strict = self.is_strict || Self::body_has_use_strict(&body);
                self.validate_params(&params, is_async, is_generator, false, true, strict)?;
                Ok((params, body, None))
            })();
            self.restore_ctx(saved);
            let (params, body, preparsed) = m_res?;
            self.syntax_expr_kind = SE_OTHER;
            let prop_src_end = self.last_tok_end_byte_pos();
            return Ok(ObjectProp::KeyValue {
                key,
                value: Expr::Function(Box::new(FuncDecl {
                    name: None,
                    params: std::sync::Arc::from(params),
                    body: std::sync::Arc::from(body),
                    is_async,
                    is_generator,
                    is_arrow: false,
                    is_method: true,
                    source_span: (prop_src_start, prop_src_end),
                    preparsed,
                })),
                computed,
                is_shorthand: false,
            });
        }

        if computed {
            self.expect(&TokenKind::Colon)?;
            let value = self.parse_assign_expr()?;
            return Ok(ObjectProp::KeyValue {
                key,
                value,
                computed: true,
                is_shorthand: false,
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
                is_shorthand: false,
            })
        } else if self.eat(&TokenKind::Eq) {
            if !is_ident_key || !self.cover_init_is_assign_target(lbrace_pos) {
                return Err(EcmaError::SyntaxError(
                    "Invalid shorthand property initializer".into(),
                ));
            }
            let name = fn_name.unwrap_or_default();
            self.validate_ident_ref(&name)?;
            self.record_syntax_ident(&name);
            let default = self.parse_assign_expr()?;
            if self.is_syntax_only() {
                self.syntax_expr_kind = if name == "eval" {
                    SE_IDENT_EVAL
                } else if name == "arguments" {
                    SE_IDENT_ARGS
                } else {
                    SE_IDENT
                };
            }
            let name_id = self.name_table.intern(&name);
            Ok(ObjectProp::KeyValue {
                key,
                value: Expr::Assign {
                    op: AssignOp::Assign,
                    target: Box::new(Expr::Ident(name_id)),
                    value: Box::new(default),
                    offset: u32::MAX,
                },
                computed: false,
                is_shorthand: true,
            })
        } else {
            if !is_ident_key {
                return Err(EcmaError::SyntaxError(
                    "Invalid shorthand property name".into(),
                ));
            }
            let name = fn_name.unwrap_or_default();
            self.validate_ident_ref(&name)?;
            let name_id = self.name_table.intern(&name);
            self.record_syntax_ident_id(name_id);
            if self.is_syntax_only() {
                self.syntax_expr_kind = if name_id == NameId::EVAL {
                    SE_IDENT_EVAL
                } else if name_id == NameId::ARGUMENTS {
                    SE_IDENT_ARGS
                } else {
                    SE_IDENT
                };
            }
            Ok(ObjectProp::KeyValue {
                key,
                value: Expr::Ident(name_id),
                computed: false,
                is_shorthand: true,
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
    fn cover_init_is_assign_target(&mut self, lbrace_byte: usize) -> bool {
        if let Some(&cached) = self.cover_init_decisions.get(&lbrace_byte) {
            return cached;
        }
        let mut scan_lex = Lexer::new_at_with_pos(
            self.lexer.src(),
            self.cur.byte_pos,
            self.cur.span.line,
            self.cur.span.col,
            self.lexer.is_module(),
        );
        let mut scan_eof = false;
        let mut tpl_braces: Vec<usize> = Vec::new();
        let mut brace_depth = 1usize;
        let mut regex_allowed = true;
        let mut next_kind = || -> Option<TokenKind<'a>> {
            if scan_eof {
                return None;
            }
            let (mut k, byte_pos, span, flags) = match scan_lex.next_token() {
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
            if matches!(k, TokenKind::Slash | TokenKind::SlashEq) && regex_allowed {
                match scan_lex.rescan_regex(byte_pos, span, flags) {
                    Ok(t) => k = t.kind,
                    Err(_) => {
                        scan_eof = true;
                        return None;
                    }
                }
            } else if matches!(k, TokenKind::RBrace) && tpl_braces.last() == Some(&brace_depth) {
                tpl_braces.pop();
                match scan_lex.rescan_template_tail(byte_pos, span, flags) {
                    Ok(t) => {
                        if matches!(t.kind, TokenKind::TemplateMiddle(_)) {
                            tpl_braces.push(brace_depth);
                        }
                        k = t.kind;
                    }
                    Err(_) => {
                        scan_eof = true;
                        return None;
                    }
                }
            } else if matches!(k, TokenKind::LBrace) {
                brace_depth += 1;
            } else if matches!(k, TokenKind::RBrace) {
                brace_depth = brace_depth.saturating_sub(1);
            } else if matches!(k, TokenKind::TemplateHead(_)) {
                tpl_braces.push(brace_depth);
            }
            regex_allowed = super::stmt::lookahead_token_allows_regex(&k);
            Some(k)
        };

        // Advance past the enclosing object literal's matching `}` (we start at depth 1).
        let mut stack: Vec<u8> = vec![2]; // 0=paren, 1=bracket, 2=brace, 3=template
        while let Some(k) = next_kind() {
            match k {
                TokenKind::LParen => stack.push(0),
                TokenKind::LBracket => stack.push(1),
                TokenKind::LBrace => stack.push(2),
                TokenKind::TemplateHead(_) => stack.push(3),
                TokenKind::RParen => {
                    if stack.last() == Some(&0) {
                        stack.pop();
                    }
                }
                TokenKind::RBracket => {
                    if stack.last() == Some(&1) {
                        stack.pop();
                    }
                }
                TokenKind::RBrace => {
                    if stack.last() == Some(&2) {
                        stack.pop();
                        if stack.is_empty() {
                            break;
                        }
                    }
                }
                TokenKind::TemplateMiddle(_) => {
                    if stack.last() == Some(&3) {
                        stack.pop();
                        stack.push(3);
                    }
                }
                TokenKind::TemplateTail(_) if stack.last() == Some(&3) => {
                    stack.pop();
                }
                _ => {}
            }
        }
        if !stack.is_empty() {
            self.cover_init_decisions.insert(lbrace_byte, false);
            return false;
        }

        let mut result = false;
        while let Some(k) = next_kind() {
            match k {
                TokenKind::Eq | TokenKind::In | TokenKind::Of => {
                    result = true;
                    break;
                }
                TokenKind::RBracket | TokenKind::RBrace => {}
                TokenKind::Comma => {
                    let mut inner_stack: Vec<u8> = Vec::new();
                    let mut found_close = false;
                    while let Some(ik) = next_kind() {
                        match ik {
                            TokenKind::LParen => inner_stack.push(0),
                            TokenKind::LBracket => inner_stack.push(1),
                            TokenKind::LBrace => inner_stack.push(2),
                            TokenKind::TemplateHead(_) => inner_stack.push(3),
                            TokenKind::RParen => {
                                if inner_stack.last() == Some(&0) {
                                    inner_stack.pop();
                                } else {
                                    break;
                                }
                            }
                            TokenKind::RBracket => {
                                if inner_stack.last() == Some(&1) {
                                    inner_stack.pop();
                                } else {
                                    found_close = true;
                                    break;
                                }
                            }
                            TokenKind::RBrace => {
                                if inner_stack.last() == Some(&2) {
                                    inner_stack.pop();
                                } else {
                                    found_close = true;
                                    break;
                                }
                            }
                            TokenKind::TemplateMiddle(_) => {
                                if inner_stack.last() == Some(&3) {
                                    inner_stack.pop();
                                    inner_stack.push(3);
                                }
                            }
                            TokenKind::TemplateTail(_) => {
                                if inner_stack.last() == Some(&3) {
                                    inner_stack.pop();
                                }
                            }
                            TokenKind::Semi | TokenKind::Eof if inner_stack.is_empty() => break,
                            _ => {}
                        }
                    }
                    if !found_close {
                        break;
                    }
                }
                _ => break,
            }
        }
        self.cover_init_decisions.insert(lbrace_byte, result);
        result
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
