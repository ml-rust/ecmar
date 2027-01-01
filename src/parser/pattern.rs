//! Destructuring binding pattern parser (`[a, b = 1, ...rest]`, `{ x, y: z = 2, ...others }`).

use crate::ast::{ArrayPatElem, Expr, ObjectPatProp, Pattern};
use crate::error::{EcmaError, EcmaResult};
use crate::lexer::TokenKind;
use crate::parser::Parser;

impl<'a> Parser<'a> {
    pub(super) fn parse_pattern(&mut self) -> EcmaResult<Pattern> {
        self.with_depth(|p| match p.peek() {
            TokenKind::LBracket => p.parse_array_pattern(),
            TokenKind::LBrace => p.parse_object_pattern(),
            tok if Parser::is_contextual_ident(tok) => Ok(Pattern::Ident(p.expect_ident_id()?)),
            other => Err(EcmaError::SyntaxError(format!(
                "Expected binding pattern, got {other:?}"
            ))),
        })
    }

    fn parse_array_pattern(&mut self) -> EcmaResult<Pattern> {
        self.expect(&TokenKind::LBracket)?;
        let mut elems = Vec::new();
        while !matches!(self.peek(), TokenKind::RBracket | TokenKind::Eof) {
            if self.eat(&TokenKind::Comma) {
                elems.push(ArrayPatElem {
                    pattern: None,
                    default: None,
                    is_rest: false,
                });
                continue;
            }
            if self.eat(&TokenKind::Ellipsis) {
                let pat = self.parse_pattern()?;
                elems.push(ArrayPatElem {
                    pattern: Some(pat),
                    default: None,
                    is_rest: true,
                });
                let _ = self.eat(&TokenKind::Comma);
                break;
            }
            let pat = self.parse_pattern()?;
            let default = if self.eat(&TokenKind::Eq) {
                Some(self.parse_assign_expr()?)
            } else {
                None
            };
            elems.push(ArrayPatElem {
                pattern: Some(pat),
                default,
                is_rest: false,
            });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RBracket)?;
        Ok(Pattern::Array(elems))
    }

    fn parse_object_pattern(&mut self) -> EcmaResult<Pattern> {
        self.expect(&TokenKind::LBrace)?;
        let mut props = Vec::new();
        while !matches!(self.peek(), TokenKind::RBrace | TokenKind::Eof) {
            if self.eat(&TokenKind::Ellipsis) {
                let name = self.expect_ident_id()?;
                props.push(ObjectPatProp::Rest(name));
                let _ = self.eat(&TokenKind::Comma);
                break;
            }
            if self.eat(&TokenKind::LBracket) {
                let key_offset = self.peek_byte_pos();
                let key = self.parse_assign_expr()?;
                self.expect(&TokenKind::RBracket)?;
                self.expect(&TokenKind::Colon)?;
                let pattern = self.parse_pattern()?;
                let default = if self.eat(&TokenKind::Eq) {
                    Some(self.parse_assign_expr()?)
                } else {
                    None
                };
                props.push(ObjectPatProp::Key {
                    key,
                    computed: true,
                    pattern,
                    default,
                    offset: key_offset,
                });
            } else {
                let key_offset = self.peek_byte_pos();
                let name = self.expect_property_name()?;
                let (pattern, default) = if self.eat(&TokenKind::Colon) {
                    let pat = self.parse_pattern()?;
                    let def = if self.eat(&TokenKind::Eq) {
                        Some(self.parse_assign_expr()?)
                    } else {
                        None
                    };
                    (pat, def)
                } else {
                    let def = if self.eat(&TokenKind::Eq) {
                        Some(self.parse_assign_expr()?)
                    } else {
                        None
                    };
                    (Pattern::Ident(self.name_table.intern(&name)), def)
                };
                props.push(ObjectPatProp::Key {
                    key: Expr::String(name),
                    computed: false,
                    pattern,
                    default,
                    offset: key_offset,
                });
            }
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RBrace)?;
        Ok(Pattern::Object(props))
    }
}
