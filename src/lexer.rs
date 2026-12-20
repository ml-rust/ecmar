//! ECMAScript lexer producing a token stream with template-literal support.

use crate::error::{EcmaError, EcmaResult};

/// Source location metadata attached to each token.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Span {
    /// 1-based line number.
    pub line: u32,
    /// 1-based column number.
    pub col: u32,
}

/// Token kind emitted by [`Lexer`].
#[derive(Debug, Clone, PartialEq)]
pub enum TokenKind {
    // Literals
    /// Numeric literal (integer or floating-point).
    Number(f64),
    /// String literal content (unescaped).
    String(String),
    /// Template literal without interpolation: `` `hello` ``.
    TemplateNoSub(String),
    /// Opening chunk of an interpolated template literal: `` `hello ${ ``.
    TemplateHead(String),
    /// Middle chunk of an interpolated template literal: `` } mid ${ ``.
    TemplateMiddle(String),
    /// Closing chunk of an interpolated template literal: `` } tail` ``.
    TemplateTail(String),
    /// Identifier name.
    Ident(String),
    /// Boolean literal `true`.
    True,
    /// Boolean literal `false`.
    False,
    /// Null literal `null`.
    Null,

    // Keywords
    /// `let`
    Let,
    /// `const`
    Const,
    /// `var`
    Var,
    /// `function`
    Function,
    /// `async`
    Async,
    /// `await`
    Await,
    /// `return`
    Return,
    /// `if`
    If,
    /// `else`
    Else,
    /// `while`
    While,
    /// `do`
    Do,
    /// `for`
    For,
    /// `of`
    Of,
    /// `in`
    In,
    /// `break`
    Break,
    /// `continue`
    Continue,
    /// `class`
    Class,
    /// `extends`
    Extends,
    /// `static`
    Static,
    /// `new`
    New,
    /// `this`
    This,
    /// `super`
    Super,
    /// `try`
    Try,
    /// `catch`
    Catch,
    /// `finally`
    Finally,
    /// `throw`
    Throw,
    /// `typeof`
    Typeof,
    /// `void`
    Void,
    /// `delete`
    Delete,
    /// `instanceof`
    Instanceof,

    // Punctuators
    /// `(`
    LParen,
    /// `)`
    RParen,
    /// `{`
    LBrace,
    /// `}`
    RBrace,
    /// `[`
    LBracket,
    /// `]`
    RBracket,
    /// `.`
    Dot,
    /// `?.`
    QuestionDot,
    /// `...`
    Ellipsis,
    /// `,`
    Comma,
    /// `;`
    Semi,
    /// `:`
    Colon,
    /// `?`
    Question,
    /// `=>`
    Arrow,

    // Operators
    /// `+`
    Plus,
    /// `-`
    Minus,
    /// `*`
    Star,
    /// `**`
    StarStar,
    /// `/`
    Slash,
    /// `%`
    Percent,
    /// `++`
    PlusPlus,
    /// `--`
    MinusMinus,
    /// `=`
    Eq,
    /// `+=`
    PlusEq,
    /// `-=`
    MinusEq,
    /// `*=`
    StarEq,
    /// `/=`
    SlashEq,
    /// `%=`
    PercentEq,
    /// `&&=`
    AndAndEq,
    /// `||=`
    OrOrEq,
    /// `??=`
    NullishEq,
    /// `==`
    EqEq,
    /// `!=`
    BangEq,
    /// `===`
    EqEqEq,
    /// `!==`
    BangEqEq,
    /// `<`
    Lt,
    /// `<=`
    LtEq,
    /// `>`
    Gt,
    /// `>=`
    GtEq,
    /// `!`
    Bang,
    /// `&&`
    AndAnd,
    /// `||`
    OrOr,
    /// `??`
    Nullish,
    /// `&`
    Amp,
    /// `|`
    Pipe,
    /// `^`
    Caret,
    /// `~`
    Tilde,
    /// `<<`
    Shl,
    /// `>>`
    Shr,
    /// `>>>`
    UShr,

    /// End of input.
    Eof,
}

/// Token paired with its source [`Span`].
#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    /// Kind and literal payload.
    pub kind: TokenKind,
    /// Source line and column.
    pub span: Span,
}

/// Stateful UTF-8 ECMAScript lexer.
pub struct Lexer<'a> {
    chars: Vec<char>,
    pos: usize,
    line: u32,
    col: u32,
    /// Nesting stack tracking `{` depth inside template `${ ... }` expressions.
    template_braces: Vec<usize>,
    _src: &'a str,
}

impl<'a> Lexer<'a> {
    /// Creates a new lexer over `src`.
    pub fn new(src: &'a str) -> Self {
        Self {
            chars: src.chars().collect(),
            pos: 0,
            line: 1,
            col: 1,
            template_braces: Vec::new(),
            _src: src,
        }
    }

    /// Tokenizes the entire input stream up to [`TokenKind::Eof`].
    pub fn tokenize(mut self) -> EcmaResult<Vec<Token>> {
        let mut tokens = Vec::new();
        loop {
            let tok = self.next_token()?;
            let done = tok.kind == TokenKind::Eof;
            tokens.push(tok);
            if done {
                break;
            }
        }
        Ok(tokens)
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn peek_at(&self, offset: usize) -> Option<char> {
        self.chars.get(self.pos + offset).copied()
    }

    fn advance(&mut self) -> Option<char> {
        let ch = self.chars.get(self.pos).copied()?;
        self.pos += 1;
        if ch == '\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        Some(ch)
    }

    fn span(&self) -> Span {
        Span {
            line: self.line,
            col: self.col,
        }
    }

    fn skip_trivia(&mut self) -> EcmaResult<()> {
        while let Some(ch) = self.peek() {
            if ch.is_whitespace() {
                self.advance();
                continue;
            }
            if ch == '/' && self.peek_at(1) == Some('/') {
                while let Some(c) = self.advance() {
                    if c == '\n' {
                        break;
                    }
                }
                continue;
            }
            if ch == '/' && self.peek_at(1) == Some('*') {
                self.advance();
                self.advance();
                let mut closed = false;
                while let Some(c) = self.advance() {
                    if c == '*' && self.peek() == Some('/') {
                        self.advance();
                        closed = true;
                        break;
                    }
                }
                if !closed {
                    return Err(EcmaError::SyntaxError("Unterminated block comment".into()));
                }
                continue;
            }
            break;
        }
        Ok(())
    }

    fn next_token(&mut self) -> EcmaResult<Token> {
        self.skip_trivia()?;
        let span = self.span();
        let Some(ch) = self.peek() else {
            return Ok(Token {
                kind: TokenKind::Eof,
                span,
            });
        };

        if ch == '}'
            && let Some(depth) = self.template_braces.last_mut()
        {
            if *depth == 0 {
                self.advance();
                let kind = self.read_template_chunk(false)?;
                return Ok(Token { kind, span });
            }
            *depth -= 1;
            self.advance();
            return Ok(Token {
                kind: TokenKind::RBrace,
                span,
            });
        }

        if ch == '{' {
            if let Some(depth) = self.template_braces.last_mut() {
                *depth += 1;
            }
            self.advance();
            return Ok(Token {
                kind: TokenKind::LBrace,
                span,
            });
        }

        if ch == '`' {
            self.advance();
            let kind = self.read_template_chunk(true)?;
            return Ok(Token { kind, span });
        }

        if ch == '\'' || ch == '"' {
            let s = self.read_string(ch)?;
            return Ok(Token {
                kind: TokenKind::String(s),
                span,
            });
        }

        if ch.is_ascii_digit() || (ch == '.' && self.peek_at(1).is_some_and(|c| c.is_ascii_digit()))
        {
            let num = self.read_number()?;
            return Ok(Token {
                kind: TokenKind::Number(num),
                span,
            });
        }

        if is_ident_start(ch) {
            let kind = self.read_ident_or_keyword();
            return Ok(Token { kind, span });
        }

        let kind = self.read_punct_or_op()?;
        Ok(Token { kind, span })
    }

    fn read_escape(&mut self) -> EcmaResult<char> {
        let Some(esc) = self.advance() else {
            return Err(EcmaError::SyntaxError("Unterminated escape".into()));
        };
        Ok(match esc {
            'n' => '\n',
            'r' => '\r',
            't' => '\t',
            '\\' => '\\',
            '\'' => '\'',
            '"' => '"',
            '`' => '`',
            '$' => '$',
            '0' => '\0',
            'b' => '\u{0008}',
            'f' => '\u{000c}',
            'v' => '\u{000b}',
            'u' => self.read_unicode_escape()?,
            other => other,
        })
    }

    fn read_unicode_escape(&mut self) -> EcmaResult<char> {
        let hex = if self.peek() == Some('{') {
            self.advance();
            let mut s = String::new();
            while let Some(c) = self.advance() {
                if c == '}' {
                    break;
                }
                s.push(c);
            }
            s
        } else {
            let mut s = String::with_capacity(4);
            for _ in 0..4 {
                let c = self
                    .advance()
                    .ok_or_else(|| EcmaError::SyntaxError("Invalid unicode escape".into()))?;
                s.push(c);
            }
            s
        };
        let code = u32::from_str_radix(&hex, 16)
            .map_err(|_| EcmaError::SyntaxError(format!("Invalid unicode escape: {hex}")))?;
        char::from_u32(code)
            .ok_or_else(|| EcmaError::SyntaxError(format!("Invalid code point: {code}")))
    }

    fn read_string(&mut self, quote: char) -> EcmaResult<String> {
        self.advance();
        let mut out = String::new();
        while let Some(ch) = self.advance() {
            if ch == quote {
                return Ok(out);
            }
            if ch == '\\' {
                out.push(self.read_escape()?);
            } else {
                out.push(ch);
            }
        }
        Err(EcmaError::SyntaxError("Unterminated string literal".into()))
    }

    fn read_template_chunk(&mut self, is_head: bool) -> EcmaResult<TokenKind> {
        let mut out = String::new();
        while let Some(ch) = self.advance() {
            if ch == '`' {
                if !is_head {
                    self.template_braces.pop();
                    return Ok(TokenKind::TemplateTail(out));
                }
                return Ok(TokenKind::TemplateNoSub(out));
            }
            if ch == '$' && self.peek() == Some('{') {
                self.advance();
                if is_head {
                    self.template_braces.push(0);
                    return Ok(TokenKind::TemplateHead(out));
                }
                return Ok(TokenKind::TemplateMiddle(out));
            }
            if ch == '\\' {
                out.push(self.read_escape()?);
            } else {
                out.push(ch);
            }
        }
        Err(EcmaError::SyntaxError(
            "Unterminated template literal".into(),
        ))
    }

    fn read_number(&mut self) -> EcmaResult<f64> {
        if self.peek() == Some('0') {
            if matches!(self.peek_at(1), Some('x' | 'X')) {
                self.advance();
                self.advance();
                return self.read_radix_number(16);
            }
            if matches!(self.peek_at(1), Some('b' | 'B')) {
                self.advance();
                self.advance();
                return self.read_radix_number(2);
            }
            if matches!(self.peek_at(1), Some('o' | 'O')) {
                self.advance();
                self.advance();
                return self.read_radix_number(8);
            }
        }
        let mut s = String::new();
        while let Some(c) = self.peek() {
            if c.is_ascii_digit() {
                s.push(c);
                self.advance();
            } else if c == '_' {
                self.advance();
            } else {
                break;
            }
        }
        if self.peek() == Some('.') && self.peek_at(1) != Some('.') {
            s.push('.');
            self.advance();
            while let Some(c) = self.peek() {
                if c.is_ascii_digit() {
                    s.push(c);
                    self.advance();
                } else if c == '_' {
                    self.advance();
                } else {
                    break;
                }
            }
        }
        if matches!(self.peek(), Some('e' | 'E')) {
            s.push('e');
            self.advance();
            if let Some(sign @ ('+' | '-')) = self.peek() {
                s.push(sign);
                self.advance();
            }
            while let Some(c) = self.peek() {
                if c.is_ascii_digit() {
                    s.push(c);
                    self.advance();
                } else if c == '_' {
                    self.advance();
                } else {
                    break;
                }
            }
        }
        s.parse::<f64>()
            .map_err(|_| EcmaError::SyntaxError(format!("Invalid number literal: {s}")))
    }

    fn read_radix_number(&mut self, radix: u32) -> EcmaResult<f64> {
        let mut s = String::new();
        while let Some(c) = self.peek() {
            if c.is_digit(radix) {
                s.push(c);
                self.advance();
            } else if c == '_' {
                self.advance();
            } else {
                break;
            }
        }
        let val = u64::from_str_radix(&s, radix)
            .map_err(|_| EcmaError::SyntaxError(format!("Invalid base-{radix} literal: {s}")))?;
        Ok(val as f64)
    }

    fn read_ident_or_keyword(&mut self) -> TokenKind {
        let mut s = String::new();
        while let Some(c) = self.peek() {
            if is_ident_part(c) {
                s.push(c);
                self.advance();
            } else {
                break;
            }
        }
        match s.as_str() {
            "true" => TokenKind::True,
            "false" => TokenKind::False,
            "null" => TokenKind::Null,
            "let" => TokenKind::Let,
            "const" => TokenKind::Const,
            "var" => TokenKind::Var,
            "function" => TokenKind::Function,
            "async" => TokenKind::Async,
            "await" => TokenKind::Await,
            "return" => TokenKind::Return,
            "if" => TokenKind::If,
            "else" => TokenKind::Else,
            "while" => TokenKind::While,
            "do" => TokenKind::Do,
            "for" => TokenKind::For,
            "of" => TokenKind::Of,
            "in" => TokenKind::In,
            "break" => TokenKind::Break,
            "continue" => TokenKind::Continue,
            "class" => TokenKind::Class,
            "extends" => TokenKind::Extends,
            "static" => TokenKind::Static,
            "new" => TokenKind::New,
            "this" => TokenKind::This,
            "super" => TokenKind::Super,
            "try" => TokenKind::Try,
            "catch" => TokenKind::Catch,
            "finally" => TokenKind::Finally,
            "throw" => TokenKind::Throw,
            "typeof" => TokenKind::Typeof,
            "void" => TokenKind::Void,
            "delete" => TokenKind::Delete,
            "instanceof" => TokenKind::Instanceof,
            _ => TokenKind::Ident(s),
        }
    }

    fn read_punct_or_op(&mut self) -> EcmaResult<TokenKind> {
        let c = self
            .advance()
            .ok_or_else(|| EcmaError::SyntaxError("Unexpected EOF".into()))?;
        let n1 = self.peek();
        let n2 = self.peek_at(1);
        let tok = match (c, n1, n2) {
            ('=', Some('='), Some('=')) => {
                self.advance();
                self.advance();
                TokenKind::EqEqEq
            }
            ('!', Some('='), Some('=')) => {
                self.advance();
                self.advance();
                TokenKind::BangEqEq
            }
            ('.', Some('.'), Some('.')) => {
                self.advance();
                self.advance();
                TokenKind::Ellipsis
            }
            ('>', Some('>'), Some('>')) => {
                self.advance();
                self.advance();
                TokenKind::UShr
            }
            ('&', Some('&'), Some('=')) => {
                self.advance();
                self.advance();
                TokenKind::AndAndEq
            }
            ('|', Some('|'), Some('=')) => {
                self.advance();
                self.advance();
                TokenKind::OrOrEq
            }
            ('?', Some('?'), Some('=')) => {
                self.advance();
                self.advance();
                TokenKind::NullishEq
            }
            ('=', Some('='), _) => {
                self.advance();
                TokenKind::EqEq
            }
            ('!', Some('='), _) => {
                self.advance();
                TokenKind::BangEq
            }
            ('=', Some('>'), _) => {
                self.advance();
                TokenKind::Arrow
            }
            ('<', Some('='), _) => {
                self.advance();
                TokenKind::LtEq
            }
            ('>', Some('='), _) => {
                self.advance();
                TokenKind::GtEq
            }
            ('<', Some('<'), _) => {
                self.advance();
                TokenKind::Shl
            }
            ('>', Some('>'), _) => {
                self.advance();
                TokenKind::Shr
            }
            ('+', Some('+'), _) => {
                self.advance();
                TokenKind::PlusPlus
            }
            ('-', Some('-'), _) => {
                self.advance();
                TokenKind::MinusMinus
            }
            ('+', Some('='), _) => {
                self.advance();
                TokenKind::PlusEq
            }
            ('-', Some('='), _) => {
                self.advance();
                TokenKind::MinusEq
            }
            ('*', Some('*'), _) => {
                self.advance();
                TokenKind::StarStar
            }
            ('*', Some('='), _) => {
                self.advance();
                TokenKind::StarEq
            }
            ('/', Some('='), _) => {
                self.advance();
                TokenKind::SlashEq
            }
            ('%', Some('='), _) => {
                self.advance();
                TokenKind::PercentEq
            }
            ('&', Some('&'), _) => {
                self.advance();
                TokenKind::AndAnd
            }
            ('|', Some('|'), _) => {
                self.advance();
                TokenKind::OrOr
            }
            ('?', Some('?'), _) => {
                self.advance();
                TokenKind::Nullish
            }
            ('?', Some('.'), _) => {
                self.advance();
                TokenKind::QuestionDot
            }
            ('(', _, _) => TokenKind::LParen,
            (')', _, _) => TokenKind::RParen,
            ('}', _, _) => TokenKind::RBrace,
            ('[', _, _) => TokenKind::LBracket,
            (']', _, _) => TokenKind::RBracket,
            ('.', _, _) => TokenKind::Dot,
            (',', _, _) => TokenKind::Comma,
            (';', _, _) => TokenKind::Semi,
            (':', _, _) => TokenKind::Colon,
            ('?', _, _) => TokenKind::Question,
            ('+', _, _) => TokenKind::Plus,
            ('-', _, _) => TokenKind::Minus,
            ('*', _, _) => TokenKind::Star,
            ('/', _, _) => TokenKind::Slash,
            ('%', _, _) => TokenKind::Percent,
            ('=', _, _) => TokenKind::Eq,
            ('<', _, _) => TokenKind::Lt,
            ('>', _, _) => TokenKind::Gt,
            ('!', _, _) => TokenKind::Bang,
            ('&', _, _) => TokenKind::Amp,
            ('|', _, _) => TokenKind::Pipe,
            ('^', _, _) => TokenKind::Caret,
            ('~', _, _) => TokenKind::Tilde,
            (other, _, _) => {
                return Err(EcmaError::SyntaxError(format!(
                    "Unexpected character '{other}' at {}:{}",
                    self.line, self.col
                )));
            }
        };
        Ok(tok)
    }
}

fn is_ident_start(ch: char) -> bool {
    ch.is_ascii_alphabetic() || ch == '_' || ch == '$'
}

fn is_ident_part(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || ch == '_' || ch == '$'
}
