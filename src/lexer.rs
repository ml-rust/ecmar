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
    /// BigInt literal (e.g. `123n`, `0xffn`, `0b101n`, `0o77n`).
    BigInt(i128),
    /// String literal content (unescaped).
    String(String),
    /// Template literal without interpolation: `` `hello` ``.
    TemplateNoSub {
        /// Unescaped string value.
        cooked: String,
        /// Raw source text with escape sequences preserved.
        raw: String,
    },
    /// Opening chunk of an interpolated template literal: `` `hello ${ ``.
    TemplateHead {
        /// Unescaped string value.
        cooked: String,
        /// Raw source text with escape sequences preserved.
        raw: String,
    },
    /// Middle chunk of an interpolated template literal: `` } mid ${ ``.
    TemplateMiddle {
        /// Unescaped string value.
        cooked: String,
        /// Raw source text with escape sequences preserved.
        raw: String,
    },
    /// Closing chunk of an interpolated template literal: `` } tail` ``.
    TemplateTail {
        /// Unescaped string value.
        cooked: String,
        /// Raw source text with escape sequences preserved.
        raw: String,
    },
    /// Regular expression literal `/pattern/flags`.
    RegExp {
        /// Pattern source without delimiting slashes.
        pattern: String,
        /// Flag characters following the closing slash.
        flags: String,
    },
    /// Private identifier `#name`.
    PrivateIdent(String),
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
    /// `yield`
    Yield,
    /// `import`
    Import,
    /// `export`
    Export,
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
    /// `switch`
    Switch,
    /// `case`
    Case,
    /// `default`
    Default,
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
    /// `with`
    With,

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
    /// `**=`
    StarStarEq,
    /// `&=`
    AmpEq,
    /// `|=`
    PipeEq,
    /// `^=`
    CaretEq,
    /// `<<=`
    ShlEq,
    /// `>>=`
    ShrEq,
    /// `>>>=`
    UShrEq,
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
    /// Whether a string literal token contained an escape sequence or line continuation.
    pub has_escape: bool,
    /// Whether a string or numeric literal used a legacy octal or non-octal decimal form.
    pub has_legacy_octal: bool,
}

/// Stateful UTF-8 ECMAScript lexer.
pub struct Lexer<'a> {
    chars: Vec<char>,
    pos: usize,
    line: u32,
    col: u32,
    /// Nesting stack tracking `{` depth inside template `${ ... }` expressions.
    template_braces: Vec<usize>,
    /// Nesting stack tracking whether each open `{` is a statement/decl block or expression.
    brace_stack: Vec<BraceKind>,
    /// Nesting stack tracking whether each open `(` is a statement/decl header.
    paren_stack: Vec<ParenKind>,
    /// Whether the next token is at a statement/declaration start position.
    stmt_start: bool,
    /// Whether the next `{` opens a statement/declaration block regardless of `stmt_start`.
    next_brace_is_block: bool,
    /// Whether we are inside a `function` declaration header awaiting its `(` param list.
    pending_fn_decl: bool,
    /// Whether we are inside a `class` declaration header awaiting its `{` body.
    pending_class_decl: bool,
    /// Pending statement header paren kind (`if`/`for`/`while`/`with`/`switch`/`catch`).
    pending_stmt_header: Option<ParenKind>,
    /// Whether `/` starts a regex literal in the current lexer position.
    regex_allowed: bool,
    /// Whether the lexer is currently at the start of a line (for Annex B `-->`).
    line_start: bool,
    /// Whether lexing an ES module (disables Annex B HTML comments and octal escapes).
    is_module: bool,
    /// Whether the immediately preceding token was `.` or `?.`.
    after_dot: bool,
    _src: &'a str,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BraceKind {
    Block,
    Expr,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ParenKind {
    StmtHeader,
    ForHeader,
    FnDeclParams,
    Other,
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
            brace_stack: Vec::new(),
            paren_stack: Vec::new(),
            stmt_start: true,
            next_brace_is_block: false,
            pending_fn_decl: false,
            pending_class_decl: false,
            pending_stmt_header: None,
            regex_allowed: true,
            line_start: true,
            is_module: false,
            after_dot: false,
            _src: src,
        }
    }

    /// Creates a new lexer configured for ES module source (disables Annex B quirks).
    pub fn new_module(src: &'a str) -> Self {
        let mut lexer = Self::new(src);
        lexer.is_module = true;
        lexer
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
            if self.pos < 2 || self.chars[self.pos - 2] != '\r' {
                self.line += 1;
            }
            self.col = 1;
            self.line_start = true;
        } else if matches!(ch, '\r' | '\u{2028}' | '\u{2029}') {
            self.line += 1;
            self.col = 1;
            self.line_start = true;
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
        if self.pos == 0 && self.peek() == Some('#') && self.peek_at(1) == Some('!') {
            while let Some(c) = self.advance() {
                if matches!(c, '\n' | '\r' | '\u{2028}' | '\u{2029}') {
                    break;
                }
            }
        }
        while let Some(ch) = self.peek() {
            if ch.is_whitespace() {
                self.advance();
                continue;
            }
            if ch == '/' && self.peek_at(1) == Some('/') {
                while let Some(c) = self.advance() {
                    if matches!(c, '\n' | '\r' | '\u{2028}' | '\u{2029}') {
                        break;
                    }
                }
                continue;
            }
            if !self.is_module
                && ch == '<'
                && self.peek_at(1) == Some('!')
                && self.peek_at(2) == Some('-')
                && self.peek_at(3) == Some('-')
            {
                while let Some(c) = self.advance() {
                    if matches!(c, '\n' | '\r' | '\u{2028}' | '\u{2029}') {
                        break;
                    }
                }
                continue;
            }
            if !self.is_module
                && self.line_start
                && ch == '-'
                && self.peek_at(1) == Some('-')
                && self.peek_at(2) == Some('>')
            {
                while let Some(c) = self.advance() {
                    if matches!(c, '\n' | '\r' | '\u{2028}' | '\u{2029}') {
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

    fn next_non_ws_char(&self) -> Option<char> {
        let mut i = self.pos;
        while let Some(&c) = self.chars.get(i) {
            if c.is_whitespace() {
                i += 1;
                continue;
            }
            if c == '/' && self.chars.get(i + 1) == Some(&'/') {
                while let Some(&lc) = self.chars.get(i) {
                    i += 1;
                    if matches!(lc, '\n' | '\r' | '\u{2028}' | '\u{2029}') {
                        break;
                    }
                }
                continue;
            }
            if c == '/' && self.chars.get(i + 1) == Some(&'*') {
                i += 2;
                while let Some(&bc) = self.chars.get(i) {
                    i += 1;
                    if bc == '*' && self.chars.get(i) == Some(&'/') {
                        i += 1;
                        break;
                    }
                }
                continue;
            }
            return Some(c);
        }
        None
    }

    fn next_token(&mut self) -> EcmaResult<Token> {
        self.skip_trivia()?;
        let span = self.span();
        let Some(ch) = self.peek() else {
            return Ok(Token {
                kind: TokenKind::Eof,
                span,
                has_escape: false,
                has_legacy_octal: false,
            });
        };
        self.line_start = false;

        if ch == '}'
            && let Some(depth) = self.template_braces.last_mut()
        {
            if *depth == 0 {
                self.advance();
                let kind = self.read_template_chunk(false)?;
                self.update_token_state(&kind);
                return Ok(Token {
                    kind,
                    span,
                    has_escape: false,
                    has_legacy_octal: false,
                });
            }
            *depth -= 1;
            self.advance();
            let kind = TokenKind::RBrace;
            self.update_token_state(&kind);
            return Ok(Token {
                kind,
                span,
                has_escape: false,
                has_legacy_octal: false,
            });
        }

        if ch == '{' {
            if let Some(depth) = self.template_braces.last_mut() {
                *depth += 1;
            }
            self.advance();
            let kind = TokenKind::LBrace;
            self.update_token_state(&kind);
            return Ok(Token {
                kind,
                span,
                has_escape: false,
                has_legacy_octal: false,
            });
        }

        if ch == '`' {
            self.advance();
            let kind = self.read_template_chunk(true)?;
            self.update_token_state(&kind);
            return Ok(Token {
                kind,
                span,
                has_escape: false,
                has_legacy_octal: false,
            });
        }

        if ch == '\'' || ch == '"' {
            let (s, has_escape, has_legacy_octal) = self.read_string(ch)?;
            let kind = TokenKind::String(s);
            self.update_token_state(&kind);
            return Ok(Token {
                kind,
                span,
                has_escape,
                has_legacy_octal,
            });
        }

        if ch == '/' && self.regex_allowed && !matches!(self.peek_at(1), Some('/' | '*')) {
            let kind = self.read_regexp()?;
            self.update_token_state(&kind);
            return Ok(Token {
                kind,
                span,
                has_escape: false,
                has_legacy_octal: false,
            });
        }

        if ch == '#'
            && (self.peek_at(1).is_some_and(is_ident_start)
                || (self.peek_at(1) == Some('\\') && self.peek_at(2) == Some('u')))
        {
            self.advance();
            let mut s = String::from("#");
            let mut first = true;
            while let Some(c) = self.peek() {
                if c == '\\' && self.peek_at(1) == Some('u') {
                    self.advance();
                    self.advance();
                    let decoded = self.read_unicode_escape()?;
                    let valid = if first {
                        is_ident_start(decoded)
                    } else {
                        is_ident_part(decoded)
                    };
                    if !valid {
                        return Err(EcmaError::SyntaxError(
                            "Invalid Unicode escape sequence in private identifier".into(),
                        ));
                    }
                    s.push(decoded);
                } else if is_ident_part(c) {
                    s.push(c);
                    self.advance();
                } else {
                    break;
                }
                first = false;
            }
            let kind = TokenKind::PrivateIdent(s);
            self.update_token_state(&kind);
            return Ok(Token {
                kind,
                span,
                has_escape: false,
                has_legacy_octal: false,
            });
        }

        if ch.is_ascii_digit() || (ch == '.' && self.peek_at(1).is_some_and(|c| c.is_ascii_digit()))
        {
            let (kind, has_legacy_octal) = self.read_number_or_bigint()?;
            self.update_token_state(&kind);
            return Ok(Token {
                kind,
                span,
                has_escape: false,
                has_legacy_octal,
            });
        }

        if is_ident_start(ch) || (ch == '\\' && self.peek_at(1) == Some('u')) {
            let (kind, has_escape) = self.read_ident_or_keyword()?;
            self.update_token_state(&kind);
            return Ok(Token {
                kind,
                span,
                has_escape,
                has_legacy_octal: false,
            });
        }

        let kind = self.read_punct_or_op()?;
        self.update_token_state(&kind);
        Ok(Token {
            kind,
            span,
            has_escape: false,
            has_legacy_octal: false,
        })
    }

    fn update_token_state(&mut self, kind: &TokenKind) {
        let was_after_dot = self.after_dot;
        self.after_dot = matches!(kind, TokenKind::Dot | TokenKind::QuestionDot);
        match kind {
            TokenKind::LBrace => {
                let is_block =
                    self.next_brace_is_block || self.stmt_start || self.pending_class_decl;
                self.brace_stack.push(if is_block {
                    BraceKind::Block
                } else {
                    BraceKind::Expr
                });
                self.stmt_start = is_block;
                self.next_brace_is_block = false;
                self.pending_fn_decl = false;
                self.pending_class_decl = false;
                self.pending_stmt_header = None;
                self.regex_allowed = true;
            }
            TokenKind::RBrace => {
                let is_block = matches!(self.brace_stack.pop(), Some(BraceKind::Block) | None);
                self.stmt_start = is_block;
                self.next_brace_is_block = false;
                self.pending_fn_decl = false;
                self.pending_class_decl = false;
                self.pending_stmt_header = None;
                self.regex_allowed = is_block;
            }
            TokenKind::LParen => {
                let pk = if let Some(h) = self.pending_stmt_header.take() {
                    h
                } else if self.pending_fn_decl {
                    self.pending_fn_decl = false;
                    ParenKind::FnDeclParams
                } else {
                    ParenKind::Other
                };
                self.paren_stack.push(pk);
                self.stmt_start = false;
                self.next_brace_is_block = false;
                self.regex_allowed = true;
            }
            TokenKind::RParen => {
                let is_header = matches!(
                    self.paren_stack.pop(),
                    Some(ParenKind::StmtHeader | ParenKind::ForHeader | ParenKind::FnDeclParams)
                );
                self.next_brace_is_block = is_header;
                self.stmt_start = false;
                self.pending_stmt_header = None;
                self.regex_allowed = is_header;
            }
            TokenKind::Semi => {
                self.stmt_start = true;
                self.next_brace_is_block = false;
                self.pending_fn_decl = false;
                self.pending_class_decl = false;
                self.pending_stmt_header = None;
                self.regex_allowed = true;
            }
            TokenKind::Else | TokenKind::Do | TokenKind::Try | TokenKind::Finally
                if !was_after_dot =>
            {
                self.stmt_start = true;
                self.next_brace_is_block = true;
                self.pending_stmt_header = None;
                self.regex_allowed = true;
            }
            TokenKind::If
            | TokenKind::While
            | TokenKind::With
            | TokenKind::Switch
            | TokenKind::Catch
                if !was_after_dot =>
            {
                self.pending_stmt_header = Some(ParenKind::StmtHeader);
                self.stmt_start = false;
                self.next_brace_is_block = false;
                self.regex_allowed = false;
            }
            TokenKind::For if !was_after_dot => {
                self.pending_stmt_header = Some(ParenKind::ForHeader);
                self.stmt_start = false;
                self.next_brace_is_block = false;
                self.regex_allowed = false;
            }
            TokenKind::Await if !was_after_dot => {
                // Keep `pending_stmt_header` for `for await (...)`.
                self.stmt_start = false;
                self.next_brace_is_block = false;
                self.regex_allowed = true;
            }
            TokenKind::Function if !was_after_dot => {
                if self.stmt_start {
                    self.pending_fn_decl = true;
                }
                self.stmt_start = false;
                self.next_brace_is_block = false;
                self.pending_stmt_header = None;
                self.regex_allowed = false;
            }
            TokenKind::Class if !was_after_dot => {
                if self.stmt_start {
                    self.pending_class_decl = true;
                }
                self.stmt_start = false;
                self.next_brace_is_block = false;
                self.pending_stmt_header = None;
                self.regex_allowed = false;
            }
            TokenKind::Async if !was_after_dot => {
                self.next_brace_is_block = false;
                self.pending_stmt_header = None;
                self.regex_allowed = false;
            }
            TokenKind::Export | TokenKind::Default if !was_after_dot => {
                self.stmt_start = true;
                self.next_brace_is_block = false;
                self.pending_stmt_header = None;
                self.regex_allowed = false;
            }
            TokenKind::Of if !was_after_dot => {
                self.stmt_start = false;
                self.next_brace_is_block = false;
                self.pending_stmt_header = None;
                self.regex_allowed = self.paren_stack.last() == Some(&ParenKind::ForHeader);
            }
            _ => {
                self.stmt_start = false;
                self.next_brace_is_block = false;
                self.pending_stmt_header = None;
                self.regex_allowed = token_allows_regex(kind);
            }
        }
    }

    fn read_regexp(&mut self) -> EcmaResult<TokenKind> {
        self.advance();
        let mut pattern = String::new();
        let mut in_class = false;
        let mut closed = false;
        while let Some(ch) = self.advance() {
            if matches!(ch, '\n' | '\r' | '\u{2028}' | '\u{2029}') {
                return Err(EcmaError::SyntaxError(
                    "Unterminated regular expression literal".into(),
                ));
            }
            if ch == '\\' {
                pattern.push('\\');
                let Some(next) = self.advance() else {
                    return Err(EcmaError::SyntaxError(
                        "Unterminated escape in regular expression literal".into(),
                    ));
                };
                if matches!(next, '\n' | '\r' | '\u{2028}' | '\u{2029}') {
                    return Err(EcmaError::SyntaxError(
                        "Unterminated regular expression literal".into(),
                    ));
                }
                pattern.push(next);
                continue;
            }
            if ch == '[' {
                in_class = true;
                pattern.push(ch);
            } else if ch == ']' {
                in_class = false;
                pattern.push(ch);
            } else if ch == '/' && !in_class {
                closed = true;
                break;
            } else {
                pattern.push(ch);
            }
        }
        if !closed {
            return Err(EcmaError::SyntaxError(
                "Unterminated regular expression literal".into(),
            ));
        }
        let mut flags = String::new();
        while let Some(c) = self.peek() {
            if c.is_ascii_alphabetic() {
                flags.push(c);
                self.advance();
            } else {
                break;
            }
        }
        crate::builtins::validate_regexp_literal(&pattern, &flags)?;
        Ok(TokenKind::RegExp { pattern, flags })
    }

    fn read_escape(&mut self) -> EcmaResult<(char, bool)> {
        let Some(esc) = self.advance() else {
            return Err(EcmaError::SyntaxError("Unterminated escape".into()));
        };
        Ok(match esc {
            'n' => ('\n', false),
            'r' => ('\r', false),
            't' => ('\t', false),
            '\\' => ('\\', false),
            '\'' => ('\'', false),
            '"' => ('"', false),
            '`' => ('`', false),
            '$' => ('$', false),
            '0'..='7' => {
                if esc == '0' && !self.peek().is_some_and(|c| c.is_ascii_digit()) {
                    ('\0', false)
                } else if self.is_module {
                    return Err(EcmaError::SyntaxError(
                        "Octal escape sequences are not allowed in strict mode".into(),
                    ));
                } else {
                    let mut val = u32::from(esc as u8 - b'0');
                    let max_more = if esc <= '3' { 2 } else { 1 };
                    for _ in 0..max_more {
                        if let Some(d @ '0'..='7') = self.peek() {
                            let next = val * 8 + u32::from(d as u8 - b'0');
                            if next <= 0o377 {
                                val = next;
                                self.advance();
                            } else {
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                    (char::from_u32(val).unwrap_or('\0'), true)
                }
            }
            '8' | '9' => {
                if self.is_module {
                    return Err(EcmaError::SyntaxError(
                        "Non-octal decimal escape sequences are not allowed in strict mode".into(),
                    ));
                }
                (esc, true)
            }
            'b' => ('\u{0008}', false),
            'f' => ('\u{000c}', false),
            'v' => ('\u{000b}', false),
            'x' => {
                let Some(h1) = self.advance() else {
                    return Err(EcmaError::SyntaxError(
                        "Invalid hexadecimal escape sequence".into(),
                    ));
                };
                let Some(h2) = self.advance() else {
                    return Err(EcmaError::SyntaxError(
                        "Invalid hexadecimal escape sequence".into(),
                    ));
                };
                let (Some(d1), Some(d2)) = (h1.to_digit(16), h2.to_digit(16)) else {
                    return Err(EcmaError::SyntaxError(
                        "Invalid hexadecimal escape sequence".into(),
                    ));
                };
                (char::from((d1 * 16 + d2) as u8), false)
            }
            'u' => (self.read_unicode_escape()?, false),
            other => (other, false),
        })
    }

    fn read_unicode_escape(&mut self) -> EcmaResult<char> {
        let is_braced = self.peek() == Some('{');
        let hex = if is_braced {
            self.advance();
            let mut s = String::new();
            let mut closed = false;
            while let Some(c) = self.advance() {
                if c == '}' {
                    closed = true;
                    break;
                }
                s.push(c);
            }
            if !closed {
                return Err(EcmaError::SyntaxError(
                    "Unterminated unicode escape sequence".into(),
                ));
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
        if hex.is_empty() || !hex.chars().all(|c| c.is_ascii_hexdigit()) {
            return Err(EcmaError::SyntaxError(format!(
                "Invalid unicode escape: {hex}"
            )));
        }
        let code = u32::from_str_radix(&hex, 16)
            .map_err(|_| EcmaError::SyntaxError(format!("Invalid unicode escape: {hex}")))?;
        if (0xD800..=0xDBFF).contains(&code) {
            if !is_braced && self.peek() == Some('\\') && self.peek_at(1) == Some('u') {
                let saved_pos = self.pos;
                let saved_line = self.line;
                let saved_col = self.col;
                self.advance();
                self.advance();
                if self.peek() != Some('{') {
                    let mut lo_hex = String::with_capacity(4);
                    let mut ok = true;
                    for _ in 0..4 {
                        if let Some(c) = self.advance() {
                            lo_hex.push(c);
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if ok
                        && let Ok(lo) = u32::from_str_radix(&lo_hex, 16)
                        && (0xDC00..=0xDFFF).contains(&lo)
                    {
                        let combined = 0x10000 + ((code - 0xD800) << 10) + (lo - 0xDC00);
                        return Ok(char::from_u32(combined).unwrap_or(char::REPLACEMENT_CHARACTER));
                    }
                }
                self.pos = saved_pos;
                self.line = saved_line;
                self.col = saved_col;
            }
            return Ok(char::REPLACEMENT_CHARACTER);
        }
        if (0xDC00..=0xDFFF).contains(&code) {
            return Ok(char::REPLACEMENT_CHARACTER);
        }
        char::from_u32(code)
            .ok_or_else(|| EcmaError::SyntaxError(format!("Invalid code point: {code}")))
    }

    fn read_string(&mut self, quote: char) -> EcmaResult<(String, bool, bool)> {
        self.advance();
        let mut out = String::new();
        let mut has_escape = false;
        let mut has_legacy_octal = false;
        while let Some(ch) = self.advance() {
            if ch == quote {
                return Ok((out, has_escape, has_legacy_octal));
            }
            if matches!(ch, '\n' | '\r') {
                return Err(EcmaError::SyntaxError("Unterminated string literal".into()));
            }
            if ch == '\\' {
                has_escape = true;
                if let Some(next) = self.peek()
                    && matches!(next, '\n' | '\r' | '\u{2028}' | '\u{2029}')
                {
                    self.advance();
                    if next == '\r' && self.peek() == Some('\n') {
                        self.advance();
                    }
                    continue;
                }
                let (decoded, is_legacy) = self.read_escape()?;
                has_legacy_octal |= is_legacy;
                out.push(decoded);
            } else {
                out.push(ch);
            }
        }
        Err(EcmaError::SyntaxError("Unterminated string literal".into()))
    }

    fn read_template_chunk(&mut self, is_head: bool) -> EcmaResult<TokenKind> {
        let mut cooked = String::new();
        let mut raw = String::new();
        while let Some(ch) = self.advance() {
            if ch == '`' {
                if !is_head {
                    self.template_braces.pop();
                    return Ok(TokenKind::TemplateTail { cooked, raw });
                }
                return Ok(TokenKind::TemplateNoSub { cooked, raw });
            }
            if ch == '$' && self.peek() == Some('{') {
                self.advance();
                if is_head {
                    self.template_braces.push(0);
                    return Ok(TokenKind::TemplateHead { cooked, raw });
                }
                return Ok(TokenKind::TemplateMiddle { cooked, raw });
            }
            if ch == '\\' {
                if let Some(esc) = self.peek() {
                    let is_invalid_decimal_esc = matches!(esc, '1'..='9')
                        || (esc == '0' && self.peek_at(1).is_some_and(|c| c.is_ascii_digit()));
                    if is_invalid_decimal_esc {
                        return Err(EcmaError::SyntaxError(
                            "Octal escape sequences are not allowed in template strings".into(),
                        ));
                    }
                }
                raw.push('\\');
                let esc_start = self.pos;
                let (decoded, _) = self.read_escape()?;
                cooked.push(decoded);
                for &rc in &self.chars[esc_start..self.pos] {
                    raw.push(rc);
                }
            } else {
                cooked.push(ch);
                raw.push(ch);
            }
        }
        Err(EcmaError::SyntaxError(
            "Unterminated template literal".into(),
        ))
    }

    fn read_digits_with_separators(&mut self, radix: u32) -> EcmaResult<(String, bool)> {
        let mut s = String::new();
        let mut has_digit = false;
        let mut prev_sep = false;
        let mut has_sep = false;
        while let Some(c) = self.peek() {
            if c.is_digit(radix) {
                s.push(c);
                has_digit = true;
                prev_sep = false;
                self.advance();
            } else if c == '_' {
                if !has_digit {
                    return Err(EcmaError::SyntaxError(
                        "Numeric separator is not allowed at start of digits".into(),
                    ));
                }
                if prev_sep {
                    return Err(EcmaError::SyntaxError(
                        "Only one underscore is allowed as numeric separator".into(),
                    ));
                }
                prev_sep = true;
                has_sep = true;
                self.advance();
            } else {
                break;
            }
        }
        if prev_sep {
            return Err(EcmaError::SyntaxError(
                "Numeric separator is not allowed at end of digits".into(),
            ));
        }
        Ok((s, has_sep))
    }

    fn read_number_or_bigint(&mut self) -> EcmaResult<(TokenKind, bool)> {
        if self.peek() == Some('0') {
            if matches!(self.peek_at(1), Some('x' | 'X')) {
                self.advance();
                self.advance();
                return Ok((self.read_radix_number_or_bigint(16)?, false));
            }
            if matches!(self.peek_at(1), Some('b' | 'B')) {
                self.advance();
                self.advance();
                return Ok((self.read_radix_number_or_bigint(2)?, false));
            }
            if matches!(self.peek_at(1), Some('o' | 'O')) {
                self.advance();
                self.advance();
                return Ok((self.read_radix_number_or_bigint(8)?, false));
            }
        }
        let (mut s, int_has_sep) = self.read_digits_with_separators(10)?;
        let is_legacy_leading_zero = s.len() > 1 && s.starts_with('0');
        if int_has_sep && is_legacy_leading_zero {
            return Err(EcmaError::SyntaxError(
                "Numeric separator is not allowed in leading-zero decimal literal".into(),
            ));
        }
        if is_legacy_leading_zero && self.is_module {
            return Err(EcmaError::SyntaxError(
                "Legacy octal or non-octal decimal literals are not allowed in strict mode".into(),
            ));
        }
        if self.peek() == Some('n') {
            self.advance();
            if s.len() > 1 && s.starts_with('0') {
                return Err(EcmaError::SyntaxError(
                    "Invalid BigInt literal: leading zero".into(),
                ));
            }
            if matches!(self.peek(), Some(c) if is_ident_start(c) || c == '\\') {
                return Err(EcmaError::SyntaxError(
                    "Identifier directly after BigInt literal".into(),
                ));
            }
            let val = s
                .parse::<i128>()
                .map_err(|_| EcmaError::SyntaxError(format!("Invalid BigInt literal: {s}n")))?;
            return Ok((TokenKind::BigInt(val), false));
        }
        if self.peek() == Some('.') {
            s.push('.');
            self.advance();
            let (frac, _) = self.read_digits_with_separators(10)?;
            s.push_str(&frac);
        }
        if matches!(self.peek(), Some('e' | 'E')) {
            s.push('e');
            self.advance();
            if let Some(sign @ ('+' | '-')) = self.peek() {
                s.push(sign);
                self.advance();
            }
            let (exp, _) = self.read_digits_with_separators(10)?;
            if exp.is_empty() {
                return Err(EcmaError::SyntaxError(
                    "Invalid exponent in number literal".into(),
                ));
            }
            s.push_str(&exp);
        }
        if matches!(self.peek(), Some(c) if is_ident_start(c) || c == '\\') {
            return Err(EcmaError::SyntaxError(
                "Identifier directly after numeric literal".into(),
            ));
        }
        let n = s
            .parse::<f64>()
            .map_err(|_| EcmaError::SyntaxError(format!("Invalid number literal: {s}")))?;
        Ok((TokenKind::Number(n), is_legacy_leading_zero))
    }

    fn read_radix_number_or_bigint(&mut self, radix: u32) -> EcmaResult<TokenKind> {
        let (s, _) = self.read_digits_with_separators(radix)?;
        if self.peek() == Some('n') {
            self.advance();
            if matches!(self.peek(), Some(c) if is_ident_start(c) || c == '\\') {
                return Err(EcmaError::SyntaxError(
                    "Identifier directly after BigInt literal".into(),
                ));
            }
            let val = i128::from_str_radix(&s, radix).map_err(|_| {
                EcmaError::SyntaxError(format!("Invalid base-{radix} BigInt literal: {s}n"))
            })?;
            return Ok(TokenKind::BigInt(val));
        }
        if matches!(self.peek(), Some(c) if is_ident_start(c) || c == '\\') {
            return Err(EcmaError::SyntaxError(
                "Identifier directly after numeric literal".into(),
            ));
        }
        let val = u64::from_str_radix(&s, radix)
            .map_err(|_| EcmaError::SyntaxError(format!("Invalid base-{radix} literal: {s}")))?;
        Ok(TokenKind::Number(val as f64))
    }

    fn read_ident_or_keyword(&mut self) -> EcmaResult<(TokenKind, bool)> {
        let mut s = String::new();
        let mut has_escape = false;
        let mut first = true;
        while let Some(c) = self.peek() {
            if c == '\\' && self.peek_at(1) == Some('u') {
                has_escape = true;
                self.advance();
                self.advance();
                let decoded = self.read_unicode_escape()?;
                let valid = if first {
                    is_ident_start(decoded)
                } else {
                    is_ident_part(decoded)
                };
                if !valid {
                    return Err(EcmaError::SyntaxError(
                        "Invalid Unicode escape sequence in identifier".into(),
                    ));
                }
                s.push(decoded);
            } else if is_ident_part(c) {
                s.push(c);
                self.advance();
            } else {
                break;
            }
            first = false;
        }
        if has_escape {
            if is_reserved_word(s.as_str())
                && !self.after_dot
                && !matches!(self.next_non_ws_char(), Some(':' | '('))
            {
                return Err(EcmaError::SyntaxError(format!(
                    "Keyword must not contain escaped characters: {s}"
                )));
            }
            return Ok((TokenKind::Ident(s), true));
        }
        let kind = match s.as_str() {
            "true" => TokenKind::True,
            "false" => TokenKind::False,
            "null" => TokenKind::Null,
            "let" => TokenKind::Let,
            "const" => TokenKind::Const,
            "var" => TokenKind::Var,
            "function" => TokenKind::Function,
            "async" => TokenKind::Async,
            "await" => TokenKind::Await,
            "yield" => TokenKind::Yield,
            "import" => TokenKind::Import,
            "export" => TokenKind::Export,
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
            "switch" => TokenKind::Switch,
            "case" => TokenKind::Case,
            "default" => TokenKind::Default,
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
            "with" => TokenKind::With,
            _ => TokenKind::Ident(s),
        };
        Ok((kind, false))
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
                if self.peek() == Some('=') {
                    self.advance();
                    TokenKind::UShrEq
                } else {
                    TokenKind::UShr
                }
            }
            ('<', Some('<'), Some('=')) => {
                self.advance();
                self.advance();
                TokenKind::ShlEq
            }
            ('>', Some('>'), Some('=')) => {
                self.advance();
                self.advance();
                TokenKind::ShrEq
            }
            ('*', Some('*'), Some('=')) => {
                self.advance();
                self.advance();
                TokenKind::StarStarEq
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
            ('&', Some('='), _) => {
                self.advance();
                TokenKind::AmpEq
            }
            ('|', Some('='), _) => {
                self.advance();
                TokenKind::PipeEq
            }
            ('^', Some('='), _) => {
                self.advance();
                TokenKind::CaretEq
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
            ('?', Some('.'), Some(d)) if d.is_ascii_digit() => TokenKind::Question,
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

fn is_reserved_word(s: &str) -> bool {
    matches!(
        s,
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

fn is_ident_start(ch: char) -> bool {
    ch.is_alphabetic()
        || matches!(
            ch,
            '_' | '$' | '\u{1885}' | '\u{1886}' | '\u{2118}' | '\u{212E}' | '\u{309B}' | '\u{309C}'
        )
}

fn is_ident_part(ch: char) -> bool {
    is_ident_start(ch)
        || ch.is_alphanumeric()
        || matches!(
            ch,
            '\u{00B7}' | '\u{0387}' | '\u{1369}'
                ..='\u{1371}' | '\u{19DA}' | '\u{200C}' | '\u{200D}'
        )
}

fn token_allows_regex(kind: &TokenKind) -> bool {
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
            | TokenKind::TemplateHead { .. }
            | TokenKind::TemplateMiddle { .. }
    )
}
