//! ECMAScript lexer producing a token stream with template-literal support.

use std::borrow::Cow;

use crate::error::{EcmaError, EcmaResult};

/// Token flag: literal or identifier contained an escape sequence or line continuation.
pub const FLAG_HAS_ESCAPE: u8 = 1 << 0;
/// Token flag: literal used a legacy octal or non-octal decimal form.
pub const FLAG_HAS_LEGACY_OCTAL: u8 = 1 << 1;
/// Token flag: string literal contained an unpaired UTF-16 surrogate escape.
pub const FLAG_HAS_LONE_SURROGATE: u8 = 1 << 2;
/// Token flag: a LineTerminator occurred in trivia immediately before this token.
pub const FLAG_LINE_TERMINATOR_BEFORE: u8 = 1 << 3;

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
pub enum TokenKind<'a> {
    // Literals
    /// Numeric literal (integer or floating-point).
    Number(f64),
    /// BigInt literal (e.g. `123n`, `0xffn`, `0b101n`, `0o77n`).
    BigInt(crate::bigint::JsBigInt),
    /// String literal content (unescaped).
    String(Cow<'a, str>),
    /// Template literal without interpolation: `` `hello` ``.
    TemplateNoSub {
        /// Unescaped string value (`None` if an invalid escape sequence appeared).
        cooked: Option<Cow<'a, str>>,
        /// Raw source text with escape sequences preserved.
        raw: Cow<'a, str>,
    },
    /// Opening chunk of an interpolated template literal: `` `hello ${ ``.
    TemplateHead {
        /// Unescaped string value (`None` if an invalid escape sequence appeared).
        cooked: Option<Cow<'a, str>>,
        /// Raw source text with escape sequences preserved.
        raw: Cow<'a, str>,
    },
    /// Middle chunk of an interpolated template literal: `` } mid ${ ``.
    TemplateMiddle {
        /// Unescaped string value (`None` if an invalid escape sequence appeared).
        cooked: Option<Cow<'a, str>>,
        /// Raw source text with escape sequences preserved.
        raw: Cow<'a, str>,
    },
    /// Closing chunk of an interpolated template literal: `` } tail` ``.
    TemplateTail {
        /// Unescaped string value (`None` if an invalid escape sequence appeared).
        cooked: Option<Cow<'a, str>>,
        /// Raw source text with escape sequences preserved.
        raw: Cow<'a, str>,
    },
    /// Regular expression literal `/pattern/flags`.
    RegExp {
        /// Pattern source without delimiting slashes.
        pattern: &'a str,
        /// Flag characters following the closing slash.
        flags: &'a str,
    },
    /// Private identifier `#name`.
    PrivateIdent(Cow<'a, str>),
    /// Identifier name.
    Ident(Cow<'a, str>),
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
pub struct Token<'a> {
    /// Kind and literal payload.
    pub kind: TokenKind<'a>,
    /// Source line and column.
    pub span: Span,
    /// Byte offset in the source string where this token starts.
    pub byte_pos: usize,
    /// Packed [`FLAG_HAS_ESCAPE`], [`FLAG_HAS_LEGACY_OCTAL`], [`FLAG_HAS_LONE_SURROGATE`] bits.
    pub flags: u8,
}

impl<'a> Token<'a> {
    /// Returns an EOF sentinel token at line 0, col 0.
    #[inline]
    pub const fn eof() -> Self {
        Self {
            kind: TokenKind::Eof,
            span: Span { line: 0, col: 0 },
            byte_pos: 0,
            flags: 0,
        }
    }

    /// Returns `true` if this token contained a backslash or Unicode escape sequence.
    #[inline]
    pub fn has_escape(&self) -> bool {
        (self.flags & FLAG_HAS_ESCAPE) != 0
    }

    /// Returns `true` if this token contained a legacy octal or non-octal decimal escape.
    #[inline]
    pub fn has_legacy_octal(&self) -> bool {
        (self.flags & FLAG_HAS_LEGACY_OCTAL) != 0
    }

    /// Returns `true` if this token contained an unpaired UTF-16 surrogate escape.
    #[inline]
    pub fn has_lone_surrogate(&self) -> bool {
        (self.flags & FLAG_HAS_LONE_SURROGATE) != 0
    }

    /// Returns `true` if a LineTerminator occurred in trivia immediately before this token.
    #[inline]
    pub fn had_line_terminator_before(&self) -> bool {
        (self.flags & FLAG_LINE_TERMINATOR_BEFORE) != 0
    }
}

/// Stateful UTF-8 ECMAScript lexer scanning a borrowed `&str` byte slice on demand.
#[derive(Clone)]
pub struct Lexer<'a> {
    src: &'a str,
    bytes: &'a [u8],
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
    /// Whether the most recently parsed `\u` escape decoded to a lone surrogate.
    last_lone_surrogate: bool,
    last_lone_surrogate_unit: Option<u16>,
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

const CHECKPOINT_INLINE_STACK: usize = 8;

/// Lightweight copyable snapshot of [`Lexer`] state for zero-allocation backtracking.
#[derive(Clone, Copy)]
pub(crate) struct LexerCheckpoint {
    pos: usize,
    line: u32,
    col: u32,
    template_len: usize,
    brace_len: usize,
    paren_len: usize,
    template_top: [usize; CHECKPOINT_INLINE_STACK],
    brace_top: [BraceKind; CHECKPOINT_INLINE_STACK],
    paren_top: [ParenKind; CHECKPOINT_INLINE_STACK],
    stmt_start: bool,
    next_brace_is_block: bool,
    pending_fn_decl: bool,
    pending_class_decl: bool,
    pending_stmt_header: Option<ParenKind>,
    regex_allowed: bool,
    line_start: bool,
    after_dot: bool,
    last_lone_surrogate: bool,
    last_lone_surrogate_unit: Option<u16>,
}

impl<'a> Lexer<'a> {
    /// Captures a zero-allocation checkpoint when all nesting stacks fit inline.
    ///
    /// Returns `None` when any stack exceeds [`CHECKPOINT_INLINE_STACK`]; callers
    /// should fall back to `self.clone()` in that rare case.
    #[inline]
    pub(crate) fn checkpoint(&self) -> Option<LexerCheckpoint> {
        let template_len = self.template_braces.len();
        let brace_len = self.brace_stack.len();
        let paren_len = self.paren_stack.len();
        if template_len > CHECKPOINT_INLINE_STACK
            || brace_len > CHECKPOINT_INLINE_STACK
            || paren_len > CHECKPOINT_INLINE_STACK
        {
            return None;
        }
        let mut template_top = [0usize; CHECKPOINT_INLINE_STACK];
        template_top[..template_len].copy_from_slice(&self.template_braces);
        let mut brace_top = [BraceKind::Block; CHECKPOINT_INLINE_STACK];
        brace_top[..brace_len].copy_from_slice(&self.brace_stack);
        let mut paren_top = [ParenKind::Other; CHECKPOINT_INLINE_STACK];
        paren_top[..paren_len].copy_from_slice(&self.paren_stack);
        Some(LexerCheckpoint {
            pos: self.pos,
            line: self.line,
            col: self.col,
            template_len,
            brace_len,
            paren_len,
            template_top,
            brace_top,
            paren_top,
            stmt_start: self.stmt_start,
            next_brace_is_block: self.next_brace_is_block,
            pending_fn_decl: self.pending_fn_decl,
            pending_class_decl: self.pending_class_decl,
            pending_stmt_header: self.pending_stmt_header,
            regex_allowed: self.regex_allowed,
            line_start: self.line_start,
            after_dot: self.after_dot,
            last_lone_surrogate: self.last_lone_surrogate,
            last_lone_surrogate_unit: self.last_lone_surrogate_unit,
        })
    }

    /// Restores the lexer state captured by [`Self::checkpoint`].
    #[inline]
    pub(crate) fn restore(&mut self, cp: LexerCheckpoint) {
        self.pos = cp.pos;
        self.line = cp.line;
        self.col = cp.col;
        self.template_braces.clear();
        self.template_braces
            .extend_from_slice(&cp.template_top[..cp.template_len]);
        self.brace_stack.clear();
        self.brace_stack
            .extend_from_slice(&cp.brace_top[..cp.brace_len]);
        self.paren_stack.clear();
        self.paren_stack
            .extend_from_slice(&cp.paren_top[..cp.paren_len]);
        self.stmt_start = cp.stmt_start;
        self.next_brace_is_block = cp.next_brace_is_block;
        self.pending_fn_decl = cp.pending_fn_decl;
        self.pending_class_decl = cp.pending_class_decl;
        self.pending_stmt_header = cp.pending_stmt_header;
        self.regex_allowed = cp.regex_allowed;
        self.line_start = cp.line_start;
        self.after_dot = cp.after_dot;
        self.last_lone_surrogate = cp.last_lone_surrogate;
        self.last_lone_surrogate_unit = cp.last_lone_surrogate_unit;
    }
    /// Creates a new lexer over `src`.
    pub fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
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
            last_lone_surrogate: false,
            last_lone_surrogate_unit: None,
        }
    }

    /// Creates a new lexer configured for ES module source (disables Annex B quirks).
    pub fn new_module(src: &'a str) -> Self {
        let mut lexer = Self::new(src);
        lexer.is_module = true;
        lexer
    }

    /// Creates a lexer positioned at `byte_pos` in expression-start state (`regex_allowed = true`).
    pub(crate) fn new_expr_at(src: &'a str, byte_pos: usize, is_module: bool) -> Self {
        let mut lexer = Self::new(src);
        lexer.pos = byte_pos;
        lexer.is_module = is_module;
        lexer.stmt_start = false;
        lexer.regex_allowed = true;
        lexer.line_start = false;
        lexer
    }

    #[inline]
    pub(crate) fn src(&self) -> &'a str {
        self.src
    }

    #[inline]
    pub(crate) fn is_module(&self) -> bool {
        self.is_module
    }

    /// Tokenizes the entire input stream up to [`TokenKind::Eof`].
    pub fn tokenize(mut self) -> EcmaResult<Vec<Token<'a>>> {
        let mut tokens = Vec::with_capacity((self.bytes.len() / 5).max(16));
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

    #[inline]
    fn peek_byte(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn peek_byte_at(&self, offset: usize) -> Option<u8> {
        self.bytes.get(self.pos + offset).copied()
    }

    #[inline]
    fn peek(&self) -> Option<char> {
        let &b = self.bytes.get(self.pos)?;
        if b < 0x80 {
            Some(b as char)
        } else {
            self.src[self.pos..].chars().next()
        }
    }

    #[inline]
    fn peek_at(&self, byte_offset: usize) -> Option<char> {
        let &b = self.bytes.get(self.pos + byte_offset)?;
        if b < 0x80 {
            Some(b as char)
        } else {
            self.src.get(self.pos + byte_offset..)?.chars().next()
        }
    }

    #[inline]
    fn advance(&mut self) -> Option<char> {
        let &b = self.bytes.get(self.pos)?;
        if b < 0x80 {
            self.pos += 1;
            if b == b'\n' {
                if self.pos < 2 || self.bytes[self.pos - 2] != b'\r' {
                    self.line += 1;
                }
                self.col = 1;
                self.line_start = true;
            } else if b == b'\r' {
                self.line += 1;
                self.col = 1;
                self.line_start = true;
            } else {
                self.col += 1;
            }
            Some(b as char)
        } else {
            let ch = self.src[self.pos..].chars().next()?;
            self.pos += ch.len_utf8();
            if ch == '\u{2028}' || ch == '\u{2029}' {
                self.line += 1;
                self.col = 1;
                self.line_start = true;
            } else {
                self.col += 1;
            }
            Some(ch)
        }
    }

    fn span(&self) -> Span {
        Span {
            line: self.line,
            col: self.col,
        }
    }

    fn skip_trivia(&mut self) -> EcmaResult<()> {
        let bytes = self.bytes;
        let len = bytes.len();
        if self.pos == 0 && len >= 2 && bytes[0] == b'#' && bytes[1] == b'!' {
            while let Some(c) = self.advance() {
                if matches!(c, '\n' | '\r' | '\u{2028}' | '\u{2029}') {
                    break;
                }
            }
        }
        while self.pos < len {
            let b = bytes[self.pos];
            if b == b' ' || b == b'\t' {
                let start = self.pos;
                let mut p = start + 1;
                while p < len {
                    let nb = bytes[p];
                    if nb == b' ' || nb == b'\t' {
                        p += 1;
                    } else {
                        break;
                    }
                }
                self.col += (p - start) as u32;
                self.pos = p;
                continue;
            }
            if b == b'\n' {
                if self.pos == 0 || bytes[self.pos - 1] != b'\r' {
                    self.line += 1;
                }
                self.pos += 1;
                self.col = 1;
                self.line_start = true;
                continue;
            }
            if b == b'\r' {
                self.pos += 1;
                if self.pos < len && bytes[self.pos] == b'\n' {
                    self.pos += 1;
                }
                self.line += 1;
                self.col = 1;
                self.line_start = true;
                continue;
            }
            if b == b'\x0B' || b == b'\x0C' {
                self.pos += 1;
                self.col += 1;
                continue;
            }
            if b == b'/' && self.pos + 1 < len {
                let next = bytes[self.pos + 1];
                if next == b'/' {
                    let start = self.pos;
                    let mut p = start + 2;
                    let mut hit_break = false;
                    while p < len {
                        let cb = bytes[p];
                        if cb == b'\n' {
                            self.pos = p + 1;
                            self.line += 1;
                            self.col = 1;
                            self.line_start = true;
                            hit_break = true;
                            break;
                        }
                        if cb == b'\r' {
                            p += 1;
                            if p < len && bytes[p] == b'\n' {
                                p += 1;
                            }
                            self.pos = p;
                            self.line += 1;
                            self.col = 1;
                            self.line_start = true;
                            hit_break = true;
                            break;
                        }
                        if cb >= 0x80 {
                            self.col += (p - start) as u32;
                            self.pos = p;
                            while let Some(c) = self.advance() {
                                if matches!(c, '\n' | '\r' | '\u{2028}' | '\u{2029}') {
                                    break;
                                }
                            }
                            hit_break = true;
                            break;
                        }
                        p += 1;
                    }
                    if !hit_break {
                        self.col += (p - start) as u32;
                        self.pos = p;
                    }
                    continue;
                }
                if next == b'*' {
                    let mut p = self.pos + 2;
                    let mut col = self.col + 2;
                    let mut line = self.line;
                    let mut closed = false;
                    while p < len {
                        let cb = bytes[p];
                        if cb == b'*' && p + 1 < len && bytes[p + 1] == b'/' {
                            p += 2;
                            col += 2;
                            closed = true;
                            break;
                        }
                        if cb == b'\n' {
                            if p == 0 || bytes[p - 1] != b'\r' {
                                line += 1;
                            }
                            col = 1;
                            self.line_start = true;
                            p += 1;
                            continue;
                        }
                        if cb == b'\r' {
                            line += 1;
                            col = 1;
                            self.line_start = true;
                            p += 1;
                            continue;
                        }
                        if cb < 0x80 {
                            p += 1;
                            col += 1;
                            continue;
                        }
                        self.pos = p;
                        self.col = col;
                        self.line = line;
                        while let Some(c) = self.advance() {
                            if c == '*' && self.peek_byte() == Some(b'/') {
                                self.advance();
                                closed = true;
                                break;
                            }
                        }
                        p = self.pos;
                        col = self.col;
                        line = self.line;
                        break;
                    }
                    self.pos = p;
                    self.col = col;
                    self.line = line;
                    if !closed {
                        return Err(EcmaError::SyntaxError("Unterminated block comment".into()));
                    }
                    continue;
                }
                break;
            }
            if b >= 0x80 {
                if let Some(ch) = self.src[self.pos..].chars().next()
                    && is_js_whitespace(ch)
                {
                    self.advance();
                    continue;
                }
                break;
            }
            if !self.is_module
                && b == b'<'
                && self.pos + 3 < len
                && bytes[self.pos + 1] == b'!'
                && bytes[self.pos + 2] == b'-'
                && bytes[self.pos + 3] == b'-'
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
                && b == b'-'
                && self.pos + 2 < len
                && bytes[self.pos + 1] == b'-'
                && bytes[self.pos + 2] == b'>'
            {
                while let Some(c) = self.advance() {
                    if matches!(c, '\n' | '\r' | '\u{2028}' | '\u{2029}') {
                        break;
                    }
                }
                continue;
            }
            break;
        }
        Ok(())
    }

    fn next_non_ws_char(&self) -> Option<char> {
        let mut i = self.pos;
        while let Some(&b) = self.bytes.get(i) {
            let c = if b < 0x80 {
                b as char
            } else {
                self.src[i..].chars().next()?
            };
            let len = c.len_utf8();
            if is_js_whitespace(c) {
                i += len;
                continue;
            }
            if b == b'/' && self.bytes.get(i + 1) == Some(&b'/') {
                i += 2;
                while let Some(&lb) = self.bytes.get(i) {
                    if lb < 0x80 {
                        i += 1;
                        if lb == b'\n' || lb == b'\r' {
                            break;
                        }
                    } else {
                        let lc = self.src[i..].chars().next()?;
                        i += lc.len_utf8();
                        if lc == '\u{2028}' || lc == '\u{2029}' {
                            break;
                        }
                    }
                }
                continue;
            }
            if b == b'/' && self.bytes.get(i + 1) == Some(&b'*') {
                i += 2;
                while let Some(&bb) = self.bytes.get(i) {
                    if bb < 0x80 {
                        i += 1;
                        if bb == b'*' && self.bytes.get(i) == Some(&b'/') {
                            i += 1;
                            break;
                        }
                    } else {
                        let bc = self.src[i..].chars().next()?;
                        i += bc.len_utf8();
                    }
                }
                continue;
            }
            return Some(c);
        }
        None
    }

    /// Scans and returns the next token on demand without buffering the full stream.
    pub fn next_token(&mut self) -> EcmaResult<Token<'a>> {
        let line_before = self.line;
        self.skip_trivia()?;
        let nl_flag = if self.line != line_before {
            FLAG_LINE_TERMINATOR_BEFORE
        } else {
            0
        };
        let span = self.span();
        let byte_pos = self.pos;
        let Some(b) = self.peek_byte() else {
            return Ok(Token {
                kind: TokenKind::Eof,
                span,
                byte_pos,
                flags: nl_flag,
            });
        };
        self.line_start = false;

        if b.is_ascii_alphabetic() || b == b'_' || b == b'$' {
            let bytes = self.bytes;
            let len = bytes.len();
            let mut p = byte_pos + 1;
            while p < len {
                let cb = bytes[p];
                if cb.is_ascii_alphanumeric() || cb == b'_' || cb == b'$' {
                    p += 1;
                } else {
                    break;
                }
            }
            if p == len || (bytes[p] < 0x80 && bytes[p] != b'\\') {
                let slice = &self.src[byte_pos..p];
                self.col += (p - byte_pos) as u32;
                self.pos = p;
                let kind = keyword_or_ident(slice);
                if matches!(kind, TokenKind::Ident(_)) {
                    self.after_dot = false;
                    self.stmt_start = false;
                    self.next_brace_is_block = false;
                    self.pending_stmt_header = None;
                    self.regex_allowed = false;
                } else {
                    self.update_token_state(&kind);
                }
                return Ok(Token {
                    kind,
                    span,
                    byte_pos,
                    flags: nl_flag,
                });
            }
            let (kind, has_escape) = self.read_ident_or_keyword()?;
            self.update_token_state(&kind);
            let flags = if has_escape {
                FLAG_HAS_ESCAPE | nl_flag
            } else {
                nl_flag
            };
            return Ok(Token {
                kind,
                span,
                byte_pos,
                flags,
            });
        }

        match b {
            b';' => {
                self.pos += 1;
                self.col += 1;
                self.after_dot = false;
                self.stmt_start = true;
                self.next_brace_is_block = false;
                self.pending_fn_decl = false;
                self.pending_class_decl = false;
                self.pending_stmt_header = None;
                self.regex_allowed = true;
                return Ok(Token {
                    kind: TokenKind::Semi,
                    span,
                    byte_pos,
                    flags: nl_flag,
                });
            }
            b',' => {
                self.pos += 1;
                self.col += 1;
                self.after_dot = false;
                self.stmt_start = false;
                self.next_brace_is_block = false;
                self.pending_stmt_header = None;
                self.regex_allowed = true;
                return Ok(Token {
                    kind: TokenKind::Comma,
                    span,
                    byte_pos,
                    flags: nl_flag,
                });
            }
            b'(' => {
                self.pos += 1;
                self.col += 1;
                let kind = TokenKind::LParen;
                self.update_token_state(&kind);
                return Ok(Token {
                    kind,
                    span,
                    byte_pos,
                    flags: nl_flag,
                });
            }
            b')' => {
                self.pos += 1;
                self.col += 1;
                let kind = TokenKind::RParen;
                self.update_token_state(&kind);
                return Ok(Token {
                    kind,
                    span,
                    byte_pos,
                    flags: nl_flag,
                });
            }
            b'[' => {
                self.pos += 1;
                self.col += 1;
                self.after_dot = false;
                self.stmt_start = false;
                self.next_brace_is_block = false;
                self.pending_stmt_header = None;
                self.regex_allowed = true;
                return Ok(Token {
                    kind: TokenKind::LBracket,
                    span,
                    byte_pos,
                    flags: nl_flag,
                });
            }
            b']' => {
                self.pos += 1;
                self.col += 1;
                self.after_dot = false;
                self.stmt_start = false;
                self.next_brace_is_block = false;
                self.pending_stmt_header = None;
                self.regex_allowed = false;
                return Ok(Token {
                    kind: TokenKind::RBracket,
                    span,
                    byte_pos,
                    flags: nl_flag,
                });
            }
            b':' => {
                self.pos += 1;
                self.col += 1;
                self.after_dot = false;
                self.stmt_start = false;
                self.next_brace_is_block = false;
                self.pending_stmt_header = None;
                self.regex_allowed = true;
                return Ok(Token {
                    kind: TokenKind::Colon,
                    span,
                    byte_pos,
                    flags: nl_flag,
                });
            }
            b'~' => {
                self.pos += 1;
                self.col += 1;
                self.after_dot = false;
                self.stmt_start = false;
                self.next_brace_is_block = false;
                self.pending_stmt_header = None;
                self.regex_allowed = true;
                return Ok(Token {
                    kind: TokenKind::Tilde,
                    span,
                    byte_pos,
                    flags: nl_flag,
                });
            }
            b'{' => {
                if let Some(depth) = self.template_braces.last_mut() {
                    *depth += 1;
                }
                self.pos += 1;
                self.col += 1;
                let kind = TokenKind::LBrace;
                self.update_token_state(&kind);
                return Ok(Token {
                    kind,
                    span,
                    byte_pos,
                    flags: nl_flag,
                });
            }
            b'}' => {
                if let Some(depth) = self.template_braces.last_mut() {
                    if *depth == 0 {
                        self.pos += 1;
                        self.col += 1;
                        let kind = self.read_template_chunk(false)?;
                        self.update_token_state(&kind);
                        return Ok(Token {
                            kind,
                            span,
                            byte_pos,
                            flags: nl_flag,
                        });
                    }
                    *depth -= 1;
                }
                self.pos += 1;
                self.col += 1;
                let kind = TokenKind::RBrace;
                self.update_token_state(&kind);
                return Ok(Token {
                    kind,
                    span,
                    byte_pos,
                    flags: nl_flag,
                });
            }
            b'\'' | b'"' => {
                let (s, flags) = self.read_string(b)?;
                let kind = TokenKind::String(s);
                self.update_token_state(&kind);
                return Ok(Token {
                    kind,
                    span,
                    byte_pos,
                    flags: flags | nl_flag,
                });
            }
            b'`' => {
                self.pos += 1;
                self.col += 1;
                let kind = self.read_template_chunk(true)?;
                self.update_token_state(&kind);
                return Ok(Token {
                    kind,
                    span,
                    byte_pos,
                    flags: nl_flag,
                });
            }
            _ => {}
        }

        if b.is_ascii_digit() {
            let bytes = self.bytes;
            let len = bytes.len();
            let next = if byte_pos + 1 < len {
                bytes[byte_pos + 1]
            } else {
                0
            };
            if b != b'0' || !matches!(next, b'0'..=b'9' | b'x' | b'X' | b'b' | b'B' | b'o' | b'O') {
                let mut val = u64::from(b - b'0');
                let mut p = byte_pos + 1;
                while p < len && p - byte_pos < 16 {
                    let db = bytes[p];
                    if db.is_ascii_digit() {
                        val = val * 10 + u64::from(db - b'0');
                        p += 1;
                    } else {
                        break;
                    }
                }
                let digit_count = p - byte_pos;
                let ok_term = p == len || {
                    let tb = bytes[p];
                    tb < 0x80
                        && !matches!(tb, b'.' | b'e' | b'E' | b'n' | b'_' | b'\\')
                        && !tb.is_ascii_alphabetic()
                        && tb != b'$'
                };
                if ok_term && digit_count <= 15 {
                    self.col += digit_count as u32;
                    self.pos = p;
                    self.after_dot = false;
                    self.stmt_start = false;
                    self.next_brace_is_block = false;
                    self.pending_stmt_header = None;
                    self.regex_allowed = false;
                    return Ok(Token {
                        kind: TokenKind::Number(val as f64),
                        span,
                        byte_pos,
                        flags: nl_flag,
                    });
                }
            }
            let (kind, has_legacy_octal) = self.read_number_or_bigint()?;
            self.update_token_state(&kind);
            let flags = if has_legacy_octal {
                FLAG_HAS_LEGACY_OCTAL | nl_flag
            } else {
                nl_flag
            };
            return Ok(Token {
                kind,
                span,
                byte_pos,
                flags,
            });
        }

        if b == b'.' && self.peek_byte_at(1).is_some_and(|n| n.is_ascii_digit()) {
            let (kind, has_legacy_octal) = self.read_number_or_bigint()?;
            self.update_token_state(&kind);
            let flags = if has_legacy_octal {
                FLAG_HAS_LEGACY_OCTAL | nl_flag
            } else {
                nl_flag
            };
            return Ok(Token {
                kind,
                span,
                byte_pos,
                flags,
            });
        }

        if b == b'/' && self.regex_allowed && !matches!(self.peek_byte_at(1), Some(b'/' | b'*')) {
            let kind = self.read_regexp()?;
            self.update_token_state(&kind);
            return Ok(Token {
                kind,
                span,
                byte_pos,
                flags: nl_flag,
            });
        }

        if b == b'#'
            && (self.peek_at(1).is_some_and(is_ident_start)
                || (self.peek_byte_at(1) == Some(b'\\') && self.peek_byte_at(2) == Some(b'u')))
        {
            let kind = self.read_private_ident(byte_pos)?;
            self.update_token_state(&kind);
            return Ok(Token {
                kind,
                span,
                byte_pos,
                flags: nl_flag,
            });
        }

        let is_non_ascii_ident = b >= 0x80
            && self.src[self.pos..]
                .chars()
                .next()
                .is_some_and(is_ident_start);
        if is_non_ascii_ident || (b == b'\\' && self.peek_byte_at(1) == Some(b'u')) {
            let (kind, has_escape) = self.read_ident_or_keyword()?;
            self.update_token_state(&kind);
            let flags = if has_escape {
                FLAG_HAS_ESCAPE | nl_flag
            } else {
                nl_flag
            };
            return Ok(Token {
                kind,
                span,
                byte_pos,
                flags,
            });
        }

        let kind = self.read_punct_or_op()?;
        self.update_token_state(&kind);
        Ok(Token {
            kind,
            span,
            byte_pos,
            flags: nl_flag,
        })
    }

    fn read_private_ident(&mut self, start: usize) -> EcmaResult<TokenKind<'a>> {
        self.advance(); // '#'
        let mut owned: Option<String> = None;
        let mut first = true;
        while let Some(&b) = self.bytes.get(self.pos) {
            if b == b'\\' && self.peek_byte_at(1) == Some(b'u') {
                let s = owned.get_or_insert_with(|| String::from(&self.src[start..self.pos]));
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
            } else if b < 0x80 {
                if b.is_ascii_alphanumeric() || b == b'_' || b == b'$' {
                    self.pos += 1;
                    self.col += 1;
                    if let Some(s) = owned.as_mut() {
                        s.push(b as char);
                    }
                } else {
                    break;
                }
            } else {
                let Some(c) = self.src[self.pos..].chars().next() else {
                    break;
                };
                if is_ident_part(c) {
                    self.pos += c.len_utf8();
                    self.col += 1;
                    if let Some(s) = owned.as_mut() {
                        s.push(c);
                    }
                } else {
                    break;
                }
            }
            first = false;
        }
        Ok(TokenKind::PrivateIdent(match owned {
            Some(s) => Cow::Owned(s),
            None => Cow::Borrowed(&self.src[start..self.pos]),
        }))
    }

    fn update_token_state(&mut self, kind: &TokenKind<'a>) {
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

    fn read_regexp(&mut self) -> EcmaResult<TokenKind<'a>> {
        self.advance(); // opening '/'
        let pat_start = self.pos;
        let mut pat_end = pat_start;
        let mut in_class = false;
        let mut closed = false;
        while let Some(ch) = self.advance() {
            if matches!(ch, '\n' | '\r' | '\u{2028}' | '\u{2029}') {
                return Err(EcmaError::SyntaxError(
                    "Unterminated regular expression literal".into(),
                ));
            }
            if ch == '\\' {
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
                continue;
            }
            if ch == '[' {
                in_class = true;
            } else if ch == ']' {
                in_class = false;
            } else if ch == '/' && !in_class {
                pat_end = self.pos - 1;
                closed = true;
                break;
            }
        }
        if !closed {
            return Err(EcmaError::SyntaxError(
                "Unterminated regular expression literal".into(),
            ));
        }
        let flags_start = self.pos;
        while let Some(b) = self.peek_byte() {
            if b.is_ascii_alphabetic() {
                self.pos += 1;
                self.col += 1;
            } else {
                break;
            }
        }
        let pattern = &self.src[pat_start..pat_end];
        let flags = &self.src[flags_start..self.pos];
        crate::builtins::validate_regexp_literal(pattern, flags)?;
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
            self.last_lone_surrogate = true;
            self.last_lone_surrogate_unit = Some(code as u16);
            return Ok(char::REPLACEMENT_CHARACTER);
        }
        if (0xDC00..=0xDFFF).contains(&code) {
            self.last_lone_surrogate = true;
            self.last_lone_surrogate_unit = Some(code as u16);
            return Ok(char::REPLACEMENT_CHARACTER);
        }
        char::from_u32(code)
            .ok_or_else(|| EcmaError::SyntaxError(format!("Invalid code point: {code}")))
    }

    fn read_string(&mut self, quote: u8) -> EcmaResult<(Cow<'a, str>, u8)> {
        self.advance(); // opening quote
        let start = self.pos;
        let mut out: Option<String> = None;
        let mut u16_buf: Option<Vec<u16>> = None;
        let mut flags: u8 = 0;
        while let Some(&b) = self.bytes.get(self.pos) {
            if b == quote {
                let end = self.pos;
                self.pos += 1;
                self.col += 1;
                if let Some(units) = u16_buf {
                    if crate::heap::has_lone_surrogate_u16(&units) {
                        return Ok((
                            Cow::Owned(crate::heap::encode_utf16_key(&units)),
                            flags | FLAG_HAS_LONE_SURROGATE,
                        ));
                    }
                    return Ok((Cow::Owned(String::from_utf16_lossy(&units)), flags));
                }
                return Ok((
                    match out {
                        Some(s) => Cow::Owned(s),
                        None => Cow::Borrowed(&self.src[start..end]),
                    },
                    flags,
                ));
            }
            if b == b'\n' || b == b'\r' {
                return Err(EcmaError::SyntaxError("Unterminated string literal".into()));
            }
            if b == b'\\' {
                flags |= FLAG_HAS_ESCAPE;
                let before_bs = self.pos;
                let out_buf = out.get_or_insert_with(|| String::from(&self.src[start..before_bs]));
                self.pos += 1;
                self.col += 1;
                if let Some(next) = self.peek()
                    && matches!(next, '\n' | '\r' | '\u{2028}' | '\u{2029}')
                {
                    self.advance();
                    if next == '\r' && self.peek_byte() == Some(b'\n') {
                        self.advance();
                    }
                    continue;
                }
                self.last_lone_surrogate = false;
                self.last_lone_surrogate_unit = None;
                let (decoded, is_legacy) = self.read_escape()?;
                if is_legacy {
                    flags |= FLAG_HAS_LEGACY_OCTAL;
                }
                if let Some(unit) = self.last_lone_surrogate_unit {
                    flags |= FLAG_HAS_LONE_SURROGATE;
                    let buf = u16_buf.get_or_insert_with(|| out_buf.encode_utf16().collect());
                    buf.push(unit);
                } else {
                    if self.last_lone_surrogate {
                        flags |= FLAG_HAS_LONE_SURROGATE;
                    }
                    if let Some(buf) = u16_buf.as_mut() {
                        let mut tmp = [0u16; 2];
                        buf.extend_from_slice(decoded.encode_utf16(&mut tmp));
                    } else {
                        out_buf.push(decoded);
                    }
                }
            } else if b < 0x80 {
                self.pos += 1;
                self.col += 1;
                if let Some(buf) = u16_buf.as_mut() {
                    buf.push(u16::from(b));
                } else if let Some(s) = out.as_mut() {
                    s.push(b as char);
                }
            } else {
                let Some(ch) = self.src[self.pos..].chars().next() else {
                    break;
                };
                self.pos += ch.len_utf8();
                self.col += 1;
                if let Some(buf) = u16_buf.as_mut() {
                    let mut tmp = [0u16; 2];
                    buf.extend_from_slice(ch.encode_utf16(&mut tmp));
                } else if let Some(s) = out.as_mut() {
                    s.push(ch);
                }
            }
        }
        Err(EcmaError::SyntaxError("Unterminated string literal".into()))
    }

    fn read_template_chunk(&mut self, is_head: bool) -> EcmaResult<TokenKind<'a>> {
        let start = self.pos;
        let mut cooked_buf: Option<String> = None;
        let mut cooked_u16: Option<Vec<u16>> = None;
        let mut cooked_invalid = false;
        let mut raw_buf: Option<String> = None;
        while let Some(&b) = self.bytes.get(self.pos) {
            if b == b'`' {
                let end = self.pos;
                self.pos += 1;
                self.col += 1;
                let cooked = if cooked_invalid {
                    None
                } else if let Some(units) = cooked_u16 {
                    Some(Cow::Owned(if crate::heap::has_lone_surrogate_u16(&units) {
                        crate::heap::encode_utf16_key(&units)
                    } else {
                        String::from_utf16_lossy(&units)
                    }))
                } else {
                    Some(match cooked_buf {
                        Some(s) => Cow::Owned(s),
                        None => Cow::Borrowed(&self.src[start..end]),
                    })
                };
                let raw = match raw_buf {
                    Some(s) => Cow::Owned(s),
                    None => Cow::Borrowed(&self.src[start..end]),
                };
                if !is_head {
                    self.template_braces.pop();
                    return Ok(TokenKind::TemplateTail { cooked, raw });
                }
                return Ok(TokenKind::TemplateNoSub { cooked, raw });
            }
            if b == b'$' && self.peek_byte_at(1) == Some(b'{') {
                let end = self.pos;
                self.pos += 2;
                self.col += 2;
                let cooked = if cooked_invalid {
                    None
                } else if let Some(units) = cooked_u16 {
                    Some(Cow::Owned(if crate::heap::has_lone_surrogate_u16(&units) {
                        crate::heap::encode_utf16_key(&units)
                    } else {
                        String::from_utf16_lossy(&units)
                    }))
                } else {
                    Some(match cooked_buf {
                        Some(s) => Cow::Owned(s),
                        None => Cow::Borrowed(&self.src[start..end]),
                    })
                };
                let raw = match raw_buf {
                    Some(s) => Cow::Owned(s),
                    None => Cow::Borrowed(&self.src[start..end]),
                };
                if is_head {
                    self.template_braces.push(0);
                    return Ok(TokenKind::TemplateHead { cooked, raw });
                }
                return Ok(TokenKind::TemplateMiddle { cooked, raw });
            }
            if b == b'\\' {
                let before = self.pos;
                let c_buf =
                    cooked_buf.get_or_insert_with(|| String::from(&self.src[start..before]));
                let r_buf = raw_buf.get_or_insert_with(|| String::from(&self.src[start..before]));
                self.pos += 1;
                self.col += 1;
                let Some(esc) = self.peek() else {
                    return Err(EcmaError::SyntaxError(
                        "Unterminated template literal".into(),
                    ));
                };
                if matches!(esc, '\n' | '\r' | '\u{2028}' | '\u{2029}') {
                    self.advance();
                    r_buf.push('\\');
                    if esc == '\r' {
                        if self.peek_byte() == Some(b'\n') {
                            self.advance();
                        }
                        r_buf.push('\n');
                    } else {
                        r_buf.push(esc);
                    }
                    continue;
                }
                let is_invalid_decimal_esc = matches!(esc, '1'..='9')
                    || (esc == '0' && self.peek_byte_at(1).is_some_and(|n| n.is_ascii_digit()));
                if is_invalid_decimal_esc {
                    cooked_invalid = true;
                    r_buf.push('\\');
                    r_buf.push(esc);
                    self.advance();
                    continue;
                }
                r_buf.push('\\');
                let esc_start = self.pos;
                let saved_line = self.line;
                let saved_col = self.col;
                self.last_lone_surrogate = false;
                self.last_lone_surrogate_unit = None;
                let esc_res = self.read_escape();
                match esc_res {
                    Ok((decoded, _)) => {
                        if !cooked_invalid {
                            if let Some(unit) = self.last_lone_surrogate_unit {
                                let buf = cooked_u16
                                    .get_or_insert_with(|| c_buf.encode_utf16().collect());
                                buf.push(unit);
                            } else if let Some(buf) = cooked_u16.as_mut() {
                                let mut tmp = [0u16; 2];
                                buf.extend_from_slice(decoded.encode_utf16(&mut tmp));
                            } else {
                                c_buf.push(decoded);
                            }
                        }
                    }
                    Err(_) => {
                        // Invalid escape inside a template literal: mark cooked as `None`
                        // (allowed in tagged templates; rejected for untagged templates in parser).
                        cooked_invalid = true;
                        self.pos = esc_start;
                        self.line = saved_line;
                        self.col = saved_col;
                        if let Some(first) = self.peek() {
                            if first == 'u' {
                                self.advance();
                                if self.peek() == Some('{') {
                                    self.advance();
                                    while let Some(c) = self.peek() {
                                        if c == '`'
                                            || (c == '$' && self.peek_byte_at(1) == Some(b'{'))
                                        {
                                            break;
                                        }
                                        self.advance();
                                        if c == '}' {
                                            break;
                                        }
                                    }
                                } else {
                                    for _ in 0..4 {
                                        let Some(c) = self.peek() else {
                                            break;
                                        };
                                        if c == '`'
                                            || (c == '$' && self.peek_byte_at(1) == Some(b'{'))
                                        {
                                            break;
                                        }
                                        self.advance();
                                    }
                                }
                            } else if first == 'x' {
                                self.advance();
                                for _ in 0..2 {
                                    let Some(c) = self.peek() else {
                                        break;
                                    };
                                    if c == '`' || (c == '$' && self.peek_byte_at(1) == Some(b'{'))
                                    {
                                        break;
                                    }
                                    self.advance();
                                }
                            } else {
                                self.advance();
                            }
                        }
                    }
                }
                let esc_slice = &self.src[esc_start..self.pos];
                if esc_slice.contains('\r') {
                    let mut chars = esc_slice.chars().peekable();
                    while let Some(rc) = chars.next() {
                        if rc == '\r' {
                            if chars.peek() == Some(&'\n') {
                                chars.next();
                            }
                            r_buf.push('\n');
                        } else {
                            r_buf.push(rc);
                        }
                    }
                } else {
                    r_buf.push_str(esc_slice);
                }
            } else if b == b'\r' {
                let before = self.pos;
                let c_buf =
                    cooked_buf.get_or_insert_with(|| String::from(&self.src[start..before]));
                let r_buf = raw_buf.get_or_insert_with(|| String::from(&self.src[start..before]));
                self.advance();
                if self.peek_byte() == Some(b'\n') {
                    self.advance();
                }
                if let Some(buf) = cooked_u16.as_mut() {
                    buf.push(b'\n' as u16);
                } else {
                    c_buf.push('\n');
                }
                r_buf.push('\n');
            } else {
                let Some(ch) = self.advance() else {
                    break;
                };
                if let Some(buf) = cooked_u16.as_mut() {
                    let mut tmp = [0u16; 2];
                    buf.extend_from_slice(ch.encode_utf16(&mut tmp));
                } else if let Some(c_buf) = cooked_buf.as_mut() {
                    c_buf.push(ch);
                }
                if let Some(r_buf) = raw_buf.as_mut() {
                    r_buf.push(ch);
                }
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

    fn read_number_or_bigint(&mut self) -> EcmaResult<(TokenKind<'a>, bool)> {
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
            let val = crate::bigint::JsBigInt::parse_radix(&s, 10)
                .ok_or_else(|| EcmaError::SyntaxError(format!("Invalid BigInt literal: {s}n")))?;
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

    fn read_radix_number_or_bigint(&mut self, radix: u32) -> EcmaResult<TokenKind<'a>> {
        let (s, _) = self.read_digits_with_separators(radix)?;
        if self.peek() == Some('n') {
            self.advance();
            if matches!(self.peek(), Some(c) if is_ident_start(c) || c == '\\') {
                return Err(EcmaError::SyntaxError(
                    "Identifier directly after BigInt literal".into(),
                ));
            }
            let val = crate::bigint::JsBigInt::parse_radix(&s, radix).ok_or_else(|| {
                EcmaError::SyntaxError(format!("Invalid base-{radix} BigInt literal: {s}n"))
            })?;
            return Ok(TokenKind::BigInt(val));
        }
        if matches!(self.peek(), Some(c) if is_ident_start(c) || c == '\\') {
            return Err(EcmaError::SyntaxError(
                "Identifier directly after numeric literal".into(),
            ));
        }
        if s.is_empty() {
            return Err(EcmaError::SyntaxError(format!(
                "Invalid base-{radix} literal: {s}"
            )));
        }
        let val = match u64::from_str_radix(&s, radix) {
            Ok(v) => v as f64,
            Err(_) => radix_digits_to_f64(&s, radix),
        };
        Ok(TokenKind::Number(val))
    }

    fn read_ident_or_keyword(&mut self) -> EcmaResult<(TokenKind<'a>, bool)> {
        let start = self.pos;
        let mut owned: Option<String> = None;
        let mut has_escape = false;
        let mut first = true;
        while let Some(&b) = self.bytes.get(self.pos) {
            if b == b'\\' && self.peek_byte_at(1) == Some(b'u') {
                has_escape = true;
                let s = owned.get_or_insert_with(|| String::from(&self.src[start..self.pos]));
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
            } else if b < 0x80 {
                if b.is_ascii_alphanumeric() || b == b'_' || b == b'$' {
                    self.pos += 1;
                    self.col += 1;
                    if let Some(s) = owned.as_mut() {
                        s.push(b as char);
                    }
                } else {
                    break;
                }
            } else {
                let Some(c) = self.src[self.pos..].chars().next() else {
                    break;
                };
                if is_ident_part(c) {
                    self.pos += c.len_utf8();
                    self.col += 1;
                    if let Some(s) = owned.as_mut() {
                        s.push(c);
                    }
                } else {
                    break;
                }
            }
            first = false;
        }
        if has_escape {
            let s = owned.unwrap_or_default();
            if is_reserved_word(s.as_str())
                && !self.after_dot
                && !matches!(self.next_non_ws_char(), Some(':' | '('))
            {
                return Err(EcmaError::SyntaxError(format!(
                    "Keyword must not contain escaped characters: {s}"
                )));
            }
            return Ok((TokenKind::Ident(Cow::Owned(s)), true));
        }
        let slice = &self.src[start..self.pos];
        Ok((keyword_or_ident(slice), false))
    }

    fn read_punct_or_op(&mut self) -> EcmaResult<TokenKind<'a>> {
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

#[inline]
fn keyword_or_ident<'a>(slice: &'a str) -> TokenKind<'a> {
    match slice {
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
        _ => TokenKind::Ident(Cow::Borrowed(slice)),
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

const IDENT_CONTINUE_EXTRA: &[(u32, u32)] = &[
    (0x00B7, 0x00B7),
    (0x0300, 0x036F),
    (0x0387, 0x0387),
    (0x0483, 0x0487),
    (0x0591, 0x05BD),
    (0x05BF, 0x05BF),
    (0x05C1, 0x05C2),
    (0x05C4, 0x05C5),
    (0x05C7, 0x05C7),
    (0x0610, 0x061A),
    (0x064B, 0x065F),
    (0x0670, 0x0670),
    (0x06D6, 0x06DC),
    (0x06DF, 0x06E4),
    (0x06E7, 0x06E8),
    (0x06EA, 0x06ED),
    (0x0711, 0x0711),
    (0x0730, 0x074A),
    (0x07A6, 0x07B0),
    (0x07EB, 0x07F3),
    (0x07FD, 0x07FD),
    (0x0816, 0x0819),
    (0x081B, 0x0823),
    (0x0825, 0x0827),
    (0x0829, 0x082D),
    (0x0859, 0x085B),
    (0x0897, 0x089F),
    (0x08CA, 0x08E1),
    (0x08E3, 0x0903),
    (0x093A, 0x093C),
    (0x093E, 0x094F),
    (0x0951, 0x0957),
    (0x0962, 0x0963),
    (0x0981, 0x0983),
    (0x09BC, 0x09BC),
    (0x09BE, 0x09C4),
    (0x09C7, 0x09C8),
    (0x09CB, 0x09CD),
    (0x09D7, 0x09D7),
    (0x09E2, 0x09E3),
    (0x09FE, 0x09FE),
    (0x0A01, 0x0A03),
    (0x0A3C, 0x0A3C),
    (0x0A3E, 0x0A42),
    (0x0A47, 0x0A48),
    (0x0A4B, 0x0A4D),
    (0x0A51, 0x0A51),
    (0x0A70, 0x0A71),
    (0x0A75, 0x0A75),
    (0x0A81, 0x0A83),
    (0x0ABC, 0x0ABC),
    (0x0ABE, 0x0AC5),
    (0x0AC7, 0x0AC9),
    (0x0ACB, 0x0ACD),
    (0x0AE2, 0x0AE3),
    (0x0AFA, 0x0AFF),
    (0x0B01, 0x0B03),
    (0x0B3C, 0x0B3C),
    (0x0B3E, 0x0B44),
    (0x0B47, 0x0B48),
    (0x0B4B, 0x0B4D),
    (0x0B55, 0x0B57),
    (0x0B62, 0x0B63),
    (0x0B82, 0x0B82),
    (0x0BBE, 0x0BC2),
    (0x0BC6, 0x0BC8),
    (0x0BCA, 0x0BCD),
    (0x0BD7, 0x0BD7),
    (0x0C00, 0x0C04),
    (0x0C3C, 0x0C3C),
    (0x0C3E, 0x0C44),
    (0x0C46, 0x0C48),
    (0x0C4A, 0x0C4D),
    (0x0C55, 0x0C56),
    (0x0C62, 0x0C63),
    (0x0C81, 0x0C83),
    (0x0CBC, 0x0CBC),
    (0x0CBE, 0x0CC4),
    (0x0CC6, 0x0CC8),
    (0x0CCA, 0x0CCD),
    (0x0CD5, 0x0CD6),
    (0x0CE2, 0x0CE3),
    (0x0CF3, 0x0CF3),
    (0x0D00, 0x0D03),
    (0x0D3B, 0x0D3C),
    (0x0D3E, 0x0D44),
    (0x0D46, 0x0D48),
    (0x0D4A, 0x0D4D),
    (0x0D57, 0x0D57),
    (0x0D62, 0x0D63),
    (0x0D81, 0x0D83),
    (0x0DCA, 0x0DCA),
    (0x0DCF, 0x0DD4),
    (0x0DD6, 0x0DD6),
    (0x0DD8, 0x0DDF),
    (0x0DF2, 0x0DF3),
    (0x0E31, 0x0E31),
    (0x0E34, 0x0E3A),
    (0x0E47, 0x0E4E),
    (0x0EB1, 0x0EB1),
    (0x0EB4, 0x0EBC),
    (0x0EC8, 0x0ECE),
    (0x0F18, 0x0F19),
    (0x0F35, 0x0F35),
    (0x0F37, 0x0F37),
    (0x0F39, 0x0F39),
    (0x0F3E, 0x0F3F),
    (0x0F71, 0x0F84),
    (0x0F86, 0x0F87),
    (0x0F8D, 0x0F97),
    (0x0F99, 0x0FBC),
    (0x0FC6, 0x0FC6),
    (0x102B, 0x103E),
    (0x1056, 0x1059),
    (0x105E, 0x1060),
    (0x1062, 0x1064),
    (0x1067, 0x106D),
    (0x1071, 0x1074),
    (0x1082, 0x108D),
    (0x108F, 0x108F),
    (0x109A, 0x109D),
    (0x135D, 0x135F),
    (0x1369, 0x1371),
    (0x1712, 0x1715),
    (0x1732, 0x1734),
    (0x1752, 0x1753),
    (0x1772, 0x1773),
    (0x17B4, 0x17D3),
    (0x17DD, 0x17DD),
    (0x180B, 0x180D),
    (0x180F, 0x180F),
    (0x1885, 0x1886),
    (0x18A9, 0x18A9),
    (0x1920, 0x192B),
    (0x1930, 0x193B),
    (0x19DA, 0x19DA),
    (0x1A17, 0x1A1B),
    (0x1A55, 0x1A5E),
    (0x1A60, 0x1A7C),
    (0x1A7F, 0x1A7F),
    (0x1AB0, 0x1ABD),
    (0x1ABF, 0x1ADD),
    (0x1AE0, 0x1AEB),
    (0x1B00, 0x1B04),
    (0x1B34, 0x1B44),
    (0x1B6B, 0x1B73),
    (0x1B80, 0x1B82),
    (0x1BA1, 0x1BAD),
    (0x1BE6, 0x1BF3),
    (0x1C24, 0x1C37),
    (0x1CD0, 0x1CD2),
    (0x1CD4, 0x1CE8),
    (0x1CED, 0x1CED),
    (0x1CF4, 0x1CF4),
    (0x1CF7, 0x1CF9),
    (0x1DC0, 0x1DFF),
    (0x200C, 0x200D),
    (0x203F, 0x2040),
    (0x2054, 0x2054),
    (0x20D0, 0x20DC),
    (0x20E1, 0x20E1),
    (0x20E5, 0x20F0),
    (0x2CEF, 0x2CF1),
    (0x2D7F, 0x2D7F),
    (0x2DE0, 0x2DFF),
    (0x302A, 0x302F),
    (0x3099, 0x309A),
    (0x30FB, 0x30FB),
    (0xA66F, 0xA66F),
    (0xA674, 0xA67D),
    (0xA69E, 0xA69F),
    (0xA6F0, 0xA6F1),
    (0xA802, 0xA802),
    (0xA806, 0xA806),
    (0xA80B, 0xA80B),
    (0xA823, 0xA827),
    (0xA82C, 0xA82C),
    (0xA880, 0xA881),
    (0xA8B4, 0xA8C5),
    (0xA8E0, 0xA8F1),
    (0xA8FF, 0xA8FF),
    (0xA926, 0xA92D),
    (0xA947, 0xA953),
    (0xA980, 0xA983),
    (0xA9B3, 0xA9C0),
    (0xA9E5, 0xA9E5),
    (0xAA29, 0xAA36),
    (0xAA43, 0xAA43),
    (0xAA4C, 0xAA4D),
    (0xAA7B, 0xAA7D),
    (0xAAB0, 0xAAB0),
    (0xAAB2, 0xAAB4),
    (0xAAB7, 0xAAB8),
    (0xAABE, 0xAABF),
    (0xAAC1, 0xAAC1),
    (0xAAEB, 0xAAEF),
    (0xAAF5, 0xAAF6),
    (0xABE3, 0xABEA),
    (0xABEC, 0xABED),
    (0xFB1E, 0xFB1E),
    (0xFE00, 0xFE0F),
    (0xFE20, 0xFE2F),
    (0xFE33, 0xFE34),
    (0xFE4D, 0xFE4F),
    (0xFF3F, 0xFF3F),
    (0xFF65, 0xFF65),
    (0x101FD, 0x101FD),
    (0x102E0, 0x102E0),
    (0x10376, 0x1037A),
    (0x10A01, 0x10A03),
    (0x10A05, 0x10A06),
    (0x10A0C, 0x10A0F),
    (0x10A38, 0x10A3A),
    (0x10A3F, 0x10A3F),
    (0x10AE5, 0x10AE6),
    (0x10D24, 0x10D27),
    (0x10D40, 0x10D49),
    (0x10D69, 0x10D6D),
    (0x10EAB, 0x10EAC),
    (0x10EFA, 0x10EFF),
    (0x10F46, 0x10F50),
    (0x10F82, 0x10F85),
    (0x11000, 0x11002),
    (0x11038, 0x11046),
    (0x11070, 0x11070),
    (0x11073, 0x11074),
    (0x1107F, 0x11082),
    (0x110B0, 0x110BA),
    (0x110C2, 0x110C2),
    (0x11100, 0x11102),
    (0x11127, 0x11134),
    (0x11145, 0x11146),
    (0x11173, 0x11173),
    (0x11180, 0x11182),
    (0x111B3, 0x111C0),
    (0x111C9, 0x111CC),
    (0x111CE, 0x111CF),
    (0x1122C, 0x11237),
    (0x1123E, 0x1123E),
    (0x11241, 0x11241),
    (0x112DF, 0x112EA),
    (0x11300, 0x11303),
    (0x1133B, 0x1133C),
    (0x1133E, 0x11344),
    (0x11347, 0x11348),
    (0x1134B, 0x1134D),
    (0x11357, 0x11357),
    (0x11362, 0x11363),
    (0x11366, 0x1136C),
    (0x11370, 0x11374),
    (0x113B8, 0x113C0),
    (0x113C2, 0x113C2),
    (0x113C5, 0x113C5),
    (0x113C7, 0x113CA),
    (0x113CC, 0x113D0),
    (0x113D2, 0x113D2),
    (0x113E1, 0x113E2),
    (0x11435, 0x11446),
    (0x1145E, 0x1145E),
    (0x114B0, 0x114C3),
    (0x115AF, 0x115B5),
    (0x115B8, 0x115C0),
    (0x115DC, 0x115DD),
    (0x11630, 0x11640),
    (0x116AB, 0x116B7),
    (0x116D0, 0x116E3),
    (0x1171D, 0x1172B),
    (0x1182C, 0x1183A),
    (0x11930, 0x11935),
    (0x11937, 0x11938),
    (0x1193B, 0x1193E),
    (0x11940, 0x11940),
    (0x11942, 0x11943),
    (0x119D1, 0x119D7),
    (0x119DA, 0x119E0),
    (0x119E4, 0x119E4),
    (0x11A01, 0x11A0A),
    (0x11A33, 0x11A39),
    (0x11A3B, 0x11A3E),
    (0x11A47, 0x11A47),
    (0x11A51, 0x11A5B),
    (0x11A8A, 0x11A99),
    (0x11B60, 0x11B67),
    (0x11BF0, 0x11BF9),
    (0x11C2F, 0x11C36),
    (0x11C38, 0x11C3F),
    (0x11C92, 0x11CA7),
    (0x11CA9, 0x11CB6),
    (0x11D31, 0x11D36),
    (0x11D3A, 0x11D3A),
    (0x11D3C, 0x11D3D),
    (0x11D3F, 0x11D45),
    (0x11D47, 0x11D47),
    (0x11D8A, 0x11D8E),
    (0x11D90, 0x11D91),
    (0x11D93, 0x11D97),
    (0x11DE0, 0x11DE9),
    (0x11EF3, 0x11EF6),
    (0x11F00, 0x11F01),
    (0x11F03, 0x11F03),
    (0x11F34, 0x11F3A),
    (0x11F3E, 0x11F42),
    (0x11F5A, 0x11F5A),
    (0x13440, 0x13440),
    (0x13447, 0x13455),
    (0x1611E, 0x16139),
    (0x16AF0, 0x16AF4),
    (0x16B30, 0x16B36),
    (0x16D70, 0x16D79),
    (0x16F4F, 0x16F4F),
    (0x16F51, 0x16F87),
    (0x16F8F, 0x16F92),
    (0x16FE4, 0x16FE4),
    (0x16FF0, 0x16FF1),
    (0x1BC9D, 0x1BC9E),
    (0x1CCF0, 0x1CCF9),
    (0x1CF00, 0x1CF2D),
    (0x1CF30, 0x1CF46),
    (0x1D165, 0x1D169),
    (0x1D16D, 0x1D172),
    (0x1D17B, 0x1D182),
    (0x1D185, 0x1D18B),
    (0x1D1AA, 0x1D1AD),
    (0x1D242, 0x1D244),
    (0x1DA00, 0x1DA36),
    (0x1DA3B, 0x1DA6C),
    (0x1DA75, 0x1DA75),
    (0x1DA84, 0x1DA84),
    (0x1DA9B, 0x1DA9F),
    (0x1DAA1, 0x1DAAF),
    (0x1E000, 0x1E006),
    (0x1E008, 0x1E018),
    (0x1E01B, 0x1E021),
    (0x1E023, 0x1E024),
    (0x1E026, 0x1E02A),
    (0x1E08F, 0x1E08F),
    (0x1E130, 0x1E136),
    (0x1E2AE, 0x1E2AE),
    (0x1E2EC, 0x1E2EF),
    (0x1E4EC, 0x1E4EF),
    (0x1E5EE, 0x1E5EF),
    (0x1E5F1, 0x1E5FA),
    (0x1E6E3, 0x1E6E3),
    (0x1E6E6, 0x1E6E6),
    (0x1E6EE, 0x1E6EF),
    (0x1E6F5, 0x1E6F5),
    (0x1E8D0, 0x1E8D6),
    (0x1E944, 0x1E94A),
    (0xE0100, 0xE01EF),
];

fn is_ident_start(ch: char) -> bool {
    if ch.is_ascii() {
        return ch.is_ascii_alphabetic() || ch == '_' || ch == '$';
    }
    if ch == '\u{2E2F}' {
        return false;
    }
    ch.is_alphabetic()
        || matches!(
            ch,
            '\u{1885}' | '\u{1886}' | '\u{2118}' | '\u{212E}' | '\u{309B}' | '\u{309C}'
        )
}

/// ECMAScript `WhiteSpace` and `LineTerminator` code points (excludes U+0085 NEL and U+180E).
#[inline]
pub(crate) fn is_js_whitespace(ch: char) -> bool {
    matches!(
        ch,
        '\t' | '\n'
            | '\x0B'
            | '\x0C'
            | '\r'
            | ' '
            | '\u{00A0}'
            | '\u{FEFF}'
            | '\u{1680}'
            | '\u{2000}'
            ..='\u{200A}' | '\u{2028}' | '\u{2029}' | '\u{202F}' | '\u{205F}' | '\u{3000}'
    )
}

fn is_ident_part(ch: char) -> bool {
    if ch.is_ascii() {
        return ch.is_ascii_alphanumeric() || ch == '_' || ch == '$';
    }
    if ch == '\u{2E2F}' {
        return false;
    }
    if is_ident_start(ch) || ch.is_alphanumeric() {
        return true;
    }
    let cp = ch as u32;
    IDENT_CONTINUE_EXTRA
        .binary_search_by(|&(start, end)| {
            if cp < start {
                std::cmp::Ordering::Greater
            } else if cp > end {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

fn token_allows_regex(kind: &TokenKind<'_>) -> bool {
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

/// Converts a non-empty string of valid base-`radix` ASCII digits (`radix` in `{2, 8, 16}`)
/// to `f64` using IEEE-754 round-to-nearest ties-to-even.
pub(crate) fn radix_digits_to_f64(digits: &str, radix: u32) -> f64 {
    let trimmed = digits.trim_start_matches('0');
    let Some((&first, rest)) = trimmed.as_bytes().split_first() else {
        return 0.0;
    };
    let bits_per_digit = radix.trailing_zeros();
    let decode = |b: u8| -> Option<u32> {
        let d = match b {
            b'0'..=b'9' => b - b'0',
            b'a'..=b'f' => b - b'a' + 10,
            b'A'..=b'F' => b - b'A' + 10,
            _ => return None,
        };
        let d = u32::from(d);
        (d < radix).then_some(d)
    };
    let Some(d0) = decode(first) else {
        return f64::NAN;
    };
    let d0_bits = 32 - d0.leading_zeros();
    let bit_len = u64::from(d0_bits)
        .saturating_add((rest.len() as u64).saturating_mul(u64::from(bits_per_digit)));
    if bit_len > 1024 {
        return f64::INFINITY;
    }

    let mut sig = 0u64;
    let mut filled = 0u64;
    let mut round_bit = false;
    let mut sticky = false;
    let mut push_bit = |bit: u64| {
        if filled < 53 {
            sig = (sig << 1) | bit;
        } else if filled == 53 {
            round_bit = bit != 0;
        } else if bit != 0 {
            sticky = true;
        }
        filled += 1;
    };

    for i in (0..d0_bits).rev() {
        push_bit(u64::from((d0 >> i) & 1));
    }
    for &b in rest {
        let Some(d) = decode(b) else {
            return f64::NAN;
        };
        for i in (0..bits_per_digit).rev() {
            push_bit(u64::from((d >> i) & 1));
        }
    }

    if filled <= 53 {
        return sig as f64;
    }
    let mut exp = (filled as i32) - 1;
    if round_bit && (sticky || (sig & 1) != 0) {
        sig += 1;
        if sig == (1u64 << 53) {
            sig >>= 1;
            exp += 1;
        }
    }
    if exp > 1023 {
        return f64::INFINITY;
    }
    f64::from_bits((((exp + 1023) as u64) << 52) | (sig & ((1u64 << 52) - 1)))
}
