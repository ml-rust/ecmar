//! Fast paths for unmodified `RegExp` objects.
//!
//! A regex qualifies when it has no own properties, no custom prototype, and
//! `RegExp.prototype` still holds every value it held after installation. The
//! algorithms then run on byte spans and create no match objects. Every guard is
//! evaluated after argument coercion and before the first side effect.

use std::sync::Arc;

use crate::builtins::ceil_char_boundary;
use crate::builtins::date_symbol_regex::{
    MAX_INPUT_BYTES, captures_from_offset, encode_str_to_pua_if_astral, find_from_offset,
    get_regexp_last_index, pattern_has_surrogate_escape, set_regexp_last_index,
    set_regexp_last_index_strict, sticky_anchored, utf16_unit_to_pua_char,
};
use crate::builtins::string::{alloc_substring, byte_to_utf16_offset, utf16_offset_to_byte_ceil};
use crate::error::{EcmaError, EcmaResult};
use crate::heap::{NamedGroups, RegExpInfo, SharedCompiledRegex};
use crate::property::{AccessorPair, PropertyAttributes, PropertyDescriptor};
use crate::shape::ShapeId;
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::{Vm, lookup_regexp_results_cache_slice};

type Span = Option<(usize, usize)>;

#[inline]
fn is_ascii_js_ws(b: u8) -> bool {
    matches!(b, b'\t' | 0x0B | 0x0C | b'\r' | b' ' | b'\n')
}

#[inline]
fn is_js_ws(ch: char) -> bool {
    if ch.is_ascii() {
        is_ascii_js_ws(ch as u8)
    } else {
        matches!(
            ch,
            '\u{00A0}' | '\u{1680}' | '\u{2000}'
                ..='\u{200A}'
                    | '\u{2028}'
                    | '\u{2029}'
                    | '\u{202F}'
                    | '\u{205F}'
                    | '\u{3000}'
                    | '\u{FEFF}'
        )
    }
}

#[inline]
fn ascii_bitmap_set(bits: &mut [u64; 2], b: u8, ignore_case: bool) {
    bits[(b >> 6) as usize] |= 1u64 << (b & 63);
    if ignore_case {
        if b.is_ascii_uppercase() {
            let l = b.to_ascii_lowercase();
            bits[(l >> 6) as usize] |= 1u64 << (l & 63);
        } else if b.is_ascii_lowercase() {
            let u = b.to_ascii_uppercase();
            bits[(u >> 6) as usize] |= 1u64 << (u & 63);
        }
    }
}

#[inline]
fn ascii_bitmap_contains(bits: &[u64; 2], b: u8) -> bool {
    (bits[(b >> 6) as usize] & (1u64 << (b & 63))) != 0
}

/// A character class predicate for anchored fast-path matching.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum FastClass {
    /// Exact ECMA-262 WhiteSpace | LineTerminator (`\s`).
    JsWhitespace,
    /// Positive ASCII-only character bitmap (bytes `< 0x80`).
    Ascii(Box<[u64; 2]>),
}

impl FastClass {
    fn ascii_digits() -> Self {
        let mut bits = [0u64; 2];
        for b in b'0'..=b'9' {
            ascii_bitmap_set(&mut bits, b, false);
        }
        Self::Ascii(Box::new(bits))
    }

    fn ascii_word() -> Self {
        let mut bits = [0u64; 2];
        for b in b'0'..=b'9' {
            ascii_bitmap_set(&mut bits, b, false);
        }
        for b in b'A'..=b'Z' {
            ascii_bitmap_set(&mut bits, b, false);
        }
        for b in b'a'..=b'z' {
            ascii_bitmap_set(&mut bits, b, false);
        }
        ascii_bitmap_set(&mut bits, b'_', false);
        Self::Ascii(Box::new(bits))
    }

    #[inline]
    fn scan_forward(&self, s: &str, pos: usize) -> usize {
        let bytes = s.as_bytes();
        let mut i = pos;
        match self {
            Self::JsWhitespace => {
                while i < bytes.len() {
                    let b = bytes[i];
                    if b < 0x80 {
                        if is_ascii_js_ws(b) {
                            i += 1;
                        } else {
                            break;
                        }
                    } else {
                        match s[i..].chars().next() {
                            Some(ch) if is_js_ws(ch) => i += ch.len_utf8(),
                            _ => break,
                        }
                    }
                }
            }
            Self::Ascii(bits) => {
                while i < bytes.len() {
                    let b = bytes[i];
                    if b < 0x80 && ascii_bitmap_contains(bits, b) {
                        i += 1;
                    } else {
                        break;
                    }
                }
            }
        }
        i
    }

    #[inline]
    fn scan_backward(&self, s: &str, min_pos: usize, end: usize) -> usize {
        let bytes = s.as_bytes();
        let mut i = end;
        match self {
            Self::JsWhitespace => {
                while i > min_pos {
                    let b = bytes[i - 1];
                    if b < 0x80 {
                        if is_ascii_js_ws(b) {
                            i -= 1;
                        } else {
                            break;
                        }
                    } else {
                        match s[min_pos..i].chars().next_back() {
                            Some(ch) if is_js_ws(ch) => i -= ch.len_utf8(),
                            _ => break,
                        }
                    }
                }
            }
            Self::Ascii(bits) => {
                while i > min_pos {
                    let b = bytes[i - 1];
                    if b < 0x80 && ascii_bitmap_contains(bits, b) {
                        i -= 1;
                    } else {
                        break;
                    }
                }
            }
        }
        i
    }
}

/// Outcome of attempting to execute a [`FastMatcher`].
pub(crate) enum FastMatch {
    /// Match found; spans have been appended.
    Matched,
    /// Guaranteed no match; nothing appended.
    NoMatch,
    /// Rare edge case; caller must fall back to the compiled `regexr` engine.
    Fallback,
}

/// Specialized matcher for common patterns that `regexr` would otherwise route
/// to `PikeVm` and scan from every byte offset.
#[derive(Debug, Clone)]
pub(crate) enum FastMatcher {
    /// `^<class>(+|*)|<class>(+|*)$` (non-multiline, non-sticky, non-unicode-sets).
    StartAltEnd {
        start_class: FastClass,
        start_min: usize,
        end_class: FastClass,
        end_min: usize,
    },
    /// `^<class>+|((?:^|[^\\])(?:\\.)*)<class>+$` (non-multiline, non-sticky,
    /// non-dotAll, non-unicode-sets). Fast-paths leading match and O(1)
    /// trailing non-match rejection; falls back to `regexr` when the last byte
    /// is in `<class>`.
    StartAltEscapedEnd { class: FastClass },
    /// `<class>(+|*)$` (non-multiline, non-sticky, non-unicode-sets).
    EndAnchored { class: FastClass, min: usize },
    /// Top-level alternation of 1..=16 pure ASCII literal branches, optionally
    /// start-anchored (`^`).
    LiteralAlt {
        branches: Vec<Box<[u8]>>,
        first_bytes: Box<[u64; 2]>,
        first_list: [u8; 4],
        first_list_len: u8,
        start_anchored: bool,
        ignore_case: bool,
    },
    /// Single positive ASCII character class `[...]` (no captures).
    AsciiCharClass { bits: Box<[u64; 2]> },
    /// `<ascii_byte>(<ascii_class>)` with one capture group.
    AsciiBytePlusClassCapture {
        prefix: u8,
        class: Box<[u64; 2]>,
        ignore_case: bool,
    },
    /// `^<CodepointClass>+$` (non-multiline, non-sticky, `u`/`v` mode) matched directly by
    /// scalar-value range lookup without compiling a huge UTF-8 DFA.
    AnchoredCodepointClassPlus {
        ranges: Arc<[(u32, u32)]>,
        negated: bool,
    },
}

fn parse_quant(bytes: &[u8], pos: usize) -> Option<(usize, usize)> {
    let min = match bytes.get(pos)? {
        b'+' => 1,
        b'*' => 0,
        _ => return None,
    };
    // Reject lazy quantifiers (`+?`, `*?`).
    if bytes.get(pos + 1) == Some(&b'?') {
        return None;
    }
    Some((min, pos + 1))
}

fn parse_hex_digit(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[inline]
fn bytes_eq_ascii(a: u8, b: u8, ignore_case: bool) -> bool {
    a == b || (ignore_case && a.eq_ignore_ascii_case(&b))
}

#[inline]
fn starts_with_ascii(haystack: &[u8], pos: usize, needle: &[u8], ignore_case: bool) -> bool {
    let end = match pos.checked_add(needle.len()) {
        Some(end) if end <= haystack.len() => end,
        _ => return false,
    };
    let slice = &haystack[pos..end];
    if !ignore_case {
        slice == needle
    } else {
        slice.eq_ignore_ascii_case(needle)
    }
}

fn parse_class_escape_char(bytes: &[u8], pos: usize) -> Option<(char, usize)> {
    let esc = *bytes.get(pos + 1)?;
    match esc {
        b't' => Some(('\t', pos + 2)),
        b'n' => Some(('\n', pos + 2)),
        b'r' => Some(('\r', pos + 2)),
        b'f' => Some(('\x0C', pos + 2)),
        b'v' => Some(('\x0B', pos + 2)),
        b'x' => {
            let hi = parse_hex_digit(*bytes.get(pos + 2)?)?;
            let lo = parse_hex_digit(*bytes.get(pos + 3)?)?;
            let val = (hi << 4) | lo;
            char::from_u32(u32::from(val)).map(|ch| (ch, pos + 4))
        }
        b'u' => {
            let h0 = parse_hex_digit(*bytes.get(pos + 2)?)?;
            let h1 = parse_hex_digit(*bytes.get(pos + 3)?)?;
            let h2 = parse_hex_digit(*bytes.get(pos + 4)?)?;
            let h3 = parse_hex_digit(*bytes.get(pos + 5)?)?;
            let val =
                (u32::from(h0) << 12) | (u32::from(h1) << 8) | (u32::from(h2) << 4) | u32::from(h3);
            char::from_u32(val).map(|ch| (ch, pos + 6))
        }
        b'\\' | b'-' | b']' | b'[' | b'^' | b'.' | b'*' | b'+' | b'?' | b'(' | b')' | b'{'
        | b'}' | b'|' | b'/' | b'$' => Some((esc as char, pos + 2)),
        _ => None,
    }
}

fn parse_class_escape_byte(bytes: &[u8], pos: usize) -> Option<(u8, usize)> {
    let (ch, next) = parse_class_escape_char(bytes, pos)?;
    u8::try_from(ch)
        .ok()
        .filter(|&b| b < 0x80)
        .map(|b| (b, next))
}

fn parse_bracket_class(source: &str, pos: usize, ignore_case: bool) -> Option<(FastClass, usize)> {
    let bytes = source.as_bytes();
    if bytes.get(pos) != Some(&b'[') {
        return None;
    }
    let mut p = pos + 1;
    if bytes.get(p) == Some(&b'^') {
        return None;
    }
    // Fast case: `[\s]` alone.
    if bytes.get(p..p + 3) == Some(b"\\s]") {
        return Some((FastClass::JsWhitespace, p + 3));
    }
    let mut bits = [0u64; 2];
    let mut any = false;
    let mut has_s = false;
    let mut all_ws = true;
    while let Some(&b) = bytes.get(p) {
        if b == b']' {
            if has_s {
                return all_ws.then_some((FastClass::JsWhitespace, p + 1));
            }
            return any.then_some((FastClass::Ascii(Box::new(bits)), p + 1));
        }
        if b == b'\\' {
            match bytes.get(p + 1)? {
                b's' => {
                    has_s = true;
                    any = true;
                    p += 2;
                    continue;
                }
                b'd' => {
                    if has_s {
                        return None;
                    }
                    all_ws = false;
                    for d in b'0'..=b'9' {
                        ascii_bitmap_set(&mut bits, d, false);
                    }
                    any = true;
                    p += 2;
                    continue;
                }
                b'w' => {
                    if has_s {
                        return None;
                    }
                    all_ws = false;
                    for d in b'0'..=b'9' {
                        ascii_bitmap_set(&mut bits, d, false);
                    }
                    for c in b'A'..=b'Z' {
                        ascii_bitmap_set(&mut bits, c, false);
                    }
                    for c in b'a'..=b'z' {
                        ascii_bitmap_set(&mut bits, c, false);
                    }
                    ascii_bitmap_set(&mut bits, b'_', false);
                    any = true;
                    p += 2;
                    continue;
                }
                _ => {}
            }
        }
        if b == b'[' {
            return None;
        }
        let (lo_ch, after_lo) = if b == b'\\' {
            parse_class_escape_char(bytes, p)?
        } else if b < 0x80 {
            (b as char, p + 1)
        } else {
            let ch = source[p..].chars().next()?;
            (ch, p + ch.len_utf8())
        };
        if bytes.get(after_lo) == Some(&b'-') && bytes.get(after_lo + 1).is_some_and(|&n| n != b']')
        {
            if has_s {
                return None;
            }
            all_ws = false;
            let lo = u8::try_from(lo_ch).ok().filter(|&v| v < 0x80)?;
            let rb = bytes[after_lo + 1];
            let (hi, after_hi) = if rb == b'\\' {
                parse_class_escape_byte(bytes, after_lo + 1)?
            } else if rb < 0x80 && rb != b'[' {
                (rb, after_lo + 2)
            } else {
                return None;
            };
            if lo > hi {
                return None;
            }
            for c in lo..=hi {
                ascii_bitmap_set(&mut bits, c, ignore_case);
            }
            any = true;
            p = after_hi;
        } else if is_js_ws(lo_ch) {
            if let Ok(lo) = u8::try_from(lo_ch)
                && lo < 0x80
            {
                ascii_bitmap_set(&mut bits, lo, ignore_case);
            } else if !has_s {
                return None;
            }
            any = true;
            p = after_lo;
        } else {
            if has_s {
                return None;
            }
            all_ws = false;
            let lo = u8::try_from(lo_ch).ok().filter(|&v| v < 0x80)?;
            ascii_bitmap_set(&mut bits, lo, ignore_case);
            any = true;
            p = after_lo;
        }
    }
    None
}

fn parse_fast_class(source: &str, pos: usize, ignore_case: bool) -> Option<(FastClass, usize)> {
    let bytes = source.as_bytes();
    match *bytes.get(pos)? {
        b'\\' => match *bytes.get(pos + 1)? {
            b's' => Some((FastClass::JsWhitespace, pos + 2)),
            b'd' => Some((FastClass::ascii_digits(), pos + 2)),
            b'w' => Some((FastClass::ascii_word(), pos + 2)),
            _ => {
                let (b, next) = parse_class_escape_byte(bytes, pos)?;
                let mut bits = [0u64; 2];
                ascii_bitmap_set(&mut bits, b, ignore_case);
                Some((FastClass::Ascii(Box::new(bits)), next))
            }
        },
        b'[' => parse_bracket_class(source, pos, ignore_case),
        b if is_plain_ascii_literal_byte(b) => {
            let mut bits = [0u64; 2];
            ascii_bitmap_set(&mut bits, b, ignore_case);
            Some((FastClass::Ascii(Box::new(bits)), pos + 1))
        }
        _ => None,
    }
}

#[inline]
fn is_plain_ascii_literal_byte(b: u8) -> bool {
    b < 0x80
        && !matches!(
            b,
            b'^' | b'$'
                | b'.'
                | b'*'
                | b'+'
                | b'?'
                | b'('
                | b')'
                | b'['
                | b']'
                | b'{'
                | b'}'
                | b'|'
                | b'\\'
        )
}

fn parse_literal_alt(source: &str, ignore_case: bool, multiline: bool) -> Option<FastMatcher> {
    let bytes = source.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let mut branches = Vec::new();
    let mut anchored: Option<bool> = None;
    let mut first_bytes = [0u64; 2];
    for part in bytes.split(|&b| b == b'|') {
        if branches.len() >= 16 {
            return None;
        }
        let (is_anchored, lit) = match part.strip_prefix(b"^") {
            Some(rest) => {
                if multiline {
                    return None;
                }
                (true, rest)
            }
            None => (false, part),
        };
        if let Some(prev) = anchored
            && prev != is_anchored
        {
            return None;
        }
        anchored = Some(is_anchored);
        if lit.is_empty() || !lit.iter().all(|&b| is_plain_ascii_literal_byte(b)) {
            return None;
        }
        ascii_bitmap_set(&mut first_bytes, lit[0], ignore_case);
        branches.push(lit.to_vec().into_boxed_slice());
    }
    let start_anchored = anchored?;
    if branches.is_empty() {
        return None;
    }
    let mut first_list = [0u8; 4];
    let mut first_list_len = 0u8;
    for b in 0u8..128 {
        if ascii_bitmap_contains(&first_bytes, b) {
            if (first_list_len as usize) < first_list.len() {
                first_list[first_list_len as usize] = b;
            }
            first_list_len = first_list_len.saturating_add(1);
        }
    }
    Some(FastMatcher::LiteralAlt {
        branches,
        first_bytes: Box::new(first_bytes),
        first_list,
        first_list_len,
        start_anchored,
        ignore_case,
    })
}

fn parse_ascii_byte_plus_class_capture(source: &str, ignore_case: bool) -> Option<FastMatcher> {
    let bytes = source.as_bytes();
    let (prefix, after_prefix) = match *bytes.first()? {
        b'\\' => parse_class_escape_byte(bytes, 0)?,
        b if is_plain_ascii_literal_byte(b) => (b, 1),
        _ => return None,
    };
    if bytes.get(after_prefix) != Some(&b'(') {
        return None;
    }
    let (class, after_class) = parse_bracket_class(source, after_prefix + 1, ignore_case)?;
    let FastClass::Ascii(bits) = class else {
        return None;
    };
    if bytes.get(after_class) == Some(&b')') && after_class + 1 == bytes.len() {
        Some(FastMatcher::AsciiBytePlusClassCapture {
            prefix,
            class: bits,
            ignore_case,
        })
    } else {
        None
    }
}

const ESCAPED_END_PREFIX: &[u8] = b"((?:^|[^\\\\])(?:\\\\.)*)";

const DIGIT_RANGES: &[(u32, u32)] = &[(0x0030, 0x0039)];
const WORD_RANGES: &[(u32, u32)] = &[
    (0x0030, 0x0039),
    (0x0041, 0x005A),
    (0x005F, 0x005F),
    (0x0061, 0x007A),
];
const JS_WS_RANGES: &[(u32, u32)] = &[
    (0x0009, 0x000D),
    (0x0020, 0x0020),
    (0x00A0, 0x00A0),
    (0x1680, 0x1680),
    (0x2000, 0x200A),
    (0x2028, 0x2029),
    (0x202F, 0x202F),
    (0x205F, 0x205F),
    (0x3000, 0x3000),
    (0xFEFF, 0xFEFF),
];

/// Matches `^\d+$`, `^\D+$`, `^\w+$`, `^\W+$`, `^\s+$`, `^\S+$`.
/// All three classes contain only BMP non-surrogate code points, so per-code-unit
/// matching (non-`u`/`v`) and per-code-point matching (`u`/`v`) agree on every UTF-16 input.
fn parse_anchored_shorthand_plus(source: &str) -> Option<(&'static [(u32, u32)], bool)> {
    match source {
        r"^\d+$" => Some((DIGIT_RANGES, false)),
        r"^\D+$" => Some((DIGIT_RANGES, true)),
        r"^\w+$" => Some((WORD_RANGES, false)),
        r"^\W+$" => Some((WORD_RANGES, true)),
        r"^\s+$" => Some((JS_WS_RANGES, false)),
        r"^\S+$" => Some((JS_WS_RANGES, true)),
        _ => None,
    }
}

impl FastMatcher {
    /// Compiles a specialized matcher if `source` and flags match a supported shape.
    pub(crate) fn compile(
        source: &str,
        ignore_case: bool,
        multiline: bool,
        dot_all: bool,
        sticky: bool,
        unicode: bool,
        unicode_sets: bool,
    ) -> Option<Self> {
        if !ignore_case
            && !multiline
            && !sticky
            && let Some((ranges, negated)) = parse_anchored_shorthand_plus(source)
        {
            return Some(Self::AnchoredCodepointClassPlus {
                ranges: Arc::from(ranges),
                negated,
            });
        }
        // In unicode mode with `i`, non-ASCII characters (`ſ`, `K`) fold to ASCII.
        if unicode_sets || (ignore_case && unicode) {
            return None;
        }
        let bytes = source.as_bytes();
        if !multiline && !sticky {
            if bytes.first() == Some(&b'^') {
                if let Some((start_class, p)) = parse_fast_class(source, 1, ignore_case)
                    && let Some((start_min, p)) = parse_quant(bytes, p)
                    && bytes.get(p) == Some(&b'|')
                {
                    let alt_pos = p + 1;
                    if let Some((end_class, p)) = parse_fast_class(source, alt_pos, ignore_case)
                        && let Some((end_min, p)) = parse_quant(bytes, p)
                        && p + 1 == bytes.len()
                        && bytes[p] == b'$'
                    {
                        return Some(Self::StartAltEnd {
                            start_class,
                            start_min,
                            end_class,
                            end_min,
                        });
                    }
                    if !dot_all
                        && start_min == 1
                        && bytes.get(alt_pos..alt_pos + ESCAPED_END_PREFIX.len())
                            == Some(ESCAPED_END_PREFIX)
                        && let Some((end_class, p)) = parse_fast_class(
                            source,
                            alt_pos + ESCAPED_END_PREFIX.len(),
                            ignore_case,
                        )
                        && let Some((end_min, p)) = parse_quant(bytes, p)
                        && end_min == 1
                        && p + 1 == bytes.len()
                        && bytes[p] == b'$'
                        && start_class == end_class
                    {
                        return Some(Self::StartAltEscapedEnd { class: start_class });
                    }
                }
            } else if let Some((class, p)) = parse_fast_class(source, 0, ignore_case)
                && let Some((min, p)) = parse_quant(bytes, p)
                && p + 1 == bytes.len()
                && bytes[p] == b'$'
            {
                return Some(Self::EndAnchored { class, min });
            }
        }
        if let Some((FastClass::Ascii(bits), end)) = parse_bracket_class(source, 0, ignore_case)
            && end == bytes.len()
        {
            return Some(Self::AsciiCharClass { bits });
        }
        if let Some(m) = parse_ascii_byte_plus_class_capture(source, ignore_case) {
            return Some(m);
        }
        parse_literal_alt(source, ignore_case, multiline)
    }

    /// Builds a specialized matcher directly from a Unicode JS pattern and its parsed AST.
    /// Ranges cover the full ECMAScript code-point space `0..=0x10FFFF`, including surrogates
    /// `0xD800..=0xDFFF`.
    pub(crate) fn from_ast(
        source: &str,
        ast: &regexr::parser::Ast,
        ignore_case: bool,
        multiline: bool,
        sticky: bool,
        unicode: bool,
    ) -> Option<Self> {
        use regexr::parser::{Anchor, Expr, GroupKind};
        if ignore_case || multiline || sticky || !unicode {
            return None;
        }
        if let Some((ranges, negated)) = parse_anchored_unicode_class_plus(source) {
            return Some(Self::AnchoredCodepointClassPlus {
                ranges: Arc::from(ranges),
                negated,
            });
        }
        let inner_src = source.strip_prefix('^')?.strip_suffix("+$")?;
        let is_negated_prop = inner_src.starts_with(r"\P{");
        let want_surrogates = if let Some(prop) = inner_src
            .strip_prefix(r"\p{")
            .or_else(|| inner_src.strip_prefix(r"\P{"))
            .and_then(|s| s.strip_suffix('}'))
        {
            let matches = unicode_prop_matches_surrogates(prop);
            Some(if is_negated_prop { !matches } else { matches })
        } else if matches!(inner_src, r"\s" | r"\S" | r"\d" | r"\D" | r"\w" | r"\W") {
            None
        } else {
            return None;
        };
        let mut expr = &ast.expr;
        while let Expr::Group(g) = expr {
            match g.kind {
                GroupKind::NonCapturing => expr = &g.expr,
                GroupKind::Flagged(f) if !f.case_insensitive && !f.multi_line => expr = &g.expr,
                _ => return None,
            }
        }
        let Expr::Concat(parts) = expr else {
            return None;
        };
        let [
            Expr::Anchor(Anchor::StartOfString | Anchor::StartOfInput),
            Expr::Repeat(rep),
            Expr::Anchor(Anchor::EndOfString | Anchor::EndOfInput),
        ] = parts.as_slice()
        else {
            return None;
        };
        if rep.min != 1 || rep.max.is_some() || !rep.greedy {
            return None;
        }
        let mut inner = &rep.expr;
        while let Expr::Group(g) = inner {
            if matches!(g.kind, GroupKind::NonCapturing) {
                inner = &g.expr;
            } else {
                return None;
            }
        }
        let (mut raw, negated): (Vec<(u32, u32)>, bool) = match inner {
            Expr::Class(cls) => (
                cls.ranges
                    .iter()
                    .map(|r| (r.start as u32, r.end as u32))
                    .collect(),
                cls.negated,
            ),
            _ => {
                use regexr::hir::HirExpr;
                let hir = regexr::hir::translate_with_limit(ast, 1024 * 1024).ok()?;
                let HirExpr::Concat(hparts) = &hir.expr else {
                    return None;
                };
                let [_, HirExpr::Repeat(hrep), _] = hparts.as_slice() else {
                    return None;
                };
                let HirExpr::UnicodeCpClass(hcls) = &hrep.expr else {
                    return None;
                };
                (hcls.ranges.to_vec(), hcls.negated)
            }
        };
        let toggle_surrogates = want_surrogates.is_some_and(|want| want != negated);
        if raw.is_empty() && !toggle_surrogates {
            return None;
        }
        if toggle_surrogates {
            raw.push((0xD800, 0xDFFF));
        }
        let merged = merge_u32_ranges(raw);
        Some(Self::AnchoredCodepointClassPlus {
            ranges: Arc::from(merged),
            negated,
        })
    }

    #[inline]
    pub(crate) fn match_into(
        &self,
        input: &str,
        start: usize,
        sticky: bool,
        captures: bool,
        spans: &mut Vec<Span>,
    ) -> FastMatch {
        let len = input.len();
        if start > len {
            return FastMatch::NoMatch;
        }
        match self {
            Self::StartAltEnd {
                start_class,
                start_min,
                end_class,
                end_min,
            } => {
                if start == 0 {
                    let end = start_class.scan_forward(input, 0);
                    if *start_min == 0 || end > 0 {
                        spans.push(Some((0, end)));
                        return FastMatch::Matched;
                    }
                }
                if *end_min > 0 && start >= len {
                    return FastMatch::NoMatch;
                }
                let tail_start = end_class.scan_backward(input, start, len);
                if *end_min == 0 || tail_start < len {
                    spans.push(Some((tail_start, len)));
                    FastMatch::Matched
                } else {
                    FastMatch::NoMatch
                }
            }
            Self::StartAltEscapedEnd { class } => {
                if start == 0 {
                    let end = class.scan_forward(input, 0);
                    if end > 0 {
                        spans.push(Some((0, end)));
                        if captures {
                            spans.push(None);
                        }
                        return FastMatch::Matched;
                    }
                }
                if start >= len || class.scan_backward(input, start, len) == len {
                    FastMatch::NoMatch
                } else {
                    FastMatch::Fallback
                }
            }
            Self::EndAnchored { class, min } => {
                if *min > 0 && start >= len {
                    return FastMatch::NoMatch;
                }
                let tail_start = class.scan_backward(input, start, len);
                if *min == 0 || tail_start < len {
                    spans.push(Some((tail_start, len)));
                    FastMatch::Matched
                } else {
                    FastMatch::NoMatch
                }
            }
            Self::LiteralAlt {
                branches,
                first_bytes,
                first_list,
                first_list_len,
                start_anchored,
                ignore_case,
            } => {
                let bytes = input.as_bytes();
                if *start_anchored {
                    if start != 0 {
                        return FastMatch::NoMatch;
                    }
                    for branch in branches {
                        if starts_with_ascii(bytes, 0, branch, *ignore_case) {
                            spans.push(Some((0, branch.len())));
                            return FastMatch::Matched;
                        }
                    }
                    return FastMatch::NoMatch;
                }
                if sticky {
                    for branch in branches {
                        if starts_with_ascii(bytes, start, branch, *ignore_case) {
                            spans.push(Some((start, start + branch.len())));
                            return FastMatch::Matched;
                        }
                    }
                    return FastMatch::NoMatch;
                }
                let mut i = start;
                match *first_list_len {
                    1 => {
                        let b0 = first_list[0];
                        while i < len {
                            if bytes[i] == b0 {
                                for branch in branches {
                                    if starts_with_ascii(bytes, i, branch, *ignore_case) {
                                        spans.push(Some((i, i + branch.len())));
                                        return FastMatch::Matched;
                                    }
                                }
                            }
                            i += 1;
                        }
                    }
                    2 => {
                        let b0 = first_list[0];
                        let b1 = first_list[1];
                        while i < len {
                            let b = bytes[i];
                            if b == b0 || b == b1 {
                                for branch in branches {
                                    if starts_with_ascii(bytes, i, branch, *ignore_case) {
                                        spans.push(Some((i, i + branch.len())));
                                        return FastMatch::Matched;
                                    }
                                }
                            }
                            i += 1;
                        }
                    }
                    _ => {
                        while i < len {
                            let b = bytes[i];
                            if b < 128 && ascii_bitmap_contains(first_bytes, b) {
                                for branch in branches {
                                    if starts_with_ascii(bytes, i, branch, *ignore_case) {
                                        spans.push(Some((i, i + branch.len())));
                                        return FastMatch::Matched;
                                    }
                                }
                            }
                            i += 1;
                        }
                    }
                }
                FastMatch::NoMatch
            }
            Self::AsciiCharClass { bits } => {
                let bytes = input.as_bytes();
                if sticky {
                    if let Some(&b) = bytes.get(start)
                        && b < 128
                        && ascii_bitmap_contains(bits, b)
                    {
                        spans.push(Some((start, start + 1)));
                        return FastMatch::Matched;
                    }
                    return FastMatch::NoMatch;
                }
                let mut i = start;
                while i < len {
                    let b = bytes[i];
                    if b < 128 && ascii_bitmap_contains(bits, b) {
                        spans.push(Some((i, i + 1)));
                        return FastMatch::Matched;
                    }
                    i += 1;
                }
                FastMatch::NoMatch
            }
            Self::AsciiBytePlusClassCapture {
                prefix,
                class,
                ignore_case,
            } => {
                let bytes = input.as_bytes();
                if sticky {
                    if start.saturating_add(2) <= len
                        && bytes_eq_ascii(bytes[start], *prefix, *ignore_case)
                        && bytes[start + 1] < 128
                        && ascii_bitmap_contains(class, bytes[start + 1])
                    {
                        spans.push(Some((start, start + 2)));
                        if captures {
                            spans.push(Some((start + 1, start + 2)));
                        }
                        return FastMatch::Matched;
                    }
                    return FastMatch::NoMatch;
                }
                let limit = len.saturating_sub(1);
                let mut i = start;
                while i < limit {
                    if bytes_eq_ascii(bytes[i], *prefix, *ignore_case) {
                        let next = bytes[i + 1];
                        if next < 128 && ascii_bitmap_contains(class, next) {
                            spans.push(Some((i, i + 2)));
                            if captures {
                                spans.push(Some((i + 1, i + 2)));
                            }
                            return FastMatch::Matched;
                        }
                    }
                    i += 1;
                }
                FastMatch::NoMatch
            }
            Self::AnchoredCodepointClassPlus { ranges, negated } => {
                if start != 0 || input.is_empty() {
                    return FastMatch::NoMatch;
                }
                // 1-element cache: sorted inputs stay inside the same range or gap.
                let mut last = (u32::MAX, 0u32);
                for c in input.chars() {
                    let cp = c as u32;
                    if !(cp >= last.0 && cp <= last.1) {
                        let found = ranges.binary_search_by(|&(lo, hi)| {
                            if cp < lo {
                                std::cmp::Ordering::Greater
                            } else if cp > hi {
                                std::cmp::Ordering::Less
                            } else {
                                std::cmp::Ordering::Equal
                            }
                        });
                        if *negated {
                            match found {
                                Ok(_) => return FastMatch::NoMatch,
                                Err(idx) => {
                                    let lo = if idx == 0 {
                                        0
                                    } else {
                                        ranges[idx - 1].1.saturating_add(1)
                                    };
                                    let hi = if idx == ranges.len() {
                                        u32::MAX
                                    } else {
                                        ranges[idx].0.saturating_sub(1)
                                    };
                                    last = (lo, hi);
                                }
                            }
                        } else {
                            match found {
                                Ok(idx) => last = ranges[idx],
                                Err(_) => return FastMatch::NoMatch,
                            }
                        }
                    }
                }
                spans.push(Some((0, input.len())));
                FastMatch::Matched
            }
        }
    }
}

#[derive(Debug)]
struct Utf8SubjectCache {
    handle: Handle,
    gc_runs: u64,
    unicode: bool,
    encoded: bool,
    pua_surrogates: bool,
    /// When `encoded && unicode`, only cached if `!has_lone` (marker is fixed `'\u{FDD0}'`,
    /// independent of `pattern_source`).
    text: Arc<str>,
    cursor_u16: usize,
    cursor_byte: usize,
}

/// Subject string representation for a single `exec` call, avoiding repeated UTF-16 -> UTF-8
/// conversions and enabling O(1)-amortized incremental cursor conversion on non-ASCII subjects.
pub(crate) enum CachedSubject {
    /// Subject is flat ASCII (byte offset == UTF-16 offset, O(1) borrowed from heap).
    Ascii,
    /// Subject is non-ASCII (either plain UTF-8 or Plane-16/UTF-8 encoded) stored in `Arc<str>`.
    /// When `encoded` is `true`, byte offsets are indexed via
    /// `pua_char_utf16_len(ch, unicode, pua_surrogates)`.
    /// When `encoded` is `false`, byte offsets are standard UTF-8.
    NonAscii {
        text: Arc<str>,
        encoded: bool,
        pua_surrogates: bool,
        is_utf16_storage: bool,
    },
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn step_u16_to_byte(
    text: &str,
    mut u16_pos: usize,
    byte_pos: usize,
    target_u16: usize,
    unicode: bool,
    encoded: bool,
    pua_surrogates: bool,
    floor: bool,
) -> (usize, usize) {
    let tail = text.get(byte_pos..).unwrap_or("");
    for (rel_byte, ch) in tail.char_indices() {
        let w = if encoded {
            pua_char_utf16_len(ch, unicode, pua_surrogates)
        } else {
            ch.len_utf16()
        };
        if floor || encoded {
            if u16_pos + w > target_u16 {
                return (u16_pos, byte_pos + rel_byte);
            }
        } else if u16_pos >= target_u16 {
            return (u16_pos, byte_pos + rel_byte);
        }
        u16_pos += w;
    }
    (u16_pos, text.len())
}

#[inline]
fn step_byte_to_u16(
    text: &str,
    mut u16_pos: usize,
    mut byte_pos: usize,
    target_byte: usize,
    unicode: bool,
    encoded: bool,
    pua_surrogates: bool,
) -> (usize, usize) {
    let clamped = target_byte.min(text.len());
    if clamped <= byte_pos {
        return (u16_pos, byte_pos);
    }
    let slice = text.get(byte_pos..clamped).unwrap_or("");
    for ch in slice.chars() {
        u16_pos += if encoded {
            pua_char_utf16_len(ch, unicode, pua_surrogates)
        } else {
            ch.len_utf16()
        };
    }
    byte_pos = clamped;
    (u16_pos, byte_pos)
}

/// Per-realm state of the `RegExp` fast paths.
#[derive(Debug, Default)]
pub(crate) struct RegExpFast {
    /// Shape of `RegExp.prototype` after installation.
    shape: Option<ShapeId>,
    /// Slot value and accessor pair of each `RegExp.prototype` slot after installation.
    slots: Vec<(JsValue, Option<AccessorPair>)>,
    /// The intrinsic `%RegExp%` constructor.
    ctor: Option<JsValue>,
    /// `(regexp_proto_cell.version(), unmodified)` of the last prototype comparison.
    checked: Option<(u32, bool)>,
    /// Reusable capture span buffer.
    spans: Vec<Span>,
    /// Cached UTF-8 / encoded representation and incremental cursor for the last non-ASCII subject.
    /// NOT a GC root; validated against `(handle, gc_runs, unicode)` so a collected/reused handle
    /// never aliases.
    utf8_subject: Option<Utf8SubjectCache>,
}

impl RegExpFast {
    /// Takes the reusable span buffer, empty. A reentrant caller gets a fresh one.
    pub(crate) fn take_spans(&mut self) -> Vec<Span> {
        let mut spans = std::mem::take(&mut self.spans);
        spans.clear();
        spans
    }

    /// Returns the span buffer for reuse.
    pub(crate) fn put_spans(&mut self, spans: Vec<Span>) {
        self.spans = spans;
    }

    /// Converts a UTF-16 code-unit offset to a byte offset in `text`, reusing the incremental
    /// cursor when `utf8_subject` matches `(handle, gc_runs, unicode, encoded, pua_surrogates)`
    /// and `target_u16 >= cursor_u16`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn utf16_to_byte_cached(
        &mut self,
        handle: Handle,
        gc_runs: u64,
        text: &str,
        target_u16: usize,
        unicode: bool,
        encoded: bool,
        pua_surrogates: bool,
        floor: bool,
    ) -> usize {
        if target_u16 == 0 {
            return 0;
        }
        let (start_u16, start_byte) = match self.utf8_subject.as_ref().filter(|c| {
            c.handle == handle
                && c.gc_runs == gc_runs
                && c.unicode == unicode
                && c.encoded == encoded
                && c.pua_surrogates == pua_surrogates
        }) {
            Some(c) if target_u16 >= c.cursor_u16 && c.cursor_byte <= text.len() => {
                (c.cursor_u16, c.cursor_byte)
            }
            _ => (0, 0),
        };
        let (new_u16, new_byte) = step_u16_to_byte(
            text,
            start_u16,
            start_byte,
            target_u16,
            unicode,
            encoded,
            pua_surrogates,
            floor,
        );
        if let Some(c) = self.utf8_subject.as_mut().filter(|c| {
            c.handle == handle
                && c.gc_runs == gc_runs
                && c.unicode == unicode
                && c.encoded == encoded
                && c.pua_surrogates == pua_surrogates
        }) {
            c.cursor_u16 = new_u16;
            c.cursor_byte = new_byte;
        }
        new_byte
    }

    /// Converts a byte offset in `text` to a UTF-16 code-unit offset, reusing the incremental
    /// cursor when `utf8_subject` matches `(handle, gc_runs, unicode, encoded, pua_surrogates)`
    /// and `target_byte >= cursor_byte`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn byte_to_utf16_cached(
        &mut self,
        handle: Handle,
        gc_runs: u64,
        text: &str,
        target_byte: usize,
        unicode: bool,
        encoded: bool,
        pua_surrogates: bool,
    ) -> usize {
        if target_byte == 0 {
            return 0;
        }
        let clamped = target_byte.min(text.len());
        let (start_u16, start_byte) = match self.utf8_subject.as_ref().filter(|c| {
            c.handle == handle
                && c.gc_runs == gc_runs
                && c.unicode == unicode
                && c.encoded == encoded
                && c.pua_surrogates == pua_surrogates
        }) {
            Some(c) if clamped >= c.cursor_byte && c.cursor_byte <= text.len() => {
                (c.cursor_u16, c.cursor_byte)
            }
            _ => (0, 0),
        };
        let (new_u16, new_byte) = step_byte_to_u16(
            text,
            start_u16,
            start_byte,
            clamped,
            unicode,
            encoded,
            pua_surrogates,
        );
        if let Some(c) = self.utf8_subject.as_mut().filter(|c| {
            c.handle == handle
                && c.gc_runs == gc_runs
                && c.unicode == unicode
                && c.encoded == encoded
                && c.pua_surrogates == pua_surrogates
        }) {
            c.cursor_u16 = new_u16;
            c.cursor_byte = new_byte;
        }
        new_u16
    }

    /// Values that must stay alive so that a freed cell is never mistaken for an original.
    pub(crate) fn roots(&self) -> impl Iterator<Item = JsValue> + '_ {
        self.slots
            .iter()
            .flat_map(|(v, a)| {
                let a = a.unwrap_or_default();
                [Some(*v), a.getter, a.setter]
            })
            .flatten()
            .chain(self.ctor)
    }
}

/// Records the original `RegExp.prototype`. Call once, after installation.
pub(crate) fn capture_intrinsics(vm: &mut Vm) {
    let Some(obj) = vm.cur_realm.regexp_proto.and_then(|p| vm.heap.obj(p)) else {
        return;
    };
    if obj.is_dict() {
        return;
    }
    let shape = obj.shape();
    let slots = (0..obj.slot_len())
        .map(|i| {
            (
                obj.slot(i).unwrap_or_else(JsValue::undefined),
                obj.accessor(i),
            )
        })
        .collect();
    let ctor = vm.cur_realm.globals.get("RegExp").copied();
    vm.cur_realm.regexp_fast.shape = Some(shape);
    vm.cur_realm.regexp_fast.slots = slots;
    vm.cur_realm.regexp_fast.ctor = ctor;
}

fn prototype_unmodified(vm: &mut Vm) -> bool {
    let Some(rp) = vm.cur_realm.regexp_proto else {
        return false;
    };
    let ver = vm.validity_cell_for(rp).version();
    if let Some((at, ok)) = vm.cur_realm.regexp_fast.checked
        && at == ver
    {
        return ok;
    }
    let ok = vm.heap.obj(rp).is_some_and(|obj| {
        !obj.is_dict()
            && Some(obj.shape()) == vm.cur_realm.regexp_fast.shape
            && obj.slot_len() as usize == vm.cur_realm.regexp_fast.slots.len()
            && (0u32..)
                .zip(&vm.cur_realm.regexp_fast.slots)
                .all(|(i, (v, a))| obj.slot(i) == Some(*v) && obj.accessor(i) == *a)
    });
    vm.cur_realm.regexp_fast.checked = Some((ver, ok));
    ok
}

/// Returns the handle of `rx` when it is a `RegExp` with unmodified behaviour.
pub(crate) fn unmodified(vm: &mut Vm, rx: JsValue) -> Option<Handle> {
    let h = rx.as_handle().filter(|h| h.kind() == HeapKind::RegExp)?;
    let plain = !(vm.array_props_len > 0 && vm.array_props.contains_key(&h))
        && vm.effective_builtin_proto(h, vm.cur_realm.regexp_proto) == vm.cur_realm.regexp_proto;
    (plain && prototype_unmodified(vm)).then_some(h)
}

/// Returns `true` when `ctor` is the intrinsic `%RegExp%`.
pub(crate) fn is_intrinsic_ctor(vm: &Vm, ctor: JsValue) -> bool {
    vm.cur_realm.regexp_fast.ctor == Some(ctor)
}

/// Subject of a heap string (borrowed for flat UTF-8, lossy owned for UTF-16 lone-surrogate strings).
fn text(vm: &Vm, s_val: JsValue) -> EcmaResult<std::borrow::Cow<'_, str>> {
    s_val
        .as_handle()
        .and_then(|h| vm.heap.get_string_lossy(h))
        .ok_or_else(|| EcmaError::TypeError("Expected string receiver".into()))
}

/// Subject and cached O(1) ASCII flag of a heap string.
fn text_and_ascii(vm: &Vm, s_val: JsValue) -> EcmaResult<(std::borrow::Cow<'_, str>, bool)> {
    let h = s_val
        .as_handle()
        .filter(|h| h.kind() == HeapKind::String)
        .ok_or_else(|| EcmaError::TypeError("Expected string receiver".into()))?;
    let ascii = vm.heap.string_is_ascii(h);
    let s = vm
        .heap
        .get_string_lossy(h)
        .ok_or_else(|| EcmaError::TypeError("Expected string receiver".into()))?;
    Ok((s, ascii))
}

/// Searches `input` from byte offset `start` and appends one span per capture group,
/// group 0 first, or only the group 0 span without `captures`. Appends nothing and returns
/// `false` without a match. This is the one matcher behind every `RegExp` method.
#[allow(clippy::too_many_arguments)]
fn match_into(
    shared: &SharedCompiledRegex,
    anchored: Option<&regexr::Regex>,
    input: &str,
    start: usize,
    sticky: bool,
    captures: bool,
    encoded: bool,
    spans: &mut Vec<Span>,
) -> EcmaResult<bool> {
    if let Some(fast) = shared.fast.as_ref()
        && !(encoded && matches!(fast, FastMatcher::AnchoredCodepointClassPlus { .. }))
    {
        match fast.match_into(input, start, sticky, captures, spans) {
            FastMatch::Matched => return Ok(true),
            FastMatch::NoMatch => return Ok(false),
            FastMatch::Fallback => {}
        }
    }
    let regex = shared.get_or_compile()?;
    let limit = |_| EcmaError::RangeError("RegExp backtracking limit exceeded".into());
    let suffix = || input.get(start..).unwrap_or_default();
    let at_start = |from: usize| !sticky || from == start;
    if !captures {
        let found = match anchored {
            Some(a) => a
                .try_find(suffix())
                .map(|opt| opt.map(|m| (start + m.start(), start + m.end())))
                .map_err(|_| ()),
            None => find_from_offset(regex, input, start, sticky),
        }
        .map_err(limit)?;
        let found = found.filter(|m| at_start(m.0));
        spans.extend(found.map(Some));
        return Ok(found.is_some());
    }
    let found = match anchored {
        Some(a) => a
            .try_captures(suffix())
            .map(|opt| opt.map(|c| (c, start)))
            .map_err(|_| ()),
        None => captures_from_offset(regex, input, start, sticky),
    }
    .map_err(limit)?;
    let Some((caps, base)) = found else {
        return Ok(false);
    };
    if !caps.get(0).is_some_and(|m| at_start(base + m.start())) {
        return Ok(false);
    }
    spans.extend((0..caps.len()).map(|i| caps.get(i).map(|m| (base + m.start(), base + m.end()))));
    Ok(true)
}

/// Updates the legacy `RegExp.$1` statics from one match.
fn record_statics(vm: &mut Vm, s_val: JsValue, caps: &[Span]) {
    let (Some(h), Some(&Some((start, end)))) = (s_val.as_handle(), caps.first()) else {
        return;
    };
    let mut groups = [None; 10];
    for (slot, span) in groups.iter_mut().zip(caps.iter().skip(1)) {
        *slot = *span;
    }
    let last_paren = caps.get(1..).and_then(|c| c.last()).copied().flatten();
    vm.record_regexp_match(h, start, end, groups, last_paren);
}

/// Updates the legacy `RegExp.$1` / `lastMatch` / `leftContext` / `rightContext` / `lastParen`
/// statics from a match whose byte spans index into a Plane-16 `encoded` subject.
/// Always stores UTF-16 code-unit offsets (`utf16_offsets = true`) so mid-surrogate slices
/// on flat UTF-8 astral strings and lone surrogates are both exact.
fn record_statics_encoded(
    vm: &mut Vm,
    s_val: JsValue,
    encoded: &str,
    unicode: bool,
    pua_surrogates: bool,
    caps: &[Span],
) {
    let (Some(h), Some(&Some((raw_start, raw_end)))) = (s_val.as_handle(), caps.first()) else {
        return;
    };
    let full_u16_len = vm.heap.str_utf16_len(h);
    let gc_runs = vm.heap.gc_runs();
    let to_u16 = |vm: &mut Vm, b: usize| {
        if b == 0 {
            0
        } else if b >= encoded.len()
            && let Some(len) = full_u16_len
        {
            len
        } else {
            vm.cur_realm.regexp_fast.byte_to_utf16_cached(
                h,
                gc_runs,
                encoded,
                b,
                unicode,
                true,
                pua_surrogates,
            )
        }
    };
    let start_u16 = to_u16(vm, raw_start);
    let end_u16 = to_u16(vm, raw_end);
    let mut groups = [None; 10];
    for (slot, span) in groups.iter_mut().zip(caps.iter().skip(1)) {
        *slot = span.map(|(a, b)| (to_u16(vm, a), to_u16(vm, b)));
    }
    let last_paren = caps
        .get(1..)
        .and_then(|c| c.last())
        .copied()
        .flatten()
        .map(|(a, b)| (to_u16(vm, a), to_u16(vm, b)));
    vm.record_regexp_match_utf16(h, start_u16, end_u16, groups, last_paren);
}

struct Pattern {
    shared: Arc<SharedCompiledRegex>,
    info: Arc<RegExpInfo>,
    global: bool,
    sticky: bool,
    unicode: bool,
    last_index: usize,
}

fn pattern(vm: &Vm, rx: Handle) -> EcmaResult<Pattern> {
    let re = vm
        .heap
        .regexp(rx)
        .ok_or_else(|| EcmaError::TypeError("Expected RegExp receiver".into()))?;
    Ok(Pattern {
        shared: Arc::clone(&re.shared),
        info: Arc::clone(&re.info),
        global: re.global,
        sticky: re.sticky,
        unicode: re.flags.contains('u') || re.flags.contains('v'),
        last_index: re.last_index,
    })
}

impl Pattern {
    fn anchored(&self) -> EcmaResult<Option<Arc<regexr::Regex>>> {
        if self.sticky && self.shared.fast.is_none() {
            sticky_anchored(&self.shared)
        } else {
            Ok(None)
        }
    }
}

/// Looks up a stateless search at offset 0 in the last-hit slot, then by subject content.
/// Fills `spans` and returns whether it matched. A hit without the spans `captures` needs
/// is a miss.
fn cached_match(
    vm: &mut Vm,
    regex: &Arc<regexr::Regex>,
    subject: Handle,
    captures: bool,
    spans: &mut Vec<Span>,
) -> Option<bool> {
    let usable = |matched: bool, hit: Option<&[Span]>, spans: &mut Vec<Span>| {
        if !matched {
            return Some(false);
        }
        match hit {
            Some(hit) if !hit.is_empty() => {
                spans.extend_from_slice(hit);
                Some(true)
            }
            _ => (!captures).then_some(true),
        }
    };
    if let Some((matched, hit)) = vm.lookup_last_regexp_hit(regex, subject, 0)
        && let Some(found) = usable(matched, hit, spans)
    {
        return Some(found);
    }
    let s = vm.heap.string_as_flat_str(subject)?;
    let (matched, hit) = lookup_regexp_results_cache_slice(&vm.regexp_results_cache, regex, s, 0)?;
    let found = usable(matched, hit, spans)?;
    let has_spans = found && !spans.is_empty();
    vm.store_last_regexp_hit(
        regex,
        subject,
        0,
        found,
        has_spans.then_some(spans.as_slice()),
    );
    Some(found)
}

/// Encodes `s_val` into Plane-16 UTF-16 code-unit representation when needed:
/// - In non-`u`/`v` mode: whenever `s_val` contains astral code points (`> U+FFFF`) or lone surrogates.
///   Every UTF-16 code unit maps 1:1 to a distinct Rust `char`.
/// - In `u`/`v` mode: whenever `s_val` contains lone surrogates.
///   Valid surrogate pairs stay combined as astral code points; lone surrogates map to Plane 16.
///
/// Returns `None` for ASCII and BMP-only strings without lone surrogates (zero allocation).
/// Candidate BMP noncharacters used as stand-ins for lone surrogates in `u`/`v` mode.
const SURROGATE_MARKERS: &[char] = &[
    '\u{FDD0}', '\u{FDD1}', '\u{FDD2}', '\u{FDD3}', '\u{FDD4}', '\u{FDD5}', '\u{FDD6}', '\u{FDD7}',
    '\u{FDD8}', '\u{FDD9}', '\u{FDDA}', '\u{FDDB}', '\u{FDDC}', '\u{FDDD}', '\u{FDDE}', '\u{FDDF}',
    '\u{FDE0}', '\u{FDE1}', '\u{FDE2}', '\u{FDE3}', '\u{FDE4}', '\u{FDE5}', '\u{FDE6}', '\u{FDE7}',
    '\u{FDE8}', '\u{FDE9}', '\u{FDEA}', '\u{FDEB}', '\u{FDEC}', '\u{FDED}', '\u{FDEE}', '\u{FDEF}',
    '\u{FFFE}', '\u{FFFF}',
];

#[inline]
fn u16_hex_lower(code: u16) -> [u8; 4] {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    [
        HEX[((code >> 12) & 0xF) as usize],
        HEX[((code >> 8) & 0xF) as usize],
        HEX[((code >> 4) & 0xF) as usize],
        HEX[(code & 0xF) as usize],
    ]
}

fn contains_ascii_ci(haystack: &[u8], needle_lower: &[u8]) -> bool {
    haystack.windows(needle_lower.len()).any(|w| {
        w.iter()
            .zip(needle_lower)
            .all(|(a, b)| a.to_ascii_lowercase() == *b)
    })
}

fn pick_surrogate_marker(units: &[u16], pattern_source: &str) -> char {
    let pat_bytes = pattern_source.as_bytes();
    let mut eligible = 0u64;
    for (idx, &ch) in SURROGATE_MARKERS.iter().enumerate() {
        if pattern_source.contains(ch) {
            continue;
        }
        let hex = u16_hex_lower(ch as u16);
        if contains_ascii_ci(pat_bytes, &hex) {
            continue;
        }
        eligible |= 1u64 << idx;
    }
    if eligible == 0 {
        return '\u{FDD0}';
    }
    let mut seen = 0u64;
    for &u in units {
        if (0xFDD0..=0xFDEF).contains(&u) {
            seen |= 1u64 << (u - 0xFDD0);
        } else if u == 0xFFFE {
            seen |= 1u64 << 32;
        } else if u == 0xFFFF {
            seen |= 1u64 << 33;
        } else {
            continue;
        }
        if (eligible & !seen) == 0 {
            return '\u{FDD0}';
        }
    }
    let remaining = eligible & !seen;
    if remaining != 0 {
        SURROGATE_MARKERS[remaining.trailing_zeros() as usize]
    } else {
        '\u{FDD0}'
    }
}

fn encode_subject_inner(
    vm: &Vm,
    s_val: JsValue,
    unicode: bool,
    pattern_source: &str,
) -> Option<(String, bool, bool)> {
    let sh = s_val.as_handle()?;
    if sh.kind() != HeapKind::String || vm.heap.string_is_ascii(sh) {
        return None;
    }
    if unicode {
        if !vm.heap.string_is_utf16(sh) {
            return None;
        }
        let units = vm.heap.collect_utf16_units(sh);
        let has_lone = units.iter().enumerate().any(|(i, &u)| {
            if (0xD800..=0xDBFF).contains(&u) {
                !units
                    .get(i + 1)
                    .is_some_and(|&lo| (0xDC00..=0xDFFF).contains(&lo))
            } else if (0xDC00..=0xDFFF).contains(&u) {
                i == 0
                    || !units
                        .get(i - 1)
                        .is_some_and(|&hi| (0xD800..=0xDBFF).contains(&hi))
            } else {
                false
            }
        });
        let use_pua = has_lone && pattern_has_surrogate_escape(pattern_source);
        let marker = if has_lone && !use_pua {
            pick_surrogate_marker(&units, pattern_source)
        } else {
            '\u{FDD0}'
        };
        let mut out = String::with_capacity(units.len() * 3);
        let mut i = 0;
        while i < units.len() {
            let u = units[i];
            if (0xD800..=0xDBFF).contains(&u)
                && let Some(&lo) = units.get(i + 1)
                && (0xDC00..=0xDFFF).contains(&lo)
            {
                let cp = 0x10000 + (((u as u32 - 0xD800) << 10) | (lo as u32 - 0xDC00));
                if let Some(ch) = char::from_u32(cp) {
                    out.push(ch);
                } else if use_pua {
                    out.push(utf16_unit_to_pua_char(u));
                } else {
                    out.push(marker);
                }
                i += 2;
                continue;
            }
            if let Some(ch) = char::from_u32(u as u32) {
                out.push(ch);
            } else if use_pua {
                out.push(utf16_unit_to_pua_char(u));
            } else {
                out.push(marker);
            }
            i += 1;
        }
        return Some((out, !has_lone, use_pua));
    }
    if let Some(s) = vm.heap.string_as_flat_str(sh) {
        return encode_str_to_pua_if_astral(s).map(|out| (out, true, true));
    }
    if let Some(units) = vm.heap.flat_utf16_units(sh) {
        if !units.iter().any(|&u| (0xD800..=0xDFFF).contains(&u)) {
            return None;
        }
        let mut out = String::with_capacity(units.len() * 3);
        for &u in units {
            out.push(utf16_unit_to_pua_char(u));
        }
        return Some((out, true, true));
    }
    let units = vm.heap.collect_utf16_units(sh);
    if !units.iter().any(|&u| (0xD800..=0xDFFF).contains(&u)) {
        return None;
    }
    let mut out = String::with_capacity(units.len() * 3);
    for &u in &units {
        out.push(utf16_unit_to_pua_char(u));
    }
    Some((out, true, true))
}

pub(crate) fn encode_subject_if_needed(
    vm: &Vm,
    s_val: JsValue,
    unicode: bool,
    pattern_source: &str,
) -> Option<(String, bool)> {
    encode_subject_inner(vm, s_val, unicode, pattern_source).map(|(s, _, pua)| (s, pua))
}

/// Returns `(unicode, CachedSubject)` for `rx` and `s_val`, reusing the per-realm
/// [`Utf8SubjectCache`] on non-ASCII / UTF-16 subjects.
pub(crate) fn cached_subject_for_regexp(
    vm: &mut Vm,
    rx: Handle,
    s_val: JsValue,
) -> EcmaResult<(bool, CachedSubject)> {
    let unicode = vm
        .heap
        .regexp(rx)
        .ok_or_else(|| EcmaError::TypeError("Expected RegExp receiver".into()))
        .map(|re| re.flags.contains('u') || re.flags.contains('v'))?;
    let sh = s_val
        .as_handle()
        .filter(|h| h.kind() == HeapKind::String)
        .ok_or_else(|| EcmaError::TypeError("Expected string receiver".into()))?;
    if vm.heap.string_is_ascii(sh) {
        return Ok((unicode, CachedSubject::Ascii));
    }
    let gc_runs = vm.heap.gc_runs();
    let is_utf16_storage =
        vm.heap.string_has_lone_surrogate(sh) || vm.heap.flat_utf16_units(sh).is_some();
    if let Some(cache) = vm.cur_realm.regexp_fast.utf8_subject.as_ref()
        && cache.handle == sh
        && cache.gc_runs == gc_runs
        && cache.unicode == unicode
    {
        return Ok((
            unicode,
            CachedSubject::NonAscii {
                text: Arc::clone(&cache.text),
                encoded: cache.encoded,
                pua_surrogates: cache.pua_surrogates,
                is_utf16_storage,
            },
        ));
    }
    let source = if unicode && vm.heap.string_is_utf16(sh) {
        vm.heap
            .regexp(rx)
            .map(|re| re.source.clone())
            .unwrap_or_default()
    } else {
        String::new()
    };
    let (text, encoded, cacheable, pua_surrogates) =
        match encode_subject_inner(vm, s_val, unicode, &source) {
            Some((s, cacheable, pua_surrogates)) => {
                (Arc::<str>::from(s), true, cacheable, pua_surrogates)
            }
            None => {
                let s = vm
                    .heap
                    .get_string_lossy(sh)
                    .ok_or_else(|| EcmaError::TypeError("Expected string receiver".into()))?;
                (Arc::<str>::from(s.into_owned()), false, true, false)
            }
        };
    if cacheable {
        vm.cur_realm.regexp_fast.utf8_subject = Some(Utf8SubjectCache {
            handle: sh,
            gc_runs,
            unicode,
            encoded,
            pua_surrogates,
            text: Arc::clone(&text),
            cursor_u16: 0,
            cursor_byte: 0,
        });
    }
    Ok((
        unicode,
        CachedSubject::NonAscii {
            text,
            encoded,
            pua_surrogates,
            is_utf16_storage,
        },
    ))
}

#[inline]
fn pua_char_utf16_len(ch: char, unicode: bool, pua_surrogates: bool) -> usize {
    if !unicode || (pua_surrogates && (0x10_0000..=0x10_07FF).contains(&(ch as u32))) {
        1
    } else {
        ch.len_utf16()
    }
}

pub(crate) fn pua_utf16_to_byte(
    enc: &str,
    target_u16: usize,
    unicode: bool,
    pua_surrogates: bool,
) -> usize {
    if target_u16 == 0 {
        return 0;
    }
    let mut u16_pos = 0usize;
    for (byte_idx, ch) in enc.char_indices() {
        let w = pua_char_utf16_len(ch, unicode, pua_surrogates);
        if u16_pos + w > target_u16 {
            return byte_idx;
        }
        u16_pos += w;
    }
    enc.len()
}

pub(crate) fn pua_byte_to_utf16(
    enc: &str,
    byte_idx: usize,
    unicode: bool,
    pua_surrogates: bool,
) -> usize {
    if byte_idx == 0 {
        return 0;
    }
    let clamped = byte_idx.min(enc.len());
    enc[..clamped]
        .chars()
        .map(|ch| pua_char_utf16_len(ch, unicode, pua_surrogates))
        .sum()
}

/// Maps byte range `start..end` in `enc` back to UTF-16 code-unit offsets in the original
/// subject string `s_val`, then allocates that substring directly from `s_val`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn alloc_encoded_substring(
    vm: &mut Vm,
    s_val: JsValue,
    enc: &str,
    unicode: bool,
    pua_surrogates: bool,
    start: usize,
    end: usize,
) -> EcmaResult<JsValue> {
    if start >= end {
        return vm.heap.alloc_str("").map(JsValue::from_handle);
    }
    let u_start = pua_byte_to_utf16(enc, start, unicode, pua_surrogates);
    let u_end = pua_byte_to_utf16(enc, end, unicode, pua_surrogates);
    let h = s_val
        .as_handle()
        .filter(|h| h.kind() == HeapKind::String)
        .ok_or_else(|| EcmaError::TypeError("Expected string receiver".into()))?;
    let len = vm.heap.string_utf16_len(h).unwrap_or(0);
    let u_end = u_end.min(len);
    let u_start = u_start.min(u_end);
    if u_start == 0 && u_end == len {
        return Ok(s_val);
    }
    vm.heap
        .alloc_sliced_utf16_string(h, u_start, u_end)
        .map(JsValue::from_handle)
}

#[allow(clippy::too_many_arguments)]
fn push_encoded_slice_to_utf16(
    out: &mut Vec<u16>,
    enc: &str,
    subject_u16: &[u16],
    unicode: bool,
    pua_surrogates: bool,
    start: usize,
    end: usize,
    max_len: usize,
) -> EcmaResult<()> {
    if start >= end {
        return Ok(());
    }
    let u_start = pua_byte_to_utf16(enc, start, unicode, pua_surrogates).min(subject_u16.len());
    let u_end = pua_byte_to_utf16(enc, end, unicode, pua_surrogates).min(subject_u16.len());
    if u_start >= u_end {
        return Ok(());
    }
    push_utf16_slice(out, &subject_u16[u_start..u_end], max_len)
}

fn js_string_to_utf16_vec(vm: &Vm, s_val: JsValue) -> EcmaResult<Vec<u16>> {
    let h = s_val
        .as_handle()
        .filter(|h| h.kind() == HeapKind::String)
        .ok_or_else(|| EcmaError::TypeError("Expected string receiver".into()))?;
    if vm.heap.string_is_utf16(h) {
        return Ok(vm.heap.collect_utf16_units(h));
    }
    let s = vm
        .heap
        .get_string_lossy(h)
        .ok_or_else(|| EcmaError::TypeError("Expected string receiver".into()))?;
    Ok(s.encode_utf16().collect())
}

fn js_string_has_lone_surrogate(vm: &Vm, s_val: JsValue) -> bool {
    s_val
        .as_handle()
        .is_some_and(|h| vm.heap.string_has_lone_surrogate(h))
}

fn push_utf16_slice(out: &mut Vec<u16>, part: &[u16], max_len: usize) -> EcmaResult<()> {
    if out.len().saturating_add(part.len()).saturating_mul(2) > max_len {
        return Err(EcmaError::RangeError("Invalid string length".into()));
    }
    out.extend_from_slice(part);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn expand_replacement_utf16(
    out: &mut Vec<u16>,
    template_u16: &[u16],
    subject_pua: Option<&str>,
    unicode: bool,
    pua_surrogates: bool,
    subject_u16: &[u16],
    caps: &[Span],
    groups: Option<&NamedGroups>,
    max_len: usize,
) -> EcmaResult<()> {
    let (start, end) = caps.first().copied().flatten().unwrap_or_default();
    let push_span = |out: &mut Vec<u16>, a: usize, b: usize| -> EcmaResult<()> {
        if let Some(enc) = subject_pua {
            push_encoded_slice_to_utf16(
                out,
                enc,
                subject_u16,
                unicode,
                pua_surrogates,
                a,
                b,
                max_len,
            )
        } else {
            push_utf16_slice(out, subject_u16.get(a..b).unwrap_or_default(), max_len)
        }
    };
    let count = caps.len().saturating_sub(1);
    let digit = |i: usize| -> Option<usize> {
        let u = *template_u16.get(i)?;
        if (b'0' as u16..=b'9' as u16).contains(&u) {
            Some(usize::from((u as u8) - b'0'))
        } else {
            None
        }
    };
    let mut done = 0usize;
    let mut i = 0usize;
    while let Some(rel) = template_u16
        .get(i..)
        .and_then(|rest| rest.iter().position(|&u| u == b'$' as u16))
    {
        i += rel;
        let next = template_u16.get(i + 1).copied();
        match next {
            Some(u) if u == b'$' as u16 => {
                push_utf16_slice(out, &template_u16[done..i], max_len)?;
                push_utf16_slice(out, &[b'$' as u16], max_len)?;
                i += 2;
                done = i;
            }
            Some(u) if u == b'&' as u16 => {
                push_utf16_slice(out, &template_u16[done..i], max_len)?;
                push_span(out, start, end)?;
                i += 2;
                done = i;
            }
            Some(u) if u == b'`' as u16 => {
                push_utf16_slice(out, &template_u16[done..i], max_len)?;
                push_span(out, 0, start)?;
                i += 2;
                done = i;
            }
            Some(u) if u == b'\'' as u16 => {
                push_utf16_slice(out, &template_u16[done..i], max_len)?;
                let total = subject_pua.map_or(subject_u16.len(), str::len);
                push_span(out, end, total)?;
                i += 2;
                done = i;
            }
            Some(u) if u == b'<' as u16 && groups.is_some() => {
                if let Some(close) = template_u16[i + 2..].iter().position(|&c| c == b'>' as u16) {
                    let name = String::from_utf16_lossy(&template_u16[i + 2..i + 2 + close]);
                    let found = groups
                        .and_then(|g| g.names.iter().find(|(n, _)| *n == name))
                        .and_then(|(_, indices)| {
                            indices
                                .iter()
                                .find_map(|&idx| caps.get(idx).copied().flatten())
                        });
                    push_utf16_slice(out, &template_u16[done..i], max_len)?;
                    if let Some((a, b)) = found {
                        push_span(out, a, b)?;
                    }
                    i += close + 3;
                    done = i;
                } else {
                    push_utf16_slice(out, &template_u16[done..i], max_len)?;
                    push_utf16_slice(out, &[b'$' as u16, b'<' as u16], max_len)?;
                    i += 2;
                    done = i;
                }
            }
            _ => {
                let one = digit(i + 1);
                let two = one.zip(digit(i + 2)).map(|(a, b)| a * 10 + b);
                if let Some(n) = two.filter(|&n| n >= 1 && n <= count) {
                    push_utf16_slice(out, &template_u16[done..i], max_len)?;
                    if let Some((a, b)) = caps.get(n).copied().flatten() {
                        push_span(out, a, b)?;
                    }
                    i += 3;
                    done = i;
                } else if let Some(n) = one.filter(|&n| n >= 1 && n <= count) {
                    push_utf16_slice(out, &template_u16[done..i], max_len)?;
                    if let Some((a, b)) = caps.get(n).copied().flatten() {
                        push_span(out, a, b)?;
                    }
                    i += 2;
                    done = i;
                } else {
                    i += 1;
                }
            }
        }
    }
    push_utf16_slice(out, &template_u16[done..], max_len)
}

fn merge_u32_ranges(mut raw: Vec<(u32, u32)>) -> Vec<(u32, u32)> {
    raw.sort_unstable();
    let mut merged: Vec<(u32, u32)> = Vec::with_capacity(raw.len());
    for (lo, hi) in raw {
        if let Some(last) = merged.last_mut()
            && lo <= last.1.saturating_add(1)
        {
            if hi > last.1 {
                last.1 = hi;
            }
            continue;
        }
        merged.push((lo, hi));
    }
    merged
}

fn unicode_prop_matches_surrogates(expr: &str) -> bool {
    matches!(
        expr,
        "Cs" | "Surrogate"
            | "C"
            | "Other"
            | "Any"
            | "Assigned"
            | "General_Category=Cs"
            | "General_Category=Surrogate"
            | "General_Category=C"
            | "General_Category=Other"
            | "gc=Cs"
            | "gc=Surrogate"
            | "gc=C"
            | "gc=Other"
    )
}

fn parse_u32_hex_digits(chars: &[char], start: usize, count: usize) -> Option<u32> {
    let mut val = 0u32;
    for k in 0..count {
        let d = chars.get(start + k)?.to_digit(16)?;
        val = (val << 4) | d;
    }
    Some(val)
}

fn parse_class_escape_code_point(chars: &[char], pos: usize) -> Option<(u32, usize)> {
    if chars.get(pos)? != &'\\' {
        return None;
    }
    let next = *chars.get(pos + 1)?;
    match next {
        '0' => Some((0x00, pos + 2)),
        'n' => Some((0x0A, pos + 2)),
        'r' => Some((0x0D, pos + 2)),
        't' => Some((0x09, pos + 2)),
        'f' => Some((0x0C, pos + 2)),
        'v' => Some((0x0B, pos + 2)),
        'b' => Some((0x08, pos + 2)),
        'x' => Some((parse_u32_hex_digits(chars, pos + 2, 2)?, pos + 4)),
        'u' => {
            if chars.get(pos + 2) == Some(&'{') {
                let mut j = pos + 3;
                let mut cp = 0u32;
                let mut digits = 0usize;
                while j < chars.len() && chars[j] != '}' {
                    let d = chars[j].to_digit(16)?;
                    cp = cp.checked_mul(16)?.checked_add(d)?;
                    if cp > 0x10FFFF {
                        return None;
                    }
                    digits += 1;
                    j += 1;
                }
                if digits == 0 || chars.get(j) != Some(&'}') {
                    return None;
                }
                Some((cp, j + 1))
            } else {
                let mut cp = parse_u32_hex_digits(chars, pos + 2, 4)?;
                let mut end = pos + 6;
                if (0xD800..=0xDBFF).contains(&cp)
                    && chars.get(end) == Some(&'\\')
                    && chars.get(end + 1) == Some(&'u')
                    && chars.get(end + 2) != Some(&'{')
                    && let Some(lo) = parse_u32_hex_digits(chars, end + 2, 4)
                    && (0xDC00..=0xDFFF).contains(&lo)
                {
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    end += 6;
                }
                Some((cp, end))
            }
        }
        'd' | 'D' | 's' | 'S' | 'w' | 'W' | 'p' | 'P' | 'q' | 'c' => None,
        other => Some((other as u32, pos + 2)),
    }
}

fn parse_anchored_unicode_class_plus(source: &str) -> Option<(Vec<(u32, u32)>, bool)> {
    let body = source.strip_prefix('^')?.strip_suffix("+$")?;
    if let Some(expr) = body.strip_prefix(r"\p{").and_then(|s| s.strip_suffix('}')) {
        return match expr {
            "Any" => Some((Vec::new(), true)),
            "Cs"
            | "Surrogate"
            | "General_Category=Cs"
            | "General_Category=Surrogate"
            | "gc=Cs"
            | "gc=Surrogate" => Some((vec![(0xD800, 0xDFFF)], false)),
            _ => None,
        };
    }
    if let Some(expr) = body.strip_prefix(r"\P{").and_then(|s| s.strip_suffix('}')) {
        return match expr {
            "Any" => Some((Vec::new(), false)),
            "Cs"
            | "Surrogate"
            | "General_Category=Cs"
            | "General_Category=Surrogate"
            | "gc=Cs"
            | "gc=Surrogate" => Some((vec![(0xD800, 0xDFFF)], true)),
            _ => None,
        };
    }
    let inner = body.strip_prefix('[')?.strip_suffix(']')?;
    let chars: Vec<char> = inner.chars().collect();
    let mut pos = 0usize;
    let negated = if chars.first() == Some(&'^') {
        pos = 1;
        true
    } else {
        false
    };
    if pos == chars.len() {
        return Some((Vec::new(), negated));
    }
    let mut raw: Vec<(u32, u32)> = Vec::new();
    let (mut has_s, mut has_big_s) = (false, false);
    let (mut has_w, mut has_big_w) = (false, false);
    let (mut has_d, mut has_big_d) = (false, false);
    let mut has_non_shorthand = false;
    while pos < chars.len() {
        let ch = chars[pos];
        if ch == '[' {
            return None;
        }
        if ch == '\\' {
            match chars.get(pos + 1)? {
                's' => {
                    has_s = true;
                    pos += 2;
                    continue;
                }
                'S' => {
                    has_big_s = true;
                    pos += 2;
                    continue;
                }
                'w' => {
                    has_w = true;
                    pos += 2;
                    continue;
                }
                'W' => {
                    has_big_w = true;
                    pos += 2;
                    continue;
                }
                'd' => {
                    has_d = true;
                    pos += 2;
                    continue;
                }
                'D' => {
                    has_big_d = true;
                    pos += 2;
                    continue;
                }
                _ => {}
            }
        }
        has_non_shorthand = true;
        let (lo, next) = if ch == '\\' {
            parse_class_escape_code_point(&chars, pos)?
        } else {
            (ch as u32, pos + 1)
        };
        if chars.get(next) == Some(&'-') && next + 1 < chars.len() {
            let (hi, after) = if chars[next + 1] == '\\' {
                parse_class_escape_code_point(&chars, next + 1)?
            } else {
                (chars[next + 1] as u32, next + 2)
            };
            if lo > hi {
                return None;
            }
            raw.push((lo, hi));
            pos = after;
        } else {
            raw.push((lo, lo));
            pos = next;
        }
    }
    let is_universal = (has_s && has_big_s) || (has_w && has_big_w) || (has_d && has_big_d);
    if is_universal {
        return Some((Vec::new(), !negated));
    }
    if has_s || has_big_s || has_w || has_big_w || has_d || has_big_d || !has_non_shorthand {
        return None;
    }
    Some((merge_u32_ranges(raw), negated))
}

fn match_utf16_fast_anchored_class_plus(
    vm: &Vm,
    subject: Handle,
    encoded: &str,
    start: usize,
    ranges: &[(u32, u32)],
    negated: bool,
    spans: &mut Vec<Span>,
) -> Option<bool> {
    if start != 0 {
        return Some(false);
    }
    if !vm.heap.string_is_utf16(subject) {
        return None;
    }
    let units = vm.heap.flat_utf16_units(subject)?;
    let matched = match_utf16_anchored_class_plus(units, ranges, negated);
    if matched {
        spans.push(Some((0, encoded.len())));
    }
    Some(matched)
}

/// `RegExpBuiltinExec` on a flat subject: reads and writes `lastIndex`, records the legacy
/// statics, and leaves the match in `spans`. Without `captures` the spans are unspecified
/// and only the result is meaningful.
fn match_utf16_anchored_class_plus(units: &[u16], ranges: &[(u32, u32)], negated: bool) -> bool {
    if units.is_empty() {
        return false;
    }
    let mut last_lo = u32::MAX;
    let mut last_hi = 0u32;
    let mut i = 0usize;
    while i < units.len() {
        let u = units[i];
        let cp = if (0xD800..=0xDBFF).contains(&u)
            && i + 1 < units.len()
            && (0xDC00..=0xDFFF).contains(&units[i + 1])
        {
            let hi = u32::from(u - 0xD800);
            let lo = u32::from(units[i + 1] - 0xDC00);
            i += 2;
            0x10000 + (hi << 10) + lo
        } else {
            i += 1;
            u32::from(u)
        };
        if cp >= last_lo && cp <= last_hi {
            continue;
        }
        let res = ranges.binary_search_by(|&(lo, hi)| {
            if cp < lo {
                std::cmp::Ordering::Greater
            } else if cp > hi {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        });
        if negated {
            match res {
                Ok(_) => return false,
                Err(idx) => {
                    last_lo = if idx == 0 {
                        0
                    } else {
                        ranges[idx - 1].1.saturating_add(1)
                    };
                    last_hi = if idx == ranges.len() {
                        u32::MAX
                    } else {
                        ranges[idx].0.saturating_sub(1)
                    };
                }
            }
        } else {
            match res {
                Ok(idx) => {
                    last_lo = ranges[idx].0;
                    last_hi = ranges[idx].1;
                }
                Err(_) => return false,
            }
        }
    }
    true
}

pub(crate) fn builtin_exec(
    vm: &mut Vm,
    this: JsValue,
    rx: Handle,
    s_val: JsValue,
    spans: &mut Vec<Span>,
    captures: bool,
) -> EcmaResult<bool> {
    if !captures
        && let Some(subject) = s_val.as_handle()
        && let Some((raw_li, ranges, negated)) = vm.heap.regexp(rx).and_then(|re| {
            if re.global || re.sticky {
                return None;
            }
            match re.shared.fast.as_ref() {
                Some(FastMatcher::AnchoredCodepointClassPlus { ranges, negated }) => {
                    Some((re.last_index, Arc::clone(ranges), *negated))
                }
                _ => None,
            }
        })
        && vm.heap.string_is_utf16(subject)
    {
        let _ = get_regexp_last_index(vm, this, rx, raw_li)?;
        let units = vm.heap.collect_utf16_units(subject);
        let u_len = units.len();
        if u_len > MAX_INPUT_BYTES {
            return Err(EcmaError::RangeError(
                "RegExp input exceeds maximum allowed length".into(),
            ));
        }
        let matched = match_utf16_anchored_class_plus(&units, &ranges, negated);
        if matched {
            vm.cur_realm.last_regexp_match = Some(crate::vm::LastRegExpMatch {
                input: subject,
                start: 0,
                end: u_len,
                groups: [None; 10],
                last_paren: None,
                pending_regex: None,
                utf16_offsets: true,
            });
        }
        return Ok(matched);
    }
    let (_, subject_cache) = cached_subject_for_regexp(vm, rx, s_val)?;
    builtin_exec_encoded(vm, this, rx, s_val, &subject_cache, spans, captures)
}

/// Like [`builtin_exec`], using a precomputed [`CachedSubject`] to avoid repeated UTF-16
/// conversions and O(N) offset scans.
pub(crate) fn builtin_exec_encoded(
    vm: &mut Vm,
    this: JsValue,
    rx: Handle,
    s_val: JsValue,
    subject_cache: &CachedSubject,
    spans: &mut Vec<Span>,
    captures: bool,
) -> EcmaResult<bool> {
    let raw = vm
        .heap
        .regexp(rx)
        .ok_or_else(|| EcmaError::TypeError("Expected RegExp receiver".into()))?
        .last_index;
    // `lastIndex` coercion can run user code, including `compile`, so read the pattern after.
    let last_index = get_regexp_last_index(vm, this, rx, raw)?;
    // Skip `Arc::clone(&re.info)` — `builtin_exec_encoded` never reads capture group metadata.
    let (shared, global, sticky, unicode) = {
        let re = vm
            .heap
            .regexp(rx)
            .ok_or_else(|| EcmaError::TypeError("Expected RegExp receiver".into()))?;
        (
            Arc::clone(&re.shared),
            re.global,
            re.sticky,
            re.flags.contains('u') || re.flags.contains('v'),
        )
    };
    let subject = s_val
        .as_handle()
        .ok_or_else(|| EcmaError::TypeError("Expected string receiver".into()))?;
    let units = vm.heap.str_utf16_len(subject).unwrap_or(0);
    let gc_runs = vm.heap.gc_runs();
    let (len, encoded) = match subject_cache {
        CachedSubject::Ascii => (units, false),
        CachedSubject::NonAscii { text, encoded, .. } => (text.len(), *encoded),
    };
    if len > MAX_INPUT_BYTES {
        return Err(EcmaError::RangeError(
            "RegExp input exceeds maximum allowed length".into(),
        ));
    }
    let stateful = global || sticky;
    let start = if !stateful {
        0
    } else if last_index > units {
        set_regexp_last_index_strict(vm, rx, 0)?;
        return Ok(false);
    } else {
        match subject_cache {
            CachedSubject::Ascii => last_index,
            CachedSubject::NonAscii {
                text,
                encoded,
                pua_surrogates,
                ..
            } => vm.cur_realm.regexp_fast.utf16_to_byte_cached(
                subject,
                gc_runs,
                text,
                last_index,
                unicode,
                *encoded,
                *pua_surrogates,
                unicode,
            ),
        }
    };
    let cached = if stateful || encoded {
        None
    } else if let Some(Ok(regex)) = shared.compiled.get() {
        cached_match(vm, regex, subject, captures, spans)
    } else {
        None
    };
    let matched = match cached {
        Some(matched) => matched,
        None => {
            let anchored = if sticky && shared.fast.is_none() {
                sticky_anchored(&shared)?
            } else {
                None
            };
            let found = match subject_cache {
                CachedSubject::Ascii => {
                    let s = text(vm, s_val)?;
                    match_into(
                        &shared,
                        anchored.as_deref(),
                        &s,
                        start,
                        sticky,
                        captures,
                        false,
                        spans,
                    )
                }
                CachedSubject::NonAscii {
                    text,
                    encoded: true,
                    ..
                } => {
                    if let Some(FastMatcher::AnchoredCodepointClassPlus { ranges, negated }) =
                        shared.fast.as_ref()
                        && let Some(matched) = match_utf16_fast_anchored_class_plus(
                            vm, subject, text, start, ranges, *negated, spans,
                        )
                    {
                        Ok(matched)
                    } else {
                        match_into(
                            &shared,
                            anchored.as_deref(),
                            text,
                            start,
                            sticky,
                            captures,
                            true,
                            spans,
                        )
                    }
                }
                CachedSubject::NonAscii {
                    text,
                    encoded: false,
                    ..
                } => match_into(
                    &shared,
                    anchored.as_deref(),
                    text,
                    start,
                    sticky,
                    captures,
                    false,
                    spans,
                ),
            };
            let matched = match found {
                Ok(matched) => matched,
                Err(error) => {
                    if stateful {
                        set_regexp_last_index_strict(vm, rx, 0)?;
                    }
                    return Err(error);
                }
            };
            if !stateful
                && !encoded
                && let Some(Ok(regex)) = shared.compiled.get()
            {
                let kept = (captures || !matched).then_some(spans.as_slice());
                vm.store_last_regexp_hit(regex, subject, 0, matched, kept);
                vm.store_regexp_results_cache(regex, subject, 0, matched, kept);
            }
            matched
        }
    };
    if stateful {
        let next = match spans.first() {
            Some(&Some((_, end))) if matched => match subject_cache {
                CachedSubject::Ascii => end,
                CachedSubject::NonAscii {
                    text,
                    encoded,
                    pua_surrogates,
                    ..
                } => vm.cur_realm.regexp_fast.byte_to_utf16_cached(
                    subject,
                    gc_runs,
                    text,
                    end,
                    unicode,
                    *encoded,
                    *pua_surrogates,
                ),
            },
            _ => 0,
        };
        set_regexp_last_index_strict(vm, rx, next)?;
    }
    if matched {
        match subject_cache {
            CachedSubject::NonAscii {
                text,
                encoded: true,
                pua_surrogates,
                ..
            } => record_statics_encoded(vm, s_val, text, unicode, *pua_surrogates, spans),
            _ if captures => record_statics(vm, s_val, spans),
            _ => {
                if let Some(Ok(regex)) = shared.compiled.get() {
                    vm.record_regexp_match_lazy(subject, Arc::clone(regex), start);
                } else {
                    record_statics(vm, s_val, spans);
                }
            }
        }
    }
    Ok(matched)
}

/// Runs every `exec` that `replace` or global `match` performs, collects the spans, writes
/// `lastIndex`, and records the statics. Returns the number of spans per match, or 0.
#[allow(clippy::too_many_arguments)]
fn collect(
    vm: &mut Vm,
    rx: Handle,
    pat: &Pattern,
    s_val: JsValue,
    encoded: Option<&str>,
    pua_surrogates: bool,
    spans: &mut Vec<Span>,
) -> EcmaResult<usize> {
    let anchored = pat.anchored()?;
    let subject = s_val
        .as_handle()
        .ok_or_else(|| EcmaError::TypeError("Expected string receiver".into()))?;
    let (s, ascii) = text_and_ascii(vm, s_val)?;
    let len = encoded.map_or(s.len(), str::len);
    let mut pos = 0;
    let mut in_range = true;
    if pat.sticky && !pat.global {
        if let Some(enc) = encoded {
            let max_u16 = pua_byte_to_utf16(enc, len, pat.unicode, pua_surrogates);
            in_range = pat.last_index <= max_u16;
            pos = pua_utf16_to_byte(enc, pat.last_index, pat.unicode, pua_surrogates);
        } else {
            in_range = pat.last_index <= byte_to_utf16_offset(&s, ascii, len);
            pos = if ascii {
                pat.last_index.min(len)
            } else {
                utf16_offset_to_byte_ceil(&s, pat.last_index)
            };
        }
    }
    let mut stride = 0;
    let mut last_end = 0;
    // A preceding `test` or `exec` on the same string leaves its spans here.
    let cached = if pat.global || pat.sticky || encoded.is_some() {
        None
    } else if let Some(Ok(regex)) = pat.shared.compiled.get() {
        match vm.lookup_last_regexp_hit(regex, subject, 0) {
            Some((false, _)) => Some(false),
            Some((true, Some(hit))) if !hit.is_empty() => {
                spans.extend_from_slice(hit);
                Some(true)
            }
            _ => None,
        }
    } else {
        None
    };
    if cached.is_some() {
        stride = spans.len();
    }
    while cached.is_none() && in_range {
        vm.consume_fuel()?;
        vm.check_stop_signal()?;
        let before = spans.len();
        let matched = if let Some(enc) = encoded {
            if let Some(FastMatcher::AnchoredCodepointClassPlus { ranges, negated }) =
                pat.shared.fast.as_ref()
                && let Some(hit) = match_utf16_fast_anchored_class_plus(
                    vm, subject, enc, pos, ranges, *negated, spans,
                )
            {
                hit
            } else {
                match_into(
                    &pat.shared,
                    anchored.as_deref(),
                    enc,
                    pos,
                    pat.sticky,
                    true,
                    true,
                    spans,
                )?
            }
        } else {
            let s = text(vm, s_val)?;
            match_into(
                &pat.shared,
                anchored.as_deref(),
                &s,
                pos,
                pat.sticky,
                true,
                false,
                spans,
            )?
        };
        if !matched {
            break;
        }
        stride = spans.len() - before;
        if spans.len().saturating_mul(std::mem::size_of::<Span>()) > vm.heap.max_heap_bytes() {
            return Err(EcmaError::OutOfMemory);
        }
        let Some(&Some((start, end))) = spans.get(before) else {
            break;
        };
        last_end = end;
        if !pat.global {
            break;
        }
        pos = if start != end {
            end
        } else if end >= len {
            break;
        } else if let Some(enc) = encoded {
            ceil_char_boundary(enc, end + 1)
        } else {
            ceil_char_boundary(&text(vm, s_val)?, end + 1)
        };
    }
    if cached.is_none()
        && encoded.is_none()
        && !pat.global
        && !pat.sticky
        && let Some(Ok(regex)) = pat.shared.compiled.get()
    {
        vm.store_last_regexp_hit(regex, subject, 0, !spans.is_empty(), Some(spans.as_slice()));
    }
    if pat.global || pat.sticky {
        let next = if pat.global || spans.is_empty() {
            0
        } else if let Some(enc) = encoded {
            pua_byte_to_utf16(enc, last_end, pat.unicode, pua_surrogates)
        } else {
            byte_to_utf16_offset(&text(vm, s_val)?, ascii, last_end)
        };
        set_regexp_last_index(vm, rx, next);
    }
    if stride > 0 {
        let last_caps = &spans[spans.len() - stride..];
        if let Some(enc) = encoded {
            record_statics_encoded(vm, s_val, enc, pat.unicode, pua_surrogates, last_caps);
        } else {
            record_statics(vm, s_val, last_caps);
        }
    }
    Ok(stride)
}

/// Appends `part`, keeping the result within `max_len` bytes.
fn push(out: &mut String, part: &str, max_len: usize) -> EcmaResult<()> {
    if out.len().saturating_add(part.len()) > max_len {
        return Err(EcmaError::RangeError("Invalid string length".into()));
    }
    out.push_str(part);
    Ok(())
}

/// Appends the expansion of a replacement template (`GetSubstitution`) for one match.
/// `caps[0]` is the whole match and `groups` describes the named captures.
pub(crate) fn expand_replacement(
    out: &mut String,
    template: &str,
    input: &str,
    caps: &[Span],
    groups: Option<&NamedGroups>,
    max_len: usize,
) -> EcmaResult<()> {
    let (start, end) = caps.first().copied().flatten().unwrap_or_default();
    let group = |i: usize| {
        caps.get(i)
            .copied()
            .flatten()
            .and_then(|(a, b)| input.get(a..b))
    };
    let count = caps.len().saturating_sub(1);
    let bytes = template.as_bytes();
    let digit = |i: usize| {
        bytes
            .get(i)
            .filter(|b| b.is_ascii_digit())
            .map(|b| usize::from(b - b'0'))
    };
    let mut done = 0;
    let mut i = 0;
    while let Some(found) = bytes
        .get(i..)
        .and_then(|rest| rest.iter().position(|&b| b == b'$'))
    {
        i += found;
        let (value, width) = match bytes.get(i + 1) {
            Some(b'$') => ("$", 2),
            Some(b'&') => (group(0).unwrap_or_default(), 2),
            Some(b'`') => (input.get(..start).unwrap_or_default(), 2),
            Some(b'\'') => (input.get(end..).unwrap_or_default(), 2),
            Some(b'<') if groups.is_some() => match template[i + 2..].find('>') {
                Some(close) => {
                    let name = &template[i + 2..i + 2 + close];
                    let value = groups
                        .and_then(|g| g.names.iter().find(|(n, _)| n == name))
                        .and_then(|(_, indices)| indices.iter().find_map(|&idx| group(idx)));
                    (value.unwrap_or_default(), close + 3)
                }
                None => ("$<", 2),
            },
            _ => {
                let one = digit(i + 1);
                let two = one.zip(digit(i + 2)).map(|(a, b)| a * 10 + b);
                if let Some(n) = two.filter(|&n| n >= 1 && n <= count) {
                    (group(n).unwrap_or_default(), 3)
                } else if let Some(n) = one.filter(|&n| n >= 1 && n <= count) {
                    (group(n).unwrap_or_default(), 2)
                } else {
                    // Not a substitution. The `$` stays with the text that follows.
                    i += 1;
                    continue;
                }
            }
        };
        push(out, &template[done..i], max_len)?;
        push(out, value, max_len)?;
        i += width;
        done = i;
    }
    push(out, &template[done..], max_len)
}

/// Creates the null-prototype `groups` object from the capture values of one match. Of
/// duplicate names, the participating capture supplies the value.
pub(crate) fn groups_object(
    vm: &mut Vm,
    groups: &NamedGroups,
    captures: &[JsValue],
) -> EcmaResult<JsValue> {
    let value = |indices: &[usize]| {
        indices
            .iter()
            .filter_map(|&i| captures.get(i).copied())
            .find(|v| !v.is_undefined())
            .unwrap_or_else(JsValue::undefined)
    };
    if let Some(shape) = groups.shape {
        if groups.names.len() <= 8 {
            let mut buf = [JsValue::undefined(); 8];
            for (slot, (_, i)) in buf.iter_mut().zip(&groups.names) {
                *slot = value(i);
            }
            let slots = buf.get(..groups.names.len()).unwrap_or(&[]);
            return vm
                .heap
                .alloc_object_with_slots(None, shape, slots)
                .map(JsValue::from_handle);
        }
        let slots: Vec<JsValue> = groups.names.iter().map(|(_, i)| value(i)).collect();
        return vm
            .heap
            .alloc_object_with_slots(None, shape, &slots)
            .map(JsValue::from_handle);
    }
    let desc = PropertyDescriptor::data(PropertyAttributes::new(true, true, true));
    let obj = vm.heap.alloc_object(None)?;
    for (name, indices) in &groups.names {
        let _ = vm
            .heap
            .define_property(obj, name, value(indices), desc, &mut vm.shapes)?;
    }
    Ok(JsValue::from_handle(obj))
}

/// `RegExp.prototype[Symbol.replace]` for an [`unmodified`] regex. `s_val` is a flat string
/// and `replacement` is a flat string or a function. Returns `None` for an oversized subject.
pub(crate) fn replace(
    vm: &mut Vm,
    rx: Handle,
    s_val: JsValue,
    replacement: JsValue,
    functional: bool,
) -> EcmaResult<Option<JsValue>> {
    vm.check_native_stack()?;
    if text(vm, s_val)?.len() > MAX_INPUT_BYTES {
        return Ok(None);
    }
    let pat = pattern(vm, rx)?;
    let (encoded, pua_surrogates) = {
        let src = vm.heap.regexp(rx).map_or("", |re| re.source.as_str());
        match encode_subject_if_needed(vm, s_val, pat.unicode, src) {
            Some((s, pua)) => (Some(s), pua),
            None => (None, false),
        }
    };
    let mut spans = std::mem::take(&mut vm.cur_realm.regexp_fast.spans);
    spans.clear();
    if functional && pat.global && !pat.sticky && encoded.is_none() && pat.info.groups.is_none() {
        let res = replace_global_streaming(vm, rx, &pat, s_val, replacement, &mut spans);
        vm.cur_realm.regexp_fast.spans = spans;
        return res.map(Some);
    }
    let stride = collect(
        vm,
        rx,
        &pat,
        s_val,
        encoded.as_deref(),
        pua_surrogates,
        &mut spans,
    )?;
    if stride == 0 {
        vm.cur_realm.regexp_fast.spans = spans;
        return Ok(Some(s_val));
    }
    let max_len = vm.heap.max_heap_bytes();
    let result_val = if functional {
        let roots = [s_val, replacement, JsValue::from_handle(rx)];
        vm.with_temp_roots(&roots, |vm| {
            replace_with_function(
                vm,
                pat.info.groups.as_ref(),
                pat.unicode,
                pua_surrogates,
                s_val,
                encoded.as_deref(),
                replacement,
                &spans,
                stride,
            )
        })?
    } else if encoded.is_some() || js_string_has_lone_surrogate(vm, replacement) {
        let subject_u16 = js_string_to_utf16_vec(vm, s_val)?;
        let template_u16 = js_string_to_utf16_vec(vm, replacement)?;
        let mut out = Vec::with_capacity(subject_u16.len());
        let mut copied = 0usize;
        for caps in spans.chunks_exact(stride) {
            let Some((start, end)) = caps.first().copied().flatten() else {
                continue;
            };
            if start >= copied {
                if let Some(enc) = encoded.as_deref() {
                    push_encoded_slice_to_utf16(
                        &mut out,
                        enc,
                        &subject_u16,
                        pat.unicode,
                        pua_surrogates,
                        copied,
                        start,
                        max_len,
                    )?;
                } else {
                    push_utf16_slice(
                        &mut out,
                        subject_u16.get(copied..start).unwrap_or_default(),
                        max_len,
                    )?;
                }
                expand_replacement_utf16(
                    &mut out,
                    &template_u16,
                    encoded.as_deref(),
                    pat.unicode,
                    pua_surrogates,
                    &subject_u16,
                    caps,
                    pat.info.groups.as_ref(),
                    max_len,
                )?;
                copied = end;
            }
        }
        if let Some(enc) = encoded.as_deref() {
            push_encoded_slice_to_utf16(
                &mut out,
                enc,
                &subject_u16,
                pat.unicode,
                pua_surrogates,
                copied,
                enc.len(),
                max_len,
            )?;
        } else {
            push_utf16_slice(
                &mut out,
                subject_u16.get(copied..).unwrap_or_default(),
                max_len,
            )?;
        }
        vm.heap
            .alloc_utf16_string_vec(out)
            .map(JsValue::from_handle)?
    } else {
        let s = text(vm, s_val)?;
        let template = text(vm, replacement)?;
        let mut out = String::with_capacity(s.len());
        let mut copied = 0;
        for caps in spans.chunks_exact(stride) {
            let Some((start, end)) = caps.first().copied().flatten() else {
                continue;
            };
            if start >= copied {
                push(&mut out, &s[copied..start], max_len)?;
                expand_replacement(
                    &mut out,
                    &template,
                    &s,
                    caps,
                    pat.info.groups.as_ref(),
                    max_len,
                )?;
                copied = end;
            }
        }
        push(&mut out, &s[copied..], max_len)?;
        vm.heap.alloc_string(out)?
    };
    vm.cur_realm.regexp_fast.spans = spans;
    Ok(Some(result_val))
}

#[inline]
fn alloc_ascii_substring_fast(
    vm: &mut Vm,
    sh: Handle,
    s_val: JsValue,
    total_len: usize,
    start: usize,
    end: usize,
) -> EcmaResult<JsValue> {
    let len = end.saturating_sub(start);
    if len == 0 {
        return vm.heap.alloc_inline_ascii(b"").map(JsValue::from_handle);
    }
    if start == 0 && end == total_len {
        return Ok(s_val);
    }
    if len == 1
        && let Some(byte) = vm
            .heap
            .string_as_flat_str(sh)
            .and_then(|s| s.as_bytes().get(start).copied())
    {
        return vm.get_or_alloc_ascii_char(byte);
    }
    if len <= 16
        && let Some(bytes) = vm
            .heap
            .string_as_flat_str(sh)
            .and_then(|s| s.as_bytes().get(start..end))
    {
        let mut buf = [0u8; 16];
        buf[..len].copy_from_slice(bytes);
        return vm
            .heap
            .alloc_inline_ascii(&buf[..len])
            .map(JsValue::from_handle);
    }
    vm.heap
        .alloc_sliced_string(sh, start, end)
        .map(JsValue::from_handle)
}

#[inline(always)]
fn call_replace_cb(
    vm: &mut Vm,
    cb: JsValue,
    #[cfg(feature = "jit")] fast_cb: &mut Option<Box<crate::vm::FastJsComparator>>,
    args: &[JsValue],
) -> EcmaResult<JsValue> {
    #[cfg(feature = "jit")]
    if let Some(fast) = fast_cb.as_deref_mut() {
        return vm.call_fast_callback(fast, cb, args);
    }
    vm.call_compiled_direct(cb, JsValue::undefined(), args)
}

/// Streams global `RegExp.prototype[Symbol.replace]` with a callback over a plain
/// (unencoded) string without collecting all match spans into a `Vec` up front.
/// `lastIndex` is reset to `0` once before the loop and never overwritten afterward,
/// so callback mutations (e.g. `re.lastIndex = 7; re.exec('zz')`) are preserved.
fn replace_global_streaming(
    vm: &mut Vm,
    rx: Handle,
    pat: &Pattern,
    s_val: JsValue,
    function: JsValue,
    spans: &mut Vec<Span>,
) -> EcmaResult<JsValue> {
    let sh = s_val
        .as_handle()
        .filter(|h| h.kind() == HeapKind::String)
        .ok_or_else(|| EcmaError::TypeError("Expected string receiver".into()))?;
    let ascii = vm.heap.string_is_ascii(sh);
    let s_total_len = text(vm, s_val)?.len();
    let max_len = vm.heap.max_heap_bytes();
    set_regexp_last_index(vm, rx, 0);
    vm.with_temp_roots(&[s_val, function, JsValue::from_handle(rx)], |vm| {
        let s_handle_ascii = ascii.then_some(sh);
        let mut use_stack_out = ascii && s_total_len <= 64;
        let mut stack_out = [0u8; 64];
        let mut stack_len = 0usize;
        let mut out = if use_stack_out {
            String::new()
        } else {
            String::with_capacity(s_total_len)
        };
        let mut out_u16: Option<Vec<u16>> = None;
        let mut copied = 0usize;
        let mut search_pos = 0usize;
        let mut byte = 0usize;
        let mut unit = 0usize;
        let mut matched_any = false;
        let mut iter = 0usize;
        const STACK_ARGS_MAX: usize = 16;
        let mut stack_args = [JsValue::undefined(); STACK_ARGS_MAX];
        let mut args: Vec<JsValue> = Vec::new();
        #[cfg(feature = "jit")]
        let mut fast_cb: Option<Box<crate::vm::FastJsComparator>> = None;
        let res = (|| -> EcmaResult<JsValue> {
            loop {
                vm.consume_fuel()?;
                vm.check_stop_signal()?;
                spans.clear();
                let matched = {
                    let s = text(vm, s_val)?;
                    match_into(&pat.shared, None, &s, search_pos, false, true, false, spans)?
                };
                if !matched {
                    break;
                }
                let Some(&Some((start, end))) = spans.first() else {
                    break;
                };
                matched_any = true;
                let stride = spans.len();
                record_statics(vm, s_val, spans);
                let arg_count = stride + 2;
                #[cfg(feature = "jit")]
                if iter == 16 && fast_cb.is_none() {
                    fast_cb =
                        vm.prepare_fast_callback(function, JsValue::undefined(), arg_count, 64);
                }
                let result = if stride == 1 {
                    let m_val = if let Some(sh) = s_handle_ascii {
                        alloc_ascii_substring_fast(vm, sh, s_val, s_total_len, start, end)?
                    } else {
                        alloc_substring(vm, s_val, start, end)?
                    };
                    if ascii {
                        unit = start;
                    } else {
                        let s = text(vm, s_val)?;
                        unit += byte_to_utf16_offset(&s[byte..], false, start - byte);
                    }
                    byte = start;
                    let fixed = [m_val, Vm::number_to_value(unit as f64), s_val];
                    call_replace_cb(
                        vm,
                        function,
                        #[cfg(feature = "jit")]
                        &mut fast_cb,
                        &fixed,
                    )?
                } else if arg_count <= STACK_ARGS_MAX {
                    let iter_mark = vm.save_roots();
                    for (idx, span) in spans.iter().enumerate() {
                        let v = match *span {
                            Some((a, b)) => {
                                let part = if let Some(sh) = s_handle_ascii {
                                    alloc_ascii_substring_fast(vm, sh, s_val, s_total_len, a, b)?
                                } else {
                                    alloc_substring(vm, s_val, a, b)?
                                };
                                vm.push_root(part);
                                part
                            }
                            None => JsValue::undefined(),
                        };
                        stack_args[idx] = v;
                    }
                    if ascii {
                        unit = start;
                    } else {
                        let s = text(vm, s_val)?;
                        unit += byte_to_utf16_offset(&s[byte..], false, start - byte);
                    }
                    byte = start;
                    stack_args[stride] = Vm::number_to_value(unit as f64);
                    stack_args[stride + 1] = s_val;
                    let call_res = call_replace_cb(
                        vm,
                        function,
                        #[cfg(feature = "jit")]
                        &mut fast_cb,
                        &stack_args[..arg_count],
                    );
                    vm.restore_roots(iter_mark);
                    call_res?
                } else {
                    let iter_mark = vm.save_roots();
                    args.clear();
                    for span in spans.iter() {
                        let v = match *span {
                            Some((a, b)) => {
                                if let Some(sh) = s_handle_ascii {
                                    alloc_ascii_substring_fast(vm, sh, s_val, s_total_len, a, b)?
                                } else {
                                    alloc_substring(vm, s_val, a, b)?
                                }
                            }
                            None => JsValue::undefined(),
                        };
                        vm.push_root(v);
                        args.push(v);
                    }
                    if ascii {
                        unit = start;
                    } else {
                        let s = text(vm, s_val)?;
                        unit += byte_to_utf16_offset(&s[byte..], false, start - byte);
                    }
                    byte = start;
                    args.push(Vm::number_to_value(unit as f64));
                    args.push(s_val);
                    let call_res = call_replace_cb(
                        vm,
                        function,
                        #[cfg(feature = "jit")]
                        &mut fast_cb,
                        &args,
                    );
                    vm.restore_roots(iter_mark);
                    call_res?
                };
                if let Some(res_h) = result.as_handle().filter(|h| h.kind() == HeapKind::String) {
                    if start >= copied {
                        if out_u16.is_none()
                            && let Some(rep) = vm.heap.string_as_flat_str(res_h)
                            && let Some(s) = vm.heap.string_as_flat_str(sh)
                        {
                            if use_stack_out {
                                let pre = &s.as_bytes()[copied..start];
                                let rep_b = rep.as_bytes();
                                let need = stack_len + pre.len() + rep_b.len();
                                if rep_b.is_ascii() && need <= stack_out.len() {
                                    stack_out[stack_len..stack_len + pre.len()]
                                        .copy_from_slice(pre);
                                    stack_len += pre.len();
                                    stack_out[stack_len..stack_len + rep_b.len()]
                                        .copy_from_slice(rep_b);
                                    stack_len += rep_b.len();
                                } else {
                                    use_stack_out = false;
                                    if let Ok(prev) = std::str::from_utf8(&stack_out[..stack_len]) {
                                        push(&mut out, prev, max_len)?;
                                    }
                                    push(&mut out, &s[copied..start], max_len)?;
                                    push(&mut out, rep, max_len)?;
                                }
                            } else {
                                push(&mut out, &s[copied..start], max_len)?;
                                push(&mut out, rep, max_len)?;
                            }
                        } else {
                            if use_stack_out {
                                use_stack_out = false;
                                if let Ok(prev) = std::str::from_utf8(&stack_out[..stack_len]) {
                                    push(&mut out, prev, max_len)?;
                                }
                            }
                            let has_lone = js_string_has_lone_surrogate(vm, result);
                            if has_lone && out_u16.is_none() {
                                out_u16 = Some(out.encode_utf16().collect());
                            }
                            if let Some(buf) = out_u16.as_mut() {
                                let s = text(vm, s_val)?;
                                let mid: Vec<u16> = s[copied..start].encode_utf16().collect();
                                push_utf16_slice(buf, &mid, max_len)?;
                                let rep_u16 = js_string_to_utf16_vec(vm, result)?;
                                push_utf16_slice(buf, &rep_u16, max_len)?;
                            } else {
                                let rep = text(vm, result)?;
                                push(&mut out, &text(vm, s_val)?[copied..start], max_len)?;
                                push(&mut out, &rep, max_len)?;
                            }
                        }
                        copied = end;
                    }
                } else {
                    let rep_str = vm.to_js_string(result)?;
                    if start >= copied {
                        if use_stack_out {
                            let rep_b = rep_str.as_bytes();
                            let pre_ok = vm.heap.string_as_flat_str(sh).is_some_and(|s| {
                                let pre = &s.as_bytes()[copied..start];
                                let need = stack_len + pre.len() + rep_b.len();
                                if rep_b.is_ascii() && need <= stack_out.len() {
                                    stack_out[stack_len..stack_len + pre.len()]
                                        .copy_from_slice(pre);
                                    stack_len += pre.len();
                                    stack_out[stack_len..stack_len + rep_b.len()]
                                        .copy_from_slice(rep_b);
                                    stack_len += rep_b.len();
                                    true
                                } else {
                                    false
                                }
                            });
                            if !pre_ok {
                                use_stack_out = false;
                                if let Ok(prev) = std::str::from_utf8(&stack_out[..stack_len]) {
                                    push(&mut out, prev, max_len)?;
                                }
                                push(&mut out, &text(vm, s_val)?[copied..start], max_len)?;
                                push(&mut out, &rep_str, max_len)?;
                            }
                        } else if let Some(buf) = out_u16.as_mut() {
                            let s = text(vm, s_val)?;
                            let mid: Vec<u16> = s[copied..start].encode_utf16().collect();
                            push_utf16_slice(buf, &mid, max_len)?;
                            let rep_u16: Vec<u16> = rep_str.encode_utf16().collect();
                            push_utf16_slice(buf, &rep_u16, max_len)?;
                        } else {
                            push(&mut out, &text(vm, s_val)?[copied..start], max_len)?;
                            push(&mut out, &rep_str, max_len)?;
                        }
                        copied = end;
                    }
                }
                if start != end {
                    search_pos = end;
                } else if end >= s_total_len {
                    break;
                } else {
                    let s = text(vm, s_val)?;
                    search_pos = ceil_char_boundary(&s, end + 1);
                }
                iter += 1;
            }
            if !matched_any {
                return Ok(s_val);
            }
            if use_stack_out {
                let fits = {
                    let tail_str = text(vm, s_val)?;
                    let tail = tail_str.as_bytes();
                    let rem = &tail[copied..];
                    if stack_len + rem.len() <= stack_out.len() {
                        stack_out[stack_len..stack_len + rem.len()].copy_from_slice(rem);
                        stack_len += rem.len();
                        true
                    } else {
                        false
                    }
                };
                if fits {
                    return vm
                        .heap
                        .alloc_inline_ascii(&stack_out[..stack_len])
                        .map(JsValue::from_handle);
                }
                if let Ok(prev) = std::str::from_utf8(&stack_out[..stack_len]) {
                    push(&mut out, prev, max_len)?;
                }
            }
            if let Some(mut buf) = out_u16 {
                let s = text(vm, s_val)?;
                let tail: Vec<u16> = s[copied..].encode_utf16().collect();
                push_utf16_slice(&mut buf, &tail, max_len)?;
                return vm
                    .heap
                    .alloc_utf16_string_vec(buf)
                    .map(JsValue::from_handle);
            }
            push(&mut out, &text(vm, s_val)?[copied..], max_len)?;
            vm.heap.alloc_string(out)
        })();
        #[cfg(feature = "jit")]
        if let Some(fast) = fast_cb {
            vm.finish_fast_callback(fast);
        }
        res
    })
}

#[allow(clippy::too_many_arguments)]
fn replace_with_function(
    vm: &mut Vm,
    names: Option<&NamedGroups>,
    unicode: bool,
    pua_surrogates: bool,
    s_val: JsValue,
    encoded: Option<&str>,
    function: JsValue,
    spans: &[Span],
    stride: usize,
) -> EcmaResult<JsValue> {
    vm.check_native_stack()?;
    let match_count = spans.len().checked_div(stride).unwrap_or(0);
    if match_count == 0 {
        return Ok(s_val);
    }
    let max_len = vm.heap.max_heap_bytes();
    let (_, ascii) = text_and_ascii(vm, s_val)?;
    let arg_count = stride + 2 + usize::from(names.is_some());
    let simple_match = stride == 1 && names.is_none();
    vm.with_temp_roots(&[s_val, function], |vm| {
        #[cfg(feature = "jit")]
        let mut fast_cb = if match_count >= 16 {
            vm.prepare_fast_callback(function, JsValue::undefined(), arg_count, match_count)
        } else {
            None
        };
        let res = (|| -> EcmaResult<JsValue> {
            if let Some(enc) = encoded {
                let subject_u16 = js_string_to_utf16_vec(vm, s_val)?;
                let mut out: Vec<u16> = Vec::with_capacity(subject_u16.len());
                let mut copied = 0usize;
                let (mut byte, mut unit) = (0usize, 0usize);
                let mut args = if simple_match {
                    Vec::new()
                } else {
                    Vec::with_capacity(arg_count)
                };
                for (iter, caps) in spans.chunks_exact(stride).enumerate() {
                    if iter & 0x3FF == 0 {
                        vm.check_stop_signal()?;
                    }
                    let Some((start, end)) = caps.first().copied().flatten() else {
                        continue;
                    };
                    let result = if simple_match {
                        let m_val = alloc_encoded_substring(
                            vm,
                            s_val,
                            enc,
                            unicode,
                            pua_surrogates,
                            start,
                            end,
                        )?;
                        unit +=
                            pua_byte_to_utf16(&enc[byte..], start - byte, unicode, pua_surrogates);
                        byte = start;
                        let fixed = [m_val, Vm::number_to_value(unit as f64), s_val];
                        call_replace_cb(
                            vm,
                            function,
                            #[cfg(feature = "jit")]
                            &mut fast_cb,
                            &fixed,
                        )?
                    } else {
                        let iter_mark = vm.save_roots();
                        args.clear();
                        for span in caps {
                            let v = match *span {
                                Some((a, b)) => alloc_encoded_substring(
                                    vm,
                                    s_val,
                                    enc,
                                    unicode,
                                    pua_surrogates,
                                    a,
                                    b,
                                )?,
                                None => JsValue::undefined(),
                            };
                            vm.push_root(v);
                            args.push(v);
                        }
                        unit +=
                            pua_byte_to_utf16(&enc[byte..], start - byte, unicode, pua_surrogates);
                        byte = start;
                        let groups = match names {
                            Some(named) => Some(groups_object(vm, named, &args)?),
                            None => None,
                        };
                        args.push(Vm::number_to_value(unit as f64));
                        args.push(s_val);
                        if let Some(g) = groups {
                            vm.push_root(g);
                            args.push(g);
                        }
                        let call_res = call_replace_cb(
                            vm,
                            function,
                            #[cfg(feature = "jit")]
                            &mut fast_cb,
                            &args,
                        );
                        vm.restore_roots(iter_mark);
                        call_res?
                    };
                    let result_val = if result
                        .as_handle()
                        .is_some_and(|h| h.kind() == HeapKind::String)
                    {
                        result
                    } else {
                        let s = vm.to_js_string(result)?;
                        vm.heap.alloc_string(s)?
                    };
                    if start >= copied {
                        push_encoded_slice_to_utf16(
                            &mut out,
                            enc,
                            &subject_u16,
                            unicode,
                            pua_surrogates,
                            copied,
                            start,
                            max_len,
                        )?;
                        let rep_u16 = js_string_to_utf16_vec(vm, result_val)?;
                        push_utf16_slice(&mut out, &rep_u16, max_len)?;
                        copied = end;
                    }
                }
                push_encoded_slice_to_utf16(
                    &mut out,
                    enc,
                    &subject_u16,
                    unicode,
                    pua_surrogates,
                    copied,
                    enc.len(),
                    max_len,
                )?;
                return vm
                    .heap
                    .alloc_utf16_string_vec(out)
                    .map(JsValue::from_handle);
            }
            let s_handle_ascii = if ascii {
                s_val.as_handle().filter(|h| h.kind() == HeapKind::String)
            } else {
                None
            };
            let s_total_len = text(vm, s_val)?.len();
            let mut use_stack_out = ascii && s_total_len <= 64;
            let mut stack_out = [0u8; 64];
            let mut stack_len = 0usize;
            let mut out = if use_stack_out {
                String::new()
            } else {
                String::with_capacity(s_total_len)
            };
            let mut out_u16: Option<Vec<u16>> = None;
            let mut copied = 0;
            // Byte offset and its UTF-16 offset, advanced match by match.
            let (mut byte, mut unit) = (0, 0);
            const STACK_ARGS_MAX: usize = 16;
            let use_stack_args = !simple_match && names.is_none() && arg_count <= STACK_ARGS_MAX;
            let mut stack_args = [JsValue::undefined(); STACK_ARGS_MAX];
            let mut args = if simple_match || use_stack_args {
                Vec::new()
            } else {
                Vec::with_capacity(arg_count)
            };
            for (iter, caps) in spans.chunks_exact(stride).enumerate() {
                if iter & 0x3FF == 0 {
                    vm.check_stop_signal()?;
                }
                let Some((start, end)) = caps.first().copied().flatten() else {
                    continue;
                };
                let result = if simple_match {
                    let m_val = if let Some(sh) = s_handle_ascii {
                        alloc_ascii_substring_fast(vm, sh, s_val, s_total_len, start, end)?
                    } else {
                        alloc_substring(vm, s_val, start, end)?
                    };
                    if ascii {
                        unit = start;
                    } else {
                        let s = text(vm, s_val)?;
                        unit += byte_to_utf16_offset(&s[byte..], false, start - byte);
                    }
                    byte = start;
                    let fixed = [m_val, Vm::number_to_value(unit as f64), s_val];
                    call_replace_cb(
                        vm,
                        function,
                        #[cfg(feature = "jit")]
                        &mut fast_cb,
                        &fixed,
                    )?
                } else if use_stack_args {
                    let iter_mark = vm.save_roots();
                    for (idx, span) in caps.iter().enumerate() {
                        let v = match *span {
                            Some((a, b)) => {
                                let part = if let Some(sh) = s_handle_ascii {
                                    alloc_ascii_substring_fast(vm, sh, s_val, s_total_len, a, b)?
                                } else {
                                    alloc_substring(vm, s_val, a, b)?
                                };
                                vm.push_root(part);
                                part
                            }
                            None => JsValue::undefined(),
                        };
                        stack_args[idx] = v;
                    }
                    if ascii {
                        unit = start;
                    } else {
                        let s = text(vm, s_val)?;
                        unit += byte_to_utf16_offset(&s[byte..], false, start - byte);
                    }
                    byte = start;
                    stack_args[stride] = Vm::number_to_value(unit as f64);
                    stack_args[stride + 1] = s_val;
                    let call_res = call_replace_cb(
                        vm,
                        function,
                        #[cfg(feature = "jit")]
                        &mut fast_cb,
                        &stack_args[..stride + 2],
                    );
                    vm.restore_roots(iter_mark);
                    call_res?
                } else {
                    let iter_mark = vm.save_roots();
                    args.clear();
                    for span in caps {
                        let v = match *span {
                            Some((a, b)) => {
                                if let Some(sh) = s_handle_ascii {
                                    alloc_ascii_substring_fast(vm, sh, s_val, s_total_len, a, b)?
                                } else {
                                    alloc_substring(vm, s_val, a, b)?
                                }
                            }
                            None => JsValue::undefined(),
                        };
                        vm.push_root(v);
                        args.push(v);
                    }
                    if ascii {
                        unit = start;
                    } else {
                        let s = text(vm, s_val)?;
                        unit += byte_to_utf16_offset(&s[byte..], false, start - byte);
                    }
                    byte = start;
                    let groups = match names {
                        Some(named) => Some(groups_object(vm, named, &args)?),
                        None => None,
                    };
                    args.push(Vm::number_to_value(unit as f64));
                    args.push(s_val);
                    if let Some(g) = groups {
                        vm.push_root(g);
                        args.push(g);
                    }
                    let call_res = call_replace_cb(
                        vm,
                        function,
                        #[cfg(feature = "jit")]
                        &mut fast_cb,
                        &args,
                    );
                    vm.restore_roots(iter_mark);
                    call_res?
                };
                let result_val = if result
                    .as_handle()
                    .is_some_and(|h| h.kind() == HeapKind::String)
                {
                    result
                } else {
                    let s = vm.to_js_string(result)?;
                    vm.heap.alloc_string(s)?
                };
                if start >= copied {
                    if out_u16.is_none()
                        && let Some(res_h) = result_val.as_handle()
                        && let Some(rep) = vm.heap.string_as_flat_str(res_h)
                        && let Some(sh) = s_val.as_handle()
                        && let Some(s) = vm.heap.string_as_flat_str(sh)
                    {
                        if use_stack_out {
                            let pre = &s.as_bytes()[copied..start];
                            let rep_b = rep.as_bytes();
                            let need = stack_len + pre.len() + rep_b.len();
                            if rep_b.is_ascii() && need <= stack_out.len() {
                                stack_out[stack_len..stack_len + pre.len()].copy_from_slice(pre);
                                stack_len += pre.len();
                                stack_out[stack_len..stack_len + rep_b.len()]
                                    .copy_from_slice(rep_b);
                                stack_len += rep_b.len();
                            } else {
                                use_stack_out = false;
                                if let Ok(prev) = std::str::from_utf8(&stack_out[..stack_len]) {
                                    push(&mut out, prev, max_len)?;
                                }
                                push(&mut out, &s[copied..start], max_len)?;
                                push(&mut out, rep, max_len)?;
                            }
                        } else {
                            push(&mut out, &s[copied..start], max_len)?;
                            push(&mut out, rep, max_len)?;
                        }
                    } else {
                        if use_stack_out {
                            use_stack_out = false;
                            if let Ok(prev) = std::str::from_utf8(&stack_out[..stack_len]) {
                                push(&mut out, prev, max_len)?;
                            }
                        }
                        let has_lone = js_string_has_lone_surrogate(vm, result_val);
                        if has_lone && out_u16.is_none() {
                            out_u16 = Some(out.encode_utf16().collect());
                        }
                        if let Some(buf) = out_u16.as_mut() {
                            let s = text(vm, s_val)?;
                            let mid: Vec<u16> = s[copied..start].encode_utf16().collect();
                            push_utf16_slice(buf, &mid, max_len)?;
                            let rep_u16 = js_string_to_utf16_vec(vm, result_val)?;
                            push_utf16_slice(buf, &rep_u16, max_len)?;
                        } else {
                            let rep = text(vm, result_val)?;
                            push(&mut out, &text(vm, s_val)?[copied..start], max_len)?;
                            push(&mut out, &rep, max_len)?;
                        }
                    }
                    copied = end;
                }
            }
            if use_stack_out {
                let fits = {
                    let tail_str = text(vm, s_val)?;
                    let tail = tail_str.as_bytes();
                    let rem = &tail[copied..];
                    if stack_len + rem.len() <= stack_out.len() {
                        stack_out[stack_len..stack_len + rem.len()].copy_from_slice(rem);
                        stack_len += rem.len();
                        true
                    } else {
                        false
                    }
                };
                if fits {
                    return vm
                        .heap
                        .alloc_inline_ascii(&stack_out[..stack_len])
                        .map(JsValue::from_handle);
                }
                if let Ok(prev) = std::str::from_utf8(&stack_out[..stack_len]) {
                    push(&mut out, prev, max_len)?;
                }
            }
            if let Some(mut buf) = out_u16 {
                let s = text(vm, s_val)?;
                let tail: Vec<u16> = s[copied..].encode_utf16().collect();
                push_utf16_slice(&mut buf, &tail, max_len)?;
                return vm
                    .heap
                    .alloc_utf16_string_vec(buf)
                    .map(JsValue::from_handle);
            }
            push(&mut out, &text(vm, s_val)?[copied..], max_len)?;
            vm.heap.alloc_string(out)
        })();
        #[cfg(feature = "jit")]
        if let Some(fast) = fast_cb {
            vm.finish_fast_callback(fast);
        }
        res
    })
}

/// Global `RegExp.prototype[Symbol.match]` for an [`unmodified`] regex.
pub(crate) fn match_global(vm: &mut Vm, rx: Handle, s_val: JsValue) -> EcmaResult<Option<JsValue>> {
    if text(vm, s_val)?.len() > MAX_INPUT_BYTES {
        return Ok(None);
    }
    let pat = pattern(vm, rx)?;
    let (encoded, pua_surrogates) = {
        let src = vm.heap.regexp(rx).map_or("", |re| re.source.as_str());
        match encode_subject_if_needed(vm, s_val, pat.unicode, src) {
            Some((s, pua)) => (Some(s), pua),
            None => (None, false),
        }
    };
    let mut spans = std::mem::take(&mut vm.cur_realm.regexp_fast.spans);
    spans.clear();
    let stride = collect(
        vm,
        rx,
        &pat,
        s_val,
        encoded.as_deref(),
        pua_surrogates,
        &mut spans,
    )?;
    let result = if let Some(count) = spans.len().checked_div(stride) {
        let mut items = vm.rooted_vec_with_capacity(count);
        for caps in spans.chunks_exact(stride) {
            let (a, b) = caps.first().copied().flatten().unwrap_or_default();
            let part = match encoded.as_deref() {
                Some(enc) => {
                    alloc_encoded_substring(vm, s_val, enc, pat.unicode, pua_surrogates, a, b)?
                }
                None => alloc_substring(vm, s_val, a, b)?,
            };
            items.push(vm, part);
        }
        let arr_items = items.take(vm);
        JsValue::from_handle(vm.heap.alloc_array(arr_items)?)
    } else {
        JsValue::null()
    };
    vm.cur_realm.regexp_fast.spans = spans;
    Ok(Some(result))
}

/// `RegExp.prototype[Symbol.search]` for an [`unmodified`] regex. `lastIndex` is restored by
/// the algorithm, so it is neither read nor written.
pub(crate) fn search(vm: &mut Vm, rx: Handle, s_val: JsValue) -> EcmaResult<Option<JsValue>> {
    if text(vm, s_val)?.len() > MAX_INPUT_BYTES {
        return Ok(None);
    }
    let pat = pattern(vm, rx)?;
    let (encoded, pua_surrogates) = {
        let src = vm.heap.regexp(rx).map_or("", |re| re.source.as_str());
        match encode_subject_if_needed(vm, s_val, pat.unicode, src) {
            Some((s, pua)) => (Some(s), pua),
            None => (None, false),
        }
    };
    let mut spans = std::mem::take(&mut vm.cur_realm.regexp_fast.spans);
    spans.clear();
    let index = if let Some(enc) = encoded.as_deref() {
        let matched = if let Some(subject) = s_val.as_handle()
            && let Some(FastMatcher::AnchoredCodepointClassPlus { ranges, negated }) =
                pat.shared.fast.as_ref()
            && let Some(hit) = match_utf16_fast_anchored_class_plus(
                vm, subject, enc, 0, ranges, *negated, &mut spans,
            ) {
            hit
        } else {
            match_into(
                &pat.shared,
                None,
                enc,
                0,
                pat.sticky,
                true,
                true,
                &mut spans,
            )?
        };
        let idx = if matched {
            let at = spans.first().copied().flatten().map_or(0, |m| m.0);
            pua_byte_to_utf16(enc, at, pat.unicode, pua_surrogates) as f64
        } else {
            -1.0
        };
        record_statics_encoded(vm, s_val, enc, pat.unicode, pua_surrogates, &spans);
        idx
    } else {
        let (s, ascii) = text_and_ascii(vm, s_val)?;
        let idx = if match_into(
            &pat.shared,
            None,
            &s,
            0,
            pat.sticky,
            true,
            false,
            &mut spans,
        )? {
            let at = spans.first().copied().flatten().map_or(0, |m| m.0);
            byte_to_utf16_offset(&s, ascii, at) as f64
        } else {
            -1.0
        };
        record_statics(vm, s_val, &spans);
        idx
    };
    vm.cur_realm.regexp_fast.spans = spans;
    Ok(Some(Vm::number_to_value(index)))
}

/// `RegExp.prototype[Symbol.split]` for an [`unmodified`] regex with the intrinsic species.
/// The sticky splitter matches exactly where a forward search finds its next match.
pub(crate) fn split(
    vm: &mut Vm,
    rx: Handle,
    s_val: JsValue,
    limit: u32,
) -> EcmaResult<Option<JsValue>> {
    let raw_size = text(vm, s_val)?.len();
    if raw_size > MAX_INPUT_BYTES {
        return Ok(None);
    }
    let pat = pattern(vm, rx)?;
    let (encoded, pua_surrogates) = {
        let src = vm.heap.regexp(rx).map_or("", |re| re.source.as_str());
        match encode_subject_if_needed(vm, s_val, pat.unicode, src) {
            Some((s, pua)) => (Some(s), pua),
            None => (None, false),
        }
    };
    let size = encoded.as_deref().map_or(raw_size, str::len);
    let limit = limit as usize;
    let mut spans = std::mem::take(&mut vm.cur_realm.regexp_fast.spans);
    spans.clear();
    let mut parts: Vec<Span> = Vec::new();
    let (mut p, mut q) = (0, 0);
    while q < size && parts.len() < limit {
        vm.consume_fuel()?;
        vm.check_stop_signal()?;
        spans.clear();
        let (matched, next) = if let Some(enc) = encoded.as_deref() {
            let matched = if let Some(subject) = s_val.as_handle()
                && let Some(FastMatcher::AnchoredCodepointClassPlus { ranges, negated }) =
                    pat.shared.fast.as_ref()
                && let Some(hit) = match_utf16_fast_anchored_class_plus(
                    vm, subject, enc, q, ranges, *negated, &mut spans,
                ) {
                hit
            } else {
                match_into(&pat.shared, None, enc, q, false, true, true, &mut spans)?
            };
            let next = spans
                .first()
                .copied()
                .flatten()
                .map_or(size, |(start, _)| ceil_char_boundary(enc, start + 1));
            (matched, next)
        } else {
            let s = text(vm, s_val)?;
            let matched = match_into(&pat.shared, None, &s, q, false, true, false, &mut spans)?;
            let next = spans
                .first()
                .copied()
                .flatten()
                .map_or(size, |(start, _)| ceil_char_boundary(&s, start + 1));
            (matched, next)
        };
        if !matched {
            break;
        }
        let Some(&Some((start, end))) = spans.first() else {
            break;
        };
        if start >= size {
            break;
        }
        if let Some(enc) = encoded.as_deref() {
            record_statics_encoded(vm, s_val, enc, pat.unicode, pua_surrogates, &spans);
        } else {
            record_statics(vm, s_val, &spans);
        }
        if end == p {
            q = next;
            continue;
        }
        parts.push(Some((p, start)));
        parts.extend(spans.iter().skip(1));
        p = end;
        q = p;
        if parts.len().saturating_mul(std::mem::size_of::<Span>()) > vm.heap.max_heap_bytes() {
            return Err(EcmaError::OutOfMemory);
        }
    }
    let empty_subject_matches = size == 0 && {
        spans.clear();
        if let Some(enc) = encoded.as_deref() {
            let matched = match_into(&pat.shared, None, enc, 0, false, true, true, &mut spans)?;
            record_statics_encoded(vm, s_val, enc, pat.unicode, pua_surrogates, &spans);
            matched
        } else {
            let matched = match_into(
                &pat.shared,
                None,
                &text(vm, s_val)?,
                0,
                false,
                true,
                false,
                &mut spans,
            )?;
            record_statics(vm, s_val, &spans);
            matched
        }
    };
    if !empty_subject_matches && parts.len() < limit {
        parts.push(Some((p, size)));
    }
    parts.truncate(limit);
    let mut items = vm.rooted_vec_with_capacity(parts.len());
    for part in parts {
        let val = match part {
            Some((a, b)) => match encoded.as_deref() {
                Some(enc) => {
                    alloc_encoded_substring(vm, s_val, enc, pat.unicode, pua_surrogates, a, b)?
                }
                None => alloc_substring(vm, s_val, a, b)?,
            },
            None => JsValue::undefined(),
        };
        items.push(vm, val);
    }
    vm.cur_realm.regexp_fast.spans = spans;
    let arr_items = items.take(vm);
    vm.heap
        .alloc_array(arr_items)
        .map(|h| Some(JsValue::from_handle(h)))
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use crate::Realm;

    fn eval(src: &str) -> String {
        let mut realm = Realm::new().expect("realm init");
        let val = realm.eval(src).expect("eval ok");
        realm.format_value(val)
    }

    #[test]
    fn prototype_starts_unmodified_and_detects_changes() {
        let mut realm = Realm::new().expect("realm init");
        let rx = realm.eval("var r = /a/; r").expect("eval ok");
        assert!(super::unmodified(realm.vm_mut(), rx).is_some());
        realm
            .eval("RegExp.prototype.exec = function () { return null; }")
            .expect("eval ok");
        assert!(super::unmodified(realm.vm_mut(), rx).is_none());
    }

    #[test]
    fn replace_match_split_search_without_match_objects() {
        assert_eq!(
            eval(
                r#"var re = /([a-z]+)-(\d+)/;
                   [re.test("item-7"), "item-7".replace(re, "$2:$1:$&:$$:$3:$0"),
                    "a1b2".replace(/\d/g, (m, i) => "<" + m + i + ">"),
                    "ab".replace(/x*/g, "-"),
                    "k=v".replace(/(?<k>\w)=(?<v>\w)/, "$<v>=$<k>$<none>"),
                    "a1b22c".match(/\d+/g), "abc".match(/z/g),
                    "a1b2c".split(/(\d)/), "a1b2c".split(/\d/, 2), "abc".split(/x*/),
                    "".split(/x/).length, "".split(/x*/).length,
                    "\u00e9\u00e9a".search(/a/), RegExp.$1].join("|")"#
            ),
            "true|7:item:item-7:$:$3:$0|a<11>b<23>|-a-b-|v=k|1,22||a,1,b,2,c|a,b|a,b,c|1|0|2|"
        );
    }

    #[test]
    fn last_index_and_bail_outs_keep_semantics() {
        assert_eq!(
            eval(
                r#"var g = /a/g; g.lastIndex = 5; var out = ["aaa".replace(g, "b"), g.lastIndex];
                   var y = /a/y; y.lastIndex = 1; out.push("baa".replace(y, "c"), y.lastIndex);
                   var own = /a/; own.exec = function () { return null; };
                   out.push("aaa".replace(own, "b"));
                   var f = Object.freeze(/a/g);
                   try { "a".replace(f, "b"); out.push("no"); } catch (e) { out.push(e.name); }
                   var c = /a/g;
                   out.push("aa".replace(c, () => { c.compile("z"); return "x"; }));
                   var t = /a/;
                   out.push("a".replace(t, { toString() { t.compile("b"); return "n"; } }));
                   out.join("|")"#
            ),
            "bbb|0|bca|2|aaa|TypeError|xx|a"
        );
    }

    #[test]
    fn named_groups_keep_order_null_prototype_and_duplicates() {
        assert_eq!(
            eval(
                r#"var re = /(?:(?<y>\d{4})-(?<m>\d\d)|(?<m>\d\d)\/(?<y>\d{4}))/d;
                   var a = re.exec("05/2024"), b = re.exec("2023-07");
                   [Object.keys(a.groups), a.groups.y, a.groups.m, b.groups.y, b.groups.m,
                    Object.getPrototypeOf(a.groups), a.indices.groups.m.join("-"),
                    "2023-07".replace(re, "$<m>.$<y>")].join("|")"#
            ),
            "y,m|2024|05|2023|07||0-2|07.2023"
        );
    }

    #[test]
    fn sticky_tokenizer_and_global_exec_use_last_index() {
        assert_eq!(
            eval(
                r#"var t = /(\d+)|([a-z]+)|(\s+)/y, s = "ab 12 cd", out = [], m;
                   while ((m = t.exec(s)) !== null) out.push(m[0].trim() + "@" + m.index);
                   out.push(t.lastIndex);
                   var g = /x*/g; out.push(g.test("a"), g.lastIndex);
                   var u = /\u00e9/g; out.push(u.exec("a\u00e9\u00e9").index, u.lastIndex);
                   out.join("|")"#
            ),
            "ab@0|@2|12@3|@5|cd@6|0|true|0|1|2"
        );
    }

    #[test]
    fn frozen_and_read_only_last_index_throw() {
        assert_eq!(
            eval(
                r#"var out = [];
                   function t(f) { try { out.push(String(f())); } catch (e) { out.push(e.name); } }
                   var a = /a/; a.lastIndex = 3; Object.freeze(a);
                   t(() => "ba".search(a));
                   var b = /a/; b.lastIndex = 3;
                   Object.defineProperty(b, "lastIndex", { writable: false });
                   t(() => "ba".search(b));
                   var c = Object.freeze(/a/);
                   t(() => "ba".search(c)); t(() => c.test("ba"));
                   var d = Object.freeze(/a/y);
                   t(() => d.exec("a")); t(() => d.test("a"));
                   out.join("|")"#
            ),
            "TypeError|TypeError|1|true|TypeError|TypeError"
        );
    }

    #[test]
    fn match_all_clones_last_index_and_advances_empty_matches() {
        assert_eq!(
            eval(
                r#"var re = /a/g; re.lastIndex = 2;
                   var it = "aaaa".matchAll(re); re.lastIndex = 0;
                   var out = [Array.from(it, m => m.index).join(), re.lastIndex];
                   out.push(Array.from("ab".matchAll(/x*/g), m => m.index).join());
                   out.push(Array.from("k1 k2".matchAll(/k(?<n>\d)/g), m => m.groups.n).join());
                   out.join("|")"#
            ),
            "2,3|0|0,1,2|1,2"
        );
    }

    #[test]
    fn fast_matcher_matches_regexr_across_variants_flags_and_offsets() {
        use super::{FastMatch, FastMatcher};
        use crate::builtins::date_symbol_regex::{
            alloc_regexp, captures_from_offset, extract_regexp,
        };

        // Rejected patterns: non-ASCII bracket classes, mixed `\s`, `/iu`, `/v`.
        let rejected: &[(&str, bool, bool, bool, bool, bool, bool)] = &[
            (r"[\u00a0]", false, false, false, false, false, false),
            (r"[\xA0a]", false, false, false, false, false, false),
            (r"[\u2028\u2029]", false, false, false, false, false, false),
            (r"[\u00a0\u3000]", false, false, false, false, false, false),
            (r"[\u00a0\s]", false, false, false, false, false, false),
            (r"[\sa]", false, false, false, false, false, false),
            (r"[\s_]", false, false, false, false, false, false),
            (r"[a-z]", true, false, false, false, true, false),
            (r"^s+|s+$", true, false, false, false, true, false),
            (r"k+$", true, false, false, false, true, false),
            (
                r"^s+|((?:^|[^\\])(?:\\.)*)s+$",
                true,
                false,
                false,
                false,
                true,
                false,
            ),
            (r"-([a-z])", true, false, false, false, true, false),
            (r"foo|bar", true, false, false, false, true, false),
            (r"[a-z]", false, false, false, false, false, true),
        ];
        for &(src, i, m, s, y, u, v) in rejected {
            assert!(
                FastMatcher::compile(src, i, m, s, y, u, v).is_none(),
                "expected None for /{src}/ (i={i} m={m} s={s} y={y} u={u} v={v})"
            );
        }

        // Verify each FastMatcher variant is actually exercised.
        assert!(matches!(
            FastMatcher::compile(
                r"^[\s\uFEFF\xA0]+|[\s\uFEFF\xA0]+$",
                false,
                false,
                false,
                false,
                false,
                false
            ),
            Some(FastMatcher::StartAltEnd { .. })
        ));
        assert!(matches!(
            FastMatcher::compile(
                r"^[\x20\t\r\n\f]+|((?:^|[^\\])(?:\\.)*)[\x20\t\r\n\f]+$",
                false,
                false,
                false,
                false,
                false,
                false
            ),
            Some(FastMatcher::StartAltEscapedEnd { .. })
        ));
        assert!(matches!(
            FastMatcher::compile(r"k+$", false, false, false, false, false, false),
            Some(FastMatcher::EndAnchored { .. })
        ));
        assert!(matches!(
            FastMatcher::compile(r"foo|bar", false, false, false, false, false, false),
            Some(FastMatcher::LiteralAlt { .. })
        ));
        assert!(matches!(
            FastMatcher::compile(r"[a-z]", false, false, false, false, false, false),
            Some(FastMatcher::AsciiCharClass { .. })
        ));
        assert!(matches!(
            FastMatcher::compile(r"-([a-z])", false, false, false, false, false, false),
            Some(FastMatcher::AsciiBytePlusClassCapture { .. })
        ));

        let patterns = [
            r"^\s+|\s+$",
            r"^[\s\uFEFF\xA0]+|[\s\uFEFF\xA0]+$",
            r"^s+|s+$",
            r#"^['"]+|['"]+$"#,
            r"^-+|-+$",
            r"^[\x20\t\r\n\f]+|((?:^|[^\\])(?:\\.)*)[\x20\t\r\n\f]+$",
            r"^s+|((?:^|[^\\])(?:\\.)*)s+$",
            r"\s+$",
            r"k+$",
            r"[a-z]+$",
            r"foo|bar",
            r"^-ms-",
            r"<script|<style|<link",
            r"ab|abc",
            r"[a-z]",
            r#"[&<>"'=]"#,
            r"[0-9a-f]",
            r"-([a-z])",
            r"\\([a-z0-9])",
        ];

        let flag_sets: &[(&str, bool, bool, bool, bool, bool, bool)] = &[
            ("", false, false, false, false, false, false),
            ("i", true, false, false, false, false, false),
            ("m", false, true, false, false, false, false),
            ("s", false, false, true, false, false, false),
            ("y", false, false, false, true, false, false),
            ("u", false, false, false, false, true, false),
            ("iu", true, false, false, false, true, false),
            ("iv", true, false, false, false, false, true),
            ("v", false, false, false, false, false, true),
        ];

        let inputs = [
            "",
            "abc",
            "   ",
            "  abc  ",
            "\t\n\r\x0C\x0B ",
            "\u{00a0}",
            " \u{00a0}a\u{00a0} ",
            "\u{feff}hello\u{00a0}",
            "\u{2028}x\u{2029}",
            "\u{3000}hi\u{3000}",
            "\u{017f}",
            "\u{017f}cript",
            "-\u{017f}",
            "\u{212a}",
            "x\u{212a}",
            "😀",
            "😀\u{00a0}bar",
            "a😀k",
            "a\\ ",
            "a\\\\ ",
            "\\s",
            "a\\s",
            "a-b-C",
            "<STYLE>x",
            "a\nb\nbar",
        ];

        let mut realm = Realm::new().expect("realm init");
        let mut fast_spans = Vec::new();
        for &src in &patterns {
            for &(flags, i, m, s, y, u, v) in flag_sets {
                let Some(fm) = FastMatcher::compile(src, i, m, s, y, u, v) else {
                    continue;
                };
                let rx_val = alloc_regexp(realm.vm_mut(), src, flags).expect("alloc_regexp");
                let (rx, _, _, _) = extract_regexp(realm.vm(), rx_val)
                    .expect("extract_regexp")
                    .expect("regexp handle");

                for &input in &inputs {
                    let starts: Vec<usize> = input
                        .char_indices()
                        .map(|(idx, _)| idx)
                        .chain(std::iter::once(input.len()))
                        .collect();
                    for start in starts {
                        fast_spans.clear();
                        let res = fm.match_into(input, start, y, true, &mut fast_spans);
                        if matches!(res, FastMatch::Fallback) {
                            continue;
                        }
                        let actual: Option<&[Option<(usize, usize)>]> = match res {
                            FastMatch::Matched => Some(fast_spans.as_slice()),
                            FastMatch::NoMatch => None,
                            FastMatch::Fallback => continue,
                        };
                        let expected: Option<Vec<Option<(usize, usize)>>> =
                            captures_from_offset(&rx, input, start, y)
                                .expect("regexr captures_from_offset")
                                .filter(|(caps, base)| {
                                    !y || caps.get(0).is_some_and(|m| base + m.start() == start)
                                })
                                .map(|(caps, base)| {
                                    (0..caps.len())
                                        .map(|g| {
                                            caps.get(g)
                                                .map(|mat| (base + mat.start(), base + mat.end()))
                                        })
                                        .collect()
                                });
                        assert_eq!(
                            actual,
                            expected.as_deref(),
                            "mismatch for /{src}/{flags} on {input:?} at {start}"
                        );
                    }
                }
            }
        }
    }
}

#[cfg(all(test, feature = "jit"))]
#[allow(clippy::expect_used)]
mod jit_helper_tests {
    use crate::Realm;

    fn eval(src: &str) -> String {
        let mut realm = Realm::new().expect("realm init");
        let val = realm.eval(src).expect("eval ok");
        realm.format_value(val)
    }

    #[test]
    fn compiled_test_runs_a_throwing_exec_once() {
        assert_eq!(
            eval(
                r#"var calls = 0;
                   var re = /a/;
                   function hot(r, s) { return r.test(s); }
                   for (var i = 0; i < 5000; i++) hot(re, "a");
                   re.exec = function () { calls++; throw new Error("x"); };
                   try { hot(re, "a"); } catch (e) {}
                   calls"#
            ),
            "1"
        );
    }

    #[test]
    fn compiled_replace_keeps_unknown_groups_and_sees_exec() {
        assert_eq!(
            eval(
                r#"var re = /(a)/;
                   function hot(s, r, t) { return s.replace(r, t); }
                   var out = "";
                   for (var i = 0; i < 5000; i++) { re.test("ab"); out = hot("ab", re, "$1$3"); }
                   RegExp.prototype.exec = function () { return null; };
                   out + "|" + hot("ab", re, "x")"#
            ),
            "a$3b|ab"
        );
    }
}
