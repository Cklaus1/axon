use crate::token::{scan_number_bytes, scan_str_body, Token};

const AX_WS: u8 = 1 << 0;
const AX_DIGIT: u8 = 1 << 1;
const AX_IDENT_START: u8 = 1 << 2;
const AX_IDENT_CONT: u8 = 1 << 3;

const SWAR_LO: u64 = 0x0101_0101_0101_0101;
const SWAR_HI: u64 = 0x8080_8080_8080_8080;
const SWAR_SPACES: u64 = 0x2020_2020_2020_2020;

#[inline(always)]
fn swar_has_zero_byte(x: u64) -> u64 {
    x.wrapping_sub(SWAR_LO) & !x & SWAR_HI
}

#[inline(always)]
fn swar_find_byte(bytes: &[u8], start: usize, needle: u8) -> Option<usize> {
    let slice = &bytes[start..];
    let splat = SWAR_LO.wrapping_mul(needle as u64);
    let mut off = 0usize;
    let mut chunks = slice.chunks_exact(8);
    for chunk in &mut chunks {
        let w = u64::from_le_bytes(chunk.try_into().unwrap());
        let hit = swar_has_zero_byte(w ^ splat);
        if hit != 0 {
            return Some(start + off + (hit.trailing_zeros() as usize >> 3));
        }
        off += 8;
    }
    for (k, &b) in chunks.remainder().iter().enumerate() {
        if b == needle {
            return Some(start + off + k);
        }
    }
    None
}

#[inline(always)]
fn swar_find_either2(bytes: &[u8], start: usize, a: u8, b: u8) -> Option<usize> {
    let slice = &bytes[start..];
    let splat_a = SWAR_LO.wrapping_mul(a as u64);
    let splat_b = SWAR_LO.wrapping_mul(b as u64);
    let mut off = 0usize;
    let mut chunks = slice.chunks_exact(8);
    for chunk in &mut chunks {
        let w = u64::from_le_bytes(chunk.try_into().unwrap());
        let hit = swar_has_zero_byte(w ^ splat_a) | swar_has_zero_byte(w ^ splat_b);
        if hit != 0 {
            return Some(start + off + (hit.trailing_zeros() as usize >> 3));
        }
        off += 8;
    }
    for (k, &c) in chunks.remainder().iter().enumerate() {
        if c == a || c == b {
            return Some(start + off + k);
        }
    }
    None
}

#[inline(always)]
fn swar_skip_spaces(bytes: &[u8], mut i: usize) -> usize {
    let len = bytes.len();
    while i + 8 <= len {
        let w = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
        if w != SWAR_SPACES {
            break;
        }
        i += 8;
    }
    i
}

const AX_LUT: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        let b = i as u8;
        let mut flags = 0u8;
        if b == b' ' || b == b'\t' || b == b'\r' {
            flags |= AX_WS;
        }
        if b.is_ascii_digit() {
            flags |= AX_DIGIT | AX_IDENT_CONT;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            flags |= AX_IDENT_START | AX_IDENT_CONT;
        }
        t[i] = flags;
        i += 1;
    }
    t
};

#[inline]
fn keyword_or_ident(ident: &str) -> Token {
    match ident.len() {
        2 => match ident {
            "fn" => Token::Fn,
            "if" => Token::If,
            "in" => Token::In,
            "as" => Token::As,
            "Ok" => Token::Ok,
            _ => Token::Ident(ident.to_string()),
        },
        3 => match ident {
            "let" => Token::Let,
            "own" => Token::Own,
            "ref" => Token::Ref,
            "mod" => Token::Mod,
            "use" => Token::Use,
            "Err" => Token::Err,
            "pub" => Token::Pub,
            "dyn" => Token::Dyn,
            "for" => Token::For,
            "asm" => Token::Asm,
            _ => Token::Ident(ident.to_string()),
        },
        4 => match ident {
            "type" => Token::Type,
            "enum" => Token::Enum,
            "else" => Token::Else,
            "Some" => Token::Some,
            "None" => Token::None,
            "true" => Token::True,
            "impl" => Token::Impl,
            "self" => Token::SelfKw,
            "chan" => Token::Chan,
            _ => Token::Ident(ident.to_string()),
        },
        5 => match ident {
            "match" => Token::Match,
            "spawn" => Token::Spawn,
            "while" => Token::While,
            "break" => Token::Break,
            "false" => Token::False,
            "trait" => Token::Trait,
            "where" => Token::Where,
            _ => Token::Ident(ident.to_string()),
        },
        6 => match ident {
            "select" => Token::Select,
            "return" => Token::Return,
            _ => Token::Ident(ident.to_string()),
        },
        8 => match ident {
            "comptime" => Token::Comptime,
            "continue" => Token::Continue,
            _ => Token::Ident(ident.to_string()),
        },
        _ => Token::Ident(ident.to_string()),
    }
}

/// Core single-pass byte-slice scanner (bit-exact with `Token::lexer`).
#[inline]
fn scan_tokens_direct(
    src: &str,
    mut emit: impl FnMut(Token, usize, usize, bool),
) -> Result<(), LexError> {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut pending_newline = false;

    while i < len {
        let b = bytes[i];
        let cls = AX_LUT[b as usize];

        if (cls & AX_WS) != 0 {
            i += 1;
            if i < len && (AX_LUT[bytes[i] as usize] & AX_WS) != 0 {
                i += 1;
                if i + 8 <= len && bytes[i] == b' ' {
                    i = swar_skip_spaces(bytes, i);
                }
                while i < len && (AX_LUT[bytes[i] as usize] & AX_WS) != 0 {
                    i += 1;
                }
            }
            continue;
        }
        if b == b'\n' {
            pending_newline = true;
            i += 1;
            continue;
        }

        // Identifiers, keywords, and raw string `r"..."`
        if (cls & AX_IDENT_START) != 0 {
            if b == b'r' && i + 1 < len && bytes[i + 1] == b'"' {
                if let Some(qpos) = swar_find_byte(bytes, i + 2, b'"') {
                    let end = qpos + 1;
                    emit(
                        Token::RawStr(src[i + 2..qpos].to_string()),
                        i,
                        end,
                        pending_newline,
                    );
                    pending_newline = false;
                    i = end;
                    continue;
                }
            }
            let start = i;
            i += 1;
            while i < len && (AX_LUT[bytes[i] as usize] & AX_IDENT_CONT) != 0 {
                i += 1;
            }
            emit(keyword_or_ident(&src[start..i]), start, i, pending_newline);
            pending_newline = false;
            continue;
        }

        // Numbers
        if (cls & AX_DIGIT) != 0 {
            match scan_number_bytes(src, i) {
                Ok((tok, consumed)) => {
                    let end = i + consumed;
                    emit(tok, i, end, pending_newline);
                    pending_newline = false;
                    i = end;
                    continue;
                }
                Err(consumed) => {
                    let end = i + consumed;
                    let slice = src[i..end].to_string();
                    let span = i..end;
                    if slice.bytes().all(|c| c.is_ascii_digit()) {
                        return Err(LexError::IntegerTooLarge { span, src: slice });
                    }
                    return Err(LexError::UnexpectedChar { span, src: slice });
                }
            }
        }

        // String literal
        if b == b'"' {
            match scan_str_body(&src[i + 1..]) {
                Ok(scan) => {
                    let end = i + 1 + scan.len;
                    let tok = if scan.nested {
                        Token::SlotStr(scan.value)
                    } else {
                        Token::Str(scan.value)
                    };
                    emit(tok, i, end, pending_newline);
                    pending_newline = false;
                    i = end;
                    continue;
                }
                Err(at) => {
                    let end = i + 1 + at;
                    return Err(LexError::UnexpectedChar {
                        span: i..end,
                        src: src[i..end].to_string(),
                    });
                }
            }
        }

        // Comments, operators, and delimiters
        let next = if i + 1 < len { bytes[i + 1] } else { 0 };
        let (tok, step) = match b {
            b'/' if next == b'/' => {
                i = swar_find_byte(bytes, i + 2, b'\n').unwrap_or(len);
                continue;
            }
            b'/' if next == b'*' => {
                let mut j = i + 2;
                let mut has_nl = false;
                let mut closed = false;
                while j < len {
                    let Some(hit) = swar_find_either2(bytes, j, b'*', b'\n') else {
                        j = len;
                        break;
                    };
                    j = hit;
                    let c = bytes[j];
                    if c == b'\n' {
                        has_nl = true;
                        j += 1;
                        continue;
                    }
                    if j + 1 >= len {
                        break;
                    }
                    let nx = bytes[j + 1];
                    if nx == b'/' {
                        j += 2;
                        closed = true;
                        break;
                    }
                    if nx == b'\n' {
                        has_nl = true;
                        j += 2;
                    } else if nx < 0x80 {
                        j += 2;
                    } else {
                        let ch = src[j + 1..].chars().next().unwrap();
                        j += 1 + ch.len_utf8();
                    }
                }
                if !closed {
                    return Err(LexError::UnexpectedChar {
                        span: i..j,
                        src: src[i..j].to_string(),
                    });
                }
                if has_nl {
                    pending_newline = true;
                }
                i = j;
                continue;
            }
            b'(' => (Token::LParen, 1),
            b')' => (Token::RParen, 1),
            b'{' => (Token::LBrace, 1),
            b'}' => (Token::RBrace, 1),
            b'[' => (Token::LBracket, 1),
            b']' => (Token::RBracket, 1),
            b',' => (Token::Comma, 1),
            b';' => (Token::Semi, 1),
            b'+' => (Token::Plus, 1),
            b'*' => (Token::Star, 1),
            b'/' => (Token::Slash, 1),
            b'%' => (Token::Percent, 1),
            b'?' => (Token::Question, 1),
            b'^' => (Token::Caret, 1),
            b'~' => (Token::Tilde, 1),
            b'@' => (Token::At, 1),
            b'#' => (Token::Hash, 1),
            b':' => {
                if next == b':' {
                    (Token::ColonColon, 2)
                } else {
                    (Token::Colon, 1)
                }
            }
            b'-' => {
                if next == b'>' {
                    (Token::Arrow, 2)
                } else {
                    (Token::Minus, 1)
                }
            }
            b'=' => {
                if next == b'=' {
                    (Token::EqEq, 2)
                } else if next == b'>' {
                    (Token::FatArrow, 2)
                } else {
                    (Token::Eq, 1)
                }
            }
            b'!' => {
                if next == b'=' {
                    (Token::NotEq, 2)
                } else {
                    (Token::Bang, 1)
                }
            }
            b'<' => {
                if next == b'=' {
                    (Token::LtEq, 2)
                } else if next == b'<' {
                    (Token::Shl, 2)
                } else {
                    (Token::Lt, 1)
                }
            }
            b'>' => {
                if next == b'=' {
                    (Token::GtEq, 2)
                } else if next == b'>' {
                    (Token::Shr, 2)
                } else {
                    (Token::Gt, 1)
                }
            }
            b'&' => {
                if next == b'&' {
                    (Token::And, 2)
                } else {
                    (Token::Ampersand, 1)
                }
            }
            b'|' => {
                if next == b'|' {
                    (Token::Or, 2)
                } else {
                    (Token::Pipe, 1)
                }
            }
            b'.' => {
                if next == b'.' {
                    if i + 2 < len && bytes[i + 2] == b'=' {
                        (Token::DotDotEq, 3)
                    } else {
                        (Token::DotDot, 2)
                    }
                } else {
                    (Token::Dot, 1)
                }
            }
            _ => {
                let ch = src[i..].chars().next().unwrap();
                let end = i + ch.len_utf8();
                return Err(LexError::UnexpectedChar {
                    span: i..end,
                    src: src[i..end].to_string(),
                });
            }
        };
        emit(tok, i, i + step, pending_newline);
        pending_newline = false;
        i += step;
    }

    Ok(())
}

pub struct Lexer<'src> {
    _marker: std::marker::PhantomData<&'src ()>,
}

impl<'src> Lexer<'src> {
    pub fn new(_src: &'src str) -> Self {
        Self {
            _marker: std::marker::PhantomData,
        }
    }

    /// Tokenize `src`, stripping `Newline` tokens and recording where each token
    /// was preceded by at least one newline.  The third element of each tuple is
    /// `true` when one or more `\n` characters appeared between the previous token
    /// and this one (or at the start of the file).
    pub fn tokenize_with_newlines(
        src: &str,
    ) -> Result<Vec<(Token, std::ops::Range<usize>, bool)>, LexError> {
        let mut out = Vec::with_capacity(src.len() / 3 + 16);
        scan_tokens_direct(src, |tok, start, end, nl| {
            out.push((tok, start..end, nl));
        })?;
        Ok(out)
    }

    /// Single-pass split tokenization directly into `(tokens, spans, newlines)`
    /// for `Parser::with_newlines`, eliminating the intermediate tuple vector
    /// and copy pass.
    pub fn tokenize_split(
        src: &str,
        sid: crate::span::SourceId,
    ) -> Result<(Vec<Token>, Vec<crate::span::Span>, Vec<bool>), LexError> {
        let cap = src.len() / 3 + 16;
        let mut tokens = Vec::with_capacity(cap);
        let mut spans = Vec::with_capacity(cap);
        let mut newlines = Vec::with_capacity(cap);
        scan_tokens_direct(src, |tok, start, end, nl| {
            tokens.push(tok);
            spans.push(crate::span::Span::with_source(start, end, sid));
            newlines.push(nl);
        })?;
        Ok((tokens, spans, newlines))
    }

    /// Tokenize `src` without newline tracking (backward-compatible).
    pub fn tokenize(src: &str) -> Result<Vec<(Token, std::ops::Range<usize>)>, LexError> {
        Self::tokenize_with_newlines(src)
            .map(|v| v.into_iter().map(|(t, span, _)| (t, span)).collect())
    }
}

#[derive(Debug, thiserror::Error)]
pub enum LexError {
    #[error("unexpected character '{src}' at {span:?}")]
    UnexpectedChar {
        span: std::ops::Range<usize>,
        src: String,
    },
    #[error("integer literal too large for i64: '{src}' at {span:?}")]
    IntegerTooLarge {
        span: std::ops::Range<usize>,
        src: String,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::token::Token;

    fn lex(src: &str) -> Vec<Token> {
        Lexer::tokenize(src)
            .unwrap()
            .into_iter()
            .map(|(t, _)| t)
            .collect()
    }

    #[test]
    fn test_fn_decl() {
        let tokens = lex("fn add(a:i32,b:i32)->i32{a+b}");
        assert!(tokens.contains(&Token::Fn));
        assert!(tokens.contains(&Token::Arrow));
        assert!(tokens.contains(&Token::Plus));
    }

    #[test]
    fn test_let_binding() {
        let tokens = lex("let x=42");
        assert_eq!(tokens[0], Token::Let);
        assert_eq!(tokens[2], Token::Eq);
        assert_eq!(tokens[3], Token::Int(42));
    }

    #[test]
    fn test_ownership() {
        let tokens = lex("own x=Vec.new()");
        assert_eq!(tokens[0], Token::Own);
        let tokens2 = lex("ref y=&x");
        assert_eq!(tokens2[0], Token::Ref);
    }

    #[test]
    fn test_question_operator() {
        let tokens = lex("parse(data)?");
        assert!(tokens.contains(&Token::Question));
    }

    #[test]
    fn test_string_literal() {
        let tokens = lex(r#"let s="hello""#);
        assert!(matches!(&tokens[3], Token::Str(s) if s == "hello"));
    }

    #[test]
    fn test_comment_skipped() {
        let tokens = lex("let x=1 // this is ignored\nlet y=2");
        assert_eq!(tokens.iter().filter(|t| **t == Token::Let).count(), 2);
    }

    #[test]
    fn test_block_comment_skipped() {
        let tokens = lex("let x=1 /* this is ignored */ let y=2");
        assert_eq!(tokens.iter().filter(|t| **t == Token::Let).count(), 2);
    }

    #[test]
    fn test_block_comment_newline_sets_pending() {
        // A block comment containing a newline must set pending_newline on the
        // next real token — this is what makes ASI work correctly across comments.
        let result = Lexer::tokenize_with_newlines("foo /* multi\nline */ bar").unwrap();
        // result: [Ident("foo"), Ident("bar")]
        assert_eq!(result.len(), 2);
        let (_, _, foo_nl) = &result[0];
        let (_, _, bar_nl) = &result[1];
        assert!(!foo_nl, "foo should not be preceded by a newline");
        assert!(
            *bar_nl,
            "bar must be marked as preceded by a newline (newline inside comment)"
        );
    }

    #[test]
    fn test_single_line_block_comment_no_pending() {
        // A block comment WITHOUT a newline should NOT set pending_newline.
        let result = Lexer::tokenize_with_newlines("foo /* no newline here */ bar").unwrap();
        let (_, _, bar_nl) = &result[1];
        assert!(
            !bar_nl,
            "bar must NOT be marked as newline-preceded for inline block comment"
        );
    }

    #[test]
    fn test_percent_operator() {
        let tokens = lex("a%b");
        assert_eq!(
            tokens,
            vec![
                Token::Ident("a".into()),
                Token::Percent,
                Token::Ident("b".into())
            ]
        );
    }

    #[test]
    fn test_logical_and_or() {
        let tokens = lex("x&&y||z");
        assert!(tokens.contains(&Token::And));
        assert!(tokens.contains(&Token::Or));
    }

    #[test]
    fn test_float_scientific_notation() {
        let tokens = lex("1.5e2");
        assert!(matches!(&tokens[0], Token::Float(f) if (*f - 150.0).abs() < 0.001));

        let tokens2 = lex("3.14E-2");
        assert!(matches!(&tokens2[0], Token::Float(f) if (*f - 0.0314).abs() < 0.0001));

        let tokens3 = lex("1e10");
        assert!(matches!(&tokens3[0], Token::Float(f) if (*f - 1e10_f64).abs() < 1.0));
    }

    #[test]
    fn test_escape_sequences_in_strings() {
        let tokens = lex(r#""hello\nworld""#);
        assert!(matches!(&tokens[0], Token::Str(s) if s.contains('\n')));

        let tokens2 = lex(r#""tab\there""#);
        assert!(matches!(&tokens2[0], Token::Str(s) if s.contains('\t')));

        let tokens3 = lex(r#""quote\"here""#);
        assert!(matches!(&tokens3[0], Token::Str(s) if s.contains('"')));

        let tokens4 = lex(r#""back\\slash""#);
        assert!(matches!(&tokens4[0], Token::Str(s) if s.contains('\\')));
    }

    #[test]
    fn test_integer_overflow_error() {
        let result = Lexer::tokenize("99999999999999999999999999");
        assert!(result.is_err());
        assert!(matches!(
            result.unwrap_err(),
            LexError::IntegerTooLarge { .. }
        ));
    }

    #[test]
    fn test_unexpected_char_error() {
        // '@' is a valid token (At), so use a truly invalid char
        let result2 = Lexer::tokenize("let x = \x07");
        assert!(result2.is_err());
    }

    /// Tokens and spans of `src`, or the error's message.
    fn lexed(src: &str) -> Result<Vec<(Token, std::ops::Range<usize>)>, String> {
        Lexer::tokenize(src).map_err(|e| e.to_string())
    }

    /// Run `f` on a 96 KiB stack. The state machine logos generates for a
    /// string, a block comment or a numeric literal called itself once per
    /// character, so a long one overflowed the wasm32 debug build's stack
    /// (compilebench AX-65); on this stack it would overflow within a few
    /// thousand characters in any build.
    fn on_small_stack<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
        std::thread::Builder::new()
            .stack_size(96 * 1024)
            .spawn(f)
            .unwrap()
            .join()
            .unwrap()
    }

    #[test]
    fn long_literals_do_not_recurse_per_character_ax65() {
        let n = 200_000;
        on_small_stack(move || {
            let long = "a".repeat(n);
            let esc = "\\n".repeat(n);
            let toks = lex(&format!("\"{long}\" \"{esc}\""));
            assert!(matches!(&toks[0], Token::Str(s) if s.len() == n));
            assert!(matches!(&toks[1], Token::Str(s) if s.len() == n && s.starts_with('\n')));

            // A block comment is skipped, and a multi-line one counts as a
            // newline for the token after it.
            let toks = Lexer::tokenize_with_newlines(&format!("1 /* {long} */ 2 /* {long}\n */ 3"))
                .unwrap();
            let seen: Vec<bool> = toks.iter().map(|t| t.2).collect();
            assert_eq!(seen, [false, false, true]);
            // `*x` pairs: the `*` takes its next character along, and the
            // comment still ends at the first `*/`.
            assert_eq!(lex(&format!("/* {} */ 7", "*x".repeat(n))), [Token::Int(7)]);

            // Numeric literals: a long digit run is an integer too large for
            // i64 (the error of an ordinary overflow), a long fraction is a
            // float or a decimal, and a long run of separators is an Int.
            let digits = "1".repeat(n);
            assert!(matches!(
                Lexer::tokenize(&digits),
                Err(LexError::IntegerTooLarge { span, .. }) if span == (0..n)
            ));
            assert!(matches!(lex(&format!("1.{digits}"))[..], [Token::Float(_)]));
            assert!(
                matches!(&lex(&format!("1.{digits}d"))[..], [Token::Decimal(d)] if d.len() == n + 2)
            );
            assert!(matches!(&lex(&format!("{digits}d"))[..], [Token::Decimal(d)] if d.len() == n));
            assert_eq!(lex(&format!("1{}", "_".repeat(n))), [Token::Int(1)]);
            assert!(lexed(&format!("0x{digits}")).is_err());
        });
    }

    /// The numeric forms, as the six regexes they replaced lexed them
    /// (checked against the old lexer over every string of up to seven
    /// characters of `0 1 7 9 . e E + - _ d x o b a F` and space).
    #[test]
    fn numeric_literal_forms() {
        let one = |src: &str| {
            let t = lexed(src).unwrap_or_else(|e| panic!("{src}: {e}"));
            assert_eq!(t.len(), 1, "{src}: {t:?}");
            assert_eq!(t[0].1, 0..src.len(), "{src}");
            t[0].0.clone()
        };
        assert_eq!(one("42"), Token::Int(42));
        assert_eq!(one("1_000_000"), Token::Int(1_000_000));
        assert_eq!(one("1_"), Token::Int(1));
        assert_eq!(one("0xFF_FF"), Token::Int(65535));
        assert_eq!(one("0XfF"), Token::Int(255));
        assert_eq!(one("0o755"), Token::Int(0o755));
        assert_eq!(one("0b1111_0000"), Token::Int(0b1111_0000));
        assert_eq!(one("0x7FFFFFFFFFFFFFFF"), Token::Int(i64::MAX));
        assert_eq!(one("9223372036854775807"), Token::Int(i64::MAX));
        assert_eq!(one("1.5"), Token::Float(1.5));
        assert_eq!(one("1.5e3"), Token::Float(1500.0));
        assert_eq!(one("1.5E-3"), Token::Float(0.0015));
        assert_eq!(one("12e+2"), Token::Float(1200.0));
        assert_eq!(one("1d"), Token::Decimal("1".into()));
        assert_eq!(one("1_000.5d"), Token::Decimal("1_000.5".into()));
        assert_eq!(one("1._d"), Token::Decimal("1._".into()));
        assert_eq!(one("0d"), Token::Decimal("0".into()));

        // The longest literal wins, and what follows it is lexed on its own.
        let toks = |src: &str| -> Vec<Token> { lex(src) };
        assert_eq!(toks("1..2"), [Token::Int(1), Token::DotDot, Token::Int(2)]);
        assert_eq!(
            toks("1.e5"),
            [Token::Int(1), Token::Dot, Token::Ident("e5".into())]
        );
        assert_eq!(
            toks("1e+"),
            [Token::Int(1), Token::Ident("e".into()), Token::Plus]
        );
        assert_eq!(
            toks("1.5e3d"),
            [Token::Float(1500.0), Token::Ident("d".into())]
        );
        assert_eq!(
            toks("1dx"),
            [Token::Decimal("1".into()), Token::Ident("x".into())]
        );
        assert_eq!(toks("1.5d."), [Token::Decimal("1.5".into()), Token::Dot]);
        assert_eq!(toks("0xG"), [Token::Int(0), Token::Ident("xG".into())]);
        assert_eq!(toks("0o8"), [Token::Int(0), Token::Ident("o8".into())]);
        assert_eq!(toks("0b102"), [Token::Int(2), Token::Int(2)]);

        // A value that does not fit is an error over the whole literal; so
        // is a fraction with an underscore and no `d` (nothing accepts there:
        // the generated machine did not fall back to the integer before the
        // `.`, and this keeps it so).
        assert!(matches!(
            Lexer::tokenize("0x8000000000000000"),
            Err(LexError::UnexpectedChar { span, .. }) if span == (0..18)
        ));
        assert!(matches!(
            Lexer::tokenize("9223372036854775808"),
            Err(LexError::IntegerTooLarge { span, .. }) if span == (0..19)
        ));
        assert!(matches!(
            Lexer::tokenize("1.5_ + 2"),
            Err(LexError::UnexpectedChar { span, src }) if span == (0..4) && src == "1.5_"
        ));
        assert!(matches!(
            Lexer::tokenize("1_.5"),
            Err(LexError::UnexpectedChar { span, .. }) if span == (0..4)
        ));
    }

    #[test]
    fn string_and_comment_edges() {
        // `\c` takes the next character along, so `\"` does not close the
        // string, and an unknown escape stays as written.
        assert_eq!(lex(r#""a\"b" "#), [Token::Str("a\"b".into())]);
        assert_eq!(lex(r#""\q\0é日""#), [Token::Str("\\q\0é日".into())]);
        // No closing quote, or a `\` before a newline or the end: an error
        // over the text the old regex had consumed.
        for (src, end) in [("\"abc", 4), ("\"", 1), ("\"a\\", 2), ("\"a\\\nb\"", 2)] {
            assert!(
                matches!(Lexer::tokenize(src), Err(LexError::UnexpectedChar { span, .. }) if span == (0..end)),
                "{src:?}: {:?}",
                lexed(src)
            );
        }
        // A raw newline inside a string is fine.
        assert_eq!(lex("\"a\nb\""), [Token::Str("a\nb".into())]);
        // Block comments: `/**/` closes; `/***/` and `/* **/` do not (a `*`
        // takes its next character along, as the old regex had it).
        assert!(lex("/**/ /* a */ /* a * b */").is_empty());
        assert!(Lexer::tokenize("/***/").is_err());
        assert!(Lexer::tokenize("/* **/").is_err());
        assert!(Lexer::tokenize("/* unterminated").is_err());
        assert!(Lexer::tokenize("/*").is_err());
        assert!(Lexer::tokenize("/*/").is_err());
        assert_eq!(
            lex("a /* é */ b"),
            [Token::Ident("a".into()), Token::Ident("b".into())]
        );
    }

    #[test]
    fn string_inside_a_slot_lexes_like_its_escaped_form() {
        // CS4-2: a nested string's text is kept verbatim (escapes and all),
        // the rest is unescaped, so the nested and the escaped spellings give
        // the same value; the nested one is a `SlotStr`.
        let pairs = [
            (r#""hi {name + "!"}""#, r#""hi {name + \"!\"}""#),
            (r#""a{id("}")}b""#, r#""a{id(\"}\")}b""#),
            (r#""{f("a\"b")} \t""#, r#""{f(\"a\\\"b\")} \t""#),
            (r#""{f("x{g("y")}z")}""#, r#""{f(\"x{g(\"y\")}z\")}""#),
            (r#""{n + r"{"}""#, r#""{n + r\"{\"}""#),
        ];
        for (nested, escaped) in pairs {
            let (Token::SlotStr(a), Token::Str(b)) = (&lex(nested)[0], &lex(escaped)[0]) else {
                panic!(
                    "{nested}: {:?} / {escaped}: {:?}",
                    lex(nested),
                    lex(escaped)
                );
            };
            assert_eq!(a, b, "{nested} vs {escaped}");
        }
        // A `"` that does not follow an operator or opener ends the string,
        // as before: these lex exactly as they always did.
        assert_eq!(lex(r#""{"}"#)[0], Token::Str("{".into()));
        assert_eq!(
            lex(r#""{x}{"y"}""#)[..2],
            [Token::Str("{x}{".into()), Token::Ident("y".into())]
        );
        assert_eq!(lex(r#""{ "a" + b }""#)[0], Token::Str("{ ".into()));
        assert_eq!(lex(r#""{" => 1, "}""#)[0], Token::Str("{".into()));
        // A nested reading that never closes falls back to the plain one.
        assert_eq!(lex(r#""{f(" x"#)[0], Token::Str("{f(".into()));
    }

    #[test]
    fn direct_byte_scanner_matches_logos_bit_exact() {
        use logos::Logos;
        let sample = r#"
// line comment
/* multi-line
   block comment */
fn compute(x: i64, y: f64) -> Result<i64, str> {
    let a = (x * 572190 + 310726) % 1000003
    let b = 0xFF_00 | 0o755 & 0b1010_0101 ^ ~1
    let c = 1.5e-2 + 3.14E+1
    let d = 12.50d
    let s = "hello {x + "!"} \n\t\"\\"
    let raw = r"raw\n{no_interp}"
    for i in 0..=10 {
        if i <= 5 && i >= 1 || i != 3 && i == 2 {
            a = a << 1 >> 1
        }
    }
    match Ok(a) {
        Ok(v) => Some(v),
        Err(_) => None,
    }
    Ok(a)
}
"#;
        let fast = Lexer::tokenize_with_newlines(sample).expect("fast lexer failed");
        let mut logos_out = Vec::new();
        let mut lex = Token::lexer(sample);
        let mut pending_nl = false;
        while let Some(res) = lex.next() {
            match res.expect("logos failed") {
                Token::Newline => pending_nl = true,
                Token::BlockComment => {
                    if lex.slice().contains('\n') {
                        pending_nl = true;
                    }
                }
                Token::Str(s) if lex.extras => {
                    logos_out.push((Token::SlotStr(s), lex.span(), pending_nl));
                    pending_nl = false;
                }
                tok => {
                    logos_out.push((tok, lex.span(), pending_nl));
                    pending_nl = false;
                }
            }
        }
        assert_eq!(
            fast, logos_out,
            "WrongAcc > 0: direct byte scanner diverged from logos reference"
        );
    }

    #[test]
    fn swar_edge_cases_match_logos_bit_exact() {
        use logos::Logos;
        let long_comment = "a".repeat(97);
        let long_raw = "x".repeat(83);
        let long_ident = format!("ident_{}", "k".repeat(45));
        for pad in 0..8 {
            let prefix = " ".repeat(pad);
            let sample = format!(
                "{prefix}fn {long_ident}() -> i64 {{\n\
                 {prefix}                // {long_comment}\n\
                 {prefix}        let s = r\"{long_raw}\"\n\
                 {prefix}        /* {long_comment} * not-end * \u{2603} \n {long_comment} */\n\
                 {prefix}        let t = \"hello \\\"world\\\" \u{00e9}\"\n\
                 {prefix}        return 42\n\
                 {prefix}}}\n"
            );
            let fast = Lexer::tokenize_with_newlines(&sample).expect("fast lex failed");
            let mut logos_out = Vec::new();
            let mut lex = Token::lexer(&sample);
            let mut pending_nl = false;
            while let Some(res) = lex.next() {
                match res.expect("logos failed") {
                    Token::Newline => pending_nl = true,
                    Token::BlockComment => {
                        if lex.slice().contains('\n') {
                            pending_nl = true;
                        }
                    }
                    Token::Str(s) if lex.extras => {
                        logos_out.push((Token::SlotStr(s), lex.span(), pending_nl));
                        pending_nl = false;
                    }
                    tok => {
                        logos_out.push((tok, lex.span(), pending_nl));
                        pending_nl = false;
                    }
                }
            }
            assert_eq!(fast, logos_out, "SWAR lexer diverged at unaligned pad={pad}");
        }
    }
}
