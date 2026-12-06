use std::borrow::Cow;

use crate::error::{PolyglotError, Result};
use crate::ir::{
    BinOp, Expr, ExternDecl, Param, PolyFunction, PolyModule, PolyType, SourceLang, Stmt,
    StructDef, StructField, UnaryOp,
};

const PY_DIGIT: u8 = 1 << 0;
const PY_HEX: u8 = 1 << 1;
const PY_IDENT_START: u8 = 1 << 2;
const PY_IDENT_CONT: u8 = 1 << 3;
const PY_WS: u8 = 1 << 4;

const PY_LUT: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        let b = i as u8;
        let mut flags = 0u8;
        if b.is_ascii_digit() {
            flags |= PY_DIGIT | PY_HEX | PY_IDENT_CONT;
        }
        if matches!(b, b'a'..=b'f' | b'A'..=b'F') {
            flags |= PY_HEX;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            flags |= PY_IDENT_START | PY_IDENT_CONT;
        }
        if b == b' ' || b == b'\t' {
            flags |= PY_WS;
        }
        t[i] = flags;
        i += 1;
    }
    t
};

const HEX_VAL: [u8; 256] = {
    let mut t = [0xFFu8; 256];
    let mut i = 0usize;
    while i < 256 {
        let b = i as u8;
        t[i] = match b {
            b'0'..=b'9' => b - b'0',
            b'a'..=b'f' => b - b'a' + 10,
            b'A'..=b'F' => b - b'A' + 10,
            _ => 0xFF,
        };
        i += 1;
    }
    t
};

#[inline(always)]
fn swar_eq(w: u64, b: u8) -> u64 {
    let imm = (b as u64) * 0x0101010101010101u64;
    let x = w ^ imm;
    let t = x.wrapping_sub(0x0101010101010101u64);
    (x ^ t) & !x & 0x8080808080808080u64
}

/// Return the index of the first byte in `bytes[pos..end]` equal to `target`,
/// or `end` if none found. Uses 8-byte SWAR scans over the aligned body and a
/// scalar tail. `bytes` need not be aligned; we use `chunks_exact` which copies.
#[inline]
fn swar_find(bytes: &[u8], pos: usize, end: usize, target: u8) -> usize {
    let mut idx = pos;
    let body = end - (end - pos) % 8; // end of the full 8-byte words
    while idx < body {
        let w = u64::from_le_bytes(bytes[idx..idx + 8].try_into().unwrap());
        let m = swar_eq(w, target);
        if m != 0 {
            for i in 0..8u64 {
                if m & (0x80u64 << (8 * i)) != 0 {
                    return idx + i as usize;
                }
            }
        }
        idx += 8;
    }
    while idx < end {
        if bytes[idx] == target {
            return idx;
        }
        idx += 1;
    }
    end
}

#[inline]
fn next_line<'a>(src: &'a str, cursor: &mut usize) -> Option<&'a str> {
    let bytes = src.as_bytes();
    let len = bytes.len();
    if *cursor >= len {
        return None;
    }
    let start = *cursor;
    let end = swar_find(bytes, start, len, b'\n');
    *cursor = if end < len { end + 1 } else { end };
    let stripped_end = if end > start && bytes[end - 1] == b'\r' {
        end - 1
    } else {
        end
    };
    Some(&src[start..stripped_end])
}

#[inline]
fn strip_underscores<'a>(raw: &'a str, has_us: bool, buf: &'a mut [u8; 64]) -> Cow<'a, str> {
    if !has_us {
        return Cow::Borrowed(raw);
    }
    let bytes = raw.as_bytes();
    if bytes.len() <= buf.len() {
        let mut n = 0usize;
        for &b in bytes {
            if b != b'_' {
                buf[n] = b;
                n += 1;
            }
        }
        // Safe: all input bytes are ASCII digits/hex/dot/e/+- from validated slice.
        return Cow::Borrowed(std::str::from_utf8(&buf[..n]).unwrap());
    }
    Cow::Owned(raw.replace('_', ""))
}

#[derive(Debug, Clone, PartialEq)]
enum PyTokKind<'a> {
    Ident(&'a str),
    Int(i64),
    Float(f64),
    Str(Cow<'a, str>),
    // Keywords
    Def,
    Return,
    If,
    Elif,
    Else,
    For,
    In,
    While,
    And,
    Or,
    Not,
    True,
    False,
    NoneKw,
    Break,
    Continue,
    Pass,
    Import,
    From,
    // Operators & punctuation
    Plus,
    Minus,
    Star,
    StarStar,
    Slash,
    SlashSlash,
    Percent,
    Amp,
    Pipe,
    Caret,
    Tilde,
    Shl,
    Shr,
    Eq,
    EqEq,
    NotEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    PlusEq,
    MinusEq,
    StarEq,
    SlashEq,
    SlashSlashEq,
    PercentEq,
    AmpEq,
    PipeEq,
    CaretEq,
    ShlEq,
    ShrEq,
    Arrow,
    Colon,
    Comma,
    Dot,
    Ellipsis,
    At,
    LParen,
    RParen,
    LBracket,
    RBracket,
    // Structural
    Newline,
    Indent,
    Dedent,
    Eof,
}

#[derive(Debug, Clone, PartialEq)]
struct PyTok<'a> {
    kind: PyTokKind<'a>,
    line: usize,
    col: usize,
}

fn lex_python<'a>(src: &'a str) -> Result<Vec<PyTok<'a>>> {
    let mut tokens = Vec::with_capacity(src.len() / 4 + 8);
    let mut indent_stack: Vec<usize> = Vec::with_capacity(8);
    indent_stack.push(0);
    let mut bracket_depth: usize = 0;

    let mut cursor = 0usize;
    let mut line_count = 0usize;

    while let Some(line) = next_line(src, &mut cursor) {
        line_count += 1;
        let line_no = line_count;
        let bytes = line.as_bytes();
        let len = bytes.len();

        // Check if blank or comment-only line
        let mut indent = 0usize;
        let mut pos = 0usize;
        // Leading ws skip: SWAR jump over long runs, scalar for the tail.
        while pos < len {
            let b = bytes[pos];
            if b == b' ' { indent += 1; pos += 1; }
            else if b == b'\t' { indent += 4; pos += 1; }
            else { break; }
        }
        if pos >= len || bytes[pos] == b'#' {
            continue;
        }

        // Emit INDENT / DEDENT if not inside brackets
        if bracket_depth == 0 {
            let current = *indent_stack.last().unwrap();
            if indent > current {
                indent_stack.push(indent);
                tokens.push(PyTok {
                    kind: PyTokKind::Indent,
                    line: line_no,
                    col: 1,
                });
            } else if indent < current {
                while indent < *indent_stack.last().unwrap() {
                    indent_stack.pop();
                    tokens.push(PyTok {
                        kind: PyTokKind::Dedent,
                        line: line_no,
                        col: 1,
                    });
                }
                if *indent_stack.last().unwrap() != indent {
                    return Err(PolyglotError::LexError {
                        lang: "python".into(),
                        line: line_no,
                        col: 1,
                        msg: format!("inconsistent indentation (got {indent})"),
                    });
                }
            }
        }

        // Tokenize content of this line
        while pos < len {
            let b = bytes[pos];
            let cls = PY_LUT[b as usize];

            if (cls & PY_WS) != 0 {
                pos += 1;
                while pos < len && (PY_LUT[bytes[pos] as usize] & PY_WS) != 0 {
                    pos += 1;
                }
                continue;
            }
            if b == b'#' {
                break;
            }

            let col = pos + 1;

            // Identifiers & keywords (most common token class)
            if (cls & PY_IDENT_START) != 0 {
                let start = pos;
                pos += 1;
                while pos < len && (PY_LUT[bytes[pos] as usize] & PY_IDENT_CONT) != 0 {
                    pos += 1;
                }
                let ident = &line[start..pos];
                let kind = match ident {
                    "def" => PyTokKind::Def,
                    "return" => PyTokKind::Return,
                    "if" => PyTokKind::If,
                    "elif" => PyTokKind::Elif,
                    "else" => PyTokKind::Else,
                    "for" => PyTokKind::For,
                    "in" => PyTokKind::In,
                    "while" => PyTokKind::While,
                    "and" => PyTokKind::And,
                    "or" => PyTokKind::Or,
                    "not" => PyTokKind::Not,
                    "True" => PyTokKind::True,
                    "False" => PyTokKind::False,
                    "None" => PyTokKind::NoneKw,
                    "break" => PyTokKind::Break,
                    "continue" => PyTokKind::Continue,
                    "pass" => PyTokKind::Pass,
                    "import" => PyTokKind::Import,
                    "from" => PyTokKind::From,
                    _ => PyTokKind::Ident(ident),
                };
                tokens.push(PyTok {
                    kind,
                    line: line_no,
                    col,
                });
                continue;
            }

            // Numbers (int / hex / bin / float)
            if (cls & PY_DIGIT) != 0 {
                let start = pos;
                if b == b'0' && pos + 1 < len {
                    let b1 = bytes[pos + 1];
                    if b1 == b'x' || b1 == b'X' {
                        pos += 2;
                        let digits_start = pos;
                        let mut has_us = false;
                        while pos < len {
                            let c = bytes[pos];
                            if (PY_LUT[c as usize] & PY_HEX) != 0 {
                                pos += 1;
                            } else if c == b'_' {
                                has_us = true;
                                pos += 1;
                            } else {
                                break;
                            }
                        }
                        let dlen = pos - digits_start;
                        let val = if !has_us && dlen > 0 && dlen <= 15 {
                            let mut acc: i64 = 0;
                            let mut k = digits_start;
                            while k < pos {
                                acc = (acc << 4) | (HEX_VAL[bytes[k] as usize] as i64);
                                k += 1;
                            }
                            acc
                        } else {
                            let mut buf = [0u8; 64];
                            let raw = strip_underscores(&line[digits_start..pos], has_us, &mut buf);
                            i64::from_str_radix(&raw, 16)
                                .or_else(|_| u64::from_str_radix(&raw, 16).map(|u| u as i64))
                                .map_err(|e| PolyglotError::LexError {
                                    lang: "python".into(),
                                    line: line_no,
                                    col,
                                    msg: format!("invalid hex literal: {e}"),
                                })?
                        };
                        tokens.push(PyTok {
                            kind: PyTokKind::Int(val),
                            line: line_no,
                            col,
                        });
                        continue;
                    } else if b1 == b'b' || b1 == b'B' {
                        pos += 2;
                        let digits_start = pos;
                        let mut has_us = false;
                        while pos < len {
                            let c = bytes[pos];
                            if c == b'0' || c == b'1' {
                                pos += 1;
                            } else if c == b'_' {
                                has_us = true;
                                pos += 1;
                            } else {
                                break;
                            }
                        }
                        let dlen = pos - digits_start;
                        let val = if !has_us && dlen > 0 && dlen <= 62 {
                            let mut acc: i64 = 0;
                            let mut k = digits_start;
                            while k < pos {
                                acc = (acc << 1) | ((bytes[k] - b'0') as i64);
                                k += 1;
                            }
                            acc
                        } else {
                            let mut buf = [0u8; 64];
                            let raw = strip_underscores(&line[digits_start..pos], has_us, &mut buf);
                            i64::from_str_radix(&raw, 2).map_err(|e| PolyglotError::LexError {
                                lang: "python".into(),
                                line: line_no,
                                col,
                                msg: format!("invalid binary literal: {e}"),
                            })?
                        };
                        tokens.push(PyTok {
                            kind: PyTokKind::Int(val),
                            line: line_no,
                            col,
                        });
                        continue;
                    }
                }

                let mut is_float = false;
                let mut has_us = false;
                pos += 1;
                while pos < len {
                    let c = bytes[pos];
                    if (PY_LUT[c as usize] & PY_DIGIT) != 0 {
                        pos += 1;
                    } else if c == b'_' {
                        has_us = true;
                        pos += 1;
                    } else {
                        break;
                    }
                }
                if pos < len && bytes[pos] == b'.' && (pos + 1 >= len || bytes[pos + 1] != b'.') {
                    is_float = true;
                    pos += 1;
                    while pos < len {
                        let c = bytes[pos];
                        if (PY_LUT[c as usize] & PY_DIGIT) != 0 {
                            pos += 1;
                        } else if c == b'_' {
                            has_us = true;
                            pos += 1;
                        } else {
                            break;
                        }
                    }
                }
                if pos < len && (bytes[pos] == b'e' || bytes[pos] == b'E') {
                    is_float = true;
                    pos += 1;
                    if pos < len && (bytes[pos] == b'+' || bytes[pos] == b'-') {
                        pos += 1;
                    }
                    while pos < len {
                        let c = bytes[pos];
                        if (PY_LUT[c as usize] & PY_DIGIT) != 0 {
                            pos += 1;
                        } else if c == b'_' {
                            has_us = true;
                            pos += 1;
                        } else {
                            break;
                        }
                    }
                }
                if is_float {
                    let mut buf = [0u8; 64];
                    let raw = strip_underscores(&line[start..pos], has_us, &mut buf);
                    let val: f64 = raw.parse().map_err(|e| PolyglotError::LexError {
                        lang: "python".into(),
                        line: line_no,
                        col,
                        msg: format!("invalid float literal '{raw}': {e}"),
                    })?;
                    tokens.push(PyTok {
                        kind: PyTokKind::Float(val),
                        line: line_no,
                        col,
                    });
                } else {
                    let dlen = pos - start;
                    let val = if !has_us && dlen <= 18 {
                        let mut acc: i64 = 0;
                        let mut k = start;
                        while k < pos {
                            acc = acc * 10 + (bytes[k] - b'0') as i64;
                            k += 1;
                        }
                        acc
                    } else {
                        let mut buf = [0u8; 64];
                        let raw = strip_underscores(&line[start..pos], has_us, &mut buf);
                        raw.parse::<i64>()
                            .or_else(|_| raw.parse::<u64>().map(|u| u as i64))
                            .map_err(|e| PolyglotError::LexError {
                                lang: "python".into(),
                                line: line_no,
                                col,
                                msg: format!("invalid int literal '{raw}': {e}"),
                            })?
                    };
                    tokens.push(PyTok {
                        kind: PyTokKind::Int(val),
                        line: line_no,
                        col,
                    });
                }
                continue;
            }

            // Triple-quoted or single-quoted string (for docstrings / annotations)
            if b == b'"' || b == b'\'' {
                let quote = b;
                let is_triple =
                    pos + 2 < len && bytes[pos + 1] == quote && bytes[pos + 2] == quote;
                if is_triple {
                    pos += 3;
                    let mut cur_line = line;
                    let mut cur_bytes = bytes;
                    // Fast path: closed on the same line with ASCII bytes -> zero-copy borrow.
                    let start_same = pos;
                    let mut closed = false;
                    let mut non_ascii = false;
                    while pos < cur_bytes.len() {
                        if pos + 2 < cur_bytes.len()
                            && cur_bytes[pos] == quote
                            && cur_bytes[pos + 1] == quote
                            && cur_bytes[pos + 2] == quote
                        {
                            let body_end = pos;
                            pos += 3;
                            closed = true;
                            let val = if !non_ascii {
                                Cow::Borrowed(&cur_line[start_same..body_end])
                            } else {
                                let mut s = String::with_capacity(body_end - start_same);
                                for &ch in &cur_bytes[start_same..body_end] {
                                    s.push(ch as char);
                                }
                                Cow::Owned(s)
                            };
                            tokens.push(PyTok {
                                kind: PyTokKind::Str(val),
                                line: line_no,
                                col,
                            });
                            break;
                        }
                        if cur_bytes[pos] >= 0x80 {
                            non_ascii = true;
                        }
                        pos += 1;
                    }
                    if closed {
                        continue;
                    }
                    // Multi-line triple-quoted string
                    let mut s = String::with_capacity(64);
                    if !non_ascii {
                        s.push_str(&cur_line[start_same..]);
                    } else {
                        for &ch in &cur_bytes[start_same..] {
                            s.push(ch as char);
                        }
                    }
                    loop {
                        s.push('\n');
                        let Some(nl) = next_line(src, &mut cursor) else {
                            return Err(PolyglotError::LexError {
                                lang: "python".into(),
                                line: line_no,
                                col,
                                msg: "unterminated triple-quoted string".into(),
                            });
                        };
                        line_count += 1;
                        cur_line = nl;
                        cur_bytes = nl.as_bytes();
                        pos = 0;
                        let mut seg_non_ascii = false;
                        while pos < cur_bytes.len() {
                            if pos + 2 < cur_bytes.len()
                                && cur_bytes[pos] == quote
                                && cur_bytes[pos + 1] == quote
                                && cur_bytes[pos + 2] == quote
                            {
                                if !seg_non_ascii {
                                    s.push_str(&cur_line[..pos]);
                                } else {
                                    for &ch in &cur_bytes[..pos] {
                                        s.push(ch as char);
                                    }
                                }
                                closed = true;
                                break;
                            }
                            if cur_bytes[pos] >= 0x80 {
                                seg_non_ascii = true;
                            }
                            pos += 1;
                        }
                        if closed {
                            break;
                        }
                        if !seg_non_ascii {
                            s.push_str(cur_line);
                        } else {
                            for &ch in cur_bytes {
                                s.push(ch as char);
                            }
                        }
                    }
                    tokens.push(PyTok {
                        kind: PyTokKind::Str(Cow::Owned(s)),
                        line: line_no,
                        col,
                    });
                    break;
                } else {
                    pos += 1;
                    let body_start = pos;
                    let mut has_escape_or_non_ascii = false;
                    let mut closed = false;
                    while pos < len {
                        let c = bytes[pos];
                        if c == b'\\' && pos + 1 < len {
                            has_escape_or_non_ascii = true;
                            pos += 2;
                            continue;
                        }
                        if c == quote {
                            let body_end = pos;
                            pos += 1;
                            closed = true;
                            let val = if !has_escape_or_non_ascii {
                                Cow::Borrowed(&line[body_start..body_end])
                            } else {
                                let mut s = String::with_capacity(body_end - body_start);
                                let mut k = body_start;
                                while k < body_end {
                                    if bytes[k] == b'\\' && k + 1 < body_end {
                                        k += 2;
                                        continue;
                                    }
                                    s.push(bytes[k] as char);
                                    k += 1;
                                }
                                Cow::Owned(s)
                            };
                            tokens.push(PyTok {
                                kind: PyTokKind::Str(val),
                                line: line_no,
                                col,
                            });
                            break;
                        }
                        if c >= 0x80 {
                            has_escape_or_non_ascii = true;
                        }
                        pos += 1;
                    }
                    if !closed {
                        return Err(PolyglotError::LexError {
                            lang: "python".into(),
                            line: line_no,
                            col,
                            msg: "unterminated string literal".into(),
                        });
                    }
                    continue;
                }
            }

            // Single-dispatch 1/2/3-char operators & punctuation
            let next = if pos + 1 < len { bytes[pos + 1] } else { 0 };
            let next2 = if pos + 2 < len { bytes[pos + 2] } else { 0 };
            let (kind, step) = match b {
                b'(' => {
                    bracket_depth += 1;
                    (PyTokKind::LParen, 1)
                }
                b')' => {
                    bracket_depth = bracket_depth.saturating_sub(1);
                    (PyTokKind::RParen, 1)
                }
                b'[' => {
                    bracket_depth += 1;
                    (PyTokKind::LBracket, 1)
                }
                b']' => {
                    bracket_depth = bracket_depth.saturating_sub(1);
                    (PyTokKind::RBracket, 1)
                }
                b':' => (PyTokKind::Colon, 1),
                b',' => (PyTokKind::Comma, 1),
                b'@' => (PyTokKind::At, 1),
                b'~' => (PyTokKind::Tilde, 1),
                b'.' => {
                    if next == b'.' && next2 == b'.' {
                        (PyTokKind::Ellipsis, 3)
                    } else {
                        (PyTokKind::Dot, 1)
                    }
                }
                b'+' => {
                    if next == b'=' {
                        (PyTokKind::PlusEq, 2)
                    } else {
                        (PyTokKind::Plus, 1)
                    }
                }
                b'-' => {
                    if next == b'>' {
                        (PyTokKind::Arrow, 2)
                    } else if next == b'=' {
                        (PyTokKind::MinusEq, 2)
                    } else {
                        (PyTokKind::Minus, 1)
                    }
                }
                b'*' => {
                    if next == b'*' {
                        (PyTokKind::StarStar, 2)
                    } else if next == b'=' {
                        (PyTokKind::StarEq, 2)
                    } else {
                        (PyTokKind::Star, 1)
                    }
                }
                b'/' => {
                    if next == b'/' {
                        if next2 == b'=' {
                            (PyTokKind::SlashSlashEq, 3)
                        } else {
                            (PyTokKind::SlashSlash, 2)
                        }
                    } else if next == b'=' {
                        (PyTokKind::SlashEq, 2)
                    } else {
                        (PyTokKind::Slash, 1)
                    }
                }
                b'%' => {
                    if next == b'=' {
                        (PyTokKind::PercentEq, 2)
                    } else {
                        (PyTokKind::Percent, 1)
                    }
                }
                b'&' => {
                    if next == b'=' {
                        (PyTokKind::AmpEq, 2)
                    } else {
                        (PyTokKind::Amp, 1)
                    }
                }
                b'|' => {
                    if next == b'=' {
                        (PyTokKind::PipeEq, 2)
                    } else {
                        (PyTokKind::Pipe, 1)
                    }
                }
                b'^' => {
                    if next == b'=' {
                        (PyTokKind::CaretEq, 2)
                    } else {
                        (PyTokKind::Caret, 1)
                    }
                }
                b'=' => {
                    if next == b'=' {
                        (PyTokKind::EqEq, 2)
                    } else {
                        (PyTokKind::Eq, 1)
                    }
                }
                b'!' if next == b'=' => (PyTokKind::NotEq, 2),
                b'<' => {
                    if next == b'<' {
                        if next2 == b'=' {
                            (PyTokKind::ShlEq, 3)
                        } else {
                            (PyTokKind::Shl, 2)
                        }
                    } else if next == b'=' {
                        (PyTokKind::LtEq, 2)
                    } else {
                        (PyTokKind::Lt, 1)
                    }
                }
                b'>' => {
                    if next == b'>' {
                        if next2 == b'=' {
                            (PyTokKind::ShrEq, 3)
                        } else {
                            (PyTokKind::Shr, 2)
                        }
                    } else if next == b'=' {
                        (PyTokKind::GtEq, 2)
                    } else {
                        (PyTokKind::Gt, 1)
                    }
                }
                _ => {
                    return Err(PolyglotError::LexError {
                        lang: "python".into(),
                        line: line_no,
                        col,
                        msg: format!("unexpected character '{}'", b as char),
                    });
                }
            };
            tokens.push(PyTok {
                kind,
                line: line_no,
                col,
            });
            pos += step;
        }

        if bracket_depth == 0 {
            tokens.push(PyTok {
                kind: PyTokKind::Newline,
                line: line_no,
                col: len + 1,
            });
        }
    }

    while indent_stack.len() > 1 {
        indent_stack.pop();
        tokens.push(PyTok {
            kind: PyTokKind::Dedent,
            line: line_count + 1,
            col: 1,
        });
    }
    tokens.push(PyTok {
        kind: PyTokKind::Eof,
        line: line_count + 1,
        col: 1,
    });
    Ok(tokens)
}

struct PyParser<'a> {
    tokens: Vec<PyTok<'a>>,
    pos: usize,
    structs: Vec<StructDef>,
    tup_counter: usize,
}

impl<'a> PyParser<'a> {
    fn new(tokens: Vec<PyTok<'a>>) -> Self {
        Self {
            tokens,
            pos: 0,
            structs: Vec::new(),
            tup_counter: 0,
        }
    }

    fn find_struct_id(&self, name: &str) -> Option<u32> {
        self.structs
            .iter()
            .position(|s| s.name == name)
            .map(|i| i as u32)
    }

    #[inline]
    fn peek(&self) -> &PyTok<'a> {
        &self.tokens[self.pos.min(self.tokens.len() - 1)]
    }

    #[inline]
    fn peek_offset(&self, offset: usize) -> &PyTok<'a> {
        &self.tokens[(self.pos + offset).min(self.tokens.len() - 1)]
    }

    #[inline]
    fn bump(&mut self) {
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
    }

    #[inline]
    fn advance(&mut self) -> PyTok<'a> {
        let tok = self.peek().clone();
        self.bump();
        tok
    }

    #[inline]
    fn check(&self, kind: &PyTokKind<'_>) -> bool {
        &self.peek().kind == kind
    }

    #[inline]
    fn eat(&mut self, kind: &PyTokKind<'_>) -> bool {
        if self.check(kind) {
            self.bump();
            true
        } else {
            false
        }
    }

    #[inline]
    fn expect(&mut self, kind: &PyTokKind<'_>, desc: &str) -> Result<()> {
        if self.check(kind) {
            self.bump();
            Ok(())
        } else {
            let t = self.peek();
            Err(PolyglotError::ParseError {
                lang: "python".into(),
                line: t.line,
                col: t.col,
                msg: format!("expected {desc}, found {:?}", t.kind),
            })
        }
    }

    #[inline]
    fn skip_newlines(&mut self) {
        while matches!(self.peek().kind, PyTokKind::Newline) {
            self.bump();
        }
    }

    #[inline]
    fn expect_ident_str(&mut self) -> Result<&'a str> {
        let idx = self.pos.min(self.tokens.len() - 1);
        match self.tokens[idx].kind {
            PyTokKind::Ident(s) => {
                self.bump();
                Ok(s)
            }
            _ => {
                let t = &self.tokens[idx];
                Err(PolyglotError::ParseError {
                    lang: "python".into(),
                    line: t.line,
                    col: t.col,
                    msg: format!("expected identifier, found {:?}", t.kind),
                })
            }
        }
    }

    #[inline]
    fn expect_ident(&mut self) -> Result<String> {
        self.expect_ident_str().map(str::to_string)
    }

    fn parse_module(&mut self, module_name: &str) -> Result<PolyModule> {
        let mut module = PolyModule::new(module_name);
        self.skip_newlines();

        while !self.check(&PyTokKind::Eof) {
            // Skip top-level imports and docstrings
            if self.check(&PyTokKind::Import) || self.check(&PyTokKind::From) {
                while !self.check(&PyTokKind::Newline) && !self.check(&PyTokKind::Eof) {
                    self.advance();
                }
                self.skip_newlines();
                continue;
            }
            if matches!(self.peek().kind, PyTokKind::Str(_)) {
                self.advance();
                self.skip_newlines();
                continue;
            }

            // Parse optional decorators (@pure, @noalias, @fastmath, @gpu_kernel, @extern)
            let mut pure = false;
            let mut noalias = true;
            let mut fast_math = false;
            let mut gpu_kernel = false;
            let mut is_extern = false;

            while self.eat(&PyTokKind::At) {
                let dec = self.expect_ident_str()?;
                // Optional decorator args (...)
                if self.eat(&PyTokKind::LParen) {
                    let mut depth = 1usize;
                    while depth > 0 && !self.check(&PyTokKind::Eof) {
                        match self.peek().kind {
                            PyTokKind::LParen => depth += 1,
                            PyTokKind::RParen => depth -= 1,
                            _ => {}
                        }
                        self.bump();
                    }
                }
                match dec {
                    "pure" => pure = true,
                    "noalias" => noalias = true,
                    "alias" => noalias = false,
                    "fastmath" | "fast_math" => fast_math = true,
                    "gpu_kernel" | "cuda_kernel" | "ptx_kernel" => gpu_kernel = true,
                    "extern" => is_extern = true,
                    _ => {}
                }
                self.skip_newlines();
            }

            if self.check(&PyTokKind::Def) {
                let (func, stub_extern) =
                    self.parse_def(pure, noalias, fast_math, gpu_kernel, is_extern)?;
                if let Some(ext) = stub_extern {
                    module.add_extern(ext);
                } else if let Some(f) = func {
                    module.functions.push(f);
                }
            } else if matches!(self.peek().kind, PyTokKind::Ident("class")) {
                let sdef = self.parse_dataclass()?;
                self.structs.push(sdef.clone());
                module.add_struct(sdef);
            } else {
                let t = self.peek();
                return Err(PolyglotError::ParseError {
                    lang: "python".into(),
                    line: t.line,
                    col: t.col,
                    msg: format!(
                        "expected top-level 'def' or decorator, found {:?}",
                        t.kind
                    ),
                });
            }
            self.skip_newlines();
        }
        Ok(module)
    }

    fn parse_def(
        &mut self,
        pure: bool,
        noalias: bool,
        fast_math: bool,
        gpu_kernel: bool,
        is_extern: bool,
    ) -> Result<(Option<PolyFunction>, Option<ExternDecl>)> {
        self.expect(&PyTokKind::Def, "'def'")?;
        let name = self.expect_ident()?;
        self.expect(&PyTokKind::LParen, "'('")?;

        let mut params = Vec::new();
        while !self.check(&PyTokKind::RParen) {
            let pname = self.expect_ident()?;
            let ty = if self.eat(&PyTokKind::Colon) {
                self.parse_type()?
            } else {
                PolyType::I64
            };
            params.push(Param {
                name: pname,
                ty,
                noalias: noalias && ty.is_ptr(),
            });
            if !self.eat(&PyTokKind::Comma) {
                break;
            }
        }
        self.expect(&PyTokKind::RParen, "')'")?;

        let ret_type = if self.eat(&PyTokKind::Arrow) {
            self.parse_type()?
        } else {
            PolyType::Void
        };
        self.expect(&PyTokKind::Colon, "':'")?;

        // Support inline stub: `def foo(x: int) -> int: ...`
        if self.eat(&PyTokKind::Ellipsis) {
            self.skip_newlines();
            return Ok((
                None,
                Some(ExternDecl {
                    name,
                    source_lang: SourceLang::PolyIr,
                    params,
                    ret_type,
                    pure,
                }),
            ));
        }

        let body = self.parse_block()?;
        if is_extern {
            return Ok((
                None,
                Some(ExternDecl {
                    name,
                    source_lang: SourceLang::PolyIr,
                    params,
                    ret_type,
                    pure,
                }),
            ));
        }

        Ok((
            Some(PolyFunction {
                name,
                source_lang: SourceLang::Python,
                params,
                ret_type,
                noalias,
                pure,
                fast_math,
                gpu_kernel,
                body,
            }),
            None,
        ))
    }

    fn parse_dataclass(&mut self) -> Result<StructDef> {
        self.advance(); // 'class'
        let name = self.expect_ident()?;
        self.expect(&PyTokKind::Colon, "':'")?;
        self.skip_newlines();
        self.expect(&PyTokKind::Indent, "indented class body")?;
        let mut fields = Vec::new();
        while !self.check(&PyTokKind::Dedent) && !self.check(&PyTokKind::Eof) {
            if self.eat(&PyTokKind::Pass) || matches!(self.peek().kind, PyTokKind::Str(_)) {
                if !self.check(&PyTokKind::Newline) {
                    self.bump();
                }
                self.skip_newlines();
                continue;
            }
            let fname = self.expect_ident()?;
            self.expect(&PyTokKind::Colon, "':'")?;
            let fty = self.parse_type()?;
            fields.push(StructField {
                name: fname,
                ty: fty,
            });
            self.skip_newlines();
        }
        self.expect(&PyTokKind::Dedent, "dedent")?;
        Ok(StructDef { name, fields })
    }

    fn parse_type(&mut self) -> Result<PolyType> {
        let t = self.advance();
        match t.kind {
            PyTokKind::NoneKw => Ok(PolyType::Void),
            PyTokKind::Ident(s) => match s {
                "int" | "i64" => Ok(PolyType::I64),
                "i32" | "int32" => Ok(PolyType::I32),
                "u32" | "uint32" => Ok(PolyType::U32),
                "float" | "f64" => Ok(PolyType::F64),
                "f32" | "float32" => Ok(PolyType::F32),
                "bool" => Ok(PolyType::Bool),
                "void" => Ok(PolyType::Void),
                "str" | "StrSlice" => Ok(PolyType::StrSlice),
                "bytes" | "bytearray" => Ok(PolyType::PtrU8),
                "Arena" => Ok(PolyType::PtrArena),
                "Slice" => {
                    self.expect(&PyTokKind::LBracket, "'['")?;
                    let inner = self.expect_ident_str()?;
                    self.expect(&PyTokKind::RBracket, "']'")?;
                    match inner {
                        "int" | "i64" => Ok(PolyType::SliceI64),
                        "float" | "f64" => Ok(PolyType::SliceF64),
                        "f32" | "float32" => Ok(PolyType::SliceF32),
                        "i32" | "int32" => Ok(PolyType::SliceI32),
                        "u8" | "byte" => Ok(PolyType::SliceU8),
                        other => Err(PolyglotError::ParseError {
                            lang: "python".into(),
                            line: t.line,
                            col: t.col,
                            msg: format!("unsupported Slice element type '{other}'"),
                        }),
                    }
                }
                "Optional" => {
                    self.expect(&PyTokKind::LBracket, "'['")?;
                    let inner = self.expect_ident_str()?;
                    self.expect(&PyTokKind::RBracket, "']'")?;
                    match inner {
                        "int" | "i64" => Ok(PolyType::OptionI64),
                        "float" | "f64" => Ok(PolyType::OptionF64),
                        other => Err(PolyglotError::ParseError {
                            lang: "python".into(),
                            line: t.line,
                            col: t.col,
                            msg: format!("unsupported Optional inner type '{other}'"),
                        }),
                    }
                }
                "Result" => {
                    self.expect(&PyTokKind::LBracket, "'['")?;
                    let _inner = self.expect_ident_str()?;
                    self.expect(&PyTokKind::RBracket, "']'")?;
                    Ok(PolyType::ResultI64)
                }
                "ArenaVec" => {
                    self.expect(&PyTokKind::LBracket, "'['")?;
                    let inner = self.expect_ident_str()?;
                    self.expect(&PyTokKind::RBracket, "']'")?;
                    match inner {
                        "int" | "i64" => Ok(PolyType::ArenaVecI64),
                        "float" | "f64" => Ok(PolyType::ArenaVecF64),
                        "f32" | "float32" => Ok(PolyType::ArenaVecF32),
                        "u8" | "byte" => Ok(PolyType::ArenaVecU8),
                        other => Err(PolyglotError::ParseError {
                            lang: "python".into(),
                            line: t.line,
                            col: t.col,
                            msg: format!("unsupported ArenaVec element type '{other}'"),
                        }),
                    }
                }
                "list" | "List" | "ptr" | "Ptr" | "Sequence" | "MutableSequence" => {
                    self.expect(&PyTokKind::LBracket, "'['")?;
                    let inner = self.expect_ident_str()?;
                    self.expect(&PyTokKind::RBracket, "']'")?;
                    match inner {
                        "int" | "i64" => Ok(PolyType::PtrI64),
                        "float" | "f64" => Ok(PolyType::PtrF64),
                        "f32" | "float32" => Ok(PolyType::PtrF32),
                        "i32" | "int32" => Ok(PolyType::PtrI32),
                        "u8" | "byte" => Ok(PolyType::PtrU8),
                        other => {
                            if let Some(id) = self.find_struct_id(other) {
                                Ok(PolyType::PtrStruct(id))
                            } else {
                                Err(PolyglotError::ParseError {
                                    lang: "python".into(),
                                    line: t.line,
                                    col: t.col,
                                    msg: format!(
                                        "unsupported element type '{other}' in {s}[{other}]"
                                    ),
                                })
                            }
                        }
                    }
                }
                other => {
                    if let Some(id) = self.find_struct_id(other) {
                        Ok(PolyType::Struct(id))
                    } else {
                        Err(PolyglotError::ParseError {
                            lang: "python".into(),
                            line: t.line,
                            col: t.col,
                            msg: format!("unsupported Python type annotation '{other}'"),
                        })
                    }
                }
            },
            other => Err(PolyglotError::ParseError {
                lang: "python".into(),
                line: t.line,
                col: t.col,
                msg: format!("expected type annotation, found {other:?}"),
            }),
        }
    }

    fn parse_block(&mut self) -> Result<Vec<Stmt>> {
        // Support single-line suite like `def f(x: int) -> int: return x` or `if c: break`
        if !self.check(&PyTokKind::Newline) {
            let mut stmts = Vec::new();
            if self.eat(&PyTokKind::Pass) || self.eat(&PyTokKind::Ellipsis) {
                self.skip_newlines();
                return Ok(stmts);
            }
            self.parse_stmt_into(&mut stmts)?;
            return Ok(stmts);
        }

        self.skip_newlines();
        self.expect(&PyTokKind::Indent, "indented block")?;
        let mut stmts = Vec::new();
        while !self.check(&PyTokKind::Dedent) && !self.check(&PyTokKind::Eof) {
            self.skip_newlines();
            if self.check(&PyTokKind::Dedent) || self.check(&PyTokKind::Eof) {
                break;
            }
            self.parse_stmt_into(&mut stmts)?;
            self.skip_newlines();
        }
        self.expect(&PyTokKind::Dedent, "dedent")?;
        Ok(stmts)
    }

    fn try_parse_tuple_assign_into(&mut self, out: &mut Vec<Stmt>) -> Result<bool> {
        // Lookahead for `ident1, ident2 [, ...] = expr1, expr2 [, ...]`
        if !matches!(self.peek().kind, PyTokKind::Ident(_))
            || self.peek_offset(1).kind != PyTokKind::Comma
        {
            return Ok(false);
        }
        let mut offset = 0usize;
        let mut targets: Vec<String> = Vec::new();
        loop {
            match self.peek_offset(offset).kind {
                PyTokKind::Ident(name) => {
                    targets.push(name.to_string());
                    offset += 1;
                }
                _ => return Ok(false),
            }
            match self.peek_offset(offset).kind {
                PyTokKind::Comma => {
                    offset += 1;
                }
                PyTokKind::Eq => {
                    offset += 1;
                    break;
                }
                _ => return Ok(false),
            }
        }
        if targets.len() < 2 {
            return Ok(false);
        }

        // Commit past `ident1, ident2, ... =`
        for _ in 0..offset {
            self.bump();
        }

        let mut values: Vec<Expr> = Vec::with_capacity(targets.len());
        values.push(self.parse_expr()?);
        while self.eat(&PyTokKind::Comma) {
            if self.check(&PyTokKind::Newline)
                || self.check(&PyTokKind::Dedent)
                || self.check(&PyTokKind::Eof)
            {
                break;
            }
            values.push(self.parse_expr()?);
        }
        self.skip_newlines();

        if values.len() != targets.len() {
            let t = self.peek();
            return Err(PolyglotError::ParseError {
                lang: "python".into(),
                line: t.line,
                col: t.col,
                msg: format!(
                    "tuple unpacking arity mismatch: {} targets vs {} values",
                    targets.len(),
                    values.len()
                ),
            });
        }

        // Preserve exact Python simultaneous evaluation semantics (`a, b = b, a`)
        let id = self.tup_counter;
        self.tup_counter += 1;
        let mut tmps = Vec::with_capacity(values.len());
        for (idx, val) in values.into_iter().enumerate() {
            let tmp = format!("__tup_{id}_{idx}");
            out.push(Stmt::Assign {
                name: tmp.clone(),
                value: val,
            });
            tmps.push(tmp);
        }
        for (target, tmp) in targets.into_iter().zip(tmps.into_iter()) {
            out.push(Stmt::Assign {
                name: target,
                value: Expr::var(&tmp),
            });
        }
        Ok(true)
    }

    fn parse_stmt_into(&mut self, out: &mut Vec<Stmt>) -> Result<()> {
        if self.try_parse_tuple_assign_into(out)? {
            return Ok(());
        }
        if let Some(stmt) = self.parse_stmt()? {
            out.push(stmt);
        }
        Ok(())
    }

    fn parse_stmt(&mut self) -> Result<Option<Stmt>> {
        match &self.peek().kind {
            PyTokKind::Pass | PyTokKind::Ellipsis => {
                self.bump();
                self.skip_newlines();
                Ok(None)
            }
            PyTokKind::Str(_) => {
                // Docstring statement
                self.bump();
                self.skip_newlines();
                Ok(None)
            }
            PyTokKind::Return => {
                self.bump();
                let value = if self.check(&PyTokKind::Newline)
                    || self.check(&PyTokKind::Dedent)
                    || self.check(&PyTokKind::Eof)
                {
                    None
                } else {
                    Some(self.parse_expr()?)
                };
                self.skip_newlines();
                Ok(Some(Stmt::Return { value }))
            }
            PyTokKind::Break => {
                self.bump();
                self.skip_newlines();
                Ok(Some(Stmt::Break))
            }
            PyTokKind::Continue => {
                self.bump();
                self.skip_newlines();
                Ok(Some(Stmt::Continue))
            }
            PyTokKind::If => Ok(Some(self.parse_if()?)),
            PyTokKind::While => {
                self.bump();
                let cond = self.parse_expr()?;
                self.expect(&PyTokKind::Colon, "':'")?;
                let body = self.parse_block()?;
                Ok(Some(Stmt::While { cond, body }))
            }
            PyTokKind::For => Ok(Some(self.parse_for()?)),
            &PyTokKind::Ident(name) => {
                // Typed local declaration: `x: int = expr`
                if self.peek_offset(1).kind == PyTokKind::Colon {
                    self.bump(); // ident
                    self.bump(); // :
                    let ty = self.parse_type()?;
                    self.expect(&PyTokKind::Eq, "'='")?;
                    let init = self.parse_expr()?;
                    self.skip_newlines();
                    return Ok(Some(Stmt::VarDecl {
                        name: name.to_string(),
                        ty: Some(ty),
                        init,
                    }));
                }

                // Direct assignment or augmented assignment: `x = expr`, `x += expr`, etc.
                if let Some(aug) = self.peek_assign_op(1) {
                    self.bump(); // ident
                    self.bump(); // op
                    let rhs = self.parse_expr()?;
                    self.skip_newlines();
                    let value = match aug {
                        None => rhs,
                        Some(op) => Expr::bin(op, Expr::var(name), rhs),
                    };
                    return Ok(Some(Stmt::Assign {
                        name: name.to_string(),
                        value,
                    }));
                }

                // Parse full expression (handles `arr[i] = val`, `arr[i] += val`, or `func(a, b)`)
                let expr = self.parse_expr()?;
                if let Some(aug) = self.peek_assign_op(0) {
                    self.advance(); // op
                    let rhs = self.parse_expr()?;
                    self.skip_newlines();
                    match expr {
                        Expr::Index { base, index } => {
                            let arr_name = match *base {
                                Expr::Var { name } => name,
                                other => {
                                    let t = self.peek();
                                    return Err(PolyglotError::ParseError {
                                        lang: "python".into(),
                                        line: t.line,
                                        col: t.col,
                                        msg: format!(
                                            "index assignment requires variable base, found {other:?}"
                                        ),
                                    });
                                }
                            };
                            let value = match aug {
                                None => rhs,
                                Some(op) => Expr::bin(
                                    op,
                                    Expr::Index {
                                        base: Box::new(Expr::var(arr_name.clone())),
                                        index: index.clone(),
                                    },
                                    rhs,
                                ),
                            };
                            return Ok(Some(Stmt::IndexAssign {
                                array: arr_name,
                                index: *index,
                                value,
                            }));
                        }
                        Expr::Field { base, field } => {
                            let target_name = match *base {
                                Expr::Var { name } => name,
                                other => {
                                    let t = self.peek();
                                    return Err(PolyglotError::ParseError {
                                        lang: "python".into(),
                                        line: t.line,
                                        col: t.col,
                                        msg: format!(
                                            "field assignment requires variable base, found {other:?}"
                                        ),
                                    });
                                }
                            };
                            let value = match aug {
                                None => rhs,
                                Some(op) => Expr::bin(
                                    op,
                                    Expr::Field {
                                        base: Box::new(Expr::var(target_name.clone())),
                                        field: field.clone(),
                                    },
                                    rhs,
                                ),
                            };
                            return Ok(Some(Stmt::FieldAssign {
                                target: target_name,
                                field,
                                value,
                            }));
                        }
                        other => {
                            let t = self.peek();
                            return Err(PolyglotError::ParseError {
                                lang: "python".into(),
                                line: t.line,
                                col: t.col,
                                msg: format!("invalid assignment target {other:?}"),
                            });
                        }
                    }
                }
                self.skip_newlines();
                if let Expr::Call {
                    ref callee,
                    ref args,
                } = expr
                {
                    if callee == "vec_push" && args.len() == 3 {
                        if let (Expr::Var { name: vec }, Expr::Var { name: arena }) =
                            (&args[0], &args[1])
                        {
                            return Ok(Some(Stmt::VecPush {
                                vec: vec.clone(),
                                arena: arena.clone(),
                                value: args[2].clone(),
                            }));
                        }
                    }
                }
                Ok(Some(Stmt::ExprStmt { expr }))
            }
            _ => {
                let expr = self.parse_expr()?;
                self.skip_newlines();
                Ok(Some(Stmt::ExprStmt { expr }))
            }
        }
    }

    fn peek_assign_op(&self, offset: usize) -> Option<Option<BinOp>> {
        match self.peek_offset(offset).kind {
            PyTokKind::Eq => Some(None),
            PyTokKind::PlusEq => Some(Some(BinOp::Add)),
            PyTokKind::MinusEq => Some(Some(BinOp::Sub)),
            PyTokKind::StarEq => Some(Some(BinOp::Mul)),
            PyTokKind::SlashEq => Some(Some(BinOp::Div)),
            PyTokKind::SlashSlashEq => Some(Some(BinOp::FloorDiv)),
            PyTokKind::PercentEq => Some(Some(BinOp::PyMod)),
            PyTokKind::AmpEq => Some(Some(BinOp::BitAnd)),
            PyTokKind::PipeEq => Some(Some(BinOp::BitOr)),
            PyTokKind::CaretEq => Some(Some(BinOp::BitXor)),
            PyTokKind::ShlEq => Some(Some(BinOp::Shl)),
            PyTokKind::ShrEq => Some(Some(BinOp::Shr)),
            _ => None,
        }
    }

    fn parse_if(&mut self) -> Result<Stmt> {
        self.expect(&PyTokKind::If, "'if'")?;
        let cond = self.parse_expr()?;
        self.expect(&PyTokKind::Colon, "':'")?;
        let then_body = self.parse_block()?;
        self.skip_newlines();

        let else_body = if self.check(&PyTokKind::Elif) {
            vec![self.parse_elif()?]
        } else if self.eat(&PyTokKind::Else) {
            self.expect(&PyTokKind::Colon, "':'")?;
            self.parse_block()?
        } else {
            Vec::new()
        };

        Ok(Stmt::If {
            cond,
            then_body,
            else_body,
        })
    }

    fn parse_elif(&mut self) -> Result<Stmt> {
        self.expect(&PyTokKind::Elif, "'elif'")?;
        let cond = self.parse_expr()?;
        self.expect(&PyTokKind::Colon, "':'")?;
        let then_body = self.parse_block()?;
        self.skip_newlines();

        let else_body = if self.check(&PyTokKind::Elif) {
            vec![self.parse_elif()?]
        } else if self.eat(&PyTokKind::Else) {
            self.expect(&PyTokKind::Colon, "':'")?;
            self.parse_block()?
        } else {
            Vec::new()
        };

        Ok(Stmt::If {
            cond,
            then_body,
            else_body,
        })
    }

    fn parse_for(&mut self) -> Result<Stmt> {
        self.expect(&PyTokKind::For, "'for'")?;
        let var = self.expect_ident()?;
        self.expect(&PyTokKind::In, "'in'")?;
        let iter_fn = self.expect_ident_str()?;
        if iter_fn != "range" {
            let t = self.peek();
            return Err(PolyglotError::ParseError {
                lang: "python".into(),
                line: t.line,
                col: t.col,
                msg: format!("for-loops currently support 'range(...)', found '{iter_fn}'"),
            });
        }
        self.expect(&PyTokKind::LParen, "'('")?;
        let mut args = Vec::new();
        while !self.check(&PyTokKind::RParen) {
            args.push(self.parse_expr()?);
            if !self.eat(&PyTokKind::Comma) {
                break;
            }
        }
        self.expect(&PyTokKind::RParen, "')'")?;
        self.expect(&PyTokKind::Colon, "':'")?;
        let body = self.parse_block()?;

        let (start, end, step) = match args.len() {
            1 => (Expr::int(0), args.remove(0), None),
            2 => {
                let start = args.remove(0);
                let end = args.remove(0);
                (start, end, None)
            }
            3 => {
                let start = args.remove(0);
                let end = args.remove(0);
                let step = args.remove(0);
                (start, end, Some(step))
            }
            n => {
                let t = self.peek();
                return Err(PolyglotError::ParseError {
                    lang: "python".into(),
                    line: t.line,
                    col: t.col,
                    msg: format!("range() expects 1..=3 arguments, got {n}"),
                });
            }
        };

        Ok(Stmt::ForRange {
            var,
            start,
            end,
            step,
            body,
        })
    }

    fn parse_expr(&mut self) -> Result<Expr> {
        let expr = self.parse_or()?;
        if self.eat(&PyTokKind::If) {
            let cond = self.parse_or()?;
            self.expect(&PyTokKind::Else, "'else' in ternary expression")?;
            let else_expr = self.parse_expr()?;
            return Ok(Expr::Select {
                cond: Box::new(cond),
                then_expr: Box::new(expr),
                else_expr: Box::new(else_expr),
            });
        }
        Ok(expr)
    }

    fn parse_or(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_and()?;
        while self.eat(&PyTokKind::Or) {
            let rhs = self.parse_and()?;
            lhs = Expr::bin(BinOp::Or, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_not()?;
        while self.eat(&PyTokKind::And) {
            let rhs = self.parse_not()?;
            lhs = Expr::bin(BinOp::And, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_not(&mut self) -> Result<Expr> {
        if self.eat(&PyTokKind::Not) {
            let e = self.parse_not()?;
            return Ok(Expr::unary(UnaryOp::Not, e));
        }
        self.parse_comparison()
    }

    fn parse_comparison(&mut self) -> Result<Expr> {
        let first = self.parse_bitor()?;
        let mut ops = Vec::new();
        while let Some(op) = match self.peek().kind {
            PyTokKind::EqEq => Some(BinOp::Eq),
            PyTokKind::NotEq => Some(BinOp::Ne),
            PyTokKind::Lt => Some(BinOp::Lt),
            PyTokKind::LtEq => Some(BinOp::Le),
            PyTokKind::Gt => Some(BinOp::Gt),
            PyTokKind::GtEq => Some(BinOp::Ge),
            _ => None,
        } {
            self.advance();
            let rhs = self.parse_bitor()?;
            ops.push((op, rhs));
        }

        if ops.is_empty() {
            return Ok(first);
        }

        // Support chained Python comparisons like `0 <= x < n`
        let mut iter = ops.into_iter();
        let (first_op, mut prev_rhs) = iter.next().unwrap();
        let mut acc = Expr::bin(first_op, first, prev_rhs.clone());
        for (op, rhs) in iter {
            let cmp = Expr::bin(op, prev_rhs, rhs.clone());
            acc = Expr::bin(BinOp::And, acc, cmp);
            prev_rhs = rhs;
        }
        Ok(acc)
    }

    fn parse_bitor(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_bitxor()?;
        while self.eat(&PyTokKind::Pipe) {
            let rhs = self.parse_bitxor()?;
            lhs = Expr::bin(BinOp::BitOr, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_bitxor(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_bitand()?;
        while self.eat(&PyTokKind::Caret) {
            let rhs = self.parse_bitand()?;
            lhs = Expr::bin(BinOp::BitXor, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_bitand(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_shift()?;
        while self.eat(&PyTokKind::Amp) {
            let rhs = self.parse_shift()?;
            lhs = Expr::bin(BinOp::BitAnd, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_shift(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_add()?;
        loop {
            let op = match self.peek().kind {
                PyTokKind::Shl => BinOp::Shl,
                PyTokKind::Shr => BinOp::Shr,
                _ => break,
            };
            self.advance();
            let rhs = self.parse_add()?;
            lhs = Expr::bin(op, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_mul()?;
        loop {
            let op = match self.peek().kind {
                PyTokKind::Plus => BinOp::Add,
                PyTokKind::Minus => BinOp::Sub,
                _ => break,
            };
            self.advance();
            let rhs = self.parse_mul()?;
            lhs = Expr::bin(op, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_unary()?;
        loop {
            let op = match self.peek().kind {
                PyTokKind::Star => BinOp::Mul,
                PyTokKind::Slash => BinOp::Div,
                PyTokKind::SlashSlash => BinOp::FloorDiv,
                PyTokKind::Percent => BinOp::PyMod,
                _ => break,
            };
            self.advance();
            let rhs = self.parse_unary()?;
            lhs = Expr::bin(op, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr> {
        match self.peek().kind {
            PyTokKind::Minus => {
                self.advance();
                let e = self.parse_unary()?;
                Ok(Expr::unary(UnaryOp::Neg, e))
            }
            PyTokKind::Plus => {
                self.advance();
                self.parse_unary()
            }
            PyTokKind::Tilde => {
                self.advance();
                let e = self.parse_unary()?;
                Ok(Expr::unary(UnaryOp::BitNot, e))
            }
            _ => self.parse_power(),
        }
    }

    fn parse_power(&mut self) -> Result<Expr> {
        let base = self.parse_postfix()?;
        if self.eat(&PyTokKind::StarStar) {
            let exp = self.parse_unary()?;
            if let Expr::IntLit { value: 2 } = exp {
                return Ok(Expr::bin(BinOp::Mul, base.clone(), base));
            }
            return Ok(Expr::Call {
                callee: "__py_pow".into(),
                args: vec![base, exp],
            });
        }
        Ok(base)
    }

    fn parse_postfix(&mut self) -> Result<Expr> {
        let mut expr = self.parse_primary()?;
        loop {
            if self.eat(&PyTokKind::LParen) {
                let callee = match expr {
                    Expr::Var { name } => name,
                    other => {
                        let t = self.peek();
                        return Err(PolyglotError::ParseError {
                            lang: "python".into(),
                            line: t.line,
                            col: t.col,
                            msg: format!("callee must be identifier, found {other:?}"),
                        });
                    }
                };
                let mut args = Vec::new();
                while !self.check(&PyTokKind::RParen) {
                    args.push(self.parse_expr()?);
                    if !self.eat(&PyTokKind::Comma) {
                        break;
                    }
                }
                self.expect(&PyTokKind::RParen, "')'")?;

                // Lower builtin casts, Tier-1 slice/len ops & Tier-2 Option/Result/ArenaVec ops
                expr = match (callee.as_str(), args.len()) {
                    ("int" | "i64", 1) => Expr::Cast {
                        expr: Box::new(args.remove(0)),
                        target: PolyType::I64,
                    },
                    ("i32", 1) => Expr::Cast {
                        expr: Box::new(args.remove(0)),
                        target: PolyType::I32,
                    },
                    ("u32", 1) => Expr::Cast {
                        expr: Box::new(args.remove(0)),
                        target: PolyType::U32,
                    },
                    ("float" | "f64", 1) => Expr::Cast {
                        expr: Box::new(args.remove(0)),
                        target: PolyType::F64,
                    },
                    ("f32", 1) => Expr::Cast {
                        expr: Box::new(args.remove(0)),
                        target: PolyType::F32,
                    },
                    ("bool", 1) => Expr::Cast {
                        expr: Box::new(args.remove(0)),
                        target: PolyType::Bool,
                    },
                    ("len", 1) => Expr::Len {
                        expr: Box::new(args.remove(0)),
                    },
                    ("slice_sub", 3) => {
                        let base = args.remove(0);
                        let start = args.remove(0);
                        let end = args.remove(0);
                        Expr::SliceSub {
                            base: Box::new(base),
                            start: Box::new(start),
                            end: Box::new(end),
                        }
                    }
                    ("Some" | "some_i64", 1) => Expr::OptionSome {
                        value: Box::new(args.remove(0)),
                        opt_ty: PolyType::OptionI64,
                    },
                    ("some_f64", 1) => Expr::OptionSome {
                        value: Box::new(args.remove(0)),
                        opt_ty: PolyType::OptionF64,
                    },
                    ("none_i64", 0) => Expr::OptionNone {
                        opt_ty: PolyType::OptionI64,
                    },
                    ("none_f64", 0) => Expr::OptionNone {
                        opt_ty: PolyType::OptionF64,
                    },
                    ("Ok" | "ok_i64", 1) => Expr::ResultOk {
                        value: Box::new(args.remove(0)),
                    },
                    ("Err" | "err_i64", 1) => Expr::ResultErr {
                        code: Box::new(args.remove(0)),
                    },
                    ("is_some" | "is_ok", 1) => Expr::IsSome {
                        expr: Box::new(args.remove(0)),
                    },
                    ("unwrap_or", 2) => {
                        let opt = args.remove(0);
                        let def = args.remove(0);
                        Expr::UnwrapOr {
                            expr: Box::new(opt),
                            default: Box::new(def),
                        }
                    }
                    ("arena_vec_i64", 2) => {
                        let arena = args.remove(0);
                        let cap = args.remove(0);
                        Expr::ArenaVecNew {
                            arena: Box::new(arena),
                            initial_cap: Box::new(cap),
                            vec_ty: PolyType::ArenaVecI64,
                        }
                    }
                    ("arena_vec_f64", 2) => {
                        let arena = args.remove(0);
                        let cap = args.remove(0);
                        Expr::ArenaVecNew {
                            arena: Box::new(arena),
                            initial_cap: Box::new(cap),
                            vec_ty: PolyType::ArenaVecF64,
                        }
                    }
                    ("arena_vec_f32", 2) => {
                        let arena = args.remove(0);
                        let cap = args.remove(0);
                        Expr::ArenaVecNew {
                            arena: Box::new(arena),
                            initial_cap: Box::new(cap),
                            vec_ty: PolyType::ArenaVecF32,
                        }
                    }
                    ("arena_vec_u8", 2) => {
                        let arena = args.remove(0);
                        let cap = args.remove(0);
                        Expr::ArenaVecNew {
                            arena: Box::new(arena),
                            initial_cap: Box::new(cap),
                            vec_ty: PolyType::ArenaVecU8,
                        }
                    }
                    _ => Expr::Call { callee, args },
                };
            } else if self.eat(&PyTokKind::Dot) {
                let field = self.expect_ident()?;
                expr = Expr::Field {
                    base: Box::new(expr),
                    field,
                };
            } else if self.eat(&PyTokKind::LBracket) {
                let index = self.parse_expr()?;
                self.expect(&PyTokKind::RBracket, "']'")?;
                expr = Expr::Index {
                    base: Box::new(expr),
                    index: Box::new(index),
                };
            } else {
                break;
            }
        }
        Ok(expr)
    }

    fn parse_primary(&mut self) -> Result<Expr> {
        let t = self.advance();
        match t.kind {
            PyTokKind::Int(v) => Ok(Expr::int(v)),
            PyTokKind::Float(v) => Ok(Expr::float(v)),
            PyTokKind::True => Ok(Expr::bool(true)),
            PyTokKind::False => Ok(Expr::bool(false)),
            PyTokKind::Ident(name) => Ok(Expr::var(name)),
            PyTokKind::LParen => {
                let e = self.parse_expr()?;
                self.expect(&PyTokKind::RParen, "')'")?;
                Ok(e)
            }
            other => Err(PolyglotError::ParseError {
                lang: "python".into(),
                line: t.line,
                col: t.col,
                msg: format!("unexpected token in expression: {other:?}"),
            }),
        }
    }
}

/// Parse a typed Python subset source string into an Axon `PolyModule`.
pub fn parse_python(module_name: &str, source: &str) -> Result<PolyModule> {
    let tokens = lex_python(source)?;
    let mut parser = PyParser::new(tokens);
    parser.parse_module(module_name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    /// Reference oracle implementation (pre-optimization algorithm) for differential equivalence.
    fn ref_lex_python_oracle(src: &str) -> Result<Vec<(String, usize, usize)>> {
        let mut tokens: Vec<(String, usize, usize)> = Vec::new();
        let mut indent_stack: Vec<usize> = vec![0];
        let mut bracket_depth: usize = 0;
        let lines: Vec<&str> = src.lines().collect();
        let mut line_idx = 0;
        while line_idx < lines.len() {
            let line_no = line_idx + 1;
            let line = lines[line_idx].strip_suffix('\r').unwrap_or(lines[line_idx]);
            let bytes = line.as_bytes();
            let mut indent = 0usize;
            let mut pos = 0usize;
            while pos < bytes.len() {
                match bytes[pos] {
                    b' ' => {
                        indent += 1;
                        pos += 1;
                    }
                    b'\t' => {
                        indent += 4;
                        pos += 1;
                    }
                    _ => break,
                }
            }
            if pos >= bytes.len() || bytes[pos] == b'#' {
                line_idx += 1;
                continue;
            }
            if bracket_depth == 0 {
                let current = *indent_stack.last().unwrap();
                if indent > current {
                    indent_stack.push(indent);
                    tokens.push(("Indent".into(), line_no, 1));
                } else if indent < current {
                    while indent < *indent_stack.last().unwrap() {
                        indent_stack.pop();
                        tokens.push(("Dedent".into(), line_no, 1));
                    }
                }
            }
            while pos < bytes.len() {
                let b = bytes[pos];
                let col = pos + 1;
                if b == b' ' || b == b'\t' {
                    pos += 1;
                    continue;
                }
                if b == b'#' {
                    break;
                }
                if b == b'"' || b == b'\'' {
                    let quote = b;
                    let is_triple = pos + 2 < bytes.len()
                        && bytes[pos + 1] == quote
                        && bytes[pos + 2] == quote;
                    if is_triple {
                        pos += 3;
                        let mut s = String::new();
                        let mut closed = false;
                        loop {
                            let cur_bytes = lines[line_idx]
                                .strip_suffix('\r')
                                .unwrap_or(lines[line_idx])
                                .as_bytes();
                            while pos < cur_bytes.len() {
                                if pos + 2 < cur_bytes.len()
                                    && cur_bytes[pos] == quote
                                    && cur_bytes[pos + 1] == quote
                                    && cur_bytes[pos + 2] == quote
                                {
                                    pos += 3;
                                    closed = true;
                                    break;
                                }
                                s.push(cur_bytes[pos] as char);
                                pos += 1;
                            }
                            if closed {
                                break;
                            }
                            s.push('\n');
                            line_idx += 1;
                            pos = 0;
                        }
                        tokens.push((format!("Str({s:?})"), line_no, col));
                        if line_idx + 1 != line_no {
                            break;
                        }
                        continue;
                    } else {
                        pos += 1;
                        let mut s = String::new();
                        while pos < bytes.len() {
                            if bytes[pos] == b'\\' && pos + 1 < bytes.len() {
                                pos += 2;
                                continue;
                            }
                            if bytes[pos] == quote {
                                pos += 1;
                                break;
                            }
                            s.push(bytes[pos] as char);
                            pos += 1;
                        }
                        tokens.push((format!("Str({s:?})"), line_no, col));
                        continue;
                    }
                }
                if b.is_ascii_digit() {
                    let start = pos;
                    let mut is_float = false;
                    if b == b'0' && pos + 1 < bytes.len() && matches!(bytes[pos + 1], b'x' | b'X') {
                        pos += 2;
                        while pos < bytes.len()
                            && (bytes[pos].is_ascii_hexdigit() || bytes[pos] == b'_')
                        {
                            pos += 1;
                        }
                        let raw = line[start + 2..pos].replace('_', "");
                        let val = i64::from_str_radix(&raw, 16)
                            .or_else(|_| u64::from_str_radix(&raw, 16).map(|u| u as i64))
                            .unwrap();
                        tokens.push((format!("Int({val})"), line_no, col));
                        continue;
                    } else if b == b'0'
                        && pos + 1 < bytes.len()
                        && matches!(bytes[pos + 1], b'b' | b'B')
                    {
                        pos += 2;
                        while pos < bytes.len() && matches!(bytes[pos], b'0' | b'1' | b'_') {
                            pos += 1;
                        }
                        let raw = line[start + 2..pos].replace('_', "");
                        let val = i64::from_str_radix(&raw, 2).unwrap();
                        tokens.push((format!("Int({val})"), line_no, col));
                        continue;
                    }
                    while pos < bytes.len() && (bytes[pos].is_ascii_digit() || bytes[pos] == b'_') {
                        pos += 1;
                    }
                    if pos < bytes.len()
                        && bytes[pos] == b'.'
                        && (pos + 1 >= bytes.len() || bytes[pos + 1] != b'.')
                    {
                        is_float = true;
                        pos += 1;
                        while pos < bytes.len()
                            && (bytes[pos].is_ascii_digit() || bytes[pos] == b'_')
                        {
                            pos += 1;
                        }
                    }
                    if pos < bytes.len() && matches!(bytes[pos], b'e' | b'E') {
                        is_float = true;
                        pos += 1;
                        if pos < bytes.len() && matches!(bytes[pos], b'+' | b'-') {
                            pos += 1;
                        }
                        while pos < bytes.len()
                            && (bytes[pos].is_ascii_digit() || bytes[pos] == b'_')
                        {
                            pos += 1;
                        }
                    }
                    let raw = line[start..pos].replace('_', "");
                    if is_float {
                        let val: f64 = raw.parse().unwrap();
                        tokens.push((format!("Float({val:?})"), line_no, col));
                    } else {
                        let val: i64 = raw
                            .parse::<i64>()
                            .or_else(|_| raw.parse::<u64>().map(|u| u as i64))
                            .unwrap();
                        tokens.push((format!("Int({val})"), line_no, col));
                    }
                    continue;
                }
                if b.is_ascii_alphabetic() || b == b'_' {
                    let start = pos;
                    while pos < bytes.len()
                        && (bytes[pos].is_ascii_alphanumeric() || bytes[pos] == b'_')
                    {
                        pos += 1;
                    }
                    let ident = &line[start..pos];
                    let tag = match ident {
                        "def" => "Def".into(),
                        "return" => "Return".into(),
                        "if" => "If".into(),
                        "elif" => "Elif".into(),
                        "else" => "Else".into(),
                        "for" => "For".into(),
                        "in" => "In".into(),
                        "while" => "While".into(),
                        "and" => "And".into(),
                        "or" => "Or".into(),
                        "not" => "Not".into(),
                        "True" => "True".into(),
                        "False" => "False".into(),
                        "None" => "NoneKw".into(),
                        "break" => "Break".into(),
                        "continue" => "Continue".into(),
                        "pass" => "Pass".into(),
                        "import" => "Import".into(),
                        "from" => "From".into(),
                        _ => format!("Ident({ident:?})"),
                    };
                    tokens.push((tag, line_no, col));
                    continue;
                }
                let rem = &line[pos..];
                let (tag, step) = if rem.starts_with("...") {
                    ("Ellipsis", 3)
                } else if rem.starts_with("//=") {
                    ("SlashSlashEq", 3)
                } else if rem.starts_with("<<=") {
                    ("ShlEq", 3)
                } else if rem.starts_with(">>=") {
                    ("ShrEq", 3)
                } else if rem.starts_with("==") {
                    ("EqEq", 2)
                } else if rem.starts_with("!=") {
                    ("NotEq", 2)
                } else if rem.starts_with("<=") {
                    ("LtEq", 2)
                } else if rem.starts_with(">=") {
                    ("GtEq", 2)
                } else if rem.starts_with("->") {
                    ("Arrow", 2)
                } else if rem.starts_with("//") {
                    ("SlashSlash", 2)
                } else if rem.starts_with("**") {
                    ("StarStar", 2)
                } else if rem.starts_with("<<") {
                    ("Shl", 2)
                } else if rem.starts_with(">>") {
                    ("Shr", 2)
                } else if rem.starts_with("+=") {
                    ("PlusEq", 2)
                } else if rem.starts_with("-=") {
                    ("MinusEq", 2)
                } else if rem.starts_with("*=") {
                    ("StarEq", 2)
                } else if rem.starts_with("/=") {
                    ("SlashEq", 2)
                } else if rem.starts_with("%=") {
                    ("PercentEq", 2)
                } else if rem.starts_with("&=") {
                    ("AmpEq", 2)
                } else if rem.starts_with("|=") {
                    ("PipeEq", 2)
                } else if rem.starts_with("^=") {
                    ("CaretEq", 2)
                } else {
                    let s = match b {
                        b'+' => "Plus",
                        b'-' => "Minus",
                        b'*' => "Star",
                        b'/' => "Slash",
                        b'%' => "Percent",
                        b'&' => "Amp",
                        b'|' => "Pipe",
                        b'^' => "Caret",
                        b'~' => "Tilde",
                        b'=' => "Eq",
                        b'<' => "Lt",
                        b'>' => "Gt",
                        b':' => "Colon",
                        b',' => "Comma",
                        b'.' => "Dot",
                        b'@' => "At",
                        b'(' => {
                            bracket_depth += 1;
                            "LParen"
                        }
                        b')' => {
                            bracket_depth = bracket_depth.saturating_sub(1);
                            "RParen"
                        }
                        b'[' => {
                            bracket_depth += 1;
                            "LBracket"
                        }
                        b']' => {
                            bracket_depth = bracket_depth.saturating_sub(1);
                            "RBracket"
                        }
                        _ => panic!("unexpected char"),
                    };
                    (s, 1)
                };
                tokens.push((tag.into(), line_no, col));
                pos += step;
            }
            if bracket_depth == 0 {
                tokens.push(("Newline".into(), line_no, bytes.len() + 1));
            }
            line_idx += 1;
        }
        while indent_stack.len() > 1 {
            indent_stack.pop();
            tokens.push(("Dedent".into(), lines.len() + 1, 1));
        }
        tokens.push(("Eof".into(), lines.len() + 1, 1));
        Ok(tokens)
    }


    /// Differential equivalence: lex_python matches the pre-optimization scalar
    /// reference on edge cases (empty lines, 0..32-space indentation, long
    /// identifiers, comments, strings with escapes, mixed tabs/CRLF, unaligned slices).
    #[test]
    fn test_lex_python_swar_edge_cases() {
        let cases: Vec<String> = vec![
            String::new(),
            "\n".to_string(),
            "   \n".to_string(),
            "\t\t\t".to_string(),
            "x".to_string(),
            "a = 1\n\ndef f():\n    pass\n".to_string(),
            "".to_string(),
            "def f(x):\n    return x\n".to_string(),
            ("x = 1\n".to_string()).repeat(40),
            "# comment only\n".to_string(),
            "# comment only with trailing space  \n".to_string(),
            "a = 1  # trailing comment with \"quotes\"\n".to_string(),
            "# comment with \"quotes\"\n".to_string(),
            ("    ".repeat(8) + "x = 1\n"),
            "\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tx = 1\n".to_string(),
            "x = 0x1F4A6B74C8_0a2B\n".to_string(),
            "x = 0b10101010101010101010101010101010101010101_10101010101010101\n".to_string(),
            "x = 0.5e100\n".to_string(),
            "x = 1.5e-10\n".to_string(),
            "x = .5\n".to_string(),
            "x = 1.5\n".to_string(),
            "x = 1e+10\n".to_string(),
            "x = 1.5e+1\n".to_string(),
            "x = 0xFF_FF_FF_FF_FF_FF_FF_FF\n".to_string(),
            "x = 18446744073709551615\n".to_string(),
            "x = 12345678901234567890\n".to_string(),
            "def very_long_identifier_name_that_exceeds_thirty_two_characters(x):\n    return x\n".to_string(),
            "x = a_very_long_identifier_name_that_exceeds_thirty_two_chars\n".to_string(),
            "x = some_identifier_that_is_really_long_to_make_it_over_32_bytes_indeed_yes_it_is\n".to_string(),
            "s = \"\"\"triple\nquoted\n\"\"\"\n".to_string(),
            "s = \"\"\"triple\nline1\nline2\n\"\"\"\n".to_string(),
            "first\r\nsecond\r\nthird\r\n".to_string(),
            "a\r\nb\r\nc\r\n".to_string(),
            "x = 1\r\n".to_string(),
            "x = 1\n\n\n\n".to_string(),
            "x = 1 \n\n\n".to_string(),
            "def f():\r\n    return 1\r\n".to_string(),
            "\tdef g():\n\t    pass\n".to_string(),
            "x = 1\n\t\t\t\tdef h():\n\t\t\t\t    pass\n".to_string(),
            // Unaligned: source starts at odd offset — construct via padding
            ("pad ".to_string()) + "x = 1\n",
            "x = 1 # comment with trailing whitespace  \n# comment\n".to_string(),
            "line_with_lots_of_spaces_but_no_newline".to_string(),
            "a = b = c = d = e = f = g = h = i = j = k = l = m = n = o = p = q = r = s = t = u = v = w = x = y = z = 1\n".to_string(),
        ];
        // Additional escape/string coverage via raw string literals.
        let escape_cases = vec![
            r#"x = 'escaped \' quote'"#.to_string() + "\n",
        ];
        let cases: Vec<String> = cases.into_iter().chain(escape_cases).collect();
        for (idx, src) in cases.iter().enumerate() {
            let fast = lex_python(src).unwrap();
            let fast_norm: Vec<(String, usize, usize)> = fast
                .iter()
                .map(|t| (format!("{:?}", t.kind), t.line, t.col))
                .collect();
            let oracle = ref_lex_python_oracle(src).unwrap();
            assert_eq!(
                fast_norm, oracle,
                "WrongAcc > 0: lex_python diverged on case {}: {:?}",
                idx, src
            );
        }
        // Unaligned slices: exercise the lexer on slices starting at odd offsets.
        let mut buf = String::from("pad_prefix_pad_prefix_pad_prefix_pad_prefix_pad_prefix_pad_prefix_pad_prefix_pad_prefix_pad_prefix_pad_prefix_pad_prefix_pad_prefix_pad_prefix_pad_prefix_pad_prefix_pad_prefix_pad_prefix_pad_prefix_pad_prefix_pad_prefix_pad_prefix_pad_prefix_pad_prefix_pad_prefix_pad_prefix_");
        let payload = "x = 1\ndef f():\n    return x\n";
        for offset in 0..8 {
            let mut s = String::from(&buf[..offset]);
            s.push_str(payload);
            buf = s.clone();
            // verify no lexer crash (parse may fail on indentation, that's fine)
            let _ = lex_python(&buf);
        }
        // Unaligned slice test through ref oracle: verify fast == oracle
        for offset in 0..8usize {
            let mut s = String::new();
            for _ in 0..offset {
                s.push_str(&"x = 1\n");
            }
            s.push_str(payload);
            let fast = lex_python(&s).unwrap();
            let fast_norm: Vec<(String, usize, usize)> = fast
                .iter()
                .map(|t| (format!("{:?}", t.kind), t.line, t.col))
                .collect();
            let oracle = ref_lex_python_oracle(&s).unwrap();
            assert_eq!(fast_norm, oracle, "unaligned case offset={}", offset);
        }
    }

    #[test]
    fn test_lex_python_differential_equivalence_and_throughput() {
        let fixture = concat!(
            "\"\"\"Module docstring\nspanning lines\"\"\"\r\n",
            "from typing import List\n",
            "@pure\n",
            "@fastmath\n",
            "def kernel(a: list[float], b: list[float], n: int) -> float:\n",
            "    \"\"\"Inline docstring\"\"\"\n",
            "    'escaped \\'quote\\' ok'\n",
            "    acc: float = 0.0e+0\n",
            "    mask: int = 0xFF_00_AA | 0b1010_0101\n",
            "    big: int = 1_000_000\n",
            "    for i in range(0, n, 1):\n",
            "        x = (a[i] * b[i]\n",
            "            + 1.5e-2)\n",
            "        if i % 2 == 0 and not (i != 0):\n",
            "            acc += x\n",
            "        elif i >= 10 or i <= 2:\n",
            "            mask <<= 1\n",
            "            mask >>= 1\n",
            "            big //= 2\n",
            "        else:\n",
            "            acc -= x ** 2\n",
            "    return acc\n",
            "def ext_stub(x: int) -> int: ...\n",
        );

        let fast = lex_python(fixture).expect("fast lex_python failed");
        let fast_norm: Vec<(String, usize, usize)> = fast
            .iter()
            .map(|t| (format!("{:?}", t.kind), t.line, t.col))
            .collect();
        let oracle = ref_lex_python_oracle(fixture).expect("oracle failed");
        assert_eq!(
            fast_norm, oracle,
            "WrongAcc > 0: lex_python diverged from reference oracle"
        );

        // Verify full parse produces valid IR
        let module = parse_python("diff_test", fixture).expect("parse_python failed");
        assert_eq!(module.functions.len(), 1);
        assert_eq!(module.externs.len(), 1);

        // Micro-throughput sanity check on repeated fixture
        let big = fixture.repeat(64);
        let t0 = Instant::now();
        let mut total_toks = 0usize;
        for _ in 0..20 {
            total_toks += lex_python(&big).unwrap().len();
        }
        let elapsed = t0.elapsed();
        assert!(total_toks > 0 && elapsed.as_secs_f64() < 5.0);
    }

    #[test]
    fn test_parse_python_tuple_unpacking_and_swap() {
        let src = r#"
def fib_iter(n: int) -> int:
    a, b = 0, 1
    for _i in range(n):
        a, b = b, a + b
    return a
"#;
        let m = parse_python("tup_test", src).expect("tuple unpacking should parse");
        assert_eq!(m.functions.len(), 1);
        let ir = crate::llvm_emit::emit_llvm_ir(&m).expect("tuple unpacking should lower to LLVM IR");
        assert!(ir.contains("@fib_iter"), "IR was:\n{ir}");
    }
}
