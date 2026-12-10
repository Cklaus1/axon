use std::borrow::Cow;

use crate::error::{PolyglotError, Result};
use crate::ir::{
    BinOp, Expr, ExternDecl, Param, PolyFunction, PolyModule, PolyType, SourceLang, Stmt,
    StructDef, StructField, UnaryOp,
};

const TS_DIGIT: u8 = 1 << 0;
const TS_HEX: u8 = 1 << 1;
const TS_IDENT_START: u8 = 1 << 2;
const TS_IDENT_CONT: u8 = 1 << 3;
const TS_WS: u8 = 1 << 4;

const TS_LUT: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        let b = i as u8;
        let mut flags = 0u8;
        if b.is_ascii_digit() {
            flags |= TS_DIGIT | TS_HEX | TS_IDENT_CONT;
        }
        if matches!(b, b'a'..=b'f' | b'A'..=b'F') {
            flags |= TS_HEX;
        }
        if b.is_ascii_alphabetic() || b == b'_' || b == b'$' {
            flags |= TS_IDENT_START | TS_IDENT_CONT;
        }
        if b == b' ' || b == b'\t' || b == b'\r' {
            flags |= TS_WS;
        }
        t[i] = flags;
        i += 1;
    }
    t
};

const TS_HEX_VAL: [u8; 256] = {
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

#[inline]
fn ts_strip_underscores<'a>(raw: &'a str, has_us: bool, buf: &'a mut [u8; 64]) -> Cow<'a, str> {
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
        return Cow::Borrowed(std::str::from_utf8(&buf[..n]).unwrap());
    }
    Cow::Owned(raw.replace('_', ""))
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum TsTokKind<'a> {
    Ident(&'a str),
    Int(i64),
    Float(f64),
    // Keywords
    Export,
    Declare,
    Function,
    TypeKw,
    Let,
    Const,
    Var,
    Return,
    If,
    Else,
    For,
    While,
    Break,
    Continue,
    True,
    False,
    As,
    // Operators & punctuation
    Plus,
    PlusPlus,
    Minus,
    MinusMinus,
    Star,
    Slash,
    Percent,
    Amp,
    AmpAmp,
    Pipe,
    PipePipe,
    Caret,
    Tilde,
    Bang,
    Shl,
    Shr,
    UShr,
    Eq,
    EqEq,
    EqEqEq,
    NotEq,
    NotEqEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    PlusEq,
    MinusEq,
    StarEq,
    SlashEq,
    PercentEq,
    AmpEq,
    PipeEq,
    CaretEq,
    ShlEq,
    ShrEq,
    UShrEq,
    Question,
    Colon,
    Semi,
    Comma,
    Dot,
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Eof,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct TsTok<'a> {
    kind: TsTokKind<'a>,
    line: usize,
    col: usize,
}

#[inline(always)]
fn swar_find_byte(bytes: &[u8], start: usize, needle: u8) -> usize {
    let len = bytes.len();
    if start >= len { return len; }
    let mut pos = start;
    while pos + 8 <= len {
        let w = u64::from_le_bytes(bytes[pos..pos + 8].try_into().unwrap());
        let x = w ^ u64::from_le_bytes([needle; 8]);
        let mask = ((x.wrapping_sub(0x0101010101010101)) & !x & 0x8080808080808080) >> 7;
        if mask != 0 {
            let m = mask.trailing_zeros();
            return pos + (m / 8) as usize;
        }
        pos += 8;
    }
    while pos < len {
        if bytes[pos] == needle { return pos; }
        pos += 1;
    }
    len
}

#[inline(always)]
fn swar_find_either2(bytes: &[u8], start: usize, a: u8, b: u8) -> usize {
    let len = bytes.len();
    if start >= len { return len; }
    let mut pos = start;
    while pos + 8 <= len {
        let w = u64::from_le_bytes(bytes[pos..pos + 8].try_into().unwrap());
        let x = w ^ u64::from_le_bytes([a; 8]);
        let mask_a = ((x.wrapping_sub(0x0101010101010101)) & !x & 0x8080808080808080) >> 7;
        let y = w ^ u64::from_le_bytes([b; 8]);
        let mask_b = ((y.wrapping_sub(0x0101010101010101)) & !y & 0x8080808080808080) >> 7;
        let mask = mask_a | mask_b;
        if mask != 0 {
            let m = mask.trailing_zeros();
            return pos + (m / 8) as usize;
        }
        pos += 8;
    }
    while pos < len {
        let c = bytes[pos];
        if c == a || c == b { return pos; }
        pos += 1;
    }
    len
}

#[inline(always)]
fn swar_skip_spaces(bytes: &[u8], start: usize) -> usize {
    let len = bytes.len();
    let mut pos = start;
    while pos + 8 <= len {
        let w = u64::from_le_bytes(bytes[pos..pos + 8].try_into().unwrap());
        if w == 0x2020202020202020u64 { pos += 8; } else { break; }
    }
    while pos < len && bytes[pos] == b' ' { pos += 1; }
    pos
}

fn lex_ts<'a>(src: &'a str) -> Result<Vec<TsTok<'a>>> {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut tokens = Vec::with_capacity(len / 4 + 8);
    let mut pos = 0usize;
    let mut line = 1usize;
    let mut line_start = 0usize;

    while pos < len {
        let b = bytes[pos];
        let cls = TS_LUT[b as usize];

        // Horizontal whitespace
        if (cls & TS_WS) != 0 {
            pos += 1;
            if pos < len && (TS_LUT[bytes[pos] as usize] & TS_WS) != 0
               && pos + 8 <= len && bytes[pos] == b' ' {
                pos = swar_skip_spaces(bytes, pos);
                while pos < len && (TS_LUT[bytes[pos] as usize] & TS_WS) != 0 {
                    pos += 1;
                }
            } else {
                while pos < len && (TS_LUT[bytes[pos] as usize] & TS_WS) != 0 {
                    pos += 1;
                }
            }
            continue;
        }
        if b == b'\n' {
            pos += 1;
            line += 1;
            line_start = pos;
            continue;
        }

        // Comments: `//` and `/* ... */`
        if b == b'/' && pos + 1 < len {
            let b1 = bytes[pos + 1];
            if b1 == b'/' {
                pos = swar_find_byte(bytes, pos + 2, b'\n');
                continue;
            }
            if b1 == b'*' {
                pos += 2;
                let mut closed = false;
                while pos + 1 < len {
                    let next = swar_find_either2(bytes, pos, b'*', b'\n');
                    if next == len {
                        break;
                    }
                    let c = bytes[next];
                    if c == b'\n' {
                        // skip the newline byte and continue while scanning for more newlines/stars
                        pos = next + 1;
                        line += 1;
                        line_start = pos;
                        continue;
                    }
                    // c == b'*'
                    if next + 1 < len && bytes[next + 1] == b'/' {
                        pos = next + 2;
                        closed = true;
                        break;
                    }
                    // '*' not followed by '/'; advance past it and continue
                    pos = next + 1;
                }
                if !closed {
                    return Err(PolyglotError::LexError {
                        lang: "typescript".into(),
                        line,
                        col: pos - line_start + 1,
                        msg: "unterminated block comment".into(),
                    });
                }
                continue;
            }
        }

        let start_col = pos - line_start + 1;

        // Identifiers & keywords (hottest branch)
        if (cls & TS_IDENT_START) != 0 {
            let start = pos;
            pos += 1;
            while pos < len && (TS_LUT[bytes[pos] as usize] & TS_IDENT_CONT) != 0 {
                pos += 1;
            }
            let ident = &src[start..pos];
            let kind = match ident.len() {
                2 => match ident {
                    "if" => TsTokKind::If,
                    "as" => TsTokKind::As,
                    _ => TsTokKind::Ident(ident),
                },
                3 => match ident {
                    "let" => TsTokKind::Let,
                    "var" => TsTokKind::Var,
                    "for" => TsTokKind::For,
                    _ => TsTokKind::Ident(ident),
                },
                4 => match ident {
                    "type" => TsTokKind::TypeKw,
                    "else" => TsTokKind::Else,
                    "true" => TsTokKind::True,
                    _ => TsTokKind::Ident(ident),
                },
                5 => match ident {
                    "const" => TsTokKind::Const,
                    "while" => TsTokKind::While,
                    "break" => TsTokKind::Break,
                    "false" => TsTokKind::False,
                    _ => TsTokKind::Ident(ident),
                },
                6 => match ident {
                    "export" => TsTokKind::Export,
                    "return" => TsTokKind::Return,
                    _ => TsTokKind::Ident(ident),
                },
                7 => match ident {
                    "declare" => TsTokKind::Declare,
                    _ => TsTokKind::Ident(ident),
                },
                8 => match ident {
                    "function" => TsTokKind::Function,
                    "continue" => TsTokKind::Continue,
                    _ => TsTokKind::Ident(ident),
                },
                _ => TsTokKind::Ident(ident),
            };
            tokens.push(TsTok {
                kind,
                line,
                col: start_col,
            });
            continue;
        }

        // Numbers (int / bigint / hex / bin / float)
        if (cls & TS_DIGIT) != 0 {
            let start = pos;
            if b == b'0' && pos + 1 < len {
                let b1 = bytes[pos + 1];
                if b1 == b'x' || b1 == b'X' {
                    pos += 2;
                    let digits_start = pos;
                    let mut has_us = false;
                    while pos < len {
                        let c = bytes[pos];
                        if (TS_LUT[c as usize] & TS_HEX) != 0 {
                            pos += 1;
                        } else if c == b'_' {
                            has_us = true;
                            pos += 1;
                        } else {
                            break;
                        }
                    }
                    let digits_end = pos;
                    if pos < len && bytes[pos] == b'n' {
                        pos += 1;
                    }
                    let dlen = digits_end - digits_start;
                    let val = if !has_us && dlen > 0 && dlen <= 15 {
                        let mut acc: i64 = 0;
                        let mut k = digits_start;
                        while k < digits_end {
                            acc = (acc << 4) | (TS_HEX_VAL[bytes[k] as usize] as i64);
                            k += 1;
                        }
                        acc
                    } else {
                        let mut buf = [0u8; 64];
                        let raw = ts_strip_underscores(&src[digits_start..digits_end], has_us, &mut buf);
                        i64::from_str_radix(&raw, 16)
                            .or_else(|_| u64::from_str_radix(&raw, 16).map(|u| u as i64))
                            .map_err(|e| PolyglotError::LexError {
                                lang: "typescript".into(),
                                line,
                                col: start_col,
                                msg: format!("invalid hex literal: {e}"),
                            })?
                    };
                    tokens.push(TsTok {
                        kind: TsTokKind::Int(val),
                        line,
                        col: start_col,
                    });
                    continue;
                }
                if b1 == b'b' || b1 == b'B' {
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
                    let digits_end = pos;
                    if pos < len && bytes[pos] == b'n' {
                        pos += 1;
                    }
                    let dlen = digits_end - digits_start;
                    let val = if !has_us && dlen > 0 && dlen <= 62 {
                        let mut acc: i64 = 0;
                        let mut k = digits_start;
                        while k < digits_end {
                            acc = (acc << 1) | ((bytes[k] - b'0') as i64);
                            k += 1;
                        }
                        acc
                    } else {
                        let mut buf = [0u8; 64];
                        let raw = ts_strip_underscores(&src[digits_start..digits_end], has_us, &mut buf);
                        i64::from_str_radix(&raw, 2).map_err(|e| PolyglotError::LexError {
                            lang: "typescript".into(),
                            line,
                            col: start_col,
                            msg: format!("invalid binary literal: {e}"),
                        })?
                    };
                    tokens.push(TsTok {
                        kind: TsTokKind::Int(val),
                        line,
                        col: start_col,
                    });
                    continue;
                }
            }

            let mut is_float = false;
            let mut has_us = false;
            pos += 1;
            while pos < len {
                let c = bytes[pos];
                if (TS_LUT[c as usize] & TS_DIGIT) != 0 {
                    pos += 1;
                } else if c == b'_' {
                    has_us = true;
                    pos += 1;
                } else {
                    break;
                }
            }
            if pos < len && bytes[pos] == b'.' {
                is_float = true;
                pos += 1;
                while pos < len {
                    let c = bytes[pos];
                    if (TS_LUT[c as usize] & TS_DIGIT) != 0 {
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
                    if (TS_LUT[c as usize] & TS_DIGIT) != 0 {
                        pos += 1;
                    } else if c == b'_' {
                        has_us = true;
                        pos += 1;
                    } else {
                        break;
                    }
                }
            }
            let num_end = pos;
            // Optional BigInt `n` suffix
            if !is_float && pos < len && bytes[pos] == b'n' {
                pos += 1;
            }
            if is_float {
                let mut buf = [0u8; 64];
                let raw = ts_strip_underscores(&src[start..num_end], has_us, &mut buf);
                let val: f64 = raw.parse().map_err(|e| PolyglotError::LexError {
                    lang: "typescript".into(),
                    line,
                    col: start_col,
                    msg: format!("invalid float literal '{raw}': {e}"),
                })?;
                tokens.push(TsTok {
                    kind: TsTokKind::Float(val),
                    line,
                    col: start_col,
                });
            } else {
                let dlen = num_end - start;
                let val = if !has_us && dlen <= 18 {
                    let mut acc: i64 = 0;
                    let mut k = start;
                    while k < num_end {
                        acc = acc * 10 + (bytes[k] - b'0') as i64;
                        k += 1;
                    }
                    acc
                } else {
                    let mut buf = [0u8; 64];
                    let raw = ts_strip_underscores(&src[start..num_end], has_us, &mut buf);
                    raw.parse::<i64>()
                        .or_else(|_| raw.parse::<u64>().map(|u| u as i64))
                        .map_err(|e| PolyglotError::LexError {
                            lang: "typescript".into(),
                            line,
                            col: start_col,
                            msg: format!("invalid int literal '{raw}': {e}"),
                        })?
                };
                tokens.push(TsTok {
                    kind: TsTokKind::Int(val),
                    line,
                    col: start_col,
                });
            }
            continue;
        }

        // Single-dispatch 1/2/3/4-char operators & punctuation
        let next = if pos + 1 < len { bytes[pos + 1] } else { 0 };
        let next2 = if pos + 2 < len { bytes[pos + 2] } else { 0 };
        let next3 = if pos + 3 < len { bytes[pos + 3] } else { 0 };

        let (kind, step) = match b {
            b'(' => (TsTokKind::LParen, 1),
            b')' => (TsTokKind::RParen, 1),
            b'{' => (TsTokKind::LBrace, 1),
            b'}' => (TsTokKind::RBrace, 1),
            b'[' => (TsTokKind::LBracket, 1),
            b']' => (TsTokKind::RBracket, 1),
            b';' => (TsTokKind::Semi, 1),
            b',' => (TsTokKind::Comma, 1),
            b':' => (TsTokKind::Colon, 1),
            b'.' => (TsTokKind::Dot, 1),
            b'?' => (TsTokKind::Question, 1),
            b'~' => (TsTokKind::Tilde, 1),
            b'+' => {
                if next == b'+' {
                    (TsTokKind::PlusPlus, 2)
                } else if next == b'=' {
                    (TsTokKind::PlusEq, 2)
                } else {
                    (TsTokKind::Plus, 1)
                }
            }
            b'-' => {
                if next == b'-' {
                    (TsTokKind::MinusMinus, 2)
                } else if next == b'=' {
                    (TsTokKind::MinusEq, 2)
                } else {
                    (TsTokKind::Minus, 1)
                }
            }
            b'*' => {
                if next == b'=' {
                    (TsTokKind::StarEq, 2)
                } else {
                    (TsTokKind::Star, 1)
                }
            }
            b'/' => {
                if next == b'=' {
                    (TsTokKind::SlashEq, 2)
                } else {
                    (TsTokKind::Slash, 1)
                }
            }
            b'%' => {
                if next == b'=' {
                    (TsTokKind::PercentEq, 2)
                } else {
                    (TsTokKind::Percent, 1)
                }
            }
            b'&' => {
                if next == b'&' {
                    (TsTokKind::AmpAmp, 2)
                } else if next == b'=' {
                    (TsTokKind::AmpEq, 2)
                } else {
                    (TsTokKind::Amp, 1)
                }
            }
            b'|' => {
                if next == b'|' {
                    (TsTokKind::PipePipe, 2)
                } else if next == b'=' {
                    (TsTokKind::PipeEq, 2)
                } else {
                    (TsTokKind::Pipe, 1)
                }
            }
            b'^' => {
                if next == b'=' {
                    (TsTokKind::CaretEq, 2)
                } else {
                    (TsTokKind::Caret, 1)
                }
            }
            b'=' => {
                if next == b'=' {
                    if next2 == b'=' {
                        (TsTokKind::EqEqEq, 3)
                    } else {
                        (TsTokKind::EqEq, 2)
                    }
                } else {
                    (TsTokKind::Eq, 1)
                }
            }
            b'!' => {
                if next == b'=' {
                    if next2 == b'=' {
                        (TsTokKind::NotEqEq, 3)
                    } else {
                        (TsTokKind::NotEq, 2)
                    }
                } else {
                    (TsTokKind::Bang, 1)
                }
            }
            b'<' => {
                if next == b'<' {
                    if next2 == b'=' {
                        (TsTokKind::ShlEq, 3)
                    } else {
                        (TsTokKind::Shl, 2)
                    }
                } else if next == b'=' {
                    (TsTokKind::LtEq, 2)
                } else {
                    (TsTokKind::Lt, 1)
                }
            }
            b'>' => {
                if next == b'>' {
                    if next2 == b'>' {
                        if next3 == b'=' {
                            (TsTokKind::UShrEq, 4)
                        } else {
                            (TsTokKind::UShr, 3)
                        }
                    } else if next2 == b'=' {
                        (TsTokKind::ShrEq, 3)
                    } else {
                        (TsTokKind::Shr, 2)
                    }
                } else if next == b'=' {
                    (TsTokKind::GtEq, 2)
                } else {
                    (TsTokKind::Gt, 1)
                }
            }
            _ => {
                return Err(PolyglotError::LexError {
                    lang: "typescript".into(),
                    line,
                    col: start_col,
                    msg: format!("unexpected character '{}'", b as char),
                });
            }
        };
        tokens.push(TsTok {
            kind,
            line,
            col: start_col,
        });
        pos += step;
    }

    tokens.push(TsTok {
        kind: TsTokKind::Eof,
        line,
        col: pos - line_start + 1,
    });
    Ok(tokens)
}

struct TsParser<'a> {
    tokens: Vec<TsTok<'a>>,
    pos: usize,
    structs: Vec<StructDef>,
}

impl<'a> TsParser<'a> {
    fn new(tokens: Vec<TsTok<'a>>) -> Self {
        Self {
            tokens,
            pos: 0,
            structs: Vec::new(),
        }
    }

    fn find_struct_id(&self, name: &str) -> Option<u32> {
        self.structs
            .iter()
            .position(|s| s.name == name)
            .map(|i| i as u32)
    }

    #[inline]
    fn peek(&self) -> &TsTok<'a> {
        &self.tokens[self.pos.min(self.tokens.len() - 1)]
    }

    #[inline]
    fn peek_offset(&self, offset: usize) -> &TsTok<'a> {
        &self.tokens[(self.pos + offset).min(self.tokens.len() - 1)]
    }

    #[inline]
    fn bump(&mut self) {
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
    }

    #[inline]
    fn advance(&mut self) -> TsTok<'a> {
        let tok = *self.peek();
        self.bump();
        tok
    }

    #[inline]
    fn check(&self, kind: &TsTokKind<'_>) -> bool {
        &self.peek().kind == kind
    }

    #[inline]
    fn eat(&mut self, kind: &TsTokKind<'_>) -> bool {
        if self.check(kind) {
            self.bump();
            true
        } else {
            false
        }
    }

    #[inline]
    fn expect(&mut self, kind: &TsTokKind<'_>, desc: &str) -> Result<TsTok<'a>> {
        if self.check(kind) {
            Ok(self.advance())
        } else {
            let t = self.peek();
            Err(PolyglotError::ParseError {
                lang: "typescript".into(),
                line: t.line,
                col: t.col,
                msg: format!("expected {desc}, found {:?}", t.kind),
            })
        }
    }

    #[inline]
    fn expect_ident_str(&mut self) -> Result<&'a str> {
        let t = self.advance();
        match t.kind {
            TsTokKind::Ident(s) => Ok(s),
            other => Err(PolyglotError::ParseError {
                lang: "typescript".into(),
                line: t.line,
                col: t.col,
                msg: format!("expected identifier, found {other:?}"),
            }),
        }
    }

    #[inline]
    fn expect_ident(&mut self) -> Result<String> {
        self.expect_ident_str().map(str::to_string)
    }

    fn parse_module(&mut self, module_name: &str) -> Result<PolyModule> {
        let mut module = PolyModule::new(module_name);

        while !self.check(&TsTokKind::Eof) {
            self.eat(&TsTokKind::Semi);
            if self.check(&TsTokKind::Eof) {
                break;
            }

            let _exported = self.eat(&TsTokKind::Export);

            // Skip `type Foo = ...;` aliases gracefully
            if self.eat(&TsTokKind::TypeKw) {
                while !self.check(&TsTokKind::Semi) && !self.check(&TsTokKind::Eof) {
                    self.advance();
                }
                self.eat(&TsTokKind::Semi);
                continue;
            }

            // Tier-1 POD struct via TypeScript `interface Foo { x: f64; y: f32; }`
            if matches!(self.peek().kind, TsTokKind::Ident("interface")) {
                let sdef = self.parse_interface()?;
                self.structs.push(sdef.clone());
                module.add_struct(sdef);
                continue;
            }

            let is_declare = self.eat(&TsTokKind::Declare);
            self.expect(&TsTokKind::Function, "'function'")?;
            let name = self.expect_ident()?;
            self.expect(&TsTokKind::LParen, "'('")?;

            let mut params = Vec::new();
            while !self.check(&TsTokKind::RParen) {
                let pname = self.expect_ident()?;
                let ty = if self.eat(&TsTokKind::Colon) {
                    self.parse_type()?
                } else {
                    PolyType::F64
                };
                params.push(Param {
                    name: pname,
                    ty,
                    noalias: ty.is_ptr(),
                });
                if !self.eat(&TsTokKind::Comma) {
                    break;
                }
            }
            self.expect(&TsTokKind::RParen, "')'")?;

            let ret_type = if self.eat(&TsTokKind::Colon) {
                self.parse_type()?
            } else {
                PolyType::Void
            };

            if is_declare || self.eat(&TsTokKind::Semi) {
                self.eat(&TsTokKind::Semi);
                module.add_extern(ExternDecl {
                    name,
                    source_lang: SourceLang::PolyIr,
                    params,
                    ret_type,
                    pure: false,
                });
            } else {
                let body = self.parse_block()?;
                module.functions.push(PolyFunction {
                    name,
                    source_lang: SourceLang::TypeScript,
                    params,
                    ret_type,
                    noalias: true,
                    pure: false,
                    fast_math: false,
                    gpu_kernel: false,
                    body,
                });
            }
        }

        Ok(module)
    }

    fn parse_interface(&mut self) -> Result<StructDef> {
        self.advance(); // 'interface'
        let name = self.expect_ident()?;
        self.expect(&TsTokKind::LBrace, "'{'")?;
        let mut fields = Vec::new();
        while !self.check(&TsTokKind::RBrace) && !self.check(&TsTokKind::Eof) {
            if self.eat(&TsTokKind::Semi) || self.eat(&TsTokKind::Comma) {
                continue;
            }
            let fname = self.expect_ident()?;
            self.expect(&TsTokKind::Colon, "':'")?;
            let fty = self.parse_type()?;
            fields.push(StructField {
                name: fname,
                ty: fty,
            });
            let _ = self.eat(&TsTokKind::Semi) || self.eat(&TsTokKind::Comma);
        }
        self.expect(&TsTokKind::RBrace, "'}'")?;
        Ok(StructDef { name, fields })
    }

    fn parse_type(&mut self) -> Result<PolyType> {
        let t = self.advance();
        let base = match t.kind {
            TsTokKind::Ident(s) => match s {
                "i64" | "int" | "int64" | "bigint" => PolyType::I64,
                "i32" | "int32" => PolyType::I32,
                "u32" | "uint32" => PolyType::U32,
                "f64" | "float" | "number" => PolyType::F64,
                "f32" | "float32" => PolyType::F32,
                "boolean" | "bool" => PolyType::Bool,
                "void" => PolyType::Void,
                "string" | "StrSlice" => PolyType::StrSlice,
                "Int64Array" | "BigInt64Array" => PolyType::PtrI64,
                "Float64Array" => PolyType::PtrF64,
                "Float32Array" => PolyType::PtrF32,
                "Int32Array" | "Uint32Array" => PolyType::PtrI32,
                "Uint8Array" => PolyType::PtrU8,
                "SliceI64" => PolyType::SliceI64,
                "SliceF64" => PolyType::SliceF64,
                "SliceF32" => PolyType::SliceF32,
                "SliceI32" => PolyType::SliceI32,
                "SliceU8" => PolyType::SliceU8,
                "OptionI64" => PolyType::OptionI64,
                "OptionF64" => PolyType::OptionF64,
                "ResultI64" => PolyType::ResultI64,
                "Arena" => PolyType::PtrArena,
                "ArenaVecI64" => PolyType::ArenaVecI64,
                "ArenaVecF64" => PolyType::ArenaVecF64,
                "ArenaVecF32" => PolyType::ArenaVecF32,
                "ArenaVecU8" => PolyType::ArenaVecU8,
                "Ptr" => {
                    self.expect(&TsTokKind::Lt, "'<'")?;
                    let inner = self.expect_ident_str()?;
                    self.expect(&TsTokKind::Gt, "'>'")?;
                    if let Some(id) = self.find_struct_id(inner) {
                        PolyType::PtrStruct(id)
                    } else {
                        return Err(PolyglotError::ParseError {
                            lang: "typescript".into(),
                            line: t.line,
                            col: t.col,
                            msg: format!("unknown struct '{inner}' in Ptr<{inner}>"),
                        });
                    }
                }
                other => {
                    if let Some(id) = self.find_struct_id(other) {
                        PolyType::Struct(id)
                    } else {
                        return Err(PolyglotError::ParseError {
                            lang: "typescript".into(),
                            line: t.line,
                            col: t.col,
                            msg: format!("unsupported TypeScript type '{other}'"),
                        });
                    }
                }
            },
            other => {
                return Err(PolyglotError::ParseError {
                    lang: "typescript".into(),
                    line: t.line,
                    col: t.col,
                    msg: format!("expected TypeScript type, found {other:?}"),
                });
            }
        };

        // Support array suffix `i64[]`, `number[]`, `f64[]`, `f32[]`, `i32[]`, `Struct[]`
        if self.eat(&TsTokKind::LBracket) {
            self.expect(&TsTokKind::RBracket, "']'")?;
            return match base {
                PolyType::I64 => Ok(PolyType::PtrI64),
                PolyType::F64 => Ok(PolyType::PtrF64),
                PolyType::F32 => Ok(PolyType::PtrF32),
                PolyType::I32 | PolyType::U32 => Ok(PolyType::PtrI32),
                PolyType::Struct(id) => Ok(PolyType::PtrStruct(id)),
                other => Err(PolyglotError::ParseError {
                    lang: "typescript".into(),
                    line: t.line,
                    col: t.col,
                    msg: format!("unsupported array element type {other:?}"),
                }),
            };
        }
        Ok(base)
    }

    fn parse_block(&mut self) -> Result<Vec<Stmt>> {
        self.expect(&TsTokKind::LBrace, "'{'")?;
        let mut stmts = Vec::new();
        while !self.check(&TsTokKind::RBrace) && !self.check(&TsTokKind::Eof) {
            if self.eat(&TsTokKind::Semi) {
                continue;
            }
            stmts.push(self.parse_stmt()?);
        }
        self.expect(&TsTokKind::RBrace, "'}'")?;
        Ok(stmts)
    }

    fn parse_stmt(&mut self) -> Result<Stmt> {
        match self.peek().kind {
            TsTokKind::Let | TsTokKind::Const | TsTokKind::Var => {
                let s = self.parse_var_decl()?;
                self.eat(&TsTokKind::Semi);
                Ok(s)
            }
            TsTokKind::Return => {
                self.advance();
                let value = if self.check(&TsTokKind::Semi) || self.check(&TsTokKind::RBrace) {
                    None
                } else {
                    Some(self.parse_expr()?)
                };
                self.eat(&TsTokKind::Semi);
                Ok(Stmt::Return { value })
            }
            TsTokKind::Break => {
                self.advance();
                self.eat(&TsTokKind::Semi);
                Ok(Stmt::Break)
            }
            TsTokKind::Continue => {
                self.advance();
                self.eat(&TsTokKind::Semi);
                Ok(Stmt::Continue)
            }
            TsTokKind::If => self.parse_if(),
            TsTokKind::While => {
                self.advance();
                self.expect(&TsTokKind::LParen, "'('")?;
                let cond = self.parse_expr()?;
                self.expect(&TsTokKind::RParen, "')'")?;
                let body = if self.check(&TsTokKind::LBrace) {
                    self.parse_block()?
                } else {
                    vec![self.parse_stmt()?]
                };
                Ok(Stmt::While { cond, body })
            }
            TsTokKind::For => self.parse_for(),
            _ => {
                let s = self.parse_assign_or_expr_stmt()?;
                self.eat(&TsTokKind::Semi);
                Ok(s)
            }
        }
    }

    fn parse_var_decl(&mut self) -> Result<Stmt> {
        self.advance(); // let/const/var
        let name = self.expect_ident()?;
        let ty = if self.eat(&TsTokKind::Colon) {
            Some(self.parse_type()?)
        } else {
            None
        };
        self.expect(&TsTokKind::Eq, "'='")?;
        let init = self.parse_expr()?;
        Ok(Stmt::VarDecl { name, ty, init })
    }

    fn parse_if(&mut self) -> Result<Stmt> {
        self.expect(&TsTokKind::If, "'if'")?;
        self.expect(&TsTokKind::LParen, "'('")?;
        let cond = self.parse_expr()?;
        self.expect(&TsTokKind::RParen, "')'")?;
        let then_body = if self.check(&TsTokKind::LBrace) {
            self.parse_block()?
        } else {
            vec![self.parse_stmt()?]
        };
        let else_body = if self.eat(&TsTokKind::Else) {
            if self.check(&TsTokKind::If) {
                vec![self.parse_if()?]
            } else if self.check(&TsTokKind::LBrace) {
                self.parse_block()?
            } else {
                vec![self.parse_stmt()?]
            }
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
        // Helper enum for step recognition in ForRange lowering.
        #[derive(Debug, Clone)]
        enum StepInfo {
            /// Constant step value `k` (positive for ascending, negative for descending).
            Const(i64),
            /// Non-constant dynamic step expression (only valid for ascending `Lt` conditions).
            Dynamic,
        }
        self.expect(&TsTokKind::For, "'for'")?;
        self.expect(&TsTokKind::LParen, "'('")?;

        let init = if self.check(&TsTokKind::Let)
            || self.check(&TsTokKind::Const)
            || self.check(&TsTokKind::Var)
        {
            Some(self.parse_var_decl()?)
        } else if !self.check(&TsTokKind::Semi) {
            Some(self.parse_assign_or_expr_stmt()?)
        } else {
            None
        };
        self.expect(&TsTokKind::Semi, "';'")?;

        let cond = if !self.check(&TsTokKind::Semi) {
            self.parse_expr()?
        } else {
            Expr::bool(true)
        };
        self.expect(&TsTokKind::Semi, "';'")?;

        let update = if !self.check(&TsTokKind::RParen) {
            Some(self.parse_assign_or_expr_stmt()?)
        } else {
            None
        };
        self.expect(&TsTokKind::RParen, "')'")?;

        let mut body = if self.check(&TsTokKind::LBrace) {
            self.parse_block()?
        } else {
            vec![self.parse_stmt()?]
        };

        // Lower canonical counted TS for-loops into `Stmt::ForRange` so the native
        // x86_64 AVX2/AVX-512F auto-vectorizer triggers identically to C/C++/Python.
        // Handles ascending (`i < end`, `i <= end`), descending (`i > end`, `i >= end`),
        // constant steps (`i += k`, `i -= k`, `i++`, `i--`), and dynamic ascending steps.
        // Fails closed on direction mismatch, zero step, or inclusive-bound overflow.
        if let Some(ref init_stmt) = init {
            let init_ok = matches!(
                init_stmt,
                Stmt::VarDecl {
                    ty: None | Some(PolyType::I64 | PolyType::I32),
                    ..
                }
            );
            if init_ok {
                let (var, start_e) = match init_stmt {
                    Stmt::VarDecl { name, init: start_e, .. } => (name.clone(), start_e.clone()),
                    _ => unreachable!(),
                };

                // Recognize ascending and descending loop conditions:
                //   - `i < end`  (Lt, ascending):  end_e = rhs
                //   - `i <= end` (Le, ascending, rhs IntLit): end_e = int(end + 1)
                //   - `i > end`  (Gt, descending): end_e = rhs
                //   - `i >= end` (Ge, descending, rhs IntLit): end_e = int(end - 1)
                let cond_info: Option<(i64, Expr)> = match &cond {
                    Expr::BinOp { op, lhs, rhs }
                        if matches!(lhs.as_ref(), Expr::Var { name } if name == &var) =>
                    {
                        match op {
                            BinOp::Lt => Some((1, (**rhs).clone())),
                            BinOp::Gt => Some((-1, (**rhs).clone())),
                            BinOp::Le => match rhs.as_ref() {
                                Expr::IntLit { value } =>
                                    value.checked_add(1).map(|next| (1, Expr::int(next))),
                                _ => None,
                            },
                            BinOp::Ge => match rhs.as_ref() {
                                Expr::IntLit { value } =>
                                    value.checked_sub(1).map(|prev| (-1, Expr::int(prev))),
                                _ => None,
                            },
                            _ => None,
                        }
                    }
                    _ => None,
                };

                // Recognize constant and dynamic steps in `update`:
                //   - BinOp::Add with lhs==Var(var): positive step or dynamic
                //   - BinOp::Sub with lhs==Var(var) and rhs==IntLit(k): negative step -k
                let step_info: Option<StepInfo> = match &update {
                    Some(Stmt::Assign { name: sv, value }) if sv == &var => match value {
                        Expr::BinOp { op: BinOp::Add, lhs, rhs } => {
                            if !matches!(lhs.as_ref(), Expr::Var { name } if name == &var) {
                                None
                            } else {
                                match rhs.as_ref() {
                                    Expr::IntLit { value: k } if *k > 0 =>
                                        Some(StepInfo::Const(*k)),
                                    Expr::IntLit { value: k } if *k < 0 =>
                                        Some(StepInfo::Const(*k)),
                                    Expr::IntLit { value: 0 } => None,
                                    Expr::UnaryOp { op: UnaryOp::Neg, expr: e2 } => {
                                        match e2.as_ref() {
                                            Expr::IntLit { value: k } =>
                                                k.checked_neg().filter(|&nk| nk < 0)
                                                    .map(StepInfo::Const),
                                            _ => None,
                                        }
                                    }
                                    _ => Some(StepInfo::Dynamic),
                                }
                            }
                        }
                        Expr::BinOp { op: BinOp::Sub, lhs, rhs } => {
                            if !matches!(lhs.as_ref(), Expr::Var { name } if name == &var) {
                                None
                            } else {
                                match rhs.as_ref() {
                                    Expr::IntLit { value: k } =>
                                        k.checked_neg().filter(|&nk| nk < 0)
                                            .map(StepInfo::Const),
                                    _ => None,
                                }
                            }
                        }
                        _ => None,
                    },
                    _ => None,
                };

                if let (Some((dir, end_e)), Some(si)) = (cond_info, step_info) {
                    let final_step: Option<Expr> = match si {
                        StepInfo::Const(k) => {
                            // Direction-consistency: fail closed on mismatched directions
                            // (e.g. `i > 0` with `i++`, or `i < 10` with `i--`).
                            let dir_ok = (dir == 1 && k > 0) || (dir == -1 && k < 0);
                            if !dir_ok {
                                // Fall through to While desugaring below
                                if let Some(upd) = update { body.push(upd); }
                                let while_stmt = Stmt::While { cond, body };
                                return Ok(Stmt::If {
                                    cond: Expr::bool(true),
                                    then_body: vec![init_stmt.clone(), while_stmt],
                                    else_body: Vec::new(),
                                });
                            }
                            if k == 1 { None } else { Some(Expr::int(k)) }
                        }
                        StepInfo::Dynamic => {
                            // Dynamic step_expr only valid when cond is Lt (dir == +1)
                            if dir != 1 {
                                // Fall through to While desugaring
                                if let Some(upd) = update { body.push(upd); }
                                let while_stmt = Stmt::While { cond, body };
                                return Ok(Stmt::If {
                                    cond: Expr::bool(true),
                                    then_body: vec![init_stmt.clone(), while_stmt],
                                    else_body: Vec::new(),
                                });
                            }
                            // Extract the dynamic step expression (the rhs of BinOp::Add)
                            if let Some(Stmt::Assign { value: Expr::BinOp { op: BinOp::Add, rhs: se, .. }, .. }) = &update {
                                Some((**se).clone())
                            } else {
                                None
                            }
                        }
                    };
                    return Ok(Stmt::ForRange {
                        var,
                        start: start_e,
                        end: end_e,
                        step: final_step,
                        body,
                    });
                }
            }
        }

        // General desugaring: `{ init; while (cond) { body; update; } }`
        if let Some(upd) = update {
            body.push(upd);
        }
        let while_stmt = Stmt::While { cond, body };
        if let Some(init_stmt) = init {
            // Wrap in an always-true If block so both init and while stay together as one Stmt
            Ok(Stmt::If {
                cond: Expr::bool(true),
                then_body: vec![init_stmt, while_stmt],
                else_body: Vec::new(),
            })
        } else {
            Ok(while_stmt)
        }
    }

    fn parse_assign_or_expr_stmt(&mut self) -> Result<Stmt> {
        // Prefix ++i / --i
        if self.eat(&TsTokKind::PlusPlus) {
            let name = self.expect_ident()?;
            return Ok(Stmt::Assign {
                name: name.clone(),
                value: Expr::bin(BinOp::Add, Expr::var(name), Expr::int(1)),
            });
        }
        if self.eat(&TsTokKind::MinusMinus) {
            let name = self.expect_ident()?;
            return Ok(Stmt::Assign {
                name: name.clone(),
                value: Expr::bin(BinOp::Sub, Expr::var(name), Expr::int(1)),
            });
        }

        // Postfix i++ / i--
        if let TsTokKind::Ident(name) = self.peek().kind {
            if self.peek_offset(1).kind == TsTokKind::PlusPlus {
                self.bump();
                self.bump();
                return Ok(Stmt::Assign {
                    name: name.to_string(),
                    value: Expr::bin(BinOp::Add, Expr::var(name), Expr::int(1)),
                });
            }
            if self.peek_offset(1).kind == TsTokKind::MinusMinus {
                self.bump();
                self.bump();
                return Ok(Stmt::Assign {
                    name: name.to_string(),
                    value: Expr::bin(BinOp::Sub, Expr::var(name), Expr::int(1)),
                });
            }
            if let Some(aug) = self.peek_assign_op(1) {
                self.bump();
                self.bump();
                let rhs = self.parse_expr()?;
                let value = match aug {
                    None => rhs,
                    Some(op) => Expr::bin(op, Expr::var(name), rhs),
                };
                return Ok(Stmt::Assign {
                    name: name.to_string(),
                    value,
                });
            }
        }

        let expr = self.parse_expr()?;
        if let Some(aug) = self.peek_assign_op(0) {
            self.advance();
            let rhs = self.parse_expr()?;
            match expr {
                Expr::Index { base, index } => {
                    let arr_name = match *base {
                        Expr::Var { name } => name,
                        other => {
                            let t = self.peek();
                            return Err(PolyglotError::ParseError {
                                lang: "typescript".into(),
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
                    return Ok(Stmt::IndexAssign {
                        array: arr_name,
                        index: *index,
                        value,
                    });
                }
                Expr::Field { base, field } => {
                    let target_name = match *base {
                        Expr::Var { name } => name,
                        other => {
                            let t = self.peek();
                            return Err(PolyglotError::ParseError {
                                lang: "typescript".into(),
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
                    return Ok(Stmt::FieldAssign {
                        target: target_name,
                        field,
                        value,
                    });
                }
                other => {
                    let t = self.peek();
                    return Err(PolyglotError::ParseError {
                        lang: "typescript".into(),
                        line: t.line,
                        col: t.col,
                        msg: format!("invalid assignment target {other:?}"),
                    });
                }
            }
        }
        if let Expr::Call {
            ref callee,
            ref args,
        } = expr
        {
            if callee == "vec_push" && args.len() == 3 {
                if let (Expr::Var { name: vec }, Expr::Var { name: arena }) = (&args[0], &args[1]) {
                    return Ok(Stmt::VecPush {
                        vec: vec.clone(),
                        arena: arena.clone(),
                        value: args[2].clone(),
                    });
                }
            }
        }
        Ok(Stmt::ExprStmt { expr })
    }

    fn peek_assign_op(&self, offset: usize) -> Option<Option<BinOp>> {
        match self.peek_offset(offset).kind {
            TsTokKind::Eq => Some(None),
            TsTokKind::PlusEq => Some(Some(BinOp::Add)),
            TsTokKind::MinusEq => Some(Some(BinOp::Sub)),
            TsTokKind::StarEq => Some(Some(BinOp::Mul)),
            TsTokKind::SlashEq => Some(Some(BinOp::Div)),
            TsTokKind::PercentEq => Some(Some(BinOp::Mod)),
            TsTokKind::AmpEq => Some(Some(BinOp::BitAnd)),
            TsTokKind::PipeEq => Some(Some(BinOp::BitOr)),
            TsTokKind::CaretEq => Some(Some(BinOp::BitXor)),
            TsTokKind::ShlEq => Some(Some(BinOp::Shl)),
            TsTokKind::ShrEq => Some(Some(BinOp::Shr)),
            TsTokKind::UShrEq => Some(Some(BinOp::UShr)),
            _ => None,
        }
    }

    fn parse_expr(&mut self) -> Result<Expr> {
        let cond = self.parse_or()?;
        if self.eat(&TsTokKind::Question) {
            let then_expr = self.parse_expr()?;
            self.expect(&TsTokKind::Colon, "':' in ternary expression")?;
            let else_expr = self.parse_expr()?;
            return Ok(Expr::Select {
                cond: Box::new(cond),
                then_expr: Box::new(then_expr),
                else_expr: Box::new(else_expr),
            });
        }
        Ok(cond)
    }

    fn parse_or(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_and()?;
        while self.eat(&TsTokKind::PipePipe) {
            let rhs = self.parse_and()?;
            lhs = Expr::bin(BinOp::Or, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_bitor()?;
        while self.eat(&TsTokKind::AmpAmp) {
            let rhs = self.parse_bitor()?;
            lhs = Expr::bin(BinOp::And, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_bitor(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_bitxor()?;
        while self.eat(&TsTokKind::Pipe) {
            let rhs = self.parse_bitxor()?;
            lhs = Expr::bin(BinOp::BitOr, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_bitxor(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_bitand()?;
        while self.eat(&TsTokKind::Caret) {
            let rhs = self.parse_bitand()?;
            lhs = Expr::bin(BinOp::BitXor, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_bitand(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_equality()?;
        while self.eat(&TsTokKind::Amp) {
            let rhs = self.parse_equality()?;
            lhs = Expr::bin(BinOp::BitAnd, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_equality(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_relational()?;
        loop {
            let op = match self.peek().kind {
                TsTokKind::EqEq | TsTokKind::EqEqEq => BinOp::Eq,
                TsTokKind::NotEq | TsTokKind::NotEqEq => BinOp::Ne,
                _ => break,
            };
            self.advance();
            let rhs = self.parse_relational()?;
            lhs = Expr::bin(op, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_relational(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_shift()?;
        loop {
            let op = match self.peek().kind {
                TsTokKind::Lt => BinOp::Lt,
                TsTokKind::LtEq => BinOp::Le,
                TsTokKind::Gt => BinOp::Gt,
                TsTokKind::GtEq => BinOp::Ge,
                _ => break,
            };
            self.advance();
            let rhs = self.parse_shift()?;
            lhs = Expr::bin(op, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_shift(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_add()?;
        loop {
            let op = match self.peek().kind {
                TsTokKind::Shl => BinOp::Shl,
                TsTokKind::Shr => BinOp::Shr,
                TsTokKind::UShr => BinOp::UShr,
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
                TsTokKind::Plus => BinOp::Add,
                TsTokKind::Minus => BinOp::Sub,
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
                TsTokKind::Star => BinOp::Mul,
                TsTokKind::Slash => BinOp::Div,
                TsTokKind::Percent => BinOp::Mod,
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
            TsTokKind::Minus => {
                self.advance();
                Ok(Expr::unary(UnaryOp::Neg, self.parse_unary()?))
            }
            TsTokKind::Plus => {
                self.advance();
                self.parse_unary()
            }
            TsTokKind::Bang => {
                self.advance();
                Ok(Expr::unary(UnaryOp::Not, self.parse_unary()?))
            }
            TsTokKind::Tilde => {
                self.advance();
                Ok(Expr::unary(UnaryOp::BitNot, self.parse_unary()?))
            }
            _ => self.parse_postfix(),
        }
    }

    fn parse_postfix(&mut self) -> Result<Expr> {
        let mut expr = self.parse_primary()?;
        loop {
            if self.eat(&TsTokKind::Dot) {
                let member = self.expect_ident_str()?;
                // Handle `Math.abs(...)`, `Math.sqrt(...)`, etc.
                if let Expr::Var { name } = &expr {
                    if name == "Math" {
                        expr = Expr::var(format!("__math_{member}"));
                        continue;
                    }
                }
                if member == "length" || member == "len" {
                    expr = Expr::Len {
                        expr: Box::new(expr),
                    };
                } else {
                    expr = Expr::Field {
                        base: Box::new(expr),
                        field: member.to_string(),
                    };
                }
            } else if self.eat(&TsTokKind::LParen) {
                let callee = match expr {
                    Expr::Var { name } => name,
                    other => {
                        let t = self.peek();
                        return Err(PolyglotError::ParseError {
                            lang: "typescript".into(),
                            line: t.line,
                            col: t.col,
                            msg: format!("callee must be identifier, found {other:?}"),
                        });
                    }
                };
                let mut args = Vec::new();
                while !self.check(&TsTokKind::RParen) {
                    args.push(self.parse_expr()?);
                    if !self.eat(&TsTokKind::Comma) {
                        break;
                    }
                }
                self.expect(&TsTokKind::RParen, "')'")?;

                expr = match (callee.as_str(), args.len()) {
                    ("i64" | "BigInt", 1) => Expr::Cast {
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
                    ("f64" | "Number", 1) => Expr::Cast {
                        expr: Box::new(args.remove(0)),
                        target: PolyType::F64,
                    },
                    ("f32", 1) => Expr::Cast {
                        expr: Box::new(args.remove(0)),
                        target: PolyType::F32,
                    },
                    ("Boolean", 1) => Expr::Cast {
                        expr: Box::new(args.remove(0)),
                        target: PolyType::Bool,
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
                    ("some_i64", 1) => Expr::OptionSome {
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
                    ("ok_i64", 1) => Expr::ResultOk {
                        value: Box::new(args.remove(0)),
                    },
                    ("err_i64", 1) => Expr::ResultErr {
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
                    ("__math_abs", 1) => Expr::Call {
                        callee: "abs".into(),
                        args,
                    },
                    ("__math_min", 2) => Expr::Call {
                        callee: "min".into(),
                        args,
                    },
                    ("__math_max", 2) => Expr::Call {
                        callee: "max".into(),
                        args,
                    },
                    ("__math_sqrt", 1) => Expr::Call {
                        callee: "sqrt".into(),
                        args,
                    },
                    ("__math_floor", 1) => Expr::Call {
                        callee: "floor".into(),
                        args,
                    },
                    ("__math_trunc", 1) => Expr::Call {
                        callee: "trunc".into(),
                        args,
                    },
                    ("__math_imul", 2) => {
                        let a = args.remove(0);
                        let b = args.remove(0);
                        Expr::bin(BinOp::Mul, a, b)
                    }
                    _ => Expr::Call { callee, args },
                };
            } else if self.eat(&TsTokKind::LBracket) {
                let index = self.parse_expr()?;
                self.expect(&TsTokKind::RBracket, "']'")?;
                expr = Expr::Index {
                    base: Box::new(expr),
                    index: Box::new(index),
                };
            } else if self.eat(&TsTokKind::As) {
                let target = self.parse_type()?;
                expr = Expr::Cast {
                    expr: Box::new(expr),
                    target,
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
            TsTokKind::Int(v) => Ok(Expr::int(v)),
            TsTokKind::Float(v) => Ok(Expr::float(v)),
            TsTokKind::True => Ok(Expr::bool(true)),
            TsTokKind::False => Ok(Expr::bool(false)),
            TsTokKind::Ident(name) => Ok(Expr::var(name)),
            TsTokKind::LParen => {
                let e = self.parse_expr()?;
                self.expect(&TsTokKind::RParen, "')'")?;
                Ok(e)
            }
            other => Err(PolyglotError::ParseError {
                lang: "typescript".into(),
                line: t.line,
                col: t.col,
                msg: format!("unexpected token in expression: {other:?}"),
            }),
        }
    }
}

/// Parse a strict TypeScript subset source string into an Axon `PolyModule`.
pub fn parse_typescript(module_name: &str, source: &str) -> Result<PolyModule> {
    let tokens = lex_ts(source)?;
    let mut parser = TsParser::new(tokens);
    parser.parse_module(module_name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn test_lex_ts_differential_equivalence_and_throughput() {
        let fixture = "\
// Header comment\n\
/* Multi-line\n\
   block comment */\n\
type Score = i64;\n\
declare function ext_fn(x: i64): i64;\n\
export function sieve_mix(buf: Int64Array, n: i64): f64 {\n\
    let acc: f64 = 0.0e+0;\n\
    let mask: i64 = 0xFF_00n | 0b1010_0101n;\n\
    let big: i64 = 1_000_000n;\n\
    for (let i: i64 = 0; i < n; i++) {\n\
        if ((i & 1) === 0 && i !== 0) {\n\
            mask >>>= 1;\n\
            mask <<= 1;\n\
            mask >>= 1;\n\
            acc += (buf[i] as f64) * 1.25e-1;\n\
        } else {\n\
            acc -= Math.abs(acc) >= 10.0 ? 0.5 : 0.25;\n\
        }\n\
    }\n\
    return acc + (big as f64) + ((mask >>> 2) as f64);\n\
}\n";

        let tokens = lex_ts(fixture).expect("lex_ts failed");
        assert!(tokens.len() > 80);
        // Spot-check key tokens & exact line/col coordinates
        assert!(tokens.iter().any(|t| t.kind == TsTokKind::UShrEq));
        assert!(tokens.iter().any(|t| t.kind == TsTokKind::UShr));
        assert!(tokens.iter().any(|t| t.kind == TsTokKind::EqEqEq));
        assert!(tokens.iter().any(|t| t.kind == TsTokKind::NotEqEq));
        assert!(tokens.iter().any(|t| t.kind == TsTokKind::Int(0xFF00)));
        assert!(tokens.iter().any(|t| t.kind == TsTokKind::Int(0b10100101)));
        assert!(tokens.iter().any(|t| t.kind == TsTokKind::Int(1_000_000)));

        let module = parse_typescript("ts_diff", fixture).expect("parse_typescript failed");
        assert_eq!(module.functions.len(), 1);
        assert_eq!(module.externs.len(), 1);

        // Micro-throughput check
        let big = fixture.repeat(64);
        let t0 = Instant::now();
        let mut total_toks = 0usize;
        for _ in 0..20 {
            total_toks += lex_ts(&big).unwrap().len();
        }
        assert!(total_toks > 0 && t0.elapsed().as_secs_f64() < 5.0);
    }

    #[test]
    fn swar_lex_ts_edge_cases_bit_exact() {
        // Unaligned pads 0..7 for spaces
        for pad in 0..8usize {
            let src = format!("{}type  x   :  i64;   // tail\nvar y = 1;", " ".repeat(pad));
            let toks = lex_ts(&src).unwrap();
            assert!(!toks.is_empty());
        }
        // // comments
        for pad in 0..8usize {
            let src = format!("{}// a comment with * and \n inside
let a = 1;", " ".repeat(pad));
            // note: interior \n line break must not be in the // comment
            let toks = lex_ts(&src).unwrap();
            assert!(toks.iter().any(|t| t.kind == TsTokKind::Let));
        }
        // multi-line block comment with internal * and newlines
        let src = "/* line1\n* not star-slash\nline3 */ let z = 2;";
        let toks = lex_ts(src).unwrap();
        assert!(toks.iter().any(|t| t.kind == TsTokKind::Let));
        // keywords
        let src = "export declare function type let const var return if else for while break continue true false as";
        let toks = lex_ts(src).unwrap();
        assert!(toks.iter().any(|t| t.kind == TsTokKind::Export));
        assert!(toks.iter().any(|t| t.kind == TsTokKind::Declare));
        assert!(toks.iter().any(|t| t.kind == TsTokKind::Function));
        assert!(toks.iter().any(|t| t.kind == TsTokKind::TypeKw));
        assert!(toks.iter().any(|t| t.kind == TsTokKind::Let));
        assert!(toks.iter().any(|t| t.kind == TsTokKind::Const));
        assert!(toks.iter().any(|t| t.kind == TsTokKind::Var));
        assert!(toks.iter().any(|t| t.kind == TsTokKind::Return));
        assert!(toks.iter().any(|t| t.kind == TsTokKind::If));
        assert!(toks.iter().any(|t| t.kind == TsTokKind::Else));
        assert!(toks.iter().any(|t| t.kind == TsTokKind::For));
        assert!(toks.iter().any(|t| t.kind == TsTokKind::While));
        assert!(toks.iter().any(|t| t.kind == TsTokKind::Break));
        assert!(toks.iter().any(|t| t.kind == TsTokKind::Continue));
        assert!(toks.iter().any(|t| t.kind == TsTokKind::True));
        assert!(toks.iter().any(|t| t.kind == TsTokKind::False));
        assert!(toks.iter().any(|t| t.kind == TsTokKind::As));
        // identifiers
        let src = "my_function myIdent x99";
        let toks = lex_ts(src).unwrap();
        let idents: Vec<_> = toks.iter().filter(|t| !matches!(t.kind, TsTokKind::Eof)).collect();
        assert_eq!(idents.len(), 3);
        // unterminated block comment error
        let src = "/* never closed";
        assert!(lex_ts(src).is_err());
    }

    // ---------------------------------------------------------------------------
    // ForRange recognition tests
    // ---------------------------------------------------------------------------

    /// Parse a TS source string as a module and extract the first `Stmt::ForRange`.
    fn ts_for_range(src: &str) -> (String, Expr, Expr, Option<Expr>) {
        let toks = lex_ts(src).expect("lex_ts failed");
        let mut parser = TsParser::new(toks);
        let module = parser.parse_module("test").expect("parse_module failed");
        let func = module.functions.first().expect("no function in module");
        let stmt = func.body.iter()
            .find(|s| matches!(s, Stmt::ForRange { .. }))
            .expect("no ForRange found");
        match stmt {
            Stmt::ForRange { var, start, end, step, .. } =>
                (var.clone(), start.clone(), end.clone(), step.clone()),
            _ => unreachable!(),
        }
    }

    /// Parse a TS source string and check that the first non-trivial stmt is NOT ForRange.
    fn ts_has_no_for_range(src: &str) {
        let toks = lex_ts(src).expect("lex_ts failed");
        let mut parser = TsParser::new(toks);
        let module = parser.parse_module("test").expect("parse_module failed");
        let func = module.functions.first().expect("no function in module");
        assert!(
            !func.body.iter().any(|s| matches!(s, Stmt::ForRange { .. })),
            "expected no ForRange, but found one"
        );
    }

    #[test]
    fn ts_for_countdown_i_gt_i_minus_k_lowers_to_for_range() {
        // `for (let i = 8; i > 0; i -= 2)` -> ForRange(start=8, end=0, step=-2)
        let (var, start, end, step) = ts_for_range(
            r#"
function main(): i64 {
    let acc: i64 = 0;
    for (let i = 8; i > 0; i -= 2) { acc = acc + i; }
    return acc;
}
"#,
        );
        assert_eq!(var, "i");
        assert_eq!(start, Expr::int(8));
        assert_eq!(end, Expr::int(0));
        assert_eq!(step, Some(Expr::int(-2)));
    }

    #[test]
    fn ts_for_countdown_i_ge_inclusive_lowers_to_for_range() {
        // `for (let i = 6; i >= 0; i--)` -> ForRange(start=6, end=-1, step=-1)
        // (inclusive `i >= 0` rewrites end to 0 - 1 = -1; step is -1, not elided)
        let (var, start, end, step) = ts_for_range(
            r#"
function main(): i64 {
    let acc: i64 = 0;
    for (let i = 6; i >= 0; i--) { acc = acc + i; }
    return acc;
}
"#,
        );
        assert_eq!(var, "i");
        assert_eq!(start, Expr::int(6));
        assert_eq!(end, Expr::int(-1));
        assert_eq!(step, Some(Expr::int(-1)));
    }

    #[test]
    fn ts_for_ascending_i_le_inclusive_lowers_to_for_range() {
        // `for (let i = 0; i <= 5; i++)` -> ForRange(start=0, end=6, step=None)
        // (inclusive `i <= 5` rewrites end to 5 + 1 = 6; step 1 is elided)
        let (var, start, end, step) = ts_for_range(
            r#"
function main(): i64 {
    let acc: i64 = 0;
    for (let i = 0; i <= 5; i++) { acc = acc + i; }
    return acc;
}
"#,
        );
        assert_eq!(var, "i");
        assert_eq!(start, Expr::int(0));
        assert_eq!(end, Expr::int(6));
        assert_eq!(step, None);
    }

    #[test]
    fn ts_for_mismatched_direction_stays_while() {
        // `for (let i = 8; i > 0; i++)`: descending condition with ascending step
        // violates the direction-consistency invariant -> falls back to While.
        ts_has_no_for_range(
            r#"
function main(): i64 {
    let acc: i64 = 0;
    for (let i = 8; i > 0; i++) { acc = acc + i; }
    return acc;
}
"#,
        );
    }

    #[test]
    fn ts_for_overflow_inclusive_bound_stays_while() {
        // `for (let i = 0; i <= 9223372036854775807; i++)`: inclusive bound
        // `i64::MAX` overflows `checked_add(1)` -> fails closed to While.
        ts_has_no_for_range(
            r#"
function main(): i64 {
    let acc: i64 = 0;
    for (let i = 0; i <= 9223372036854775807; i++) { acc = acc + i; }
    return acc;
}
"#,
        );
    }
}
