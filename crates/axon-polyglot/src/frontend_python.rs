use crate::error::{PolyglotError, Result};
use crate::ir::{
    BinOp, Expr, ExternDecl, Param, PolyFunction, PolyModule, PolyType, SourceLang, Stmt, UnaryOp,
};

#[derive(Debug, Clone, PartialEq)]
enum PyTokKind {
    Ident(String),
    Int(i64),
    Float(f64),
    Str(String),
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

#[derive(Debug, Clone)]
struct PyTok {
    kind: PyTokKind,
    line: usize,
    col: usize,
}

fn lex_python(src: &str) -> Result<Vec<PyTok>> {
    let mut tokens = Vec::new();
    let mut indent_stack: Vec<usize> = vec![0];
    let mut bracket_depth: usize = 0;

    let lines: Vec<&str> = src.lines().collect();
    let mut line_idx = 0;

    while line_idx < lines.len() {
        let raw_line = lines[line_idx];
        let line_no = line_idx + 1;

        // Strip trailing \r
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        let bytes = line.as_bytes();

        // Check if blank or comment-only line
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

            // Triple-quoted or single-quoted string (for docstrings / annotations)
            if b == b'"' || b == b'\'' {
                let quote = b;
                let is_triple = pos + 2 < bytes.len()
                    && bytes[pos + 1] == quote
                    && bytes[pos + 2] == quote;
                if is_triple {
                    pos += 3;
                    let mut s = String::new();
                    let mut closed = false;
                    // Search on current line and subsequent lines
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
                        if line_idx >= lines.len() {
                            return Err(PolyglotError::LexError {
                                lang: "python".into(),
                                line: line_no,
                                col,
                                msg: "unterminated triple-quoted string".into(),
                            });
                        }
                        pos = 0;
                    }
                    tokens.push(PyTok {
                        kind: PyTokKind::Str(s),
                        line: line_no,
                        col,
                    });
                    // Re-sync `bytes` reference if we crossed lines
                    if line_idx + 1 != line_no {
                        break;
                    }
                    continue;
                } else {
                    pos += 1;
                    let mut s = String::new();
                    let mut closed = false;
                    while pos < bytes.len() {
                        if bytes[pos] == b'\\' && pos + 1 < bytes.len() {
                            pos += 2;
                            continue;
                        }
                        if bytes[pos] == quote {
                            pos += 1;
                            closed = true;
                            break;
                        }
                        s.push(bytes[pos] as char);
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
                    tokens.push(PyTok {
                        kind: PyTokKind::Str(s),
                        line: line_no,
                        col,
                    });
                    continue;
                }
            }

            // Numbers (int / hex / bin / float)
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
                        .map_err(|e| PolyglotError::LexError {
                            lang: "python".into(),
                            line: line_no,
                            col,
                            msg: format!("invalid hex literal: {e}"),
                        })?;
                    tokens.push(PyTok {
                        kind: PyTokKind::Int(val),
                        line: line_no,
                        col,
                    });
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
                    let val = i64::from_str_radix(&raw, 2).map_err(|e| PolyglotError::LexError {
                        lang: "python".into(),
                        line: line_no,
                        col,
                        msg: format!("invalid binary literal: {e}"),
                    })?;
                    tokens.push(PyTok {
                        kind: PyTokKind::Int(val),
                        line: line_no,
                        col,
                    });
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
                    while pos < bytes.len() && (bytes[pos].is_ascii_digit() || bytes[pos] == b'_') {
                        pos += 1;
                    }
                }
                if pos < bytes.len() && matches!(bytes[pos], b'e' | b'E') {
                    is_float = true;
                    pos += 1;
                    if pos < bytes.len() && matches!(bytes[pos], b'+' | b'-') {
                        pos += 1;
                    }
                    while pos < bytes.len() && (bytes[pos].is_ascii_digit() || bytes[pos] == b'_') {
                        pos += 1;
                    }
                }
                let raw = line[start..pos].replace('_', "");
                if is_float {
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
                    let val: i64 = raw
                        .parse::<i64>()
                        .or_else(|_| raw.parse::<u64>().map(|u| u as i64))
                        .map_err(|e| PolyglotError::LexError {
                            lang: "python".into(),
                            line: line_no,
                            col,
                            msg: format!("invalid int literal '{raw}': {e}"),
                        })?;
                    tokens.push(PyTok {
                        kind: PyTokKind::Int(val),
                        line: line_no,
                        col,
                    });
                }
                continue;
            }

            // Identifiers & keywords
            if b.is_ascii_alphabetic() || b == b'_' {
                let start = pos;
                while pos < bytes.len()
                    && (bytes[pos].is_ascii_alphanumeric() || bytes[pos] == b'_')
                {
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
                    _ => PyTokKind::Ident(ident.to_string()),
                };
                tokens.push(PyTok {
                    kind,
                    line: line_no,
                    col,
                });
                continue;
            }

            // 3-char operators
            let rem = &line[pos..];
            if rem.starts_with("...") {
                tokens.push(PyTok {
                    kind: PyTokKind::Ellipsis,
                    line: line_no,
                    col,
                });
                pos += 3;
                continue;
            }
            if rem.starts_with("//=") {
                tokens.push(PyTok {
                    kind: PyTokKind::SlashSlashEq,
                    line: line_no,
                    col,
                });
                pos += 3;
                continue;
            }
            if rem.starts_with("<<=") {
                tokens.push(PyTok {
                    kind: PyTokKind::ShlEq,
                    line: line_no,
                    col,
                });
                pos += 3;
                continue;
            }
            if rem.starts_with(">>=") {
                tokens.push(PyTok {
                    kind: PyTokKind::ShrEq,
                    line: line_no,
                    col,
                });
                pos += 3;
                continue;
            }

            // 2-char operators
            let two_tok = if rem.starts_with("==") {
                Some(PyTokKind::EqEq)
            } else if rem.starts_with("!=") {
                Some(PyTokKind::NotEq)
            } else if rem.starts_with("<=") {
                Some(PyTokKind::LtEq)
            } else if rem.starts_with(">=") {
                Some(PyTokKind::GtEq)
            } else if rem.starts_with("->") {
                Some(PyTokKind::Arrow)
            } else if rem.starts_with("//") {
                Some(PyTokKind::SlashSlash)
            } else if rem.starts_with("**") {
                Some(PyTokKind::StarStar)
            } else if rem.starts_with("<<") {
                Some(PyTokKind::Shl)
            } else if rem.starts_with(">>") {
                Some(PyTokKind::Shr)
            } else if rem.starts_with("+=") {
                Some(PyTokKind::PlusEq)
            } else if rem.starts_with("-=") {
                Some(PyTokKind::MinusEq)
            } else if rem.starts_with("*=") {
                Some(PyTokKind::StarEq)
            } else if rem.starts_with("/=") {
                Some(PyTokKind::SlashEq)
            } else if rem.starts_with("%=") {
                Some(PyTokKind::PercentEq)
            } else if rem.starts_with("&=") {
                Some(PyTokKind::AmpEq)
            } else if rem.starts_with("|=") {
                Some(PyTokKind::PipeEq)
            } else if rem.starts_with("^=") {
                Some(PyTokKind::CaretEq)
            } else {
                None
            };
            if let Some(kind) = two_tok {
                tokens.push(PyTok {
                    kind,
                    line: line_no,
                    col,
                });
                pos += 2;
                continue;
            }

            // 1-char operators
            let one_tok = match b {
                b'+' => PyTokKind::Plus,
                b'-' => PyTokKind::Minus,
                b'*' => PyTokKind::Star,
                b'/' => PyTokKind::Slash,
                b'%' => PyTokKind::Percent,
                b'&' => PyTokKind::Amp,
                b'|' => PyTokKind::Pipe,
                b'^' => PyTokKind::Caret,
                b'~' => PyTokKind::Tilde,
                b'=' => PyTokKind::Eq,
                b'<' => PyTokKind::Lt,
                b'>' => PyTokKind::Gt,
                b':' => PyTokKind::Colon,
                b',' => PyTokKind::Comma,
                b'.' => PyTokKind::Dot,
                b'@' => PyTokKind::At,
                b'(' => {
                    bracket_depth += 1;
                    PyTokKind::LParen
                }
                b')' => {
                    bracket_depth = bracket_depth.saturating_sub(1);
                    PyTokKind::RParen
                }
                b'[' => {
                    bracket_depth += 1;
                    PyTokKind::LBracket
                }
                b']' => {
                    bracket_depth = bracket_depth.saturating_sub(1);
                    PyTokKind::RBracket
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
                kind: one_tok,
                line: line_no,
                col,
            });
            pos += 1;
        }

        if bracket_depth == 0 {
            tokens.push(PyTok {
                kind: PyTokKind::Newline,
                line: line_no,
                col: bytes.len() + 1,
            });
        }
        line_idx += 1;
    }

    while indent_stack.len() > 1 {
        indent_stack.pop();
        tokens.push(PyTok {
            kind: PyTokKind::Dedent,
            line: lines.len() + 1,
            col: 1,
        });
    }
    tokens.push(PyTok {
        kind: PyTokKind::Eof,
        line: lines.len() + 1,
        col: 1,
    });
    Ok(tokens)
}

struct PyParser {
    tokens: Vec<PyTok>,
    pos: usize,
}

impl PyParser {
    fn new(tokens: Vec<PyTok>) -> Self {
        Self { tokens, pos: 0 }
    }

    fn peek(&self) -> &PyTok {
        &self.tokens[self.pos.min(self.tokens.len() - 1)]
    }

    fn peek_offset(&self, offset: usize) -> &PyTok {
        &self.tokens[(self.pos + offset).min(self.tokens.len() - 1)]
    }

    fn advance(&mut self) -> PyTok {
        let tok = self.peek().clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn check(&self, kind: &PyTokKind) -> bool {
        &self.peek().kind == kind
    }

    fn eat(&mut self, kind: &PyTokKind) -> bool {
        if self.check(kind) {
            self.advance();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, kind: &PyTokKind, desc: &str) -> Result<PyTok> {
        if self.check(kind) {
            Ok(self.advance())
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

    fn skip_newlines(&mut self) {
        while self.eat(&PyTokKind::Newline) {}
    }

    fn expect_ident(&mut self) -> Result<String> {
        let t = self.advance();
        match t.kind {
            PyTokKind::Ident(s) => Ok(s),
            other => Err(PolyglotError::ParseError {
                lang: "python".into(),
                line: t.line,
                col: t.col,
                msg: format!("expected identifier, found {other:?}"),
            }),
        }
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

            // Parse optional decorators (@pure, @noalias, @fastmath, @extern)
            let mut pure = false;
            let mut noalias = true;
            let mut fast_math = false;
            let mut is_extern = false;

            while self.eat(&PyTokKind::At) {
                let dec = self.expect_ident()?;
                // Optional decorator args (...)
                if self.eat(&PyTokKind::LParen) {
                    let mut depth = 1usize;
                    while depth > 0 && !self.check(&PyTokKind::Eof) {
                        match self.advance().kind {
                            PyTokKind::LParen => depth += 1,
                            PyTokKind::RParen => depth -= 1,
                            _ => {}
                        }
                    }
                }
                match dec.as_str() {
                    "pure" => pure = true,
                    "noalias" => noalias = true,
                    "alias" => noalias = false,
                    "fastmath" | "fast_math" => fast_math = true,
                    "extern" => is_extern = true,
                    _ => {}
                }
                self.skip_newlines();
            }

            if self.check(&PyTokKind::Def) {
                let (func, stub_extern) = self.parse_def(pure, noalias, fast_math, is_extern)?;
                if let Some(ext) = stub_extern {
                    module.add_extern(ext);
                } else if let Some(f) = func {
                    module.functions.push(f);
                }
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
                body,
            }),
            None,
        ))
    }

    fn parse_type(&mut self) -> Result<PolyType> {
        let t = self.advance();
        match t.kind {
            PyTokKind::NoneKw => Ok(PolyType::Void),
            PyTokKind::Ident(ref s) => match s.as_str() {
                "int" | "i64" => Ok(PolyType::I64),
                "float" | "f64" => Ok(PolyType::F64),
                "bool" => Ok(PolyType::Bool),
                "void" => Ok(PolyType::Void),
                "bytes" | "bytearray" => Ok(PolyType::PtrU8),
                "list" | "List" | "ptr" | "Ptr" | "Sequence" | "MutableSequence" => {
                    self.expect(&PyTokKind::LBracket, "'['")?;
                    let inner = self.expect_ident()?;
                    self.expect(&PyTokKind::RBracket, "']'")?;
                    match inner.as_str() {
                        "int" | "i64" => Ok(PolyType::PtrI64),
                        "float" | "f64" => Ok(PolyType::PtrF64),
                        "u8" | "byte" => Ok(PolyType::PtrU8),
                        other => Err(PolyglotError::ParseError {
                            lang: "python".into(),
                            line: t.line,
                            col: t.col,
                            msg: format!("unsupported element type '{other}' in {s}[{other}]"),
                        }),
                    }
                }
                other => Err(PolyglotError::ParseError {
                    lang: "python".into(),
                    line: t.line,
                    col: t.col,
                    msg: format!("unsupported Python type annotation '{other}'"),
                }),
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
            if let Some(s) = self.parse_stmt()? {
                stmts.push(s);
            }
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
            if let Some(stmt) = self.parse_stmt()? {
                stmts.push(stmt);
            }
            self.skip_newlines();
        }
        self.expect(&PyTokKind::Dedent, "dedent")?;
        Ok(stmts)
    }

    fn parse_stmt(&mut self) -> Result<Option<Stmt>> {
        match self.peek().kind.clone() {
            PyTokKind::Pass | PyTokKind::Ellipsis => {
                self.advance();
                self.skip_newlines();
                Ok(None)
            }
            PyTokKind::Str(_) => {
                // Docstring statement
                self.advance();
                self.skip_newlines();
                Ok(None)
            }
            PyTokKind::Return => {
                self.advance();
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
                self.advance();
                self.skip_newlines();
                Ok(Some(Stmt::Break))
            }
            PyTokKind::Continue => {
                self.advance();
                self.skip_newlines();
                Ok(Some(Stmt::Continue))
            }
            PyTokKind::If => Ok(Some(self.parse_if()?)),
            PyTokKind::While => {
                self.advance();
                let cond = self.parse_expr()?;
                self.expect(&PyTokKind::Colon, "':'")?;
                let body = self.parse_block()?;
                Ok(Some(Stmt::While { cond, body }))
            }
            PyTokKind::For => Ok(Some(self.parse_for()?)),
            PyTokKind::Ident(name) => {
                // Typed local declaration: `x: int = expr`
                if self.peek_offset(1).kind == PyTokKind::Colon {
                    self.advance(); // ident
                    self.advance(); // :
                    let ty = self.parse_type()?;
                    self.expect(&PyTokKind::Eq, "'='")?;
                    let init = self.parse_expr()?;
                    self.skip_newlines();
                    return Ok(Some(Stmt::VarDecl {
                        name,
                        ty: Some(ty),
                        init,
                    }));
                }

                // Direct assignment or augmented assignment: `x = expr`, `x += expr`, etc.
                if let Some(aug) = self.peek_assign_op(1) {
                    self.advance(); // ident
                    self.advance(); // op
                    let rhs = self.parse_expr()?;
                    self.skip_newlines();
                    let value = match aug {
                        None => rhs,
                        Some(op) => Expr::bin(op, Expr::var(name.clone()), rhs),
                    };
                    return Ok(Some(Stmt::Assign { name, value }));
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
        let iter_fn = self.expect_ident()?;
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

                // Lower builtin casts & intrinsics directly
                expr = match (callee.as_str(), args.len()) {
                    ("int", 1) => Expr::Cast {
                        expr: Box::new(args.remove(0)),
                        target: PolyType::I64,
                    },
                    ("float", 1) => Expr::Cast {
                        expr: Box::new(args.remove(0)),
                        target: PolyType::F64,
                    },
                    ("bool", 1) => Expr::Cast {
                        expr: Box::new(args.remove(0)),
                        target: PolyType::Bool,
                    },
                    _ => Expr::Call { callee, args },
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
