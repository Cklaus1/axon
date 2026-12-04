use crate::error::{PolyglotError, Result};
use crate::ir::{
    BinOp, Expr, ExternDecl, Param, PolyFunction, PolyModule, PolyType, SourceLang, Stmt, UnaryOp,
};

#[derive(Debug, Clone, PartialEq)]
enum TsTokKind {
    Ident(String),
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

#[derive(Debug, Clone)]
struct TsTok {
    kind: TsTokKind,
    line: usize,
    col: usize,
}

fn lex_ts(src: &str) -> Result<Vec<TsTok>> {
    let bytes = src.as_bytes();
    let mut tokens = Vec::new();
    let mut pos = 0usize;
    let mut line = 1usize;
    let mut col = 1usize;

    while pos < bytes.len() {
        let b = bytes[pos];

        // Whitespace
        if b == b' ' || b == b'\t' || b == b'\r' {
            pos += 1;
            col += 1;
            continue;
        }
        if b == b'\n' {
            pos += 1;
            line += 1;
            col = 1;
            continue;
        }

        // Line comment //
        if b == b'/' && pos + 1 < bytes.len() && bytes[pos + 1] == b'/' {
            while pos < bytes.len() && bytes[pos] != b'\n' {
                pos += 1;
            }
            continue;
        }

        // Block comment /* ... */
        if b == b'/' && pos + 1 < bytes.len() && bytes[pos + 1] == b'*' {
            pos += 2;
            col += 2;
            let mut closed = false;
            while pos + 1 < bytes.len() {
                if bytes[pos] == b'*' && bytes[pos + 1] == b'/' {
                    pos += 2;
                    col += 2;
                    closed = true;
                    break;
                }
                if bytes[pos] == b'\n' {
                    line += 1;
                    col = 1;
                } else {
                    col += 1;
                }
                pos += 1;
            }
            if !closed {
                return Err(PolyglotError::LexError {
                    lang: "typescript".into(),
                    line,
                    col,
                    msg: "unterminated block comment".into(),
                });
            }
            continue;
        }

        let start_col = col;

        // Numbers (int / bigint / hex / bin / float)
        if b.is_ascii_digit() {
            let start = pos;
            if b == b'0' && pos + 1 < bytes.len() && matches!(bytes[pos + 1], b'x' | b'X') {
                pos += 2;
                col += 2;
                while pos < bytes.len() && (bytes[pos].is_ascii_hexdigit() || bytes[pos] == b'_') {
                    pos += 1;
                    col += 1;
                }
                let raw = src[start + 2..pos].replace('_', "");
                if pos < bytes.len() && bytes[pos] == b'n' {
                    pos += 1;
                    col += 1;
                }
                let val = i64::from_str_radix(&raw, 16)
                    .or_else(|_| u64::from_str_radix(&raw, 16).map(|u| u as i64))
                    .map_err(|e| PolyglotError::LexError {
                        lang: "typescript".into(),
                        line,
                        col: start_col,
                        msg: format!("invalid hex literal: {e}"),
                    })?;
                tokens.push(TsTok {
                    kind: TsTokKind::Int(val),
                    line,
                    col: start_col,
                });
                continue;
            }
            if b == b'0' && pos + 1 < bytes.len() && matches!(bytes[pos + 1], b'b' | b'B') {
                pos += 2;
                col += 2;
                while pos < bytes.len() && matches!(bytes[pos], b'0' | b'1' | b'_') {
                    pos += 1;
                    col += 1;
                }
                let raw = src[start + 2..pos].replace('_', "");
                if pos < bytes.len() && bytes[pos] == b'n' {
                    pos += 1;
                    col += 1;
                }
                let val = i64::from_str_radix(&raw, 2).map_err(|e| PolyglotError::LexError {
                    lang: "typescript".into(),
                    line,
                    col: start_col,
                    msg: format!("invalid binary literal: {e}"),
                })?;
                tokens.push(TsTok {
                    kind: TsTokKind::Int(val),
                    line,
                    col: start_col,
                });
                continue;
            }

            let mut is_float = false;
            while pos < bytes.len() && (bytes[pos].is_ascii_digit() || bytes[pos] == b'_') {
                pos += 1;
                col += 1;
            }
            if pos < bytes.len() && bytes[pos] == b'.' {
                is_float = true;
                pos += 1;
                col += 1;
                while pos < bytes.len() && (bytes[pos].is_ascii_digit() || bytes[pos] == b'_') {
                    pos += 1;
                    col += 1;
                }
            }
            if pos < bytes.len() && matches!(bytes[pos], b'e' | b'E') {
                is_float = true;
                pos += 1;
                col += 1;
                if pos < bytes.len() && matches!(bytes[pos], b'+' | b'-') {
                    pos += 1;
                    col += 1;
                }
                while pos < bytes.len() && (bytes[pos].is_ascii_digit() || bytes[pos] == b'_') {
                    pos += 1;
                    col += 1;
                }
            }
            let raw = src[start..pos].replace('_', "");
            // Optional BigInt `n` suffix
            if !is_float && pos < bytes.len() && bytes[pos] == b'n' {
                pos += 1;
                col += 1;
            }
            if is_float {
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
                let val: i64 = raw
                    .parse::<i64>()
                    .or_else(|_| raw.parse::<u64>().map(|u| u as i64))
                    .map_err(|e| PolyglotError::LexError {
                        lang: "typescript".into(),
                        line,
                        col: start_col,
                        msg: format!("invalid int literal '{raw}': {e}"),
                    })?;
                tokens.push(TsTok {
                    kind: TsTokKind::Int(val),
                    line,
                    col: start_col,
                });
            }
            continue;
        }

        // Identifiers & keywords
        if b.is_ascii_alphabetic() || b == b'_' || b == b'$' {
            let start = pos;
            while pos < bytes.len()
                && (bytes[pos].is_ascii_alphanumeric() || bytes[pos] == b'_' || bytes[pos] == b'$')
            {
                pos += 1;
                col += 1;
            }
            let ident = &src[start..pos];
            let kind = match ident {
                "export" => TsTokKind::Export,
                "declare" => TsTokKind::Declare,
                "function" => TsTokKind::Function,
                "type" => TsTokKind::TypeKw,
                "let" => TsTokKind::Let,
                "const" => TsTokKind::Const,
                "var" => TsTokKind::Var,
                "return" => TsTokKind::Return,
                "if" => TsTokKind::If,
                "else" => TsTokKind::Else,
                "for" => TsTokKind::For,
                "while" => TsTokKind::While,
                "break" => TsTokKind::Break,
                "continue" => TsTokKind::Continue,
                "true" => TsTokKind::True,
                "false" => TsTokKind::False,
                "as" => TsTokKind::As,
                _ => TsTokKind::Ident(ident.to_string()),
            };
            tokens.push(TsTok {
                kind,
                line,
                col: start_col,
            });
            continue;
        }

        // Multi-char operators
        let rem = &src[pos..];
        let matched = if rem.starts_with(">>>=") {
            Some((TsTokKind::UShrEq, 4))
        } else if rem.starts_with("===") {
            Some((TsTokKind::EqEqEq, 3))
        } else if rem.starts_with("!==") {
            Some((TsTokKind::NotEqEq, 3))
        } else if rem.starts_with(">>>") {
            Some((TsTokKind::UShr, 3))
        } else if rem.starts_with("<<=") {
            Some((TsTokKind::ShlEq, 3))
        } else if rem.starts_with(">>=") {
            Some((TsTokKind::ShrEq, 3))
        } else if rem.starts_with("==") {
            Some((TsTokKind::EqEq, 2))
        } else if rem.starts_with("!=") {
            Some((TsTokKind::NotEq, 2))
        } else if rem.starts_with("<=") {
            Some((TsTokKind::LtEq, 2))
        } else if rem.starts_with(">=") {
            Some((TsTokKind::GtEq, 2))
        } else if rem.starts_with("&&") {
            Some((TsTokKind::AmpAmp, 2))
        } else if rem.starts_with("||") {
            Some((TsTokKind::PipePipe, 2))
        } else if rem.starts_with("++") {
            Some((TsTokKind::PlusPlus, 2))
        } else if rem.starts_with("--") {
            Some((TsTokKind::MinusMinus, 2))
        } else if rem.starts_with("<<") {
            Some((TsTokKind::Shl, 2))
        } else if rem.starts_with(">>") {
            Some((TsTokKind::Shr, 2))
        } else if rem.starts_with("+=") {
            Some((TsTokKind::PlusEq, 2))
        } else if rem.starts_with("-=") {
            Some((TsTokKind::MinusEq, 2))
        } else if rem.starts_with("*=") {
            Some((TsTokKind::StarEq, 2))
        } else if rem.starts_with("/=") {
            Some((TsTokKind::SlashEq, 2))
        } else if rem.starts_with("%=") {
            Some((TsTokKind::PercentEq, 2))
        } else if rem.starts_with("&=") {
            Some((TsTokKind::AmpEq, 2))
        } else if rem.starts_with("|=") {
            Some((TsTokKind::PipeEq, 2))
        } else if rem.starts_with("^=") {
            Some((TsTokKind::CaretEq, 2))
        } else {
            None
        };

        if let Some((kind, len)) = matched {
            tokens.push(TsTok {
                kind,
                line,
                col: start_col,
            });
            pos += len;
            col += len;
            continue;
        }

        let one = match b {
            b'+' => TsTokKind::Plus,
            b'-' => TsTokKind::Minus,
            b'*' => TsTokKind::Star,
            b'/' => TsTokKind::Slash,
            b'%' => TsTokKind::Percent,
            b'&' => TsTokKind::Amp,
            b'|' => TsTokKind::Pipe,
            b'^' => TsTokKind::Caret,
            b'~' => TsTokKind::Tilde,
            b'!' => TsTokKind::Bang,
            b'=' => TsTokKind::Eq,
            b'<' => TsTokKind::Lt,
            b'>' => TsTokKind::Gt,
            b'?' => TsTokKind::Question,
            b':' => TsTokKind::Colon,
            b';' => TsTokKind::Semi,
            b',' => TsTokKind::Comma,
            b'.' => TsTokKind::Dot,
            b'(' => TsTokKind::LParen,
            b')' => TsTokKind::RParen,
            b'{' => TsTokKind::LBrace,
            b'}' => TsTokKind::RBrace,
            b'[' => TsTokKind::LBracket,
            b']' => TsTokKind::RBracket,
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
            kind: one,
            line,
            col: start_col,
        });
        pos += 1;
        col += 1;
    }

    tokens.push(TsTok {
        kind: TsTokKind::Eof,
        line,
        col,
    });
    Ok(tokens)
}

struct TsParser {
    tokens: Vec<TsTok>,
    pos: usize,
}

impl TsParser {
    fn new(tokens: Vec<TsTok>) -> Self {
        Self { tokens, pos: 0 }
    }

    fn peek(&self) -> &TsTok {
        &self.tokens[self.pos.min(self.tokens.len() - 1)]
    }

    fn peek_offset(&self, offset: usize) -> &TsTok {
        &self.tokens[(self.pos + offset).min(self.tokens.len() - 1)]
    }

    fn advance(&mut self) -> TsTok {
        let tok = self.peek().clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn check(&self, kind: &TsTokKind) -> bool {
        &self.peek().kind == kind
    }

    fn eat(&mut self, kind: &TsTokKind) -> bool {
        if self.check(kind) {
            self.advance();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, kind: &TsTokKind, desc: &str) -> Result<TsTok> {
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

    fn expect_ident(&mut self) -> Result<String> {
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
                    body,
                });
            }
        }

        Ok(module)
    }

    fn parse_type(&mut self) -> Result<PolyType> {
        let t = self.advance();
        let base = match t.kind {
            TsTokKind::Ident(ref s) => match s.as_str() {
                "i64" | "int" | "int64" | "bigint" => PolyType::I64,
                "f64" | "float" | "number" => PolyType::F64,
                "boolean" | "bool" => PolyType::Bool,
                "void" => PolyType::Void,
                "Int64Array" | "BigInt64Array" => PolyType::PtrI64,
                "Float64Array" => PolyType::PtrF64,
                "Uint8Array" => PolyType::PtrU8,
                other => {
                    return Err(PolyglotError::ParseError {
                        lang: "typescript".into(),
                        line: t.line,
                        col: t.col,
                        msg: format!("unsupported TypeScript type '{other}'"),
                    });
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

        // Support array suffix `i64[]`, `number[]`, `f64[]`
        if self.eat(&TsTokKind::LBracket) {
            self.expect(&TsTokKind::RBracket, "']'")?;
            return match base {
                PolyType::I64 => Ok(PolyType::PtrI64),
                PolyType::F64 => Ok(PolyType::PtrF64),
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

        // Optimize canonical `for (let i = start; i < end; i++ / i += step)` into `Stmt::ForRange`
        if let (
            Some(Stmt::VarDecl {
                name: init_var,
                ty: init_ty,
                init: start_expr,
            }),
            Expr::BinOp {
                op: BinOp::Lt,
                lhs,
                rhs: end_expr,
            },
            Some(Stmt::Assign {
                name: upd_var,
                value:
                    Expr::BinOp {
                        op: BinOp::Add,
                        lhs: upd_lhs,
                        rhs: step_expr,
                    },
            }),
        ) = (&init, &cond, &update)
        {
            let is_int_var = matches!(init_ty, None | Some(PolyType::I64));
            if is_int_var
                && matches!(lhs.as_ref(), Expr::Var { name } if name == init_var)
                && upd_var == init_var
                && matches!(upd_lhs.as_ref(), Expr::Var { name } if name == init_var)
            {
                let step = match step_expr.as_ref() {
                    Expr::IntLit { value: 1 } => None,
                    other => Some(other.clone()),
                };
                return Ok(Stmt::ForRange {
                    var: init_var.clone(),
                    start: start_expr.clone(),
                    end: (**end_expr).clone(),
                    step,
                    body,
                });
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
        if let TsTokKind::Ident(name) = self.peek().kind.clone() {
            if self.peek_offset(1).kind == TsTokKind::PlusPlus {
                self.advance();
                self.advance();
                return Ok(Stmt::Assign {
                    name: name.clone(),
                    value: Expr::bin(BinOp::Add, Expr::var(name), Expr::int(1)),
                });
            }
            if self.peek_offset(1).kind == TsTokKind::MinusMinus {
                self.advance();
                self.advance();
                return Ok(Stmt::Assign {
                    name: name.clone(),
                    value: Expr::bin(BinOp::Sub, Expr::var(name), Expr::int(1)),
                });
            }
            if let Some(aug) = self.peek_assign_op(1) {
                self.advance();
                self.advance();
                let rhs = self.parse_expr()?;
                let value = match aug {
                    None => rhs,
                    Some(op) => Expr::bin(op, Expr::var(name.clone()), rhs),
                };
                return Ok(Stmt::Assign { name, value });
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
                let member = self.expect_ident()?;
                // Handle `Math.abs(...)`, `Math.sqrt(...)`, etc.
                if let Expr::Var { name } = &expr {
                    if name == "Math" {
                        expr = Expr::var(format!("__math_{member}"));
                        continue;
                    }
                }
                let t = self.peek();
                return Err(PolyglotError::ParseError {
                    lang: "typescript".into(),
                    line: t.line,
                    col: t.col,
                    msg: format!("unsupported member access '.{member}' on {expr:?}"),
                });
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
                    ("f64" | "Number", 1) => Expr::Cast {
                        expr: Box::new(args.remove(0)),
                        target: PolyType::F64,
                    },
                    ("Boolean", 1) => Expr::Cast {
                        expr: Box::new(args.remove(0)),
                        target: PolyType::Bool,
                    },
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
