//! Recursive-descent surface parser for Axon Metal v0.3 (`@metal(...) fn|kernel ... { ... }`).

use crate::error::{MetalError, Result};
use crate::ir::{
    AddrSpace, CmpOp, MemOrder, MemScope, MetalAbi, MetalKernel, MetalModule, MetalNode, MetalOp,
    MetalParam, MetalType, PinSpec, ReduceKind, RegClass, ScalarType, SchedMeta, TargetArch,
    TokenKind,
};

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    At,
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    LAngle,
    RAngle,
    Comma,
    Colon,
    Semi,
    Dot,
    Eq,
    Arrow,
    Plus,
    Minus,
    Star,
    Slash,
    Ident(String),
    Str(String),
    Int(i64),
    Float(f64),
    Eof,
}

#[derive(Debug, Clone)]
struct SpanTok {
    tok: Tok,
    line: usize,
    col: usize,
}

fn tokenize(src: &str) -> Result<Vec<SpanTok>> {
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut col = 1usize;
    let mut out = Vec::new();

    while i < bytes.len() {
        let b = bytes[i];
        if b == b' ' || b == b'\t' || b == b'\r' {
            i += 1;
            col += 1;
            continue;
        }
        if b == b'\n' {
            i += 1;
            line += 1;
            col = 1;
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let start_col = col;
        if b == b'"' {
            i += 1;
            col += 1;
            let s0 = i;
            while i < bytes.len() && bytes[i] != b'"' {
                if bytes[i] == b'\n' {
                    return Err(MetalError::ParseError {
                        line,
                        col,
                        msg: "unterminated string literal".into(),
                    });
                }
                i += 1;
                col += 1;
            }
            if i >= bytes.len() {
                return Err(MetalError::ParseError {
                    line,
                    col,
                    msg: "unterminated string literal".into(),
                });
            }
            let s = src[s0..i].to_string();
            i += 1;
            col += 1;
            out.push(SpanTok { tok: Tok::Str(s), line, col: start_col });
            continue;
        }
        if b == b'-' && i + 1 < bytes.len() && bytes[i + 1] == b'>' {
            out.push(SpanTok { tok: Tok::Arrow, line, col: start_col });
            i += 2;
            col += 2;
            continue;
        }
        if b.is_ascii_digit()
            || (b == b'-' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit())
        {
            let s0 = i;
            if b == b'-' {
                i += 1;
                col += 1;
            }
            let mut is_float = false;
            if i + 1 < bytes.len() && bytes[i] == b'0' && (bytes[i + 1] == b'x' || bytes[i + 1] == b'b') {
                let base = if bytes[i + 1] == b'x' { 16 } else { 2 };
                i += 2;
                col += 2;
                let d0 = i;
                while i < bytes.len() && (bytes[i].is_ascii_hexdigit() || bytes[i] == b'_') {
                    i += 1;
                    col += 1;
                }
                let cleaned = src[d0..i].replace('_', "");
                let val = i64::from_str_radix(&cleaned, base).map_err(|e| MetalError::ParseError {
                    line,
                    col: start_col,
                    msg: format!("invalid radix int: {e}"),
                })?;
                let val = if bytes[s0] == b'-' { -val } else { val };
                out.push(SpanTok { tok: Tok::Int(val), line, col: start_col });
                continue;
            }
            while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.' || bytes[i] == b'_') {
                if bytes[i] == b'.' {
                    is_float = true;
                }
                i += 1;
                col += 1;
            }
            let cleaned = src[s0..i].replace('_', "");
            if is_float {
                let v: f64 = cleaned.parse().map_err(|e| MetalError::ParseError {
                    line,
                    col: start_col,
                    msg: format!("invalid float: {e}"),
                })?;
                out.push(SpanTok { tok: Tok::Float(v), line, col: start_col });
            } else {
                let v: i64 = cleaned.parse().map_err(|e| MetalError::ParseError {
                    line,
                    col: start_col,
                    msg: format!("invalid int: {e}"),
                })?;
                out.push(SpanTok { tok: Tok::Int(v), line, col: start_col });
            }
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let s0 = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
                col += 1;
            }
            out.push(SpanTok {
                tok: Tok::Ident(src[s0..i].to_string()),
                line,
                col: start_col,
            });
            continue;
        }
        let tok = match b {
            b'@' => Tok::At,
            b'(' => Tok::LParen,
            b')' => Tok::RParen,
            b'{' => Tok::LBrace,
            b'}' => Tok::RBrace,
            b'[' => Tok::LBracket,
            b']' => Tok::RBracket,
            b'<' => Tok::LAngle,
            b'>' => Tok::RAngle,
            b',' => Tok::Comma,
            b':' => Tok::Colon,
            b';' => Tok::Semi,
            b'.' => Tok::Dot,
            b'=' => Tok::Eq,
            b'+' => Tok::Plus,
            b'-' => Tok::Minus,
            b'*' => Tok::Star,
            b'/' => Tok::Slash,
            _ => {
                return Err(MetalError::ParseError {
                    line,
                    col: start_col,
                    msg: format!("unexpected char `{}`", b as char),
                });
            }
        };
        out.push(SpanTok { tok, line, col: start_col });
        i += 1;
        col += 1;
    }
    out.push(SpanTok { tok: Tok::Eof, line, col });
    Ok(out)
}

struct Parser {
    toks: Vec<SpanTok>,
    pos: usize,
    seq: u32,
}

impl Parser {
    fn peek(&self) -> &SpanTok {
        &self.toks[self.pos.min(self.toks.len() - 1)]
    }

    fn bump(&mut self) -> SpanTok {
        let t = self.peek().clone();
        if self.pos + 1 < self.toks.len() {
            self.pos += 1;
        }
        t
    }

    fn err(&self, msg: impl Into<String>) -> MetalError {
        let t = self.peek();
        MetalError::ParseError {
            line: t.line,
            col: t.col,
            msg: msg.into(),
        }
    }

    fn expect(&mut self, want: &Tok) -> Result<()> {
        if &self.peek().tok == want {
            self.bump();
            Ok(())
        } else {
            Err(self.err(format!("expected {want:?}, found {:?}", self.peek().tok)))
        }
    }

    fn expect_ident(&mut self) -> Result<String> {
        match self.bump().tok {
            Tok::Ident(s) => Ok(s),
            other => Err(self.err(format!("expected identifier, found {other:?}"))),
        }
    }

    fn fresh_id(&mut self, prefix: &str) -> String {
        self.seq += 1;
        format!("{prefix}_{}", self.seq)
    }

    fn parse_scalar(name: &str) -> Option<ScalarType> {
        match name {
            "u8" => Some(ScalarType::U8),
            "i32" => Some(ScalarType::I32),
            "u32" => Some(ScalarType::U32),
            "i64" => Some(ScalarType::I64),
            "u64" => Some(ScalarType::U64),
            "f16" => Some(ScalarType::F16),
            "bf16" => Some(ScalarType::Bf16),
            "f32" => Some(ScalarType::F32),
            "f64" => Some(ScalarType::F64),
            "bool" => Some(ScalarType::Bool),
            "void" => Some(ScalarType::Void),
            _ => None,
        }
    }

    fn parse_addr_space(name: &str) -> Option<AddrSpace> {
        match name {
            "global" => Some(AddrSpace::Global),
            "flat" => Some(AddrSpace::Flat),
            "lds" => Some(AddrSpace::Lds),
            "shared" | "smem" => Some(AddrSpace::Shared),
            "tmem" => Some(AddrSpace::Tmem),
            "stack" => Some(AddrSpace::Stack),
            "kernarg" => Some(AddrSpace::Kernarg),
            "mmio" => Some(AddrSpace::Mmio),
            _ => None,
        }
    }

    /// Parse `(MetalType, Option<RegClass>)` e.g. `gp<i64>`, `sgpr<f64>`, `ptr<global, f64>`, `secret<u64>`.
    fn parse_metal_type(&mut self) -> Result<(MetalType, Option<RegClass>)> {
        let head = self.expect_ident()?;
        if let Some(cls) = match head.as_str() {
            "gp" => Some(RegClass::Gp),
            "xmm" => Some(RegClass::Xmm),
            "ymm" => Some(RegClass::Ymm),
            "zmm" => Some(RegClass::Zmm),
            "sgpr" => Some(RegClass::Sgpr),
            "vgpr" => Some(RegClass::Vgpr),
            _ => None,
        } {
            self.expect(&Tok::LAngle)?;
            let (inner, _) = self.parse_metal_type()?;
            self.expect(&Tok::RAngle)?;
            return Ok((inner, Some(cls)));
        }
        if head == "secret" {
            self.expect(&Tok::LAngle)?;
            let (inner, cls) = self.parse_metal_type()?;
            self.expect(&Tok::RAngle)?;
            return Ok((MetalType::Secret(Box::new(inner)), cls));
        }
        if head == "ptr" {
            self.expect(&Tok::LAngle)?;
            let sp_name = self.expect_ident()?;
            let space = Self::parse_addr_space(&sp_name)
                .ok_or_else(|| self.err(format!("unknown address space `{sp_name}`")))?;
            self.expect(&Tok::Comma)?;
            let elem_name = self.expect_ident()?;
            let elem = Self::parse_scalar(&elem_name)
                .ok_or_else(|| self.err(format!("unknown scalar `{elem_name}`")))?;
            self.expect(&Tok::RAngle)?;
            return Ok((
                MetalType::Ptr {
                    space,
                    elem,
                    layout: None,
                    residency: None,
                    noalias: false,
                },
                None,
            ));
        }
        if head == "vec" {
            self.expect(&Tok::LAngle)?;
            let lanes = match self.bump().tok {
                Tok::Int(n) if n > 0 => n as u16,
                other => return Err(self.err(format!("expected vector lanes int, found {other:?}"))),
            };
            self.expect(&Tok::Comma)?;
            let elem_name = self.expect_ident()?;
            let elem = Self::parse_scalar(&elem_name)
                .ok_or_else(|| self.err(format!("unknown scalar `{elem_name}`")))?;
            self.expect(&Tok::RAngle)?;
            return Ok((MetalType::Vec { lanes, elem }, None));
        }
        if let Some(sc) = Self::parse_scalar(&head) {
            return Ok((MetalType::Scalar(sc), None));
        }
        Err(self.err(format!("unknown metal type `{head}`")))
    }

    fn parse_pin(&mut self) -> Result<Option<PinSpec>> {
        if self.peek().tok != Tok::At {
            return Ok(None);
        }
        self.bump();
        let kind = self.expect_ident()?;
        self.expect(&Tok::LParen)?;
        let pin = match kind.as_str() {
            "reg" => PinSpec::Reg(self.expect_ident()?),
            "kernarg" => match self.bump().tok {
                Tok::Int(v) if v >= 0 => PinSpec::Kernarg(v as u32),
                other => return Err(self.err(format!("expected non-negative kernarg offset, got {other:?}"))),
            },
            "stack" => match self.bump().tok {
                Tok::Int(v) => PinSpec::Stack(v as i32),
                other => return Err(self.err(format!("expected stack offset, got {other:?}"))),
            },
            _ => return Err(self.err(format!("unknown pin spec `@{kind}`"))),
        };
        self.expect(&Tok::RParen)?;
        Ok(Some(pin))
    }

    fn parse_kernel(&mut self) -> Result<MetalKernel> {
        self.expect(&Tok::At)?;
        let kw = self.expect_ident()?;
        if kw != "metal" {
            return Err(self.err(format!("expected `@metal`, found `@{kw}`")));
        }
        self.expect(&Tok::LParen)?;
        let mut target = TargetArch::X86_64;
        let mut abi = MetalAbi::SysV64;
        let mut wave_size = 1u32;
        let mut features = Vec::new();
        let mut refines = None;
        let mut fast_math = false;
        let mut domain = None;
        let mut constant_time = false;
        let mut machine = None;
        let mut no_frame = false;
        let mut vgpr_limit = None;
        let mut sgpr_limit = None;
        let mut lds_bytes = 0u32;

        while self.peek().tok != Tok::RParen {
            let attr = self.expect_ident()?;
            self.expect(&Tok::Eq)?;
            match attr.as_str() {
                "target" => match self.bump().tok {
                    Tok::Str(s) => {
                        target = TargetArch::from_str_name(&s)
                            .ok_or_else(|| self.err(format!("unknown target `{s}`")))?;
                        if target.is_gpu() && wave_size == 1 {
                            wave_size = 32;
                        }
                    }
                    other => return Err(self.err(format!("expected string target, got {other:?}"))),
                },
                "abi" => {
                    let s = match self.bump().tok {
                        Tok::Str(s) | Tok::Ident(s) => s,
                        other => return Err(self.err(format!("expected abi, got {other:?}"))),
                    };
                    abi = match s.as_str() {
                        "sysv64" => MetalAbi::SysV64,
                        "amdhsa_wave32" => MetalAbi::AmdhsaWave32,
                        "ptx_kernel" => MetalAbi::PtxKernel,
                        "sass_kernel" => MetalAbi::SassKernel,
                        _ => return Err(self.err(format!("unknown abi `{s}`"))),
                    };
                }
                "wave" => match self.bump().tok {
                    Tok::Int(v) if v > 0 => wave_size = v as u32,
                    other => return Err(self.err(format!("expected wave int, got {other:?}"))),
                },
                "features" => {
                    self.expect(&Tok::LBracket)?;
                    while self.peek().tok != Tok::RBracket {
                        if let Tok::Str(f) = self.bump().tok {
                            features.push(f);
                        } else {
                            return Err(self.err("expected feature string"));
                        }
                        if self.peek().tok == Tok::Comma {
                            self.bump();
                        }
                    }
                    self.expect(&Tok::RBracket)?;
                }
                "refines" => refines = Some(self.expect_ident()?),
                "fast_math" => fast_math = self.expect_ident()? == "true",
                "constant_time" => constant_time = self.expect_ident()? == "true",
                "no_frame" => no_frame = self.expect_ident()? == "true",
                "domain" => match self.bump().tok {
                    Tok::Str(s) => domain = Some(s),
                    _ => return Err(self.err("expected domain string")),
                },
                "machine" => match self.bump().tok {
                    Tok::Str(s) => machine = Some(s),
                    _ => return Err(self.err("expected machine string")),
                },
                "vgpr_limit" => match self.bump().tok {
                    Tok::Int(v) if v > 0 => vgpr_limit = Some(v as u32),
                    _ => return Err(self.err("expected vgpr_limit int")),
                },
                "sgpr_limit" => match self.bump().tok {
                    Tok::Int(v) if v > 0 => sgpr_limit = Some(v as u32),
                    _ => return Err(self.err("expected sgpr_limit int")),
                },
                "lds_bytes" => match self.bump().tok {
                    Tok::Int(v) if v >= 0 => lds_bytes = v as u32,
                    _ => return Err(self.err("expected lds_bytes int")),
                },
                other => return Err(self.err(format!("unknown @metal attribute `{other}`"))),
            }
            if self.peek().tok == Tok::Comma {
                self.bump();
            }
        }
        self.expect(&Tok::RParen)?;

        let item_kw = self.expect_ident()?;
        let is_kernel = match item_kw.as_str() {
            "fn" => false,
            "kernel" => true,
            _ => return Err(self.err(format!("expected `fn` or `kernel`, got `{item_kw}`"))),
        };
        let name = self.expect_ident()?;
        self.expect(&Tok::LParen)?;
        let mut params = Vec::new();
        while self.peek().tok != Tok::RParen {
            let pname = self.expect_ident()?;
            self.expect(&Tok::Colon)?;
            let (pty, cls_opt) = self.parse_metal_type()?;
            let pin = self.parse_pin()?;
            let class = cls_opt.unwrap_or_else(|| {
                if target.is_gpu() {
                    RegClass::Sgpr
                } else if pty.is_float() {
                    RegClass::Xmm
                } else {
                    RegClass::Gp
                }
            });
            params.push(MetalParam {
                name: pname,
                ty: pty,
                class,
                pin,
            });
            if self.peek().tok == Tok::Comma {
                self.bump();
            }
        }
        self.expect(&Tok::RParen)?;

        let ret_type = if self.peek().tok == Tok::Arrow {
            self.bump();
            self.parse_metal_type()?.0
        } else {
            MetalType::Scalar(ScalarType::Void)
        };

        let body = self.parse_block(target)?;
        Ok(MetalKernel {
            name,
            is_kernel,
            target,
            abi,
            wave_size,
            features,
            refines,
            fast_math,
            domain,
            constant_time,
            machine,
            no_frame,
            vgpr_limit,
            sgpr_limit,
            lds_bytes,
            tmem_bytes: 0,
            params,
            ret_type,
            body,
        })
    }

    fn parse_sched(&mut self) -> Result<SchedMeta> {
        self.expect(&Tok::LParen)?;
        let mut sc = SchedMeta::default();
        while self.peek().tok != Tok::RParen {
            let key = self.expect_ident()?;
            self.expect(&Tok::Eq)?;
            match key.as_str() {
                "stall" => {
                    if let Tok::Int(v) = self.bump().tok {
                        sc.stall = v.clamp(0, 255) as u8;
                    }
                }
                "yield_hint" => sc.yield_hint = self.expect_ident()? == "true",
                "wr_bar" => {
                    if let Tok::Int(v) = self.bump().tok {
                        sc.wr_bar = Some(v.clamp(0, 255) as u8);
                    }
                }
                "rd_bar" => {
                    if let Tok::Int(v) = self.bump().tok {
                        sc.rd_bar = Some(v.clamp(0, 255) as u8);
                    }
                }
                "wait_mask" => {
                    if let Tok::Int(v) = self.bump().tok {
                        sc.wait_mask = v.clamp(0, 255) as u8;
                    }
                }
                "reuse" => {
                    self.expect(&Tok::LBracket)?;
                    while self.peek().tok != Tok::RBracket {
                        if let Tok::Ident(s) = self.bump().tok {
                            let idx = s.trim_start_matches("src").parse::<u8>().unwrap_or(0);
                            sc.reuse.push(idx);
                        }
                        if self.peek().tok == Tok::Comma {
                            self.bump();
                        }
                    }
                    self.expect(&Tok::RBracket)?;
                }
                other => return Err(self.err(format!("unknown sched field `{other}`"))),
            }
            if self.peek().tok == Tok::Comma {
                self.bump();
            }
        }
        self.expect(&Tok::RParen)?;
        Ok(sc)
    }

    fn parse_block(&mut self, target: TargetArch) -> Result<Vec<MetalNode>> {
        self.expect(&Tok::LBrace)?;
        let mut nodes = Vec::new();
        while self.peek().tok != Tok::RBrace && self.peek().tok != Tok::Eof {
            let mut sched = None;
            if let Tok::Ident(ref s) = self.peek().tok {
                if s == "sched" {
                    self.bump();
                    sched = Some(self.parse_sched()?);
                }
            }
            let stmt_nodes = self.parse_stmt(target, sched)?;
            nodes.extend(stmt_nodes);
        }
        self.expect(&Tok::RBrace)?;
        Ok(nodes)
    }

    fn parse_stmt(&mut self, target: TargetArch, sched: Option<SchedMeta>) -> Result<Vec<MetalNode>> {
        let kw = self.expect_ident()?;
        match kw.as_str() {
            "let" | "mut" => {
                // Either `let x: ty = expr;` or `let (val, tok) = load.global.async<T>(base, off);`
                let (val_name, tok_name) = if self.peek().tok == Tok::LParen {
                    self.bump();
                    let v = self.expect_ident()?;
                    self.expect(&Tok::Comma)?;
                    let t = self.expect_ident()?;
                    self.expect(&Tok::RParen)?;
                    (v, Some(t))
                } else {
                    (self.expect_ident()?, None)
                };
                let (mut ty_opt, mut cls_opt) = (None, None);
                if self.peek().tok == Tok::Colon {
                    self.bump();
                    let (t, c) = self.parse_metal_type()?;
                    ty_opt = Some(t);
                    cls_opt = c;
                }
                let pin = self.parse_pin()?;
                self.expect(&Tok::Eq)?;
                let (mut pre, mut node) = self.parse_rhs_expr(target, &val_name, tok_name)?;
                if ty_opt.is_some() {
                    node.ty = ty_opt;
                }
                if cls_opt.is_some() {
                    node.class = cls_opt;
                }
                node.pin = pin;
                if let Some(ref sc) = sched {
                    if let Some((_, ref mut tk)) = node.out_token {
                        match tk {
                            TokenKind::SbWr { bar } => {
                                if let Some(wb) = sc.wr_bar {
                                    *bar = wb;
                                }
                            }
                            TokenKind::SbRd { bar } => {
                                if let Some(rb) = sc.rd_bar {
                                    *bar = rb;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                node.sched = sched;
                self.expect(&Tok::Semi)?;
                pre.push(node);
                Ok(pre)
            }
            "await" => {
                self.expect(&Tok::LParen)?;
                let mut toks = Vec::new();
                while self.peek().tok != Tok::RParen {
                    toks.push(self.expect_ident()?);
                    if self.peek().tok == Tok::Comma {
                        self.bump();
                    }
                }
                self.expect(&Tok::RParen)?;
                self.expect(&Tok::Semi)?;
                let id = self.fresh_id("await");
                let mut n = MetalNode::new(id, MetalOp::Await { tokens: toks });
                n.sched = sched;
                Ok(vec![n])
            }
            "vzeroupper" => {
                self.expect(&Tok::LParen)?;
                self.expect(&Tok::RParen)?;
                self.expect(&Tok::Semi)?;
                Ok(vec![MetalNode::new(self.fresh_id("vzu"), MetalOp::VZeroUpper)])
            }
            "mask" => {
                self.expect(&Tok::LParen)?;
                let (mut pre, cond_id) = self.parse_cond(target)?;
                self.expect(&Tok::RParen)?;
                let body = self.parse_block(target)?;
                let else_body = if matches!(&self.peek().tok, Tok::Ident(s) if s == "else") {
                    self.bump();
                    self.parse_block(target)?
                } else {
                    Vec::new()
                };
                pre.push(MetalNode::new(
                    self.fresh_id("mask"),
                    MetalOp::Mask { cond: cond_id, body, else_body },
                ));
                Ok(pre)
            }
            "if" => {
                self.expect(&Tok::LParen)?;
                let (mut pre, cond_id) = self.parse_cond(target)?;
                self.expect(&Tok::RParen)?;
                let then_body = self.parse_block(target)?;
                let else_body = if matches!(&self.peek().tok, Tok::Ident(s) if s == "else") {
                    self.bump();
                    self.parse_block(target)?
                } else {
                    Vec::new()
                };
                pre.push(MetalNode::new(
                    self.fresh_id("if"),
                    MetalOp::If { cond: cond_id, then_body, else_body },
                ));
                Ok(pre)
            }
            "return" => {
                if self.peek().tok == Tok::Semi {
                    self.bump();
                    return Ok(vec![MetalNode::new(
                        self.fresh_id("ret"),
                        MetalOp::Return { value: None },
                    )]);
                }
                let val_id = self.fresh_id("retv");
                let (mut pre, node) = self.parse_rhs_expr(target, &val_id, None)?;
                self.expect(&Tok::Semi)?;
                let ret_ref = if matches!(node.op, MetalOp::VMov { ref val } if node.id == val_id) {
                    if let MetalOp::VMov { val } = node.op {
                        val
                    } else {
                        unreachable!()
                    }
                } else {
                    let id = node.id.clone();
                    pre.push(node);
                    id
                };
                pre.push(MetalNode::new(
                    self.fresh_id("ret"),
                    MetalOp::Return { value: Some(ret_ref) },
                ));
                Ok(pre)
            }
            other => Err(self.err(format!("unexpected statement keyword `{other}`"))),
        }
    }

    fn parse_cond(&mut self, target: TargetArch) -> Result<(Vec<MetalNode>, String)> {
        let lhs = self.expect_ident()?;
        if matches!(self.peek().tok, Tok::LAngle | Tok::RAngle) {
            let op = if self.bump().tok == Tok::LAngle {
                CmpOp::Lt
            } else {
                CmpOp::Gt
            };
            let rhs = self.expect_ident()?;
            let cid = self.fresh_id("cmp");
            let mut n = MetalNode::new(cid.clone(), MetalOp::Cmp { pred: op, lhs, rhs });
            n.ty = Some(MetalType::Scalar(ScalarType::Bool));
            n.class = Some(if target.is_gpu() { RegClass::Pred } else { RegClass::Flags });
            Ok((vec![n], cid))
        } else {
            Ok((Vec::new(), lhs))
        }
    }

    fn parse_arg_atom(&mut self, target: TargetArch, pre: &mut Vec<MetalNode>) -> Result<String> {
        match self.bump().tok {
            Tok::Ident(name) => {
                if self.peek().tok == Tok::LParen {
                    let id = self.fresh_id("tmp");
                    let (p2, node) = self.parse_call_rhs(target, &name, &id, None)?;
                    pre.extend(p2);
                    let out_id = node.id.clone();
                    pre.push(node);
                    Ok(out_id)
                } else {
                    Ok(name)
                }
            }
            Tok::Int(v) => {
                let id = self.fresh_id("ic");
                let mut n = MetalNode::new(id.clone(), MetalOp::IntConst { value: v });
                n.ty = Some(MetalType::Scalar(ScalarType::I64));
                n.class = Some(if target.is_gpu() { RegClass::Sgpr } else { RegClass::Gp });
                pre.push(n);
                Ok(id)
            }
            Tok::Float(v) => {
                let id = self.fresh_id("fc");
                let mut n = MetalNode::new(id.clone(), MetalOp::FloatConst { value: v });
                n.ty = Some(MetalType::Scalar(ScalarType::F64));
                n.class = Some(if target.is_gpu() { RegClass::Sgpr } else { RegClass::Xmm });
                pre.push(n);
                Ok(id)
            }
            other => Err(self.err(format!("expected argument atom, found {other:?}"))),
        }
    }

    fn parse_rhs_expr(
        &mut self,
        target: TargetArch,
        dst_id: &str,
        tok_name: Option<String>,
    ) -> Result<(Vec<MetalNode>, MetalNode)> {
        match self.bump().tok {
            Tok::Int(v) => Ok((
                Vec::new(),
                MetalNode::new(dst_id, MetalOp::IntConst { value: v }).with_ty(
                    MetalType::Scalar(ScalarType::I64),
                    if target.is_gpu() { RegClass::Sgpr } else { RegClass::Gp },
                ),
            )),
            Tok::Float(v) => Ok((
                Vec::new(),
                MetalNode::new(dst_id, MetalOp::FloatConst { value: v }).with_ty(
                    MetalType::Scalar(ScalarType::F64),
                    if target.is_gpu() { RegClass::Sgpr } else { RegClass::Xmm },
                ),
            )),
            Tok::Ident(name) => {
                if self.peek().tok == Tok::Dot || self.peek().tok == Tok::LAngle || self.peek().tok == Tok::LParen {
                    self.parse_call_rhs(target, &name, dst_id, tok_name)
                } else {
                    Ok((Vec::new(), MetalNode::new(dst_id, MetalOp::VMov { val: name })))
                }
            }
            other => Err(self.err(format!("unexpected expression start {other:?}"))),
        }
    }

    fn parse_call_rhs(
        &mut self,
        target: TargetArch,
        head: &str,
        dst_id: &str,
        tok_name: Option<String>,
    ) -> Result<(Vec<MetalNode>, MetalNode)> {
        let mut pre = Vec::new();

        // Handle dotted forms: `load.global.async<f64>(x, off)` and `store.global<f64>(y, off, val)`
        if head == "load" {
            self.expect(&Tok::Dot)?;
            let sp_s = self.expect_ident()?;
            let space = Self::parse_addr_space(&sp_s)
                .ok_or_else(|| self.err(format!("unknown load space `{sp_s}`")))?;
            self.expect(&Tok::Dot)?;
            let mode = self.expect_ident()?;
            let async_op = mode == "async";
            self.expect(&Tok::LAngle)?;
            let (ty, _) = self.parse_metal_type()?;
            self.expect(&Tok::RAngle)?;
            self.expect(&Tok::LParen)?;
            let base = self.parse_arg_atom(target, &mut pre)?;
            self.expect(&Tok::Comma)?;
            let off = self.parse_arg_atom(target, &mut pre)?;
            self.expect(&Tok::RParen)?;
            let mut n = MetalNode::new(
                dst_id,
                MetalOp::Load {
                    base,
                    byte_off: off,
                    space,
                    async_op,
                    order: MemOrder::Relaxed,
                    scope: MemScope::Device,
                    align_bytes: 1,
                    claim_conflict_free: false,
                },
            );
            n.ty = Some(ty);
            n.class = Some(if target.is_gpu() { RegClass::Vgpr } else { RegClass::Gp });
            if let Some(tn) = tok_name {
                let tk = match (target, space) {
                    (TargetArch::Gfx1151, AddrSpace::Lds) => TokenKind::Lds { seq: self.seq },
                    (TargetArch::Gfx1151, _) => TokenKind::Vm { seq: self.seq },
                    (TargetArch::Sm120 | TargetArch::Sm100a, _) => TokenKind::SbWr { bar: 0 },
                    _ => TokenKind::Vm { seq: self.seq },
                };
                n.out_token = Some((tn, tk));
            }
            return Ok((pre, n));
        }

        if head == "store" {
            self.expect(&Tok::Dot)?;
            let sp_s = self.expect_ident()?;
            let space = Self::parse_addr_space(&sp_s)
                .ok_or_else(|| self.err(format!("unknown store space `{sp_s}`")))?;
            self.expect(&Tok::LAngle)?;
            let (_ty, _) = self.parse_metal_type()?;
            self.expect(&Tok::RAngle)?;
            self.expect(&Tok::LParen)?;
            let base = self.parse_arg_atom(target, &mut pre)?;
            self.expect(&Tok::Comma)?;
            let off = self.parse_arg_atom(target, &mut pre)?;
            self.expect(&Tok::Comma)?;
            let val = self.parse_arg_atom(target, &mut pre)?;
            self.expect(&Tok::RParen)?;
            let mut n = MetalNode::new(
                self.fresh_id("st"),
                MetalOp::Store {
                    base,
                    byte_off: off,
                    val,
                    space,
                    order: MemOrder::Relaxed,
                    scope: MemScope::Device,
                    align_bytes: 1,
                    lane_injective: true,
                },
            );
            if target == TargetArch::Gfx1151 && matches!(space, AddrSpace::Global | AddrSpace::Flat) {
                n.out_token = Some((dst_id.to_string(), TokenKind::Vs { seq: self.seq }));
            } else {
                n.out_token = Some((dst_id.to_string(), TokenKind::SbRd { bar: 0 }));
            }
            return Ok((pre, n));
        }

        // Optional `<T>` generic type arg (e.g. `fma<f64>(...)`, `index<f64>(i)`)
        let mut generic_ty: Option<MetalType> = None;
        if self.peek().tok == Tok::LAngle {
            self.bump();
            generic_ty = Some(self.parse_metal_type()?.0);
            self.expect(&Tok::RAngle)?;
        }
        self.expect(&Tok::LParen)?;
        let mut args = Vec::new();
        while self.peek().tok != Tok::RParen {
            args.push(self.parse_arg_atom(target, &mut pre)?);
            if self.peek().tok == Tok::Comma {
                self.bump();
            }
        }
        self.expect(&Tok::RParen)?;

        let op = match head {
            "sar" if args.len() == 2 => {
                let sh = pop_const_u8(&mut pre, &args[1]).unwrap_or(1);
                MetalOp::Sar { val: args[0].clone(), shift: sh }
            }
            "shl" if args.len() == 2 => {
                let sh = pop_const_u8(&mut pre, &args[1]).unwrap_or(1);
                MetalOp::Shl { val: args[0].clone(), shift: sh }
            }
            "shr" if args.len() == 2 => {
                let sh = pop_const_u8(&mut pre, &args[1]).unwrap_or(1);
                MetalOp::Shr { val: args[0].clone(), shift: sh }
            }
            "lea_affine" if args.len() == 3 => {
                let add = pop_const_i64(&mut pre, &args[2]).unwrap_or(0);
                let mul = pop_const_i64(&mut pre, &args[1]).unwrap_or(1);
                MetalOp::LeaAffine {
                    base: args[0].clone(),
                    mul,
                    add,
                }
            }
            "test_zero" if args.len() == 2 => MetalOp::Cmp {
                pred: CmpOp::TestZero,
                lhs: args[0].clone(),
                rhs: args[1].clone(),
            },
            "select" if args.len() == 3 => MetalOp::Select {
                cond: args[0].clone(),
                then_val: args[1].clone(),
                else_val: args[2].clone(),
            },
            "fma" if args.len() == 3 => MetalOp::Fma {
                a: args[0].clone(),
                b: args[1].clone(),
                c: args[2].clone(),
            },
            "index" if args.len() == 1 => {
                let elem = match generic_ty {
                    Some(MetalType::Scalar(s)) => s,
                    _ => ScalarType::F64,
                };
                MetalOp::IndexBytes { idx: args[0].clone(), elem }
            }
            "gid_x" => MetalOp::GidX,
            "add" if args.len() == 2 => MetalOp::Add { lhs: args[0].clone(), rhs: args[1].clone() },
            "sub" if args.len() == 2 => MetalOp::Sub { lhs: args[0].clone(), rhs: args[1].clone() },
            "mul" if args.len() == 2 => MetalOp::Mul { lhs: args[0].clone(), rhs: args[1].clone() },
            "declassify" if args.len() == 1 => MetalOp::Declassify { val: args[0].clone() },
            "readfirstlane" if args.len() == 1 => MetalOp::ReadFirstLane { val: args[0].clone() },
            "warp_reduce_sum" if args.len() == 1 => MetalOp::WarpReduce {
                kind: ReduceKind::Sum,
                val: args[0].clone(),
            },
            "warp_reduce_max" if args.len() == 1 => MetalOp::WarpReduce {
                kind: ReduceKind::Max,
                val: args[0].clone(),
            },
            "rsqrt" if args.len() == 1 => MetalOp::Rsqrt { val: args[0].clone() },
            "sqrt" if args.len() == 1 => MetalOp::Sqrt { val: args[0].clone() },
            "exp2" if args.len() == 1 => MetalOp::Exp2 { val: args[0].clone() },
            "int_to_float" if args.len() == 1 => MetalOp::IntToFloat { val: args[0].clone() },
            "float_to_int" if args.len() == 1 => MetalOp::FloatToInt { val: args[0].clone() },
            "float_to_float" if args.len() == 1 => MetalOp::FloatToFloat { val: args[0].clone() },
            "floor" if args.len() == 1 => MetalOp::Round { mode: crate::ir::RoundMode::Floor, val: args[0].clone() },
            "ceil" if args.len() == 1 => MetalOp::Round { mode: crate::ir::RoundMode::Ceil, val: args[0].clone() },
            "trunc" if args.len() == 1 => MetalOp::Round { mode: crate::ir::RoundMode::Trunc, val: args[0].clone() },
            "round_nearest" if args.len() == 1 => MetalOp::Round { mode: crate::ir::RoundMode::Nearest, val: args[0].clone() },
            "fabs" if args.len() == 1 => MetalOp::Abs { val: args[0].clone() },
            "sext" if args.len() == 1 => MetalOp::SignExtend { val: args[0].clone() },
            _ => MetalOp::Call { callee: head.to_string(), args },
        };

        let mut node = MetalNode::new(dst_id, op);
        if let Some(gt) = generic_ty {
            if !matches!(node.op, MetalOp::IndexBytes { .. }) {
                node.ty = Some(gt);
            } else {
                node.ty = Some(MetalType::Scalar(ScalarType::U64));
            }
        }
        Ok((pre, node))
    }
}

fn pop_const_i64(nodes: &mut Vec<MetalNode>, id: &str) -> Option<i64> {
    if let Some(pos) = nodes.iter().rposition(|n| n.id == id) {
        if let MetalOp::IntConst { value } = nodes[pos].op {
            nodes.remove(pos);
            return Some(value);
        }
    }
    None
}

fn pop_const_u8(nodes: &mut Vec<MetalNode>, id: &str) -> Option<u8> {
    pop_const_i64(nodes, id).and_then(|v| u8::try_from(v).ok())
}

/// Parse one or more `@metal(...) fn|kernel` declarations into a canonical `MetalModule`.
pub fn parse_metal_source(module_name: &str, src: &str) -> Result<MetalModule> {
    let toks = tokenize(src)?;
    let mut p = Parser { toks, pos: 0, seq: 0 };
    let mut m = MetalModule::new(module_name);
    while p.peek().tok != Tok::Eof {
        m.kernels.push(p.parse_kernel()?);
    }
    Ok(m)
}
