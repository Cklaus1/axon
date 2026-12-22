//! Tier 3: SQL / Vectorized DataFrame Query Frontend -> Tight Native Loops in Axon PolyIR.
//!
//! Compiles SQL analytics queries and DataFrame pipelines directly into tight, zero-allocation
//! columnar scan loops in `PolyModule` (compilable via zero-LLVM `native_x86_64`, LLVM SIMD,
//! or GPU backends):
//! - SQL syntax: `SELECT SUM(x * y + 1.0) FROM tbl WHERE x > 10.0 AND y <= 100.0`
//!   Supports `SUM(expr)`, `COUNT(*)`, `COUNT(expr)`, `MIN(expr)`, `MAX(expr)`, `AVG(expr)`,
//!   arbitrary arithmetic (`+`, `-`, `*`, `/`), comparisons (`=`, `!=`, `<`, `<=`, `>`, `>=`),
//!   boolean predicates (`AND`, `OR`, `NOT`), and multiple queries separated by `;` (named via
//!   optional `-- @name <fn_name>` header comment or `sql_query_<idx>`).
//! - DataFrame pipeline syntax: `df.filter(x > 10.0 && y <= 100.0).map(x * y + 1.0).sum()`
//!   (supports `.filter(...)`, `.map(...)`, `.sum()`, `.count()`, `.min()`, `.max()`, `.avg()`).
//!
//! Generated C-ABI function signature:
//!   `fn <query_name>(col0: *const f64, col1: *const f64, ..., n: i64) -> f64`
//!   where column parameters are ordered alphabetically by referenced column name so callers
//!   (and `NativeJitModule`) have a 100% deterministic ABI!

use std::collections::BTreeSet;

use crate::error::{PolyglotError, Result};
use crate::ir::{BinOp, Expr, Param, PolyFunction, PolyModule, PolyType, SourceLang, Stmt, UnaryOp};

fn sql_err(msg: impl Into<String>) -> PolyglotError {
    PolyglotError::ParseError {
        lang: "sql".into(),
        line: 0,
        col: 0,
        msg: msg.into(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SqlAggKind {
    Sum,
    Count,
    Min,
    Max,
    Avg,
}

#[derive(Debug, Clone)]
pub struct ParsedSqlQuery {
    pub fn_name: String,
    pub agg: SqlAggKind,
    pub columns: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
enum STok {
    Ident(String),
    Num(f64),
    LParen,
    RParen,
    Plus,
    Minus,
    Star,
    Slash,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
    Not,
}

fn tokenize_sql_expr(s: &str) -> Result<Vec<STok>> {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    let mut out = Vec::new();
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b.is_ascii_digit() || (b == b'.' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit()) {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                i += 1;
            }
            let v: f64 = s[start..i]
                .parse()
                .map_err(|e| sql_err(format!("bad number '{}': {e}", &s[start..i])))?;
            out.push(STok::Num(v));
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let word = &s[start..i];
            match word.to_ascii_uppercase().as_str() {
                "AND" => out.push(STok::And),
                "OR" => out.push(STok::Or),
                "NOT" => out.push(STok::Not),
                _ => out.push(STok::Ident(word.to_string())),
            }
            continue;
        }
        let two = if i + 1 < bytes.len() { &s[i..i + 2] } else { "" };
        match two {
            "<=" => { out.push(STok::Le); i += 2; continue; }
            ">=" => { out.push(STok::Ge); i += 2; continue; }
            "!=" | "<>" => { out.push(STok::Ne); i += 2; continue; }
            "==" => { out.push(STok::Eq); i += 2; continue; }
            "&&" => { out.push(STok::And); i += 2; continue; }
            "||" => { out.push(STok::Or); i += 2; continue; }
            _ => {}
        }
        match b {
            b'(' => out.push(STok::LParen),
            b')' => out.push(STok::RParen),
            b'+' => out.push(STok::Plus),
            b'-' => out.push(STok::Minus),
            b'*' => out.push(STok::Star),
            b'/' => out.push(STok::Slash),
            b'=' => out.push(STok::Eq),
            b'<' => out.push(STok::Lt),
            b'>' => out.push(STok::Gt),
            b'!' => out.push(STok::Not),
            other => return Err(sql_err(format!("unexpected SQL token '{}'", other as char))),
        }
        i += 1;
    }
    Ok(out)
}

struct SqlExprParser {
    toks: Vec<STok>,
    pos: usize,
    cols: BTreeSet<String>,
}

impl SqlExprParser {
    fn new(toks: Vec<STok>) -> Self {
        Self {
            toks,
            pos: 0,
            cols: BTreeSet::new(),
        }
    }

    fn peek(&self) -> Option<&STok> {
        self.toks.get(self.pos)
    }

    fn bump(&mut self) -> Option<STok> {
        if self.pos < self.toks.len() {
            let t = self.toks[self.pos].clone();
            self.pos += 1;
            Some(t)
        } else {
            None
        }
    }

    fn parse_or(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_and()?;
        while matches!(self.peek(), Some(STok::Or)) {
            self.bump();
            let rhs = self.parse_and()?;
            lhs = Expr::bin(BinOp::Or, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_cmp()?;
        while matches!(self.peek(), Some(STok::And)) {
            self.bump();
            let rhs = self.parse_cmp()?;
            lhs = Expr::bin(BinOp::And, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_cmp(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_add()?;
        while let Some(op) = match self.peek() {
            Some(STok::Eq) => Some(BinOp::Eq),
            Some(STok::Ne) => Some(BinOp::Ne),
            Some(STok::Lt) => Some(BinOp::Lt),
            Some(STok::Le) => Some(BinOp::Le),
            Some(STok::Gt) => Some(BinOp::Gt),
            Some(STok::Ge) => Some(BinOp::Ge),
            _ => None,
        } {
            self.bump();
            let rhs = self.parse_add()?;
            lhs = Expr::bin(op, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_mul()?;
        while let Some(op) = match self.peek() {
            Some(STok::Plus) => Some(BinOp::Add),
            Some(STok::Minus) => Some(BinOp::Sub),
            _ => None,
        } {
            self.bump();
            let rhs = self.parse_mul()?;
            lhs = Expr::bin(op, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_unary()?;
        while let Some(op) = match self.peek() {
            Some(STok::Star) => Some(BinOp::Mul),
            Some(STok::Slash) => Some(BinOp::Div),
            _ => None,
        } {
            self.bump();
            let rhs = self.parse_unary()?;
            lhs = Expr::bin(op, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr> {
        match self.peek() {
            Some(STok::Minus) => {
                self.bump();
                Ok(Expr::unary(UnaryOp::Neg, self.parse_unary()?))
            }
            Some(STok::Not) => {
                self.bump();
                Ok(Expr::unary(UnaryOp::Not, self.parse_unary()?))
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> Result<Expr> {
        match self.bump() {
            Some(STok::Num(v)) => Ok(Expr::float(v)),
            Some(STok::Ident(col)) => {
                self.cols.insert(col.clone());
                Ok(Expr::Index {
                    base: Box::new(Expr::var(col)),
                    index: Box::new(Expr::var("__row")),
                })
            }
            Some(STok::LParen) => {
                let e = self.parse_or()?;
                if !matches!(self.bump(), Some(STok::RParen)) {
                    return Err(sql_err("missing closing ')' in SQL expression"));
                }
                Ok(e)
            }
            other => Err(sql_err(format!("unexpected token in SQL expression: {other:?}"))),
        }
    }
}

fn parse_agg_call(select_expr: &str) -> Result<(SqlAggKind, String)> {
    let s = select_expr.trim();
    let lp = s
        .find('(')
        .ok_or_else(|| sql_err(format!("expected aggregate SUM/COUNT/MIN/MAX/AVG(...), got '{s}'")))?;
    let rp = s
        .rfind(')')
        .ok_or_else(|| sql_err(format!("missing ')' in aggregate '{s}'")))?;
    let fn_name = s[..lp].trim().to_ascii_uppercase();
    let inner = s[lp + 1..rp].trim().to_string();
    let agg = match fn_name.as_str() {
        "SUM" => SqlAggKind::Sum,
        "COUNT" => SqlAggKind::Count,
        "MIN" => SqlAggKind::Min,
        "MAX" => SqlAggKind::Max,
        "AVG" => SqlAggKind::Avg,
        other => return Err(sql_err(format!("unsupported SQL aggregate '{other}'"))),
    };
    Ok((agg, inner))
}

fn parse_dataframe_pipeline(src: &str) -> Result<(SqlAggKind, String, Option<String>)> {
    let mut filter_expr: Option<String> = None;
    let mut map_expr = "*".to_string();
    let mut agg = SqlAggKind::Sum;
    let mut cur = src.trim();
    if let Some(dot) = cur.find('.') {
        cur = &cur[dot + 1..];
    }
    // Walk chained `.op(args)` segments
    let bytes = cur.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b'.') {
            i += 1;
        }
        let name_start = i;
        while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
            i += 1;
        }
        let method = cur[name_start..i].to_ascii_lowercase();
        if i >= bytes.len() || bytes[i] != b'(' {
            break;
        }
        let arg_start = i + 1;
        let mut depth = 1usize;
        i += 1;
        while i < bytes.len() && depth > 0 {
            if bytes[i] == b'(' {
                depth += 1;
            } else if bytes[i] == b')' {
                depth -= 1;
            }
            i += 1;
        }
        let arg = cur[arg_start..i - 1].trim().to_string();
        match method.as_str() {
            "filter" => filter_expr = Some(arg),
            "map" | "select" => map_expr = arg,
            "sum" => {
                agg = SqlAggKind::Sum;
                if !arg.is_empty() { map_expr = arg; }
            }
            "count" => agg = SqlAggKind::Count,
            "min" => {
                agg = SqlAggKind::Min;
                if !arg.is_empty() { map_expr = arg; }
            }
            "max" => {
                agg = SqlAggKind::Max;
                if !arg.is_empty() { map_expr = arg; }
            }
            "avg" | "mean" => {
                agg = SqlAggKind::Avg;
                if !arg.is_empty() { map_expr = arg; }
            }
            other => return Err(sql_err(format!("unsupported DataFrame stage '.{other}()'"))),
        }
    }
    Ok((agg, map_expr, filter_expr))
}

fn compile_single_query(fn_name: &str, raw_query: &str) -> Result<(PolyFunction, ParsedSqlQuery)> {
    let trimmed = raw_query.trim();
    let (agg, val_str, where_str) = if trimmed.to_ascii_uppercase().starts_with("SELECT ") {
        let up = trimmed.to_ascii_uppercase();
        let from_pos = up
            .find(" FROM ")
            .ok_or_else(|| sql_err("SQL query missing FROM clause"))?;
        let select_part = trimmed[7..from_pos].trim();
        let after_from = &trimmed[from_pos + 6..];
        let after_up = after_from.to_ascii_uppercase();
        let where_clause = after_up
            .find(" WHERE ")
            .map(|wp| after_from[wp + 7..].trim().to_string());
        let (agg, inner) = parse_agg_call(select_part)?;
        (agg, inner, where_clause)
    } else {
        parse_dataframe_pipeline(trimmed)?
    };

    let mut all_cols = BTreeSet::new();
    let val_expr = if agg == SqlAggKind::Count && (val_str == "*" || val_str.is_empty()) {
        Expr::float(1.0)
    } else {
        let mut p = SqlExprParser::new(tokenize_sql_expr(&val_str)?);
        let e = p.parse_or()?;
        all_cols.extend(p.cols);
        e
    };
    let pred_expr = if let Some(ref w) = where_str {
        let mut p = SqlExprParser::new(tokenize_sql_expr(w)?);
        let e = p.parse_or()?;
        all_cols.extend(p.cols);
        Some(e)
    } else {
        None
    };

    let columns: Vec<String> = all_cols.into_iter().collect();
    let mut params: Vec<Param> = columns
        .iter()
        .map(|c| Param::new(c.clone(), PolyType::PtrF64))
        .collect();
    params.push(Param::new("n", PolyType::I64));

    let mut body = Vec::new();
    let init_acc = match agg {
        SqlAggKind::Sum | SqlAggKind::Count | SqlAggKind::Avg => Expr::float(0.0),
        SqlAggKind::Min => Expr::float(1.0e300),
        SqlAggKind::Max => Expr::float(-1.0e300),
    };
    body.push(Stmt::VarDecl {
        name: "__acc".into(),
        ty: Some(PolyType::F64),
        init: init_acc,
    });
    if matches!(agg, SqlAggKind::Avg | SqlAggKind::Min | SqlAggKind::Max) {
        body.push(Stmt::VarDecl {
            name: "__cnt".into(),
            ty: Some(PolyType::F64),
            init: Expr::float(0.0),
        });
    }

    let update_stmts: Vec<Stmt> = match agg {
        SqlAggKind::Sum => vec![Stmt::Assign {
            name: "__acc".into(),
            value: Expr::bin(BinOp::Add, Expr::var("__acc"), val_expr),
        }],
        SqlAggKind::Count => vec![Stmt::Assign {
            name: "__acc".into(),
            value: Expr::bin(BinOp::Add, Expr::var("__acc"), Expr::float(1.0)),
        }],
        SqlAggKind::Avg => vec![
            Stmt::Assign {
                name: "__acc".into(),
                value: Expr::bin(BinOp::Add, Expr::var("__acc"), val_expr),
            },
            Stmt::Assign {
                name: "__cnt".into(),
                value: Expr::bin(BinOp::Add, Expr::var("__cnt"), Expr::float(1.0)),
            },
        ],
        SqlAggKind::Min => vec![
            Stmt::VarDecl {
                name: "__v".into(),
                ty: Some(PolyType::F64),
                init: val_expr,
            },
            Stmt::If {
                cond: Expr::bin(BinOp::Lt, Expr::var("__v"), Expr::var("__acc")),
                then_body: vec![Stmt::Assign {
                    name: "__acc".into(),
                    value: Expr::var("__v"),
                }],
                else_body: vec![],
            },
            Stmt::Assign {
                name: "__cnt".into(),
                value: Expr::bin(BinOp::Add, Expr::var("__cnt"), Expr::float(1.0)),
            },
        ],
        SqlAggKind::Max => vec![
            Stmt::VarDecl {
                name: "__v".into(),
                ty: Some(PolyType::F64),
                init: val_expr,
            },
            Stmt::If {
                cond: Expr::bin(BinOp::Gt, Expr::var("__v"), Expr::var("__acc")),
                then_body: vec![Stmt::Assign {
                    name: "__acc".into(),
                    value: Expr::var("__v"),
                }],
                else_body: vec![],
            },
            Stmt::Assign {
                name: "__cnt".into(),
                value: Expr::bin(BinOp::Add, Expr::var("__cnt"), Expr::float(1.0)),
            },
        ],
    };

    let loop_body = if let Some(pred) = pred_expr {
        vec![Stmt::If {
            cond: pred,
            then_body: update_stmts,
            else_body: vec![],
        }]
    } else {
        update_stmts
    };

    body.push(Stmt::ForRange {
        var: "__row".into(),
        start: Expr::int(0),
        end: Expr::var("n"),
        step: Some(Expr::int(1)),
        body: loop_body,
    });

    match agg {
        SqlAggKind::Avg => {
            body.push(Stmt::If {
                cond: Expr::bin(BinOp::Gt, Expr::var("__cnt"), Expr::float(0.0)),
                then_body: vec![Stmt::Return {
                    value: Some(Expr::bin(BinOp::Div, Expr::var("__acc"), Expr::var("__cnt"))),
                }],
                else_body: vec![Stmt::Return {
                    value: Some(Expr::float(0.0)),
                }],
            });
        }
        SqlAggKind::Min | SqlAggKind::Max => {
            body.push(Stmt::If {
                cond: Expr::bin(BinOp::Gt, Expr::var("__cnt"), Expr::float(0.0)),
                then_body: vec![Stmt::Return {
                    value: Some(Expr::var("__acc")),
                }],
                else_body: vec![Stmt::Return {
                    value: Some(Expr::float(0.0)),
                }],
            });
        }
        _ => {
            body.push(Stmt::Return {
                value: Some(Expr::var("__acc")),
            });
        }
    }

    let func = PolyFunction {
        name: fn_name.to_string(),
        source_lang: SourceLang::PolyIr,
        params,
        ret_type: PolyType::F64,
        noalias: true,
        pure: false,
        fast_math: true,
        gpu_kernel: false,
        body,
    };
    let meta = ParsedSqlQuery {
        fn_name: fn_name.to_string(),
        agg,
        columns,
    };
    Ok((func, meta))
}

/// Parse one or more SQL queries or DataFrame pipelines (separated by `;`) into a vectorized
/// native `PolyModule`. Optional `-- @name <fn_name>` comment sets the exported function name.
pub fn parse_sql_to_poly_module(module_name: &str, source: &str) -> Result<PolyModule> {
    let mut module = PolyModule::new(module_name);
    let mut pending_name: Option<String> = None;
    let mut buf = String::new();
    let mut q_idx = 0usize;

    let flush = |buf: &mut String,
                 pending_name: &mut Option<String>,
                 q_idx: &mut usize,
                 module: &mut PolyModule|
     -> Result<()> {
        let q = buf.trim().to_string();
        buf.clear();
        if q.is_empty() {
            return Ok(());
        }
        let fname = pending_name
            .take()
            .unwrap_or_else(|| format!("sql_query_{}", *q_idx));
        *q_idx += 1;
        let (f, _) = compile_single_query(&fname, &q)?;
        module.functions.push(f);
        Ok(())
    };

    for line in source.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(comment) = trimmed.strip_prefix("--") {
            if let Some(name) = comment.trim().strip_prefix("@name ") {
                pending_name = Some(name.trim().to_string());
            }
            continue;
        }
        for part in trimmed.split_inclusive(';') {
            if let Some(before_semi) = part.strip_suffix(';') {
                buf.push(' ');
                buf.push_str(before_semi);
                flush(&mut buf, &mut pending_name, &mut q_idx, &mut module)?;
            } else {
                buf.push(' ');
                buf.push_str(part);
            }
        }
    }
    flush(&mut buf, &mut pending_name, &mut q_idx, &mut module)?;

    if module.functions.is_empty() {
        return Err(sql_err("no SQL or DataFrame queries found"));
    }
    Ok(module)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_x86_64::{compile_module_to_x86_64, NativeJitModule};

    #[test]
    fn test_sql_and_dataframe_vectorized_queries_native_x86_64_exact() {
        let sql = r#"
-- @name revenue_filtered
SELECT SUM(price * qty + 1.0) FROM orders WHERE price > 10.0 AND qty <= 5.0;

-- @name avg_price_filtered
SELECT AVG(price) FROM orders WHERE qty >= 2.0;

-- @name df_max_margin
df.filter(price > 5.0).map(price * qty).max();
"#;
        let m = parse_sql_to_poly_module("analytics", sql).expect("parse_sql_to_poly_module");
        let art = compile_module_to_x86_64(&m).expect("compile_module_to_x86_64");
        let jit = NativeJitModule::from_artifact(&art).expect("NativeJitModule");

        let prices = [4.0f64, 12.0, 25.0, 8.0, 15.0, 30.0];
        let qtys = [3.0f64, 2.0, 6.0, 4.0, 5.0, 1.0];
        let n = prices.len() as i64;

        // Params sorted alphabetically: (price, qty, n)
        let rev: extern "C" fn(*const f64, *const f64, i64) -> f64 =
            unsafe { jit.get_fn("revenue_filtered").expect("revenue_filtered") };
        let got_rev = rev(prices.as_ptr(), qtys.as_ptr(), n);
        let want_rev: f64 = prices
            .iter()
            .zip(qtys.iter())
            .filter(|(&p, &q)| p > 10.0 && q <= 5.0)
            .map(|(&p, &q)| p * q + 1.0)
            .sum();
        assert!((got_rev - want_rev).abs() < 1e-12, "rev got={got_rev} want={want_rev}");

        let avg: extern "C" fn(*const f64, *const f64, i64) -> f64 =
            unsafe { jit.get_fn("avg_price_filtered").expect("avg_price_filtered") };
        let got_avg = avg(prices.as_ptr(), qtys.as_ptr(), n);
        let filt: Vec<f64> = prices
            .iter()
            .zip(qtys.iter())
            .filter(|(_, &q)| q >= 2.0)
            .map(|(&p, _)| p)
            .collect();
        let want_avg = filt.iter().sum::<f64>() / (filt.len() as f64);
        assert!((got_avg - want_avg).abs() < 1e-12, "avg got={got_avg} want={want_avg}");

        let maxm: extern "C" fn(*const f64, *const f64, i64) -> f64 =
            unsafe { jit.get_fn("df_max_margin").expect("df_max_margin") };
        let got_max = maxm(prices.as_ptr(), qtys.as_ptr(), n);
        let want_max = prices
            .iter()
            .zip(qtys.iter())
            .filter(|(&p, _)| p > 5.0)
            .map(|(&p, &q)| p * q)
            .fold(f64::NEG_INFINITY, f64::max);
        assert!((got_max - want_max).abs() < 1e-12, "max got={got_max} want={want_max}");
    }
}
