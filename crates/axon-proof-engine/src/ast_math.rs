//! Mathematical expression & conjecture AST, dual surface parser (Axon `@proof` + Lean 4),
//! polynomial lowering, and fast numeric evaluator.

use axon_proof_kernel::{BigRat, Monomial, Poly};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum VarDomain {
    Nat,
    Int,
    Real,
    NonNegReal,
    PosReal,
    BitVec64,
    UnitInterval, // [0, 1] (probabilities, calibration, attention weights)
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MathExpr {
    IntLit(i64),
    RatLit(i64, i64),
    Var(String),
    Neg(Box<MathExpr>),
    Add(Box<MathExpr>, Box<MathExpr>),
    Sub(Box<MathExpr>, Box<MathExpr>),
    Mul(Box<MathExpr>, Box<MathExpr>),
    Div(Box<MathExpr>, Box<MathExpr>),
    Mod(Box<MathExpr>, Box<MathExpr>),
    Pow(Box<MathExpr>, u32),
    Abs(Box<MathExpr>),
    Sqrt(Box<MathExpr>),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MathPred {
    True,
    False,
    Eq(MathExpr, MathExpr),
    Ne(MathExpr, MathExpr),
    Le(MathExpr, MathExpr),
    Lt(MathExpr, MathExpr),
    Ge(MathExpr, MathExpr),
    Gt(MathExpr, MathExpr),
    And(Box<MathPred>, Box<MathPred>),
    Or(Box<MathPred>, Box<MathPred>),
    Not(Box<MathPred>),
    Implies(Box<MathPred>, Box<MathPred>),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Conjecture {
    pub name: String,
    pub domain: String,
    pub vars: Vec<(String, VarDomain)>,
    pub hypotheses: Vec<MathPred>,
    pub goal: MathPred,
    pub description: String,
}

impl MathExpr {
    pub fn lit(n: i64) -> Self {
        Self::IntLit(n)
    }
    pub fn var(s: impl Into<String>) -> Self {
        Self::Var(s.into())
    }
    pub fn add(a: Self, b: Self) -> Self {
        Self::Add(Box::new(a), Box::new(b))
    }
    pub fn sub(a: Self, b: Self) -> Self {
        Self::Sub(Box::new(a), Box::new(b))
    }
    pub fn mul(a: Self, b: Self) -> Self {
        Self::Mul(Box::new(a), Box::new(b))
    }
    pub fn div(a: Self, b: Self) -> Self {
        Self::Div(Box::new(a), Box::new(b))
    }
    pub fn pow(a: Self, e: u32) -> Self {
        Self::Pow(Box::new(a), e)
    }
    pub fn neg(a: Self) -> Self {
        Self::Neg(Box::new(a))
    }

    /// Collect all variable names referenced in `self`.
    pub fn vars(&self, out: &mut Vec<String>) {
        match self {
            MathExpr::Var(v) => {
                if !out.contains(v) {
                    out.push(v.clone());
                }
            }
            MathExpr::Neg(a) | MathExpr::Abs(a) | MathExpr::Sqrt(a) | MathExpr::Pow(a, _) => {
                a.vars(out);
            }
            MathExpr::Add(a, b)
            | MathExpr::Sub(a, b)
            | MathExpr::Mul(a, b)
            | MathExpr::Div(a, b)
            | MathExpr::Mod(a, b) => {
                a.vars(out);
                b.vars(out);
            }
            MathExpr::IntLit(_) | MathExpr::RatLit(_, _) => {}
        }
    }

    /// Lower polynomial expression into exact `axon_proof_kernel::Poly` given variable index map.
    pub fn to_poly(&self, var_idx: &BTreeMap<String, u16>) -> Option<Poly> {
        match self {
            MathExpr::IntLit(n) => Some(Poly::from_i64(*n)),
            MathExpr::RatLit(n, d) => BigRat::from_frac(*n, *d).ok().map(Poly::constant),
            MathExpr::Var(v) => var_idx.get(v).map(|&i| Poly::var(i)),
            MathExpr::Neg(a) => a.to_poly(var_idx).map(|p| p.scale(&BigRat::from_i64(-1))),
            MathExpr::Add(a, b) => Some(a.to_poly(var_idx)?.add(&b.to_poly(var_idx)?)),
            MathExpr::Sub(a, b) => Some(a.to_poly(var_idx)?.sub(&b.to_poly(var_idx)?)),
            MathExpr::Mul(a, b) => Some(a.to_poly(var_idx)?.mul(&b.to_poly(var_idx)?)),
            MathExpr::Div(a, b) => {
                let pa = a.to_poly(var_idx)?;
                let pb = b.to_poly(var_idx)?;
                // Constant denominator division is polynomial!
                if pb.terms.len() == 1 {
                    if let Some(c) = pb.terms.get(&Monomial::one()) {
                        let inv = (BigRat::one() / c.clone()).ok()?;
                        return Some(pa.scale(&inv));
                    }
                }
                None
            }
            MathExpr::Pow(a, e) => {
                let base = a.to_poly(var_idx)?;
                let mut acc = Poly::from_i64(1);
                for _ in 0..*e {
                    acc = acc.mul(&base);
                }
                Some(acc)
            }
            MathExpr::Mod(_, _) | MathExpr::Abs(_) | MathExpr::Sqrt(_) => None,
        }
    }

    /// Fast floating-point evaluation for `O1` falsifier.
    pub fn eval_f64(&self, env: &BTreeMap<String, f64>) -> Option<f64> {
        let v = match self {
            MathExpr::IntLit(n) => *n as f64,
            MathExpr::RatLit(n, d) => {
                if *d == 0 {
                    return None;
                }
                (*n as f64) / (*d as f64)
            }
            MathExpr::Var(name) => *env.get(name)?,
            MathExpr::Neg(a) => -a.eval_f64(env)?,
            MathExpr::Add(a, b) => a.eval_f64(env)? + b.eval_f64(env)?,
            MathExpr::Sub(a, b) => a.eval_f64(env)? - b.eval_f64(env)?,
            MathExpr::Mul(a, b) => a.eval_f64(env)? * b.eval_f64(env)?,
            MathExpr::Div(a, b) => {
                let d = b.eval_f64(env)?;
                if d.abs() < 1e-15 {
                    return None;
                }
                a.eval_f64(env)? / d
            }
            MathExpr::Mod(a, b) => {
                let d = b.eval_f64(env)?;
                if d.abs() < 1e-15 {
                    return None;
                }
                a.eval_f64(env)? % d
            }
            MathExpr::Pow(a, e) => a.eval_f64(env)?.powi(*e as i32),
            MathExpr::Abs(a) => a.eval_f64(env)?.abs(),
            MathExpr::Sqrt(a) => {
                let x = a.eval_f64(env)?;
                if x < -1e-12 {
                    return None;
                }
                x.max(0.0).sqrt()
            }
        };
        if v.is_finite() { Some(v) } else { None }
    }

    /// Exact `BigRat` evaluation (for `norm_num` and confirmed exact counterexamples).
    pub fn eval_exact(&self, env: &BTreeMap<String, BigRat>) -> Option<BigRat> {
        match self {
            MathExpr::IntLit(n) => Some(BigRat::from_i64(*n)),
            MathExpr::RatLit(n, d) => BigRat::from_frac(*n, *d).ok(),
            MathExpr::Var(name) => env.get(name).cloned(),
            MathExpr::Neg(a) => Some(-a.eval_exact(env)?),
            MathExpr::Add(a, b) => Some(a.eval_exact(env)? + b.eval_exact(env)?),
            MathExpr::Sub(a, b) => Some(a.eval_exact(env)? - b.eval_exact(env)?),
            MathExpr::Mul(a, b) => Some(a.eval_exact(env)? * b.eval_exact(env)?),
            MathExpr::Div(a, b) => (a.eval_exact(env)? / b.eval_exact(env)?).ok(),
            MathExpr::Pow(a, e) => {
                let base = a.eval_exact(env)?;
                let mut acc = BigRat::one();
                for _ in 0..*e {
                    acc = acc * base.clone();
                }
                Some(acc)
            }
            MathExpr::Abs(a) => {
                let x = a.eval_exact(env)?;
                Some(if x.is_neg() { -x } else { x })
            }
            MathExpr::Mod(_, _) | MathExpr::Sqrt(_) => None,
        }
    }

    pub fn format_lean(&self) -> String {
        match self {
            MathExpr::IntLit(n) => n.to_string(),
            MathExpr::RatLit(n, d) => format!("({n} / {d})"),
            MathExpr::Var(v) => v.clone(),
            MathExpr::Neg(a) => format!("(-{})", a.format_lean()),
            MathExpr::Add(a, b) => format!("({} + {})", a.format_lean(), b.format_lean()),
            MathExpr::Sub(a, b) => format!("({} - {})", a.format_lean(), b.format_lean()),
            MathExpr::Mul(a, b) => format!("({} * {})", a.format_lean(), b.format_lean()),
            MathExpr::Div(a, b) => format!("({} / {})", a.format_lean(), b.format_lean()),
            MathExpr::Mod(a, b) => format!("({} % {})", a.format_lean(), b.format_lean()),
            MathExpr::Pow(a, e) => format!("({} ^ {e})", a.format_lean()),
            MathExpr::Abs(a) => format!("|{}|", a.format_lean()),
            MathExpr::Sqrt(a) => format!("Real.sqrt ({})", a.format_lean()),
        }
    }
}

impl MathPred {
    /// Returns signed margin `>= 0` when satisfied, `< 0` when violated (for `O1` optimization).
    pub fn margin_f64(&self, env: &BTreeMap<String, f64>) -> Option<f64> {
        match self {
            MathPred::True => Some(1.0),
            MathPred::False => Some(-1.0),
            MathPred::Ge(a, b) => Some(a.eval_f64(env)? - b.eval_f64(env)?),
            MathPred::Le(a, b) => Some(b.eval_f64(env)? - a.eval_f64(env)?),
            MathPred::Gt(a, b) => Some(a.eval_f64(env)? - b.eval_f64(env)? - 1e-12),
            MathPred::Lt(a, b) => Some(b.eval_f64(env)? - a.eval_f64(env)? - 1e-12),
            MathPred::Eq(a, b) => Some(-(a.eval_f64(env)? - b.eval_f64(env)?).abs()),
            MathPred::Ne(a, b) => Some((a.eval_f64(env)? - b.eval_f64(env)?).abs() - 1e-12),
            MathPred::And(p, q) => Some(p.margin_f64(env)?.min(q.margin_f64(env)?)),
            MathPred::Or(p, q) => Some(p.margin_f64(env)?.max(q.margin_f64(env)?)),
            MathPred::Not(p) => Some(-p.margin_f64(env)?),
            MathPred::Implies(p, q) => Some((-p.margin_f64(env)?).max(q.margin_f64(env)?)),
        }
    }

    pub fn eval_exact(&self, env: &BTreeMap<String, BigRat>) -> Option<bool> {
        match self {
            MathPred::True => Some(true),
            MathPred::False => Some(false),
            MathPred::Eq(a, b) => Some(a.eval_exact(env)? == b.eval_exact(env)?),
            MathPred::Ne(a, b) => Some(a.eval_exact(env)? != b.eval_exact(env)?),
            MathPred::Le(a, b) => Some(a.eval_exact(env)? <= b.eval_exact(env)?),
            MathPred::Lt(a, b) => Some(a.eval_exact(env)? < b.eval_exact(env)?),
            MathPred::Ge(a, b) => Some(a.eval_exact(env)? >= b.eval_exact(env)?),
            MathPred::Gt(a, b) => Some(a.eval_exact(env)? > b.eval_exact(env)?),
            MathPred::And(p, q) => Some(p.eval_exact(env)? && q.eval_exact(env)?),
            MathPred::Or(p, q) => Some(p.eval_exact(env)? || q.eval_exact(env)?),
            MathPred::Not(p) => Some(!p.eval_exact(env)?),
            MathPred::Implies(p, q) => Some(!p.eval_exact(env)? || q.eval_exact(env)?),
        }
    }

    /// Lower inequality predicate into polynomial `P(x)` such that `P(x) >= 0` represents the predicate.
    pub fn to_nonneg_poly(&self, var_idx: &BTreeMap<String, u16>) -> Option<Poly> {
        match self {
            MathPred::Ge(a, b) => Some(a.to_poly(var_idx)?.sub(&b.to_poly(var_idx)?)),
            MathPred::Le(a, b) => Some(b.to_poly(var_idx)?.sub(&a.to_poly(var_idx)?)),
            _ => None,
        }
    }

    pub fn vars(&self, out: &mut Vec<String>) {
        match self {
            MathPred::True | MathPred::False => {}
            MathPred::Eq(a, b)
            | MathPred::Ne(a, b)
            | MathPred::Le(a, b)
            | MathPred::Lt(a, b)
            | MathPred::Ge(a, b)
            | MathPred::Gt(a, b) => {
                a.vars(out);
                b.vars(out);
            }
            MathPred::And(p, q) | MathPred::Or(p, q) | MathPred::Implies(p, q) => {
                p.vars(out);
                q.vars(out);
            }
            MathPred::Not(p) => p.vars(out),
        }
    }

    pub fn format_lean(&self) -> String {
        match self {
            MathPred::True => "True".into(),
            MathPred::False => "False".into(),
            MathPred::Eq(a, b) => format!("{} = {}", a.format_lean(), b.format_lean()),
            MathPred::Ne(a, b) => format!("{} ≠ {}", a.format_lean(), b.format_lean()),
            MathPred::Le(a, b) => format!("{} ≤ {}", a.format_lean(), b.format_lean()),
            MathPred::Lt(a, b) => format!("{} < {}", a.format_lean(), b.format_lean()),
            MathPred::Ge(a, b) => format!("{} ≥ {}", a.format_lean(), b.format_lean()),
            MathPred::Gt(a, b) => format!("{} > {}", a.format_lean(), b.format_lean()),
            MathPred::And(p, q) => format!("({} ∧ {})", p.format_lean(), q.format_lean()),
            MathPred::Or(p, q) => format!("({} ∨ {})", p.format_lean(), q.format_lean()),
            MathPred::Not(p) => format!("¬({})", p.format_lean()),
            MathPred::Implies(p, q) => format!("({} → {})", p.format_lean(), q.format_lean()),
        }
    }
}

// ============================================================================
// Recursive-Descent Surface Parser (ASCII + Unicode aliases)
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
enum Tok {
    Int(i64),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Caret,
    LParen,
    RParen,
    Eq,
    Ne,
    Le,
    Lt,
    Ge,
    Gt,
    And,
    Or,
    Implies,
    Not,
}

fn tokenize(input: &str) -> Result<Vec<Tok>, String> {
    let chars: Vec<char> = input.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        match c {
            '+' => { out.push(Tok::Plus); i += 1; }
            '*' => { out.push(Tok::Star); i += 1; }
            '/' => { out.push(Tok::Slash); i += 1; }
            '%' => { out.push(Tok::Percent); i += 1; }
            '^' => { out.push(Tok::Caret); i += 1; }
            '(' => { out.push(Tok::LParen); i += 1; }
            ')' => { out.push(Tok::RParen); i += 1; }
            '≤' => { out.push(Tok::Le); i += 1; }
            '≥' => { out.push(Tok::Ge); i += 1; }
            '≠' => { out.push(Tok::Ne); i += 1; }
            '∧' => { out.push(Tok::And); i += 1; }
            '∨' => { out.push(Tok::Or); i += 1; }
            '→' => { out.push(Tok::Implies); i += 1; }
            '¬' => { out.push(Tok::Not); i += 1; }
            '-' => {
                if chars.get(i + 1) == Some(&'>') {
                    out.push(Tok::Implies);
                    i += 2;
                } else {
                    out.push(Tok::Minus);
                    i += 1;
                }
            }
            '=' => {
                if chars.get(i + 1) == Some(&'=') {
                    out.push(Tok::Eq);
                    i += 2;
                } else {
                    out.push(Tok::Eq);
                    i += 1;
                }
            }
            '!' => {
                if chars.get(i + 1) == Some(&'=') {
                    out.push(Tok::Ne);
                    i += 2;
                } else {
                    out.push(Tok::Not);
                    i += 1;
                }
            }
            '<' => {
                if chars.get(i + 1) == Some(&'=') {
                    out.push(Tok::Le);
                    i += 2;
                } else {
                    out.push(Tok::Lt);
                    i += 1;
                }
            }
            '>' => {
                if chars.get(i + 1) == Some(&'=') {
                    out.push(Tok::Ge);
                    i += 2;
                } else {
                    out.push(Tok::Gt);
                    i += 1;
                }
            }
            '&' if chars.get(i + 1) == Some(&'&') => {
                out.push(Tok::And);
                i += 2;
            }
            '|' if chars.get(i + 1) == Some(&'|') => {
                out.push(Tok::Or);
                i += 2;
            }
            _ if c.is_ascii_digit() => {
                let start = i;
                while i < chars.len() && chars[i].is_ascii_digit() {
                    i += 1;
                }
                let s: String = chars[start..i].iter().collect();
                let n = s.parse::<i64>().map_err(|e| format!("bad int '{s}': {e}"))?;
                out.push(Tok::Int(n));
            }
            _ if c.is_alphabetic() || c == '_' => {
                let start = i;
                while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_' || chars[i] == '.') {
                    i += 1;
                }
                let s: String = chars[start..i].iter().collect();
                match s.as_str() {
                    "and" => out.push(Tok::And),
                    "or" => out.push(Tok::Or),
                    "not" => out.push(Tok::Not),
                    _ => out.push(Tok::Ident(s)),
                }
            }
            other => return Err(format!("unexpected character '{other}' in '{input}'")),
        }
    }
    Ok(out)
}

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }
    fn bump(&mut self) -> Option<Tok> {
        let t = self.toks.get(self.pos).cloned();
        if t.is_some() {
            self.pos += 1;
        }
        t
    }

    fn parse_pred(&mut self) -> Result<MathPred, String> {
        let mut lhs = self.parse_or()?;
        while self.peek() == Some(&Tok::Implies) {
            self.bump();
            let rhs = self.parse_pred()?;
            lhs = MathPred::Implies(Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_or(&mut self) -> Result<MathPred, String> {
        let mut lhs = self.parse_and()?;
        while self.peek() == Some(&Tok::Or) {
            self.bump();
            let rhs = self.parse_and()?;
            lhs = MathPred::Or(Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<MathPred, String> {
        let mut lhs = self.parse_atom_pred()?;
        while self.peek() == Some(&Tok::And) {
            self.bump();
            let rhs = self.parse_atom_pred()?;
            lhs = MathPred::And(Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_atom_pred(&mut self) -> Result<MathPred, String> {
        if self.peek() == Some(&Tok::Not) {
            self.bump();
            return Ok(MathPred::Not(Box::new(self.parse_atom_pred()?)));
        }
        if let Some(Tok::Ident(s)) = self.peek() {
            if s == "True" || s == "true" {
                self.bump();
                return Ok(MathPred::True);
            }
            if s == "False" || s == "false" {
                self.bump();
                return Ok(MathPred::False);
            }
        }
        // Try parenthesized predicate if we hit `(` and it doesn't parse as expr comparison
        let save = self.pos;
        if self.peek() == Some(&Tok::LParen) {
            self.bump();
            if let Ok(p) = self.parse_pred() {
                if self.peek() == Some(&Tok::RParen) {
                    self.bump();
                    // Check if followed by arithmetic op -> then it was an expr paren!
                    if !matches!(
                        self.peek(),
                        Some(Tok::Plus | Tok::Minus | Tok::Star | Tok::Slash | Tok::Caret | Tok::Eq | Tok::Le | Tok::Lt | Tok::Ge | Tok::Gt | Tok::Ne)
                    ) {
                        return Ok(p);
                    }
                }
            }
            self.pos = save;
        }
        let lhs = self.parse_expr()?;
        let op = self.bump().ok_or_else(|| "expected comparison operator".to_string())?;
        let rhs = self.parse_expr()?;
        match op {
            Tok::Eq => Ok(MathPred::Eq(lhs, rhs)),
            Tok::Ne => Ok(MathPred::Ne(lhs, rhs)),
            Tok::Le => Ok(MathPred::Le(lhs, rhs)),
            Tok::Lt => Ok(MathPred::Lt(lhs, rhs)),
            Tok::Ge => Ok(MathPred::Ge(lhs, rhs)),
            Tok::Gt => Ok(MathPred::Gt(lhs, rhs)),
            other => Err(format!("expected comparison op, got {other:?}")),
        }
    }

    fn parse_expr(&mut self) -> Result<MathExpr, String> {
        let mut lhs = self.parse_mul()?;
        while matches!(self.peek(), Some(Tok::Plus | Tok::Minus)) {
            let op = self.bump().unwrap();
            let rhs = self.parse_mul()?;
            lhs = match op {
                Tok::Plus => MathExpr::add(lhs, rhs),
                Tok::Minus => MathExpr::sub(lhs, rhs),
                _ => unreachable!(),
            };
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<MathExpr, String> {
        let mut lhs = self.parse_unary()?;
        while matches!(self.peek(), Some(Tok::Star | Tok::Slash | Tok::Percent)) {
            let op = self.bump().unwrap();
            let rhs = self.parse_unary()?;
            lhs = match op {
                Tok::Star => MathExpr::mul(lhs, rhs),
                Tok::Slash => MathExpr::div(lhs, rhs),
                Tok::Percent => MathExpr::Mod(Box::new(lhs), Box::new(rhs)),
                _ => unreachable!(),
            };
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<MathExpr, String> {
        if self.peek() == Some(&Tok::Minus) {
            self.bump();
            return Ok(MathExpr::neg(self.parse_unary()?));
        }
        self.parse_pow()
    }

    fn parse_pow(&mut self) -> Result<MathExpr, String> {
        let base = self.parse_primary()?;
        if self.peek() == Some(&Tok::Caret) {
            self.bump();
            match self.bump() {
                Some(Tok::Int(e)) if (0..=16).contains(&e) => Ok(MathExpr::pow(base, e as u32)),
                other => Err(format!("expected small nonneg int exponent, got {other:?}")),
            }
        } else {
            Ok(base)
        }
    }

    fn parse_primary(&mut self) -> Result<MathExpr, String> {
        match self.bump() {
            Some(Tok::Int(n)) => Ok(MathExpr::IntLit(n)),
            Some(Tok::Ident(name)) => {
                if (name == "sqrt" || name == "Real.sqrt" || name == "abs")
                    && self.peek() == Some(&Tok::LParen)
                {
                    self.bump();
                    let inner = self.parse_expr()?;
                    if self.bump() != Some(Tok::RParen) {
                        return Err("expected ')'".into());
                    }
                    if name == "abs" {
                        Ok(MathExpr::Abs(Box::new(inner)))
                    } else {
                        Ok(MathExpr::Sqrt(Box::new(inner)))
                    }
                } else {
                    Ok(MathExpr::Var(name))
                }
            }
            Some(Tok::LParen) => {
                let inner = self.parse_expr()?;
                if self.bump() != Some(Tok::RParen) {
                    return Err("expected ')'".into());
                }
                Ok(inner)
            }
            other => Err(format!("unexpected token {other:?}")),
        }
    }
}

pub fn parse_pred(s: &str) -> Result<MathPred, String> {
    let toks = tokenize(s)?;
    let mut p = Parser { toks, pos: 0 };
    let pred = p.parse_pred()?;
    if p.pos != p.toks.len() {
        return Err(format!("trailing tokens starting at {:?}", &p.toks[p.pos..]));
    }
    Ok(pred)
}

pub fn parse_expr(s: &str) -> Result<MathExpr, String> {
    let toks = tokenize(s)?;
    let mut p = Parser { toks, pos: 0 };
    let e = p.parse_expr()?;
    if p.pos != p.toks.len() {
        return Err(format!("trailing tokens starting at {:?}", &p.toks[p.pos..]));
    }
    Ok(e)
}
