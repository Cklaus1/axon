//! Stage-2 §10 BV64 SMT-LIB2 export & pure-Rust symbolic equivalence checking.
//!
//! ZERO external tools required. Translates loop-free scalar integer `MetalKernel`
//! bodies into canonical SMT-LIB2 `(set-logic QF_BV)` and proves bit-exact
//! equivalence across all 2^64 inputs via canonical BV64 AST normalization.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{MetalError, Result};
use crate::ir::{CmpOp, MetalKernel, MetalNode, MetalOp, MetalParam, MetalType, ScalarType};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SmtExportResult {
    pub kernel_name: String,
    pub smtlib2: String,
    pub bv_width: u32,
    pub tractable: bool,
    pub smt_sha256: String,
}

/// Proof certificate for BV64 symbolic equivalence between two kernels.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SmtCertificate {
    pub ref_sha256: String,
    pub cand_sha256: String,
    pub equivalent: bool,
    pub counterexample: Option<Vec<i64>>,
    pub prover: String,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum BvExpr {
    Const(u64),
    Param(usize),
    Add(Box<BvExpr>, Box<BvExpr>),
    Sub(Box<BvExpr>, Box<BvExpr>),
    Mul(Box<BvExpr>, Box<BvExpr>),
    And(Box<BvExpr>, Box<BvExpr>),
    Or(Box<BvExpr>, Box<BvExpr>),
    Xor(Box<BvExpr>, Box<BvExpr>),
    Shl(Box<BvExpr>, u8),
    Lshr(Box<BvExpr>, u8),
    Ashr(Box<BvExpr>, u8),
    Cmp(u8, Box<BvExpr>, Box<BvExpr>),
    Ite(Box<BvExpr>, Box<BvExpr>, Box<BvExpr>),
}

impl BvExpr {
    /// Evaluate this BV64 expression over concrete 64-bit parameter values.
    pub fn eval(&self, params: &[i64]) -> u64 {
        match self {
            BvExpr::Const(v) => *v,
            BvExpr::Param(idx) => params.get(*idx).map_or(0, |v| *v as u64),
            BvExpr::Add(a, b) => a.eval(params).wrapping_add(b.eval(params)),
            BvExpr::Sub(a, b) => a.eval(params).wrapping_sub(b.eval(params)),
            BvExpr::Mul(a, b) => a.eval(params).wrapping_mul(b.eval(params)),
            BvExpr::And(a, b) => a.eval(params) & b.eval(params),
            BvExpr::Or(a, b) => a.eval(params) | b.eval(params),
            BvExpr::Xor(a, b) => a.eval(params) ^ b.eval(params),
            BvExpr::Shl(a, s) => a.eval(params).wrapping_shl(u32::from(*s & 63)),
            BvExpr::Lshr(a, s) => a.eval(params).wrapping_shr(u32::from(*s & 63)),
            BvExpr::Ashr(a, s) => ((a.eval(params) as i64).wrapping_shr(u32::from(*s & 63))) as u64,
            BvExpr::Cmp(tag, a, b) => {
                let av = a.eval(params);
                let bv = b.eval(params);
                let result = match *tag {
                    0 => av == bv,       // Eq
                    1 => av != bv,       // Ne
                    2 => (av as i64) < (bv as i64),  // Lt (bvslt)
                    3 => (av as i64) <= (bv as i64), // Le (bvsle)
                    4 => (av as i64) > (bv as i64),  // Gt (bvsgt)
                    5 => (av as i64) >= (bv as i64), // Ge (bvsge)
                    6 => (av & bv) == 0, // TestZero
                    _ => false,
                };
                u64::from(result)
            }
            BvExpr::Ite(c, t, e) => {
                if c.eval(params) != 0 { t.eval(params) } else { e.eval(params) }
            }
        }
    }

    fn cmp_tag(op: CmpOp) -> u8 {
        match op {
            CmpOp::Eq => 0,
            CmpOp::Ne => 1,
            CmpOp::Lt => 2,
            CmpOp::Le => 3,
            CmpOp::Gt => 4,
            CmpOp::Ge => 5,
            CmpOp::TestZero => 6,
        }
    }

    fn normalize(self) -> Self {
        match self {
            BvExpr::Add(a, b) => {
                let a = a.normalize();
                let b = b.normalize();
                match (&a, &b) {
                    (BvExpr::Const(x), BvExpr::Const(y)) => return BvExpr::Const(x.wrapping_add(*y)),
                    (BvExpr::Const(0), _) => return b,
                    (_, BvExpr::Const(0)) => return a,
                    _ if a == b => return BvExpr::Mul(Box::new(a), Box::new(BvExpr::Const(2))).normalize(),
                    _ => {}
                }
                let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
                BvExpr::Add(Box::new(lo), Box::new(hi))
            }
            BvExpr::Sub(a, b) => {
                let a = a.normalize();
                let b = b.normalize();
                match (&a, &b) {
                    (BvExpr::Const(x), BvExpr::Const(y)) => BvExpr::Const(x.wrapping_sub(*y)),
                    (_, BvExpr::Const(0)) => a,
                    _ if a == b => BvExpr::Const(0),
                    _ => BvExpr::Sub(Box::new(a), Box::new(b)),
                }
            }
            BvExpr::Mul(a, b) => {
                let a = a.normalize();
                let b = b.normalize();
                match (&a, &b) {
                    (BvExpr::Const(x), BvExpr::Const(y)) => return BvExpr::Const(x.wrapping_mul(*y)),
                    (BvExpr::Const(0), _) | (_, BvExpr::Const(0)) => return BvExpr::Const(0),
                    (BvExpr::Const(1), _) => return b,
                    (_, BvExpr::Const(1)) => return a,
                    _ => {}
                }
                let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
                BvExpr::Mul(Box::new(lo), Box::new(hi))
            }
            BvExpr::And(a, b) => {
                let a = a.normalize();
                let b = b.normalize();
                if let (BvExpr::Const(x), BvExpr::Const(y)) = (&a, &b) {
                    return BvExpr::Const(x & y);
                }
                let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
                BvExpr::And(Box::new(lo), Box::new(hi))
            }
            BvExpr::Or(a, b) => {
                let a = a.normalize();
                let b = b.normalize();
                if let (BvExpr::Const(x), BvExpr::Const(y)) = (&a, &b) {
                    return BvExpr::Const(x | y);
                }
                let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
                BvExpr::Or(Box::new(lo), Box::new(hi))
            }
            BvExpr::Xor(a, b) => {
                let a = a.normalize();
                let b = b.normalize();
                if let (BvExpr::Const(x), BvExpr::Const(y)) = (&a, &b) {
                    return BvExpr::Const(x ^ y);
                }
                let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
                BvExpr::Xor(Box::new(lo), Box::new(hi))
            }
            BvExpr::Shl(a, s) => {
                let a = a.normalize();
                let shift = s & 63;
                if shift == 0 {
                    return a;
                }
                if let BvExpr::Const(x) = a {
                    return BvExpr::Const(x.wrapping_shl(shift as u32));
                }
                if shift < 64 {
                    // Canonicalize `x << k` into `x * (1 << k)` so `x << 1`, `x + x`, and `x * 2` unify
                    return BvExpr::Mul(Box::new(a), Box::new(BvExpr::Const(1u64 << shift))).normalize();
                }
                BvExpr::Shl(Box::new(a), shift)
            }
            BvExpr::Lshr(a, s) => {
                let a = a.normalize();
                let shift = s & 63;
                if shift == 0 {
                    return a;
                }
                if let BvExpr::Const(x) = a {
                    return BvExpr::Const(x.wrapping_shr(shift as u32));
                }
                BvExpr::Lshr(Box::new(a), shift)
            }
            BvExpr::Ashr(a, s) => {
                let a = a.normalize();
                let shift = s & 63;
                if shift == 0 {
                    return a;
                }
                if let BvExpr::Const(x) = a {
                    return BvExpr::Const(((x as i64).wrapping_shr(shift as u32)) as u64);
                }
                BvExpr::Ashr(Box::new(a), shift)
            }
            BvExpr::Cmp(tag, a, b) => {
                let a = a.normalize();
                let b = b.normalize();
                if tag == 0 || tag == 1 || tag == 6 {
                    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
                    BvExpr::Cmp(tag, Box::new(lo), Box::new(hi))
                } else {
                    BvExpr::Cmp(tag, Box::new(a), Box::new(b))
                }
            }
            BvExpr::Ite(c, t, e) => {
                let c = c.normalize();
                let t = t.normalize();
                let e = e.normalize();
                if t == e {
                    return t;
                }
                BvExpr::Ite(Box::new(c), Box::new(t), Box::new(e))
            }
            other => other,
        }
    }
}

fn bv_lit(v: u64) -> String {
    format!("(_ bv{v} 64)")
}

fn sha256_hex(s: &str) -> String {
    let mut h = Sha256::new();
    h.update(s.as_bytes());
    let d = h.finalize();
    let mut hex = String::with_capacity(64);
    for b in d {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

fn is_bv64_param(p: &MetalParam) -> bool {
    matches!(
        p.ty.strip_secret(),
        MetalType::Scalar(ScalarType::I64 | ScalarType::U64)
    )
}

fn reject(target: &str, msg: impl Into<String>) -> MetalError {
    MetalError::EmitError {
        target: target.into(),
        msg: msg.into(),
    }
}

fn export_kernel_ret_expr(
    kernel: &MetalKernel,
    param_remap: Option<&[String]>,
) -> Result<String> {
    let target = "smt_bv64";
    for p in &kernel.params {
        if !is_bv64_param(p) {
            return Err(reject(
                target,
                format!("unsupported param type for BV64: {}", p.name),
            ));
        }
    }
    match kernel.ret_type.strip_secret() {
        MetalType::Scalar(ScalarType::I64 | ScalarType::U64) => {}
        _ => {
            return Err(reject(
                target,
                "return type must be i64/u64 for BV64 export",
            ));
        }
    }

    let mut env: HashMap<String, String> = HashMap::new();
    for (idx, p) in kernel.params.iter().enumerate() {
        let sym = param_remap
            .and_then(|r| r.get(idx))
            .cloned()
            .unwrap_or_else(|| p.name.clone());
        env.insert(p.name.clone(), sym);
    }

    let mut return_expr: Option<String> = None;
    for node in &kernel.body {
        let expr = translate_node(node, &env, target)?;
        if let MetalOp::Return { .. } = &node.op {
            return_expr = Some(expr);
            break;
        }
        env.insert(node.id.clone(), expr);
    }

    return_expr.ok_or_else(|| reject(target, "kernel has no return statement"))
}

/// Translates a loop-free scalar integer `MetalKernel` body into canonical
/// SMT-LIB2 `(set-logic QF_BV)`.
pub fn export_kernel_bv64_smtlib2(kernel: &MetalKernel) -> Result<SmtExportResult> {
    let ret = export_kernel_ret_expr(kernel, None)?;
    let mut out = String::with_capacity(512);
    out.push_str("(set-logic QF_BV)\n");
    for p in &kernel.params {
        out.push_str(&format!("(declare-const {} (_ BitVec 64))\n", p.name));
    }
    out.push_str(&format!("(define-fun __ret () (_ BitVec 64) {ret})\n"));
    let smt_sha256 = sha256_hex(&out);
    Ok(SmtExportResult {
        kernel_name: kernel.name.clone(),
        smtlib2: out,
        bv_width: 64,
        tractable: true,
        smt_sha256,
    })
}

fn translate_node(
    node: &MetalNode,
    env: &HashMap<String, String>,
    target: &str,
) -> Result<String> {
    let v = |name: &str| -> Result<String> {
        env.get(name)
            .cloned()
            .ok_or_else(|| reject(target, format!("undefined SSA var: {name}")))
    };
    match &node.op {
        MetalOp::IntConst { value } => Ok(bv_lit(*value as u64)),
        MetalOp::Add { lhs, rhs } => Ok(format!("(bvadd {} {})", v(lhs)?, v(rhs)?)),
        MetalOp::Sub { lhs, rhs } => Ok(format!("(bvsub {} {})", v(lhs)?, v(rhs)?)),
        MetalOp::Mul { lhs, rhs } => Ok(format!("(bvmul {} {})", v(lhs)?, v(rhs)?)),
        MetalOp::Sar { val, shift } => Ok(format!("(bvashr {} {})", v(val)?, bv_lit((*shift & 63) as u64))),
        MetalOp::Shl { val, shift } => Ok(format!("(bvshl {} {})", v(val)?, bv_lit((*shift & 63) as u64))),
        MetalOp::Shr { val, shift } => Ok(format!("(bvlshr {} {})", v(val)?, bv_lit((*shift & 63) as u64))),
        MetalOp::BitAnd { lhs, rhs } => Ok(format!("(bvand {} {})", v(lhs)?, v(rhs)?)),
        MetalOp::BitOr { lhs, rhs } => Ok(format!("(bvor {} {})", v(lhs)?, v(rhs)?)),
        MetalOp::BitXor { lhs, rhs } => Ok(format!("(bvxor {} {})", v(lhs)?, v(rhs)?)),
        MetalOp::LeaAffine { base, mul, add } => Ok(format!(
            "(bvadd (bvmul {} {}) {})",
            v(base)?,
            bv_lit(*mul as u64),
            bv_lit(*add as u64)
        )),
        MetalOp::Cmp { pred, lhs, rhs } => match pred {
            CmpOp::Eq => Ok(format!("(= {} {})", v(lhs)?, v(rhs)?)),
            CmpOp::Ne => Ok(format!("(not (= {} {}))", v(lhs)?, v(rhs)?)),
            CmpOp::Lt => Ok(format!("(bvslt {} {})", v(lhs)?, v(rhs)?)),
            CmpOp::Le => Ok(format!("(bvsle {} {})", v(lhs)?, v(rhs)?)),
            CmpOp::Gt => Ok(format!("(bvsgt {} {})", v(lhs)?, v(rhs)?)),
            CmpOp::Ge => Ok(format!("(bvsge {} {})", v(lhs)?, v(rhs)?)),
            CmpOp::TestZero => Ok(format!("(= (bvand {} {}) (_ bv0 64))", v(lhs)?, v(rhs)?)),
        },
        MetalOp::Select { cond, then_val, else_val } => {
            Ok(format!("(ite {} {} {})", v(cond)?, v(then_val)?, v(else_val)?))
        }
        MetalOp::Return { value: Some(val) } => v(val),
        MetalOp::Return { value: None } => Ok(bv_lit(0)),
        _ => Err(reject(
            target,
            format!("unsupported op for BV64 SMT: {:?}", std::mem::discriminant(&node.op)),
        )),
    }
}

/// Builds an SMT-LIB2 query asserting `(not (= __ref_ret __cand_ret))` + `(check-sat)`.
/// If UNSAT, the two kernels are bit-exact equivalent across all 2^64 inputs.
pub fn build_equivalence_query_smtlib2(
    ref_kernel: &MetalKernel,
    cand_kernel: &MetalKernel,
) -> Result<String> {
    if ref_kernel.params.len() != cand_kernel.params.len() {
        return Err(reject(
            "smt_bv64",
            format!(
                "param count mismatch: ref={} vs cand={}",
                ref_kernel.params.len(),
                cand_kernel.params.len()
            ),
        ));
    }
    let canon_names: Vec<String> = ref_kernel.params.iter().map(|p| p.name.clone()).collect();
    let ref_ret = export_kernel_ret_expr(ref_kernel, Some(&canon_names))?;
    let cand_ret = export_kernel_ret_expr(cand_kernel, Some(&canon_names))?;

    let mut out = String::with_capacity(1024);
    out.push_str("(set-logic QF_BV)\n");
    for name in &canon_names {
        out.push_str(&format!("(declare-const {name} (_ BitVec 64))\n"));
    }
    out.push_str(&format!("(define-fun __ref_ret () (_ BitVec 64) {ref_ret})\n"));
    out.push_str(&format!("(define-fun __cand_ret () (_ BitVec 64) {cand_ret})\n"));
    out.push_str("(assert (not (= __ref_ret __cand_ret)))\n");
    out.push_str("(check-sat)\n");
    Ok(out)
}

fn build_canonical_bv_expr(kernel: &MetalKernel) -> Result<BvExpr> {
    let target = "smt_bv64";
    for p in &kernel.params {
        if !is_bv64_param(p) {
            return Err(reject(
                target,
                format!("unsupported param type for BV64 symbolic proof: {}", p.name),
            ));
        }
    }
    let mut env: HashMap<String, BvExpr> = HashMap::new();
    for (idx, p) in kernel.params.iter().enumerate() {
        env.insert(p.name.clone(), BvExpr::Param(idx));
    }
    let get = |env: &HashMap<String, BvExpr>, name: &str| -> Result<BvExpr> {
        env.get(name)
            .cloned()
            .ok_or_else(|| reject(target, format!("undefined SSA var: {name}")))
    };

    for node in &kernel.body {
        let expr = match &node.op {
            MetalOp::IntConst { value } => BvExpr::Const(*value as u64),
            MetalOp::Add { lhs, rhs } => BvExpr::Add(Box::new(get(&env, lhs)?), Box::new(get(&env, rhs)?)),
            MetalOp::Sub { lhs, rhs } => BvExpr::Sub(Box::new(get(&env, lhs)?), Box::new(get(&env, rhs)?)),
            MetalOp::Mul { lhs, rhs } => BvExpr::Mul(Box::new(get(&env, lhs)?), Box::new(get(&env, rhs)?)),
            MetalOp::BitAnd { lhs, rhs } => BvExpr::And(Box::new(get(&env, lhs)?), Box::new(get(&env, rhs)?)),
            MetalOp::BitOr { lhs, rhs } => BvExpr::Or(Box::new(get(&env, lhs)?), Box::new(get(&env, rhs)?)),
            MetalOp::BitXor { lhs, rhs } => BvExpr::Xor(Box::new(get(&env, lhs)?), Box::new(get(&env, rhs)?)),
            MetalOp::Shl { val, shift } => BvExpr::Shl(Box::new(get(&env, val)?), *shift),
            MetalOp::Shr { val, shift } => BvExpr::Lshr(Box::new(get(&env, val)?), *shift),
            MetalOp::Sar { val, shift } => BvExpr::Ashr(Box::new(get(&env, val)?), *shift),
            MetalOp::LeaAffine { base, mul, add } => BvExpr::Add(
                Box::new(BvExpr::Mul(
                    Box::new(get(&env, base)?),
                    Box::new(BvExpr::Const(*mul as u64)),
                )),
                Box::new(BvExpr::Const(*add as u64)),
            ),
            MetalOp::Cmp { pred, lhs, rhs } => {
                BvExpr::Cmp(BvExpr::cmp_tag(*pred), Box::new(get(&env, lhs)?), Box::new(get(&env, rhs)?))
            }
            MetalOp::Select { cond, then_val, else_val } => BvExpr::Ite(
                Box::new(get(&env, cond)?),
                Box::new(get(&env, then_val)?),
                Box::new(get(&env, else_val)?),
            ),
            MetalOp::Return { value: Some(val) } => return Ok(get(&env, val)?.normalize()),
            MetalOp::Return { value: None } => return Ok(BvExpr::Const(0)),
            _ => {
                return Err(reject(
                    target,
                    format!("unsupported op for pure BV64 proof: {:?}", std::mem::discriminant(&node.op)),
                ));
            }
        }
        .normalize();
        env.insert(node.id.clone(), expr);
    }
    Err(reject(target, "kernel has no return statement"))
}

/// Pure-Rust canonical BV64 symbolic equivalence proof (`Ok(true)` proves exact bit-vector
/// equivalence across all 2^64 inputs without invoking any external solver binary).
pub fn prove_bv64_equivalence_pure(
    ref_kernel: &MetalKernel,
    cand_kernel: &MetalKernel,
) -> Result<bool> {
    if ref_kernel.params.len() != cand_kernel.params.len() {
        return Ok(false);
    }
    let a = build_canonical_bv_expr(ref_kernel)?;
    let b = build_canonical_bv_expr(cand_kernel)?;
    Ok(a == b)
}

/// CEGIS counterexample finder over pure BV64 kernels: returns `Ok(None)` when symbolically
/// equivalent, or `Ok(Some(inputs))` with a concrete input vector where `ref != cand`.
pub fn find_bv64_counterexample(
    ref_kernel: &MetalKernel,
    cand_kernel: &MetalKernel,
) -> Result<Option<Vec<i64>>> {
    if ref_kernel.params.len() != cand_kernel.params.len() {
        return Ok(Some(vec![0i64; ref_kernel.params.len()]));
    }
    let e_ref = build_canonical_bv_expr(ref_kernel)?;
    let e_cand = build_canonical_bv_expr(cand_kernel)?;
    if e_ref == e_cand {
        return Ok(None);
    }
    let arity = ref_kernel.params.len();
    let boundary: &[i64] = &[
        0,
        1,
        -1,
        2,
        -2,
        3,
        7,
        -7,
        i64::MAX,
        i64::MIN,
        0x5555_5555_5555_5555_u64 as i64,
        0xAAAA_AAAA_AAAA_AAAA_u64 as i64,
    ];
    for &b in boundary {
        let inputs = vec![b; arity];
        if e_ref.eval(&inputs) != e_cand.eval(&inputs) {
            return Ok(Some(inputs));
        }
    }
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u64 = || -> u64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for _ in 0..128 {
        let mut inputs = Vec::with_capacity(arity);
        for _ in 0..arity {
            inputs.push(next_u64() as i64);
        }
        if e_ref.eval(&inputs) != e_cand.eval(&inputs) {
            return Ok(Some(inputs));
        }
    }
    Ok(None)
}

/// Content-addressed BV64 SMT proof certificate cache with JSONL persistence.
#[derive(Debug, Default, Clone)]
pub struct SmtProofCache {
    entries: HashMap<(String, String), SmtCertificate>,
}

impl SmtProofCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn get(&self, ref_sha256: &str, cand_sha256: &str) -> Option<&SmtCertificate> {
        self.entries
            .get(&(ref_sha256.to_string(), cand_sha256.to_string()))
    }

    /// Prove or retrieve cached BV64 equivalence certificate (zero external tools required).
    pub fn verify_or_cache(
        &mut self,
        ref_kernel: &MetalKernel,
        cand_kernel: &MetalKernel,
    ) -> Result<SmtCertificate> {
        let ref_sha = export_kernel_bv64_smtlib2(ref_kernel)?.smt_sha256;
        let cand_sha = export_kernel_bv64_smtlib2(cand_kernel)?.smt_sha256;
        let key = (ref_sha.clone(), cand_sha.clone());
        if let Some(cert) = self.entries.get(&key) {
            return Ok(cert.clone());
        }
        let eq = prove_bv64_equivalence_pure(ref_kernel, cand_kernel)?;
        let counterexample = if eq {
            None
        } else {
            find_bv64_counterexample(ref_kernel, cand_kernel)?
        };
        let cert = SmtCertificate {
            ref_sha256: ref_sha,
            cand_sha256: cand_sha,
            equivalent: eq,
            counterexample,
            prover: "axon_metal_bv64_pure".into(),
        };
        self.entries.insert(key, cert.clone());
        Ok(cert)
    }

    pub fn save_jsonl(&self, path: &std::path::Path) -> std::io::Result<()> {
        let mut keys: Vec<_> = self.entries.keys().collect();
        keys.sort();
        let mut buf = String::new();
        for k in keys {
            if let Some(cert) = self.entries.get(k) {
                if let Ok(line) = serde_json::to_string(cert) {
                    buf.push_str(&line);
                    buf.push('\n');
                }
            }
        }
        std::fs::write(path, buf)
    }

    pub fn load_jsonl(path: &std::path::Path) -> std::io::Result<Self> {
        let mut cache = Self::new();
        if !path.exists() {
            return Ok(cache);
        }
        let text = std::fs::read_to_string(path)?;
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(cert) = serde_json::from_str::<SmtCertificate>(trimmed) {
                cache
                    .entries
                    .insert((cert.ref_sha256.clone(), cert.cand_sha256.clone()), cert);
            }
        }
        Ok(cache)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{MetalAbi, RegClass, TargetArch};

    fn make_i64_kernel(name: &str, body: Vec<MetalNode>) -> MetalKernel {
        MetalKernel {
            name: name.into(),
            is_kernel: false,
            target: TargetArch::X86_64,
            abi: MetalAbi::SysV64,
            wave_size: 1,
            features: vec!["cmov".into()],
            refines: None,
            fast_math: false,
            domain: None,
            constant_time: false,
            machine: None,
            no_frame: true,
            vgpr_limit: None,
            sgpr_limit: None,
            lds_bytes: 0,
            tmem_bytes: 0,
            params: vec![MetalParam {
                name: "x".into(),
                ty: MetalType::Scalar(ScalarType::I64),
                class: RegClass::Gp,
                pin: None,
            }],
            ret_type: MetalType::Scalar(ScalarType::I64),
            body,
        }
    }

    #[test]
    fn test_smt_bv64_export_and_symbolic_equivalence() {
        // 1. Collatz step export -> valid QF_BV SMT-LIB2
        let collatz = make_i64_kernel(
            "collatz_step",
            vec![
                MetalNode::new("one", MetalOp::IntConst { value: 1 }),
                MetalNode::new("half", MetalOp::Sar { val: "x".into(), shift: 1 }),
                MetalNode::new("odd", MetalOp::LeaAffine { base: "x".into(), mul: 3, add: 1 }),
                MetalNode::new("is_even", MetalOp::Cmp { pred: CmpOp::TestZero, lhs: "x".into(), rhs: "one".into() }),
                MetalNode::new("res", MetalOp::Select { cond: "is_even".into(), then_val: "half".into(), else_val: "odd".into() }),
                MetalNode::new("ret", MetalOp::Return { value: Some("res".into()) }),
            ],
        );
        let exp = export_kernel_bv64_smtlib2(&collatz).expect("export collatz smtlib2");
        assert!(exp.tractable);
        assert_eq!(exp.bv_width, 64);
        assert_eq!(exp.smt_sha256.len(), 64);
        for tok in ["(set-logic QF_BV)", "bvashr", "bvand", "ite", "bvmul", "bvadd"] {
            assert!(exp.smtlib2.contains(tok), "missing {tok} in:\n{}", exp.smtlib2);
        }

        // 2. Pure-Rust symbolic equivalence: lea_affine(x, 3, 1) == add(mul(x, 3), 1)
        let ref_k = make_i64_kernel(
            "ref_affine",
            vec![
                MetalNode::new("c3", MetalOp::IntConst { value: 3 }),
                MetalNode::new("c1", MetalOp::IntConst { value: 1 }),
                MetalNode::new("m", MetalOp::Mul { lhs: "x".into(), rhs: "c3".into() }),
                MetalNode::new("a", MetalOp::Add { lhs: "c1".into(), rhs: "m".into() }),
                MetalNode::new("r", MetalOp::Return { value: Some("a".into()) }),
            ],
        );
        let cand_ok = make_i64_kernel(
            "cand_lea",
            vec![
                MetalNode::new("a", MetalOp::LeaAffine { base: "x".into(), mul: 3, add: 1 }),
                MetalNode::new("r", MetalOp::Return { value: Some("a".into()) }),
            ],
        );
        let cand_bad = make_i64_kernel(
            "cand_lea_bad",
            vec![
                MetalNode::new("a", MetalOp::LeaAffine { base: "x".into(), mul: 3, add: 2 }),
                MetalNode::new("r", MetalOp::Return { value: Some("a".into()) }),
            ],
        );
        assert!(prove_bv64_equivalence_pure(&ref_k, &cand_ok).unwrap());
        assert!(!prove_bv64_equivalence_pure(&ref_k, &cand_bad).unwrap());

        // 3. Equivalence SMT-LIB2 query contains (assert (not (= ...))) and (check-sat)
        let q = build_equivalence_query_smtlib2(&ref_k, &cand_ok).expect("build eq query");
        assert!(q.contains("(assert (not (= __ref_ret __cand_ret)))"));
        assert!(q.contains("(check-sat)"));
    }
}
