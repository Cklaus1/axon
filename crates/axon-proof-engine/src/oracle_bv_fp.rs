//! `O3b` + `O5b` — Exact Bitvector-to-SAT (`C1` LRAT) & Exact `BigRat` IEEE-754 FP Interval Oracles.
//!
//! Designed specifically for verifying real production invariants across Axon subsystems:
//! - `O3b` bit-blasts fixed-width bitvector expressions (`1..=64` bits) into Tseitin CNF and
//!   dispatches to `oracle_sat::solve_cnf_certified` (`axon_proof_kernel::check_lrat`, Layer-0 `C1`).
//!   Every `Proved` outcome carries a genuine `C1` LRAT digest (`WrongAcc == 0`), and every
//!   `Falsified` outcome carries concrete `u64` variable assignments independently double-checked
//!   by direct exact bitvector evaluation.
//! - `O5b` propagates exact arbitrary-precision `BigRat` intervals through IEEE-754 FP16/BF16/FP32
//!   rounding envelopes (`x*(1 ± u) ± eta` + finite range guard), `rsqrt(x + eps)` no-NaN checks,
//!   and shifted softmax `exp(x <= 0)` enclosures with adaptive box bisection.

use crate::domains::statement_sha256;
use crate::oracle_sat::{solve_cnf_certified, SatOutcome};
use axon_proof_kernel::{BigInt, BigNat, BigRat, Lit};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

// ============================================================================
// Part 1: O3b — Exact Bitvector-to-SAT Bit-Blaster (C1 LRAT Certified)
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum BvExpr {
    Var { name: String },
    Const { value: u64 },
    Add { a: Box<BvExpr>, b: Box<BvExpr> },
    Sub { a: Box<BvExpr>, b: Box<BvExpr> },
    Mul { a: Box<BvExpr>, b: Box<BvExpr> },
    And { a: Box<BvExpr>, b: Box<BvExpr> },
    Or { a: Box<BvExpr>, b: Box<BvExpr> },
    Xor { a: Box<BvExpr>, b: Box<BvExpr> },
    Not { a: Box<BvExpr> },
    Shl { a: Box<BvExpr>, shift: u8 },
    Lshr { a: Box<BvExpr>, shift: u8 },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum BvPred {
    BoolConst { value: bool },
    Eq { a: BvExpr, b: BvExpr },
    Ne { a: BvExpr, b: BvExpr },
    Ult { a: BvExpr, b: BvExpr },
    Ule { a: BvExpr, b: BvExpr },
    Ugt { a: BvExpr, b: BvExpr },
    Uge { a: BvExpr, b: BvExpr },
    /// True iff unsigned `a + b < 2^width` (carry-out bit is 0).
    AddNoOverflow { a: BvExpr, b: BvExpr },
    /// True iff unsigned `a >= b` (no wraparound underflow on `a - b`).
    SubNoUnderflow { a: BvExpr, b: BvExpr },
    /// True iff unsigned `a * b < 2^width` (upper `width` bits of full `2*width` product are 0).
    MulNoOverflow { a: BvExpr, b: BvExpr },
    /// True iff `x + (2^align_log2 - 1) < 2^width` (power-of-two `align_up` does not wrap).
    AlignUpNoOverflow { x: BvExpr, align_log2: u8 },
    Not { p: Box<BvPred> },
    And { items: Vec<BvPred> },
    Or { items: Vec<BvPred> },
    Implies { lhs: Box<BvPred>, rhs: Box<BvPred> },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BvObligation {
    pub name: String,
    #[serde(default = "default_subsystem")]
    pub subsystem: String,
    #[serde(default)]
    pub source_file: String,
    #[serde(default)]
    pub source_line: u32,
    pub width: u8,
    pub vars: Vec<String>,
    #[serde(default)]
    pub hypotheses: Vec<BvPred>,
    pub goal: BvPred,
    #[serde(default = "default_bv_max_nodes")]
    pub max_nodes: usize,
}

fn default_subsystem() -> String {
    "axon_subsystem".into()
}

fn default_bv_max_nodes() -> usize {
    200_000
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BvAuditResult {
    pub name: String,
    pub subsystem: String,
    pub source_file: String,
    pub source_line: u32,
    pub width: u8,
    pub status: String, // "PROVED" | "FALSIFIED" | "BUDGET_EXCEEDED" | "INVALID"
    pub c1_lrat_verified: bool,
    pub lrat_steps: usize,
    pub cnf_vars: usize,
    pub cnf_clauses: usize,
    pub cert_digest: Option<String>,
    pub counterexample: Option<BTreeMap<String, u64>>,
    pub eval_verified: bool,
    pub detail: String,
}

#[inline]
fn width_mask(width: u8) -> u64 {
    if width >= 64 {
        u64::MAX
    } else if width == 0 {
        0
    } else {
        (1u64 << width) - 1
    }
}

/// Exact direct bitvector evaluator used to independently cross-check every SAT counterexample.
pub fn eval_bv_expr(expr: &BvExpr, width: u8, env: &BTreeMap<String, u64>) -> u64 {
    let m = width_mask(width);
    match expr {
        BvExpr::Var { name } => env.get(name).copied().unwrap_or(0) & m,
        BvExpr::Const { value } => value & m,
        BvExpr::Add { a, b } => eval_bv_expr(a, width, env).wrapping_add(eval_bv_expr(b, width, env)) & m,
        BvExpr::Sub { a, b } => eval_bv_expr(a, width, env).wrapping_sub(eval_bv_expr(b, width, env)) & m,
        BvExpr::Mul { a, b } => eval_bv_expr(a, width, env).wrapping_mul(eval_bv_expr(b, width, env)) & m,
        BvExpr::And { a, b } => (eval_bv_expr(a, width, env) & eval_bv_expr(b, width, env)) & m,
        BvExpr::Or { a, b } => (eval_bv_expr(a, width, env) | eval_bv_expr(b, width, env)) & m,
        BvExpr::Xor { a, b } => (eval_bv_expr(a, width, env) ^ eval_bv_expr(b, width, env)) & m,
        BvExpr::Not { a } => (!eval_bv_expr(a, width, env)) & m,
        BvExpr::Shl { a, shift } => {
            if *shift >= width {
                0
            } else {
                (eval_bv_expr(a, width, env) << *shift) & m
            }
        }
        BvExpr::Lshr { a, shift } => {
            if *shift >= width {
                0
            } else {
                (eval_bv_expr(a, width, env) >> *shift) & m
            }
        }
    }
}

pub fn eval_bv_pred(pred: &BvPred, width: u8, env: &BTreeMap<String, u64>) -> bool {
    let limit: u128 = 1u128 << (width as u32);
    match pred {
        BvPred::BoolConst { value } => *value,
        BvPred::Eq { a, b } => eval_bv_expr(a, width, env) == eval_bv_expr(b, width, env),
        BvPred::Ne { a, b } => eval_bv_expr(a, width, env) != eval_bv_expr(b, width, env),
        BvPred::Ult { a, b } => eval_bv_expr(a, width, env) < eval_bv_expr(b, width, env),
        BvPred::Ule { a, b } => eval_bv_expr(a, width, env) <= eval_bv_expr(b, width, env),
        BvPred::Ugt { a, b } => eval_bv_expr(a, width, env) > eval_bv_expr(b, width, env),
        BvPred::Uge { a, b } => eval_bv_expr(a, width, env) >= eval_bv_expr(b, width, env),
        BvPred::AddNoOverflow { a, b } => {
            let va = eval_bv_expr(a, width, env) as u128;
            let vb = eval_bv_expr(b, width, env) as u128;
            va + vb < limit
        }
        BvPred::SubNoUnderflow { a, b } => eval_bv_expr(a, width, env) >= eval_bv_expr(b, width, env),
        BvPred::MulNoOverflow { a, b } => {
            let va = eval_bv_expr(a, width, env) as u128;
            let vb = eval_bv_expr(b, width, env) as u128;
            va * vb < limit
        }
        BvPred::AlignUpNoOverflow { x, align_log2 } => {
            if *align_log2 >= width {
                eval_bv_expr(x, width, env) == 0
            } else {
                let addend = (1u128 << (*align_log2 as u32)) - 1;
                (eval_bv_expr(x, width, env) as u128) + addend < limit
            }
        }
        BvPred::Not { p } => !eval_bv_pred(p, width, env),
        BvPred::And { items } => items.iter().all(|it| eval_bv_pred(it, width, env)),
        BvPred::Or { items } => items.iter().any(|it| eval_bv_pred(it, width, env)),
        BvPred::Implies { lhs, rhs } => !eval_bv_pred(lhs, width, env) || eval_bv_pred(rhs, width, env),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Bit {
    Const(bool),
    Lit(Lit),
}

impl Bit {
    fn not(self) -> Self {
        match self {
            Bit::Const(b) => Bit::Const(!b),
            Bit::Lit(l) => Bit::Lit(-l),
        }
    }
}

struct BvCnfBuilder {
    width: usize,
    next_var: i32,
    asserted: Vec<Vec<Lit>>,
    gate_defs: BTreeMap<i32, Vec<Vec<Lit>>>,
    var_bits: BTreeMap<String, Vec<i32>>,
}

impl BvCnfBuilder {
    fn new(width: u8, vars: &[String]) -> Self {
        let mut b = Self {
            width: width as usize,
            next_var: 1,
            asserted: Vec::new(),
            gate_defs: BTreeMap::new(),
            var_bits: BTreeMap::new(),
        };
        for v in vars {
            b.ensure_var(v);
        }
        b
    }

    fn fresh_var(&mut self) -> i32 {
        let v = self.next_var;
        self.next_var += 1;
        v
    }

    fn ensure_var(&mut self, name: &str) -> Vec<Bit> {
        if let Some(bits) = self.var_bits.get(name) {
            return bits.iter().map(|&v| Bit::Lit(v)).collect();
        }
        // Allocate SAT variable IDs MSB-first so DPLL branches on high-order bits first
        // (collapses unsigned range/overflow comparisons from O(2^W) to O(W)!).
        let mut msb_vars = Vec::with_capacity(self.width);
        for _ in 0..self.width {
            msb_vars.push(self.fresh_var());
        }
        msb_vars.reverse(); // index i corresponds to bit i (LSB = 0, MSB = width - 1)
        self.var_bits.insert(name.to_string(), msb_vars.clone());
        msb_vars.into_iter().map(Bit::Lit).collect()
    }

    fn assert_bit(&mut self, b: Bit) {
        match b {
            Bit::Const(true) => {}
            Bit::Const(false) => {
                // Emit an explicit unsatisfiable pair `[v], [-v]` so Layer-0 LRAT certifies UNSAT.
                let v = self.fresh_var();
                self.asserted.push(vec![v]);
                self.asserted.push(vec![-v]);
            }
            Bit::Lit(l) => {
                self.asserted.push(vec![l]);
            }
        }
    }

    /// Exact directed Cone-of-Influence (COI) extraction: starts from `asserted` clauses and
    /// follows ONLY forward Tseitin gate definitions `o -> defining_clauses(o)`. Unused gates
    /// sharing input variables (e.g., other bit-lanes) are NEVER pulled in, and since
    /// `COI ⊆ full_cnf`, every Layer-0 `C1` LRAT UNSAT refutation is monotonically sound (`WrongAcc == 0`).
    fn prune_to_coi(&self) -> Vec<Vec<Lit>> {
        use std::collections::{BTreeSet, VecDeque};
        let mut out = self.asserted.clone();
        let mut visited: BTreeSet<i32> = BTreeSet::new();
        let mut queue: VecDeque<i32> = VecDeque::new();
        for cl in &self.asserted {
            for &l in cl {
                let v = l.abs();
                if visited.insert(v) {
                    queue.push_back(v);
                }
            }
        }
        while let Some(v) = queue.pop_front() {
            if let Some(defs) = self.gate_defs.get(&v) {
                for cl in defs {
                    out.push(cl.clone());
                    for &l in cl {
                        let nv = l.abs();
                        if visited.insert(nv) {
                            queue.push_back(nv);
                        }
                    }
                }
            }
        }
        out
    }

    fn mk_and(&mut self, a: Bit, b: Bit) -> Bit {
        match (a, b) {
            (Bit::Const(false), _) | (_, Bit::Const(false)) => Bit::Const(false),
            (Bit::Const(true), x) | (x, Bit::Const(true)) => x,
            (Bit::Lit(la), Bit::Lit(lb)) => {
                if la == lb {
                    return Bit::Lit(la);
                }
                if la == -lb {
                    return Bit::Const(false);
                }
                let o = self.fresh_var();
                self.gate_defs.insert(
                    o,
                    vec![vec![-o, la], vec![-o, lb], vec![o, -la, -lb]],
                );
                Bit::Lit(o)
            }
        }
    }

    fn mk_or(&mut self, a: Bit, b: Bit) -> Bit {
        self.mk_and(a.not(), b.not()).not()
    }

    fn mk_xor(&mut self, a: Bit, b: Bit) -> Bit {
        match (a, b) {
            (Bit::Const(false), x) | (x, Bit::Const(false)) => x,
            (Bit::Const(true), x) | (x, Bit::Const(true)) => x.not(),
            (Bit::Lit(la), Bit::Lit(lb)) => {
                if la == lb {
                    return Bit::Const(false);
                }
                if la == -lb {
                    return Bit::Const(true);
                }
                let o = self.fresh_var();
                self.gate_defs.insert(
                    o,
                    vec![
                        vec![-o, -la, -lb],
                        vec![-o, la, lb],
                        vec![o, -la, lb],
                        vec![o, la, -lb],
                    ],
                );
                Bit::Lit(o)
            }
        }
    }

    fn mk_eq_bit(&mut self, a: Bit, b: Bit) -> Bit {
        self.mk_xor(a, b).not()
    }

    fn full_adder(&mut self, a: Bit, b: Bit, cin: Bit) -> (Bit, Bit) {
        let axorb = self.mk_xor(a, b);
        let sum = self.mk_xor(axorb, cin);
        let ab = self.mk_and(a, b);
        let c_axorb = self.mk_and(cin, axorb);
        let cout = self.mk_or(ab, c_axorb);
        (sum, cout)
    }

    fn add_bits(&mut self, a: &[Bit], b: &[Bit], init_carry: Bit) -> (Vec<Bit>, Bit) {
        let mut out = Vec::with_capacity(self.width);
        let mut carry = init_carry;
        for i in 0..self.width {
            let (s, c) = self.full_adder(a[i], b[i], carry);
            out.push(s);
            carry = c;
        }
        (out, carry)
    }

    fn mul_bits(&mut self, a: &[Bit], b: &[Bit]) -> (Vec<Bit>, Bit) {
        let w = self.width;
        let mut acc = vec![Bit::Const(false); 2 * w];
        for i in 0..w {
            if matches!(b[i], Bit::Const(false)) {
                continue;
            }
            let mut carry = Bit::Const(false);
            for j in 0..w {
                let prod = self.mk_and(a[j], b[i]);
                let (s, c) = self.full_adder(acc[i + j], prod, carry);
                acc[i + j] = s;
                carry = c;
            }
            let mut k = i + w;
            while k < 2 * w && !matches!(carry, Bit::Const(false)) {
                let (s, c) = self.full_adder(acc[k], Bit::Const(false), carry);
                acc[k] = s;
                carry = c;
                k += 1;
            }
        }
        let lo = acc[..w].to_vec();
        let mut overflow = Bit::Const(false);
        for &hi_bit in &acc[w..] {
            overflow = self.mk_or(overflow, hi_bit);
        }
        (lo, overflow)
    }

    fn const_bits(&self, val: u64) -> Vec<Bit> {
        (0..self.width)
            .map(|i| Bit::Const(((val >> i) & 1) == 1))
            .collect()
    }

    fn encode_expr(&mut self, expr: &BvExpr) -> Vec<Bit> {
        match expr {
            BvExpr::Var { name } => self.ensure_var(name),
            BvExpr::Const { value } => self.const_bits(*value),
            BvExpr::Add { a, b } => {
                let ba = self.encode_expr(a);
                let bb = self.encode_expr(b);
                self.add_bits(&ba, &bb, Bit::Const(false)).0
            }
            BvExpr::Sub { a, b } => {
                let ba = self.encode_expr(a);
                let bb: Vec<Bit> = self.encode_expr(b).into_iter().map(Bit::not).collect();
                self.add_bits(&ba, &bb, Bit::Const(true)).0
            }
            BvExpr::Mul { a, b } => {
                let ba = self.encode_expr(a);
                let bb = self.encode_expr(b);
                self.mul_bits(&ba, &bb).0
            }
            BvExpr::And { a, b } => {
                let ba = self.encode_expr(a);
                let bb = self.encode_expr(b);
                (0..self.width).map(|i| self.mk_and(ba[i], bb[i])).collect()
            }
            BvExpr::Or { a, b } => {
                let ba = self.encode_expr(a);
                let bb = self.encode_expr(b);
                (0..self.width).map(|i| self.mk_or(ba[i], bb[i])).collect()
            }
            BvExpr::Xor { a, b } => {
                let ba = self.encode_expr(a);
                let bb = self.encode_expr(b);
                (0..self.width).map(|i| self.mk_xor(ba[i], bb[i])).collect()
            }
            BvExpr::Not { a } => self.encode_expr(a).into_iter().map(Bit::not).collect(),
            BvExpr::Shl { a, shift } => {
                let ba = self.encode_expr(a);
                let s = *shift as usize;
                (0..self.width)
                    .map(|i| if i < s { Bit::Const(false) } else { ba[i - s] })
                    .collect()
            }
            BvExpr::Lshr { a, shift } => {
                let ba = self.encode_expr(a);
                let s = *shift as usize;
                (0..self.width)
                    .map(|i| {
                        if i + s >= self.width {
                            Bit::Const(false)
                        } else {
                            ba[i + s]
                        }
                    })
                    .collect()
            }
        }
    }

    fn encode_eq(&mut self, a: &[Bit], b: &[Bit]) -> Bit {
        let mut acc = Bit::Const(true);
        for i in 0..self.width {
            let eq_i = self.mk_eq_bit(a[i], b[i]);
            acc = self.mk_and(acc, eq_i);
        }
        acc
    }

    fn encode_ult(&mut self, a: &[Bit], b: &[Bit]) -> Bit {
        // Direct exact unsigned lexicographic comparator (LSB -> MSB):
        // `lt_i = (!a[i] & b[i]) | (eq(a[i], b[i]) & lt_{i-1})`.
        // Automatically collapses any shared/identical bit-lanes (`a[i] == b[i]`) to ZERO clauses!
        let mut lt = Bit::Const(false);
        for i in 0..self.width {
            let strictly_less = self.mk_and(a[i].not(), b[i]);
            let equal = self.mk_eq_bit(a[i], b[i]);
            let carry_lt = self.mk_and(equal, lt);
            lt = self.mk_or(strictly_less, carry_lt);
        }
        lt
    }

    fn encode_pred(&mut self, pred: &BvPred) -> Bit {
        match pred {
            BvPred::BoolConst { value } => Bit::Const(*value),
            BvPred::Eq { a, b } => {
                let ba = self.encode_expr(a);
                let bb = self.encode_expr(b);
                self.encode_eq(&ba, &bb)
            }
            BvPred::Ne { a, b } => {
                let ba = self.encode_expr(a);
                let bb = self.encode_expr(b);
                self.encode_eq(&ba, &bb).not()
            }
            BvPred::Ult { a, b } => {
                let ba = self.encode_expr(a);
                let bb = self.encode_expr(b);
                self.encode_ult(&ba, &bb)
            }
            BvPred::Ule { a, b } => {
                let ba = self.encode_expr(a);
                let bb = self.encode_expr(b);
                self.encode_ult(&bb, &ba).not()
            }
            BvPred::Ugt { a, b } => {
                let ba = self.encode_expr(a);
                let bb = self.encode_expr(b);
                self.encode_ult(&bb, &ba)
            }
            BvPred::Uge { a, b } => {
                let ba = self.encode_expr(a);
                let bb = self.encode_expr(b);
                self.encode_ult(&ba, &bb).not()
            }
            BvPred::AddNoOverflow { a, b } => {
                let ba = self.encode_expr(a);
                let bb = self.encode_expr(b);
                let (_, cout) = self.add_bits(&ba, &bb, Bit::Const(false));
                cout.not()
            }
            BvPred::SubNoUnderflow { a, b } => {
                let ba = self.encode_expr(a);
                let bb = self.encode_expr(b);
                self.encode_ult(&ba, &bb).not()
            }
            BvPred::MulNoOverflow { a, b } => {
                let ba = self.encode_expr(a);
                let bb = self.encode_expr(b);
                let (_, ovf) = self.mul_bits(&ba, &bb);
                ovf.not()
            }
            BvPred::AlignUpNoOverflow { x, align_log2 } => {
                let bx = self.encode_expr(x);
                if (*align_log2 as usize) >= self.width {
                    let zero = self.const_bits(0);
                    self.encode_eq(&bx, &zero)
                } else {
                    let addend = (1u64 << (*align_log2 as u32)) - 1;
                    let badd = self.const_bits(addend);
                    let (_, cout) = self.add_bits(&bx, &badd, Bit::Const(false));
                    cout.not()
                }
            }
            BvPred::Not { p } => self.encode_pred(p).not(),
            BvPred::And { items } => {
                let mut acc = Bit::Const(true);
                for it in items {
                    let b = self.encode_pred(it);
                    acc = self.mk_and(acc, b);
                }
                acc
            }
            BvPred::Or { items } => {
                let mut acc = Bit::Const(false);
                for it in items {
                    let b = self.encode_pred(it);
                    acc = self.mk_or(acc, b);
                }
                acc
            }
            BvPred::Implies { lhs, rhs } => {
                let bl = self.encode_pred(lhs);
                let br = self.encode_pred(rhs);
                self.mk_or(bl.not(), br)
            }
        }
    }

    fn decode_model(&self, model: &BTreeMap<i32, bool>) -> BTreeMap<String, u64> {
        let mut out = BTreeMap::new();
        for (name, bits) in &self.var_bits {
            let mut val = 0u64;
            for (i, &v) in bits.iter().enumerate() {
                if *model.get(&v).unwrap_or(&false) {
                    val |= 1u64 << i;
                }
            }
            out.insert(name.clone(), val);
        }
        out
    }
}

/// Decompose top-level `And` and `Implies` in a goal into logically equivalent `(extra_hyps, atomic_goal)`
/// obligations (`H => (G1 ∧ G2)` <=> `(H => G1) ∧ (H => G2)`, `H => (P => Q)` <=> `(H ∧ P) => Q`).
fn decompose_bv_goal(
    base_hyps: &[BvPred],
    goal: &BvPred,
    out: &mut Vec<(Vec<BvPred>, BvPred)>,
) {
    match goal {
        BvPred::And { items } => {
            for it in items {
                decompose_bv_goal(base_hyps, it, out);
            }
        }
        BvPred::Implies { lhs, rhs } => {
            let mut hyps = base_hyps.to_vec();
            hyps.push((**lhs).clone());
            decompose_bv_goal(&hyps, rhs, out);
        }
        other => {
            out.push((base_hyps.to_vec(), other.clone()));
        }
    }
}

/// Audit a single atomic `(hyps => goal)` bitvector obligation; for `Eq(a, b)`, proves bit-lane by bit-lane
/// (`H => a_i == b_i` for each `i in 0..W`) so bitwise identities scale linearly (`O(W)`) even at 64-bit!
fn audit_bv_atomic(
    ob: &BvObligation,
    hyps: &[BvPred],
    goal: &BvPred,
) -> Result<(usize, usize, usize, String), BvAuditResult> {
    // Bit-lane decomposition for `Eq(a, b)`: every lane `i` gets its own Layer-0 C1 LRAT refutation!
    if let BvPred::Eq { a, b } = goal {
        let mut total_steps = 0usize;
        let mut max_vars = 0usize;
        let mut max_clauses = 0usize;
        let mut digests: Vec<String> = Vec::with_capacity(ob.width as usize);
        for lane in 0..(ob.width as usize) {
            let mut builder = BvCnfBuilder::new(ob.width, &ob.vars);
            for h in hyps {
                let hb = builder.encode_pred(h);
                if matches!(hb, Bit::Const(false)) {
                    return Err(BvAuditResult {
                        name: ob.name.clone(),
                        subsystem: ob.subsystem.clone(),
                        source_file: ob.source_file.clone(),
                        source_line: ob.source_line,
                        width: ob.width,
                        status: "INVALID".into(),
                        c1_lrat_verified: false,
                        lrat_steps: 0,
                        cnf_vars: 0,
                        cnf_clauses: 0,
                        cert_digest: None,
                        counterexample: None,
                        eval_verified: false,
                        detail: "vacuously contradictory hypothesis rejected (WrongAcc == 0 guard)".into(),
                    });
                }
                builder.assert_bit(hb);
            }
            let ba = builder.encode_expr(a);
            let bb = builder.encode_expr(b);
            let lane_eq = builder.mk_eq_bit(ba[lane], bb[lane]);
            builder.assert_bit(lane_eq.not());

            let coi_clauses = builder.prune_to_coi();
            let cnf_vars = (builder.next_var - 1).max(0) as usize;
            let cnf_clauses = coi_clauses.len();
            max_vars = max_vars.max(cnf_vars);
            max_clauses = max_clauses.max(cnf_clauses);
            match solve_cnf_certified(coi_clauses, ob.max_nodes.max(10_000)) {
                SatOutcome::Unsat { proof, receipt } if receipt.valid => {
                    total_steps += proof.steps.len();
                    digests.push(receipt.digest);
                }
                SatOutcome::Sat { model } => {
                    let cex = builder.decode_model(&model);
                    let hyps_ok = ob.hypotheses.iter().all(|h| eval_bv_pred(h, ob.width, &cex));
                    let goal_ok = eval_bv_pred(&ob.goal, ob.width, &cex);
                    let eval_verified = hyps_ok && !goal_ok;
                    return Err(BvAuditResult {
                        name: ob.name.clone(),
                        subsystem: ob.subsystem.clone(),
                        source_file: ob.source_file.clone(),
                        source_line: ob.source_line,
                        width: ob.width,
                        status: if eval_verified { "FALSIFIED".into() } else { "INVALID".into() },
                        c1_lrat_verified: false,
                        lrat_steps: 0,
                        cnf_vars,
                        cnf_clauses,
                        cert_digest: None,
                        counterexample: Some(cex),
                        eval_verified,
                        detail: format!(
                            "O3b found concrete {}-bit counterexample on bit-lane {} independently verified by exact bitvector evaluator",
                            ob.width, lane
                        ),
                    });
                }
                _ => {
                    return Err(BvAuditResult {
                        name: ob.name.clone(),
                        subsystem: ob.subsystem.clone(),
                        source_file: ob.source_file.clone(),
                        source_line: ob.source_line,
                        width: ob.width,
                        status: "BUDGET_EXCEEDED".into(),
                        c1_lrat_verified: false,
                        lrat_steps: 0,
                        cnf_vars,
                        cnf_clauses,
                        cert_digest: None,
                        counterexample: None,
                        eval_verified: false,
                        detail: format!("O3b SAT budget exceeded on Eq bit-lane {}", lane),
                    });
                }
            }
        }
        return Ok((
            total_steps,
            max_vars,
            max_clauses,
            statement_sha256(&digests.join("|")),
        ));
    }

    let mut builder = BvCnfBuilder::new(ob.width, &ob.vars);
    for h in hyps {
        let hb = builder.encode_pred(h);
        if matches!(hb, Bit::Const(false)) {
            return Err(BvAuditResult {
                name: ob.name.clone(),
                subsystem: ob.subsystem.clone(),
                source_file: ob.source_file.clone(),
                source_line: ob.source_line,
                width: ob.width,
                status: "INVALID".into(),
                c1_lrat_verified: false,
                lrat_steps: 0,
                cnf_vars: 0,
                cnf_clauses: 0,
                cert_digest: None,
                counterexample: None,
                eval_verified: false,
                detail: "vacuously contradictory hypothesis rejected (WrongAcc == 0 guard)".into(),
            });
        }
        builder.assert_bit(hb);
    }

    let gb = builder.encode_pred(goal);
    builder.assert_bit(gb.not());

    let coi_clauses = builder.prune_to_coi();
    let cnf_vars = (builder.next_var - 1).max(0) as usize;
    let cnf_clauses = coi_clauses.len();
    match solve_cnf_certified(coi_clauses, ob.max_nodes.max(10_000)) {
        SatOutcome::Unsat { proof, receipt } if receipt.valid => {
            Ok((proof.steps.len(), cnf_vars, cnf_clauses, receipt.digest))
        }
        SatOutcome::Unsat { .. } => Err(BvAuditResult {
            name: ob.name.clone(),
            subsystem: ob.subsystem.clone(),
            source_file: ob.source_file.clone(),
            source_line: ob.source_line,
            width: ob.width,
            status: "BUDGET_EXCEEDED".into(),
            c1_lrat_verified: false,
            lrat_steps: 0,
            cnf_vars,
            cnf_clauses,
            cert_digest: None,
            counterexample: None,
            eval_verified: false,
            detail: "LRAT receipt failed kernel verification".into(),
        }),
        SatOutcome::Sat { model } => {
            let cex = builder.decode_model(&model);
            let hyps_ok = ob
                .hypotheses
                .iter()
                .all(|h| eval_bv_pred(h, ob.width, &cex));
            let goal_ok = eval_bv_pred(&ob.goal, ob.width, &cex);
            let eval_verified = hyps_ok && !goal_ok;
            Err(BvAuditResult {
                name: ob.name.clone(),
                subsystem: ob.subsystem.clone(),
                source_file: ob.source_file.clone(),
                source_line: ob.source_line,
                width: ob.width,
                status: if eval_verified {
                    "FALSIFIED".into()
                } else {
                    "INVALID".into()
                },
                c1_lrat_verified: false,
                lrat_steps: 0,
                cnf_vars,
                cnf_clauses,
                cert_digest: None,
                counterexample: Some(cex),
                eval_verified,
                detail: if eval_verified {
                    format!(
                        "O3b found concrete {}-bit counterexample independently verified by exact bitvector evaluator",
                        ob.width
                    )
                } else {
                    "SAT model failed independent bitvector evaluator cross-check".into()
                },
            })
        }
        SatOutcome::BudgetExceeded => Err(BvAuditResult {
            name: ob.name.clone(),
            subsystem: ob.subsystem.clone(),
            source_file: ob.source_file.clone(),
            source_line: ob.source_line,
            width: ob.width,
            status: "BUDGET_EXCEEDED".into(),
            c1_lrat_verified: false,
            lrat_steps: 0,
            cnf_vars,
            cnf_clauses,
            cert_digest: None,
            counterexample: None,
            eval_verified: false,
            detail: format!("O3b SAT node budget ({}) exceeded", ob.max_nodes),
        }),
    }
}

/// Verify or falsify a fixed-width bitvector obligation via `O3b` bit-blasting + Layer-0 `C1` LRAT.
pub fn audit_bv_obligation(ob: &BvObligation) -> BvAuditResult {
    if ob.width == 0 || ob.width > 64 {
        return BvAuditResult {
            name: ob.name.clone(),
            subsystem: ob.subsystem.clone(),
            source_file: ob.source_file.clone(),
            source_line: ob.source_line,
            width: ob.width,
            status: "INVALID".into(),
            c1_lrat_verified: false,
            lrat_steps: 0,
            cnf_vars: 0,
            cnf_clauses: 0,
            cert_digest: None,
            counterexample: None,
            eval_verified: false,
            detail: format!("invalid bitvector width {} (must be 1..=64)", ob.width),
        };
    }

    let mut subgoals = Vec::new();
    decompose_bv_goal(&ob.hypotheses, &ob.goal, &mut subgoals);
    if subgoals.is_empty() {
        subgoals.push((ob.hypotheses.clone(), BvPred::BoolConst { value: true }));
    }

    let mut total_steps = 0usize;
    let mut max_vars = 0usize;
    let mut max_clauses = 0usize;
    let mut digests = Vec::with_capacity(subgoals.len());

    for (hyps, g) in &subgoals {
        match audit_bv_atomic(ob, hyps, g) {
            Ok((steps, v, c, dig)) => {
                total_steps += steps;
                max_vars = max_vars.max(v);
                max_clauses = max_clauses.max(c);
                digests.push(dig);
            }
            Err(early) => return early,
        }
    }

    let final_digest = if digests.len() == 1 {
        digests.pop().unwrap()
    } else {
        statement_sha256(&digests.join("|"))
    };

    BvAuditResult {
        name: ob.name.clone(),
        subsystem: ob.subsystem.clone(),
        source_file: ob.source_file.clone(),
        source_line: ob.source_line,
        width: ob.width,
        status: "PROVED".into(),
        c1_lrat_verified: true,
        lrat_steps: total_steps,
        cnf_vars: max_vars,
        cnf_clauses: max_clauses,
        cert_digest: Some(final_digest),
        counterexample: None,
        eval_verified: true,
        detail: format!(
            "O3b bitvector SAT UNSAT certified by Layer-0 C1 LRAT ({} steps across {} subgoal(s), {} vars, {} clauses, {}-bit)",
            total_steps,
            subgoals.len(),
            max_vars,
            max_clauses,
            ob.width
        ),
    }
}

// ============================================================================
// Part 2: O5b — Exact BigRat IEEE-754 Floating-Point Error-Bound Interval Oracle
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FpFormat {
    Fp16,
    Bf16,
    Fp32,
}

impl FpFormat {
    /// Unit roundoff `u = 2^-(p)` (IEEE-754 round-to-nearest-even relative error bound).
    pub fn unit_roundoff(self) -> BigRat {
        let shift: u32 = match self {
            FpFormat::Fp16 => 11,
            FpFormat::Bf16 => 8,
            FpFormat::Fp32 => 24,
        };
        let den = BigInt::from_bignat(BigNat::from_u64(2).pow(shift), false);
        BigRat::new(BigInt::one(), den).unwrap()
    }

    /// Exact absolute underflow/subnormal rounding bound `eta = 0.5 * min_subnormal`.
    pub fn min_subnormal_half(self) -> BigRat {
        let shift: u32 = match self {
            FpFormat::Fp16 => 25,
            FpFormat::Bf16 => 134,
            FpFormat::Fp32 => 150,
        };
        let den = BigInt::from_bignat(BigNat::from_u64(2).pow(shift), false);
        BigRat::new(BigInt::one(), den).unwrap()
    }

    /// Exact maximum finite representable magnitude for IEEE-754 format.
    pub fn max_finite(self) -> BigRat {
        let mag = match self {
            FpFormat::Fp16 => BigNat::from_u64(65_504),
            FpFormat::Bf16 => BigNat::from_u64(255).mul_ref(&BigNat::from_u64(2).pow(120)),
            FpFormat::Fp32 => BigNat::from_u64(16_777_215).mul_ref(&BigNat::from_u64(2).pow(104)),
        };
        BigRat::new(BigInt::from_bignat(mag, false), BigInt::one()).unwrap()
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum FpExpr {
    Var { name: String },
    /// Exact rational literal: `"p/q"` or integer string `"42"` or decimal `"0.001"`.
    Const { value: String },
    Add { a: Box<FpExpr>, b: Box<FpExpr> },
    Sub { a: Box<FpExpr>, b: Box<FpExpr> },
    Mul { a: Box<FpExpr>, b: Box<FpExpr> },
    Div { a: Box<FpExpr>, b: Box<FpExpr> },
    Neg { a: Box<FpExpr> },
    Abs { a: Box<FpExpr> },
    Sq { a: Box<FpExpr> },
    /// Exact sound enclosure of `1 / sqrt(arg + eps)` (requires `arg + eps > 0`).
    RsqrtEps { arg: Box<FpExpr>, eps: String },
    /// Exact sound enclosure of `exp(arg)` for shifted softmax (`arg <= 0`).
    ExpNonPos { arg: Box<FpExpr> },
    /// Exact IEEE-754 rounding operator `fl_fmt(inner)` with overflow/NaN guard.
    Round { fmt: FpFormat, inner: Box<FpExpr> },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FpGoal {
    /// Prove expression never divides by zero, never hits NaN domain, and stays finite in `fmt`.
    FiniteNoNan { expr: FpExpr, fmt: FpFormat },
    /// Prove `lo <= expr <= hi` (with finite/no-NaN guarantee across the entire input box).
    RangeBound { expr: FpExpr, lo: String, hi: String },
    /// Prove `|approx - exact| <= max_err` over the entire input box.
    AbsErrorBound {
        exact: FpExpr,
        approx: FpExpr,
        max_err: String,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FpVarBox {
    pub name: String,
    pub lo: String,
    pub hi: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FpObligation {
    pub name: String,
    #[serde(default = "default_subsystem")]
    pub subsystem: String,
    #[serde(default)]
    pub source_file: String,
    #[serde(default)]
    pub source_line: u32,
    pub vars: Vec<FpVarBox>,
    pub goal: FpGoal,
    #[serde(default = "default_fp_max_boxes")]
    pub max_boxes: usize,
}

fn default_fp_max_boxes() -> usize {
    64
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FpAuditResult {
    pub name: String,
    pub subsystem: String,
    pub source_file: String,
    pub source_line: u32,
    pub status: String, // "PROVED" | "FALSIFIED" | "INCONCLUSIVE" | "INVALID"
    pub finite_guaranteed: bool,
    pub subboxes_checked: usize,
    pub certified_lo: Option<String>,
    pub certified_hi: Option<String>,
    pub cert_digest: Option<String>,
    pub counterexample: Option<BTreeMap<String, String>>,
    pub detail: String,
}

/// Parse `"p/q"`, decimal `"-0.001"`, or integer `"42"` into an exact `BigRat`.
pub fn parse_exact_rat(s: &str) -> Result<BigRat, String> {
    let t = s.trim();
    if t.is_empty() {
        return Err("empty rational string".into());
    }
    if let Some((num_s, den_s)) = t.split_once('/') {
        let num = parse_bigint_str(num_s.trim())?;
        let den = parse_bigint_str(den_s.trim())?;
        return BigRat::new(num, den);
    }
    if let Some((int_part, frac_part)) = t.split_once('.') {
        let neg = int_part.starts_with('-');
        let int_digits = int_part.trim_start_matches(['-', '+']);
        let combined = format!("{}{}", if int_digits.is_empty() { "0" } else { int_digits }, frac_part);
        let mag = BigNat::parse_decimal(&combined)?;
        let den = BigNat::from_u64(10).pow(frac_part.len() as u32);
        return BigRat::new(BigInt::from_bignat(mag, neg), BigInt::from_bignat(den, false));
    }
    let num = parse_bigint_str(t)?;
    BigRat::new(num, BigInt::one())
}

fn parse_bigint_str(s: &str) -> Result<BigInt, String> {
    let t = s.trim();
    let (neg, digits) = if let Some(rest) = t.strip_prefix('-') {
        (true, rest)
    } else if let Some(rest) = t.strip_prefix('+') {
        (false, rest)
    } else {
        (false, t)
    };
    let mag = BigNat::parse_decimal(digits)?;
    Ok(BigInt::from_bignat(mag, neg))
}

fn rat_to_string(r: &BigRat) -> String {
    let n = r.num();
    let d = r.den();
    let sign = if n.is_neg() { "-" } else { "" };
    if d.is_one() {
        format!("{}{}", sign, n.abs().to_decimal_string())
    } else {
        format!("{}{}/{}", sign, n.abs().to_decimal_string(), d.to_decimal_string())
    }
}

#[derive(Clone, Debug)]
struct RatInterval {
    lo: BigRat,
    hi: BigRat,
}

impl RatInterval {
    fn new(lo: BigRat, hi: BigRat) -> Result<Self, String> {
        if lo > hi {
            return Err("inverted interval lo > hi".into());
        }
        Ok(Self { lo, hi })
    }

    fn point(v: BigRat) -> Self {
        Self { lo: v.clone(), hi: v }
    }

    fn abs_max(&self) -> BigRat {
        let a = if self.lo.is_neg() { -self.lo.clone() } else { self.lo.clone() };
        let b = if self.hi.is_neg() { -self.hi.clone() } else { self.hi.clone() };
        if a >= b { a } else { b }
    }

    fn width(&self) -> BigRat {
        self.hi.clone() - self.lo.clone()
    }

    fn midpoint(&self) -> BigRat {
        ((self.lo.clone() + self.hi.clone()) / BigRat::from_i64(2)).unwrap()
    }

    fn hull(&self, other: &Self) -> Self {
        Self {
            lo: if self.lo <= other.lo { self.lo.clone() } else { other.lo.clone() },
            hi: if self.hi >= other.hi { self.hi.clone() } else { other.hi.clone() },
        }
    }

    fn add(&self, o: &Self) -> Self {
        Self {
            lo: self.lo.clone() + o.lo.clone(),
            hi: self.hi.clone() + o.hi.clone(),
        }
    }

    fn sub(&self, o: &Self) -> Self {
        Self {
            lo: self.lo.clone() - o.hi.clone(),
            hi: self.hi.clone() - o.lo.clone(),
        }
    }

    fn neg(&self) -> Self {
        Self {
            lo: -self.hi.clone(),
            hi: -self.lo.clone(),
        }
    }

    fn abs(&self) -> Self {
        if !self.lo.is_neg() {
            self.clone()
        } else if !self.hi.is_pos() {
            self.neg()
        } else {
            Self {
                lo: BigRat::zero(),
                hi: self.abs_max(),
            }
        }
    }

    fn sq(&self) -> Self {
        let a = self.abs();
        Self {
            lo: a.lo.clone() * a.lo.clone(),
            hi: a.hi.clone() * a.hi.clone(),
        }
    }

    fn mul(&self, o: &Self) -> Self {
        let prods = [
            self.lo.clone() * o.lo.clone(),
            self.lo.clone() * o.hi.clone(),
            self.hi.clone() * o.lo.clone(),
            self.hi.clone() * o.hi.clone(),
        ];
        let mut lo = prods[0].clone();
        let mut hi = prods[0].clone();
        for p in &prods[1..] {
            if *p < lo {
                lo = p.clone();
            }
            if *p > hi {
                hi = p.clone();
            }
        }
        Self { lo, hi }
    }

    fn div(&self, o: &Self) -> Result<Self, String> {
        if !o.lo.is_pos() && !o.hi.is_neg() {
            return Err("division by interval containing zero (NaN/Inf risk)".into());
        }
        let inv = Self {
            lo: (BigRat::one() / o.hi.clone())?,
            hi: (BigRat::one() / o.lo.clone())?,
        };
        Ok(self.mul(&inv))
    }

    fn round_ieee(&self, fmt: FpFormat) -> Result<Self, String> {
        let max_f = fmt.max_finite();
        if self.abs_max() > max_f {
            return Err(format!(
                "IEEE-754 {:?} finite overflow risk: |x| up to {} > max_finite {}",
                fmt,
                rat_to_string(&self.abs_max()),
                rat_to_string(&max_f)
            ));
        }
        let u = fmt.unit_roundoff();
        let eta = fmt.min_subnormal_half();
        let one_minus_u = BigRat::one() - u.clone();
        let one_plus_u = BigRat::one() + u;
        let lo_a = self.lo.clone() * one_minus_u.clone();
        let lo_b = self.lo.clone() * one_plus_u.clone();
        let hi_a = self.hi.clone() * one_minus_u;
        let hi_b = self.hi.clone() * one_plus_u;
        let r_lo = (if lo_a <= lo_b { lo_a } else { lo_b }) - eta.clone();
        let r_hi = (if hi_a >= hi_b { hi_a } else { hi_b }) + eta;
        let res = Self { lo: r_lo, hi: r_hi };
        if res.abs_max() > max_f {
            return Err(format!(
                "IEEE-754 {:?} post-round overflow risk: |fl(x)| > max_finite",
                fmt
            ));
        }
        Ok(res)
    }
}

/// Exact rational sound enclosure `[lo, hi]` for `sqrt(y)` where `y > 0` (`lo^2 <= y <= hi^2`).
fn exact_sqrt_rat_bounds(y: &BigRat) -> Result<(BigRat, BigRat), String> {
    if !y.is_pos() {
        return Err("sqrt domain violation (y <= 0)".into());
    }
    // Initial f64 approximation converted to exact rational, then rigorously bracketed via Newton.
    let approx = y.to_f64_approx().sqrt();
    let mut hi = if approx.is_finite() && approx > 0.0 {
        // Construct an exact rational near `approx` using 1e6 scaling.
        let scaled = (approx * 1_000_000.0).ceil().max(1.0) as i64;
        BigRat::from_frac(scaled, 1_000_000).unwrap_or_else(|_| BigRat::one() + y.clone())
    } else {
        BigRat::one() + y.clone()
    };
    // Ensure hi^2 >= y
    if hi.clone() * hi.clone() < *y {
        hi = BigRat::one() + y.clone();
    }
    // 4 Newton steps from above (`hi_{k+1} = (hi_k + y / hi_k) / 2`) always satisfy `hi_{k+1}^2 >= y` by AM-GM!
    let two = BigRat::from_i64(2);
    for _ in 0..4 {
        let q = (y.clone() / hi.clone())?;
        hi = ((hi.clone() + q) / two.clone())?;
    }
    // Since `hi^2 >= y`, `lo = y / hi` satisfies `lo^2 = y^2 / hi^2 <= y`!
    let lo = (y.clone() / hi.clone())?;
    debug_assert!(lo.clone() * lo.clone() <= *y);
    debug_assert!(hi.clone() * hi.clone() >= *y);
    Ok((lo, hi))
}

/// Sound exact rational enclosure for `1 / sqrt(y)` on `[y.lo, y.hi]` with `y.lo > 0`.
fn eval_rsqrt_interval(y: &RatInterval) -> Result<RatInterval, String> {
    if !y.lo.is_pos() {
        return Err("rsqrt domain violation: argument + eps <= 0 (NaN/Inf risk)".into());
    }
    let (lo_s_lo, _) = exact_sqrt_rat_bounds(&y.lo)?;
    let (_, hi_s_hi) = exact_sqrt_rat_bounds(&y.hi)?;
    // Since `lo_s_lo <= sqrt(y.lo) <= sqrt(t) <= sqrt(y.hi) <= hi_s_hi`:
    // `1 / hi_s_hi <= 1 / sqrt(t) <= 1 / lo_s_lo`.
    Ok(RatInterval {
        lo: (BigRat::one() / hi_s_hi)?,
        hi: (BigRat::one() / lo_s_lo)?,
    })
}

/// Sound exact rational enclosure for `exp(t)` when `t <= 0` (shifted softmax):
/// For `u = -t >= 0`:
///   `max(0, 1 - u + u^2/2 - u^3/6) <= exp(-u) <= 1 / (1 + u + u^2/2)`.
fn eval_exp_nonpos_interval(x: &RatInterval) -> Result<RatInterval, String> {
    if x.hi.is_pos() {
        return Err("exp_nonpos violation: input may be > 0 (unshifted softmax overflow risk)".into());
    }
    let u_min = -x.hi.clone(); // >= 0
    let u_max = -x.lo.clone(); // >= u_min >= 0
    let two = BigRat::from_i64(2);
    let six = BigRat::from_i64(6);
    // Upper bound at smallest u: 1 / (1 + u_min + u_min^2 / 2)
    let u_min_sq_half = ((u_min.clone() * u_min.clone()) / two.clone())?;
    let hi_den = BigRat::one() + u_min + u_min_sq_half;
    let hi = (BigRat::one() / hi_den)?;
    // Lower bound at largest u: max(0, 1 - u_max + u_max^2/2 - u_max^3/6)
    let u2 = u_max.clone() * u_max.clone();
    let u3 = u2.clone() * u_max.clone();
    let taylor_lo = BigRat::one() - u_max + (u2 / two)? - (u3 / six)?;
    let lo = if taylor_lo.is_pos() {
        taylor_lo
    } else {
        BigRat::zero()
    };
    Ok(RatInterval { lo, hi })
}

fn eval_fp_expr(expr: &FpExpr, env: &BTreeMap<String, RatInterval>) -> Result<RatInterval, String> {
    match expr {
        FpExpr::Var { name } => env
            .get(name)
            .cloned()
            .ok_or_else(|| format!("unbound FP variable '{name}'")),
        FpExpr::Const { value } => Ok(RatInterval::point(parse_exact_rat(value)?)),
        FpExpr::Add { a, b } => Ok(eval_fp_expr(a, env)?.add(&eval_fp_expr(b, env)?)),
        FpExpr::Sub { a, b } => Ok(eval_fp_expr(a, env)?.sub(&eval_fp_expr(b, env)?)),
        FpExpr::Mul { a, b } => Ok(eval_fp_expr(a, env)?.mul(&eval_fp_expr(b, env)?)),
        FpExpr::Div { a, b } => eval_fp_expr(a, env)?.div(&eval_fp_expr(b, env)?),
        FpExpr::Neg { a } => Ok(eval_fp_expr(a, env)?.neg()),
        FpExpr::Abs { a } => Ok(eval_fp_expr(a, env)?.abs()),
        FpExpr::Sq { a } => Ok(eval_fp_expr(a, env)?.sq()),
        FpExpr::RsqrtEps { arg, eps } => {
            let eps_r = parse_exact_rat(eps)?;
            let shifted = eval_fp_expr(arg, env)?.add(&RatInterval::point(eps_r));
            eval_rsqrt_interval(&shifted)
        }
        FpExpr::ExpNonPos { arg } => {
            let v = eval_fp_expr(arg, env)?;
            eval_exp_nonpos_interval(&v)
        }
        FpExpr::Round { fmt, inner } => {
            let v = eval_fp_expr(inner, env)?;
            v.round_ieee(*fmt)
        }
    }
}

/// Dual interval `(exact_val, err_bound)` where `err_bound >= |approx - exact_val|` is
/// tracked symbolically across rounding operators to eliminate interval-subtraction dependency blowup.
#[derive(Clone, Debug)]
struct DualFpInterval {
    exact: RatInterval,
    approx: RatInterval,
    max_abs_err: BigRat,
}

fn eval_fp_expr_dual(
    expr: &FpExpr,
    env: &BTreeMap<String, RatInterval>,
) -> Result<DualFpInterval, String> {
    match expr {
        FpExpr::Var { name } => {
            let iv = env
                .get(name)
                .cloned()
                .ok_or_else(|| format!("unbound FP variable '{name}'"))?;
            Ok(DualFpInterval {
                exact: iv.clone(),
                approx: iv,
                max_abs_err: BigRat::zero(),
            })
        }
        FpExpr::Const { value } => {
            let iv = RatInterval::point(parse_exact_rat(value)?);
            Ok(DualFpInterval {
                exact: iv.clone(),
                approx: iv,
                max_abs_err: BigRat::zero(),
            })
        }
        FpExpr::Add { a, b } => {
            let da = eval_fp_expr_dual(a, env)?;
            let db = eval_fp_expr_dual(b, env)?;
            Ok(DualFpInterval {
                exact: da.exact.add(&db.exact),
                approx: da.approx.add(&db.approx),
                max_abs_err: da.max_abs_err + db.max_abs_err,
            })
        }
        FpExpr::Sub { a, b } => {
            let da = eval_fp_expr_dual(a, env)?;
            let db = eval_fp_expr_dual(b, env)?;
            Ok(DualFpInterval {
                exact: da.exact.sub(&db.exact),
                approx: da.approx.sub(&db.approx),
                max_abs_err: da.max_abs_err + db.max_abs_err,
            })
        }
        FpExpr::Mul { a, b } => {
            let da = eval_fp_expr_dual(a, env)?;
            let db = eval_fp_expr_dual(b, env)?;
            let err = da.exact.abs_max() * db.max_abs_err.clone()
                + db.exact.abs_max() * da.max_abs_err.clone()
                + da.max_abs_err * db.max_abs_err;
            Ok(DualFpInterval {
                exact: da.exact.mul(&db.exact),
                approx: da.approx.mul(&db.approx),
                max_abs_err: err,
            })
        }
        FpExpr::Div { a, b } => {
            let da = eval_fp_expr_dual(a, env)?;
            let db = eval_fp_expr_dual(b, env)?;
            let ex = da.exact.div(&db.exact)?;
            let ap = da.approx.div(&db.approx)?;
            let err = ap.sub(&ex).abs().hi;
            Ok(DualFpInterval {
                exact: ex,
                approx: ap,
                max_abs_err: err,
            })
        }
        FpExpr::Neg { a } => {
            let da = eval_fp_expr_dual(a, env)?;
            Ok(DualFpInterval {
                exact: da.exact.neg(),
                approx: da.approx.neg(),
                max_abs_err: da.max_abs_err,
            })
        }
        FpExpr::Abs { a } => {
            let da = eval_fp_expr_dual(a, env)?;
            Ok(DualFpInterval {
                exact: da.exact.abs(),
                approx: da.approx.abs(),
                max_abs_err: da.max_abs_err,
            })
        }
        FpExpr::Sq { a } => {
            let da = eval_fp_expr_dual(a, env)?;
            let err = BigRat::from_i64(2) * da.exact.abs_max() * da.max_abs_err.clone()
                + da.max_abs_err.clone() * da.max_abs_err;
            Ok(DualFpInterval {
                exact: da.exact.sq(),
                approx: da.approx.sq(),
                max_abs_err: err,
            })
        }
        FpExpr::RsqrtEps { arg, eps } => {
            let eps_r = parse_exact_rat(eps)?;
            let da = eval_fp_expr_dual(arg, env)?;
            let ex = eval_rsqrt_interval(&da.exact.add(&RatInterval::point(eps_r.clone())))?;
            let ap = eval_rsqrt_interval(&da.approx.add(&RatInterval::point(eps_r)))?;
            let err = ap.sub(&ex).abs().hi;
            Ok(DualFpInterval {
                exact: ex,
                approx: ap,
                max_abs_err: err,
            })
        }
        FpExpr::ExpNonPos { arg } => {
            let da = eval_fp_expr_dual(arg, env)?;
            let ex = eval_exp_nonpos_interval(&da.exact)?;
            let ap = eval_exp_nonpos_interval(&da.approx)?;
            // |exp(x) - exp(y)| <= |x - y| for all x, y <= 0 (1-Lipschitz on (-inf, 0]).
            Ok(DualFpInterval {
                exact: ex,
                approx: ap,
                max_abs_err: da.max_abs_err,
            })
        }
        FpExpr::Round { fmt, inner } => {
            let di = eval_fp_expr_dual(inner, env)?;
            let rounded = di.approx.round_ieee(*fmt)?;
            let round_err = fmt.unit_roundoff() * di.approx.abs_max() + fmt.min_subnormal_half();
            Ok(DualFpInterval {
                exact: di.exact,
                approx: rounded,
                max_abs_err: di.max_abs_err + round_err,
            })
        }
    }
}

fn strip_rounds(expr: &FpExpr) -> FpExpr {
    match expr {
        FpExpr::Round { inner, .. } => strip_rounds(inner),
        FpExpr::Add { a, b } => FpExpr::Add {
            a: Box::new(strip_rounds(a)),
            b: Box::new(strip_rounds(b)),
        },
        FpExpr::Sub { a, b } => FpExpr::Sub {
            a: Box::new(strip_rounds(a)),
            b: Box::new(strip_rounds(b)),
        },
        FpExpr::Mul { a, b } => FpExpr::Mul {
            a: Box::new(strip_rounds(a)),
            b: Box::new(strip_rounds(b)),
        },
        FpExpr::Div { a, b } => FpExpr::Div {
            a: Box::new(strip_rounds(a)),
            b: Box::new(strip_rounds(b)),
        },
        FpExpr::Neg { a } => FpExpr::Neg {
            a: Box::new(strip_rounds(a)),
        },
        FpExpr::Abs { a } => FpExpr::Abs {
            a: Box::new(strip_rounds(a)),
        },
        FpExpr::Sq { a } => FpExpr::Sq {
            a: Box::new(strip_rounds(a)),
        },
        FpExpr::RsqrtEps { arg, eps } => FpExpr::RsqrtEps {
            arg: Box::new(strip_rounds(arg)),
            eps: eps.clone(),
        },
        FpExpr::ExpNonPos { arg } => FpExpr::ExpNonPos {
            arg: Box::new(strip_rounds(arg)),
        },
        other => other.clone(),
    }
}

fn eval_goal_on_box(
    goal: &FpGoal,
    env: &BTreeMap<String, RatInterval>,
) -> Result<(bool, RatInterval, String), String> {
    match goal {
        FpGoal::FiniteNoNan { expr, fmt } => {
            let iv = eval_fp_expr(expr, env)?.round_ieee(*fmt)?;
            Ok((true, iv, "finite/no-NaN".into()))
        }
        FpGoal::RangeBound { expr, lo, hi } => {
            let req_lo = parse_exact_rat(lo)?;
            let req_hi = parse_exact_rat(hi)?;
            let iv = eval_fp_expr(expr, env)?;
            let ok = iv.lo >= req_lo && iv.hi <= req_hi;
            Ok((
                ok,
                iv,
                format!("range [{}, {}]", rat_to_string(&req_lo), rat_to_string(&req_hi)),
            ))
        }
        FpGoal::AbsErrorBound {
            exact,
            approx,
            max_err,
        } => {
            let bound = parse_exact_rat(max_err)?;
            // If `approx` is a rounded version of `exact`, use exact dual error tracking
            // (eliminates interval-subtraction dependency blowup while remaining 100% sound!).
            if strip_rounds(approx) == *exact {
                let dual = eval_fp_expr_dual(approx, env)?;
                let diff = RatInterval {
                    lo: BigRat::zero(),
                    hi: dual.max_abs_err,
                };
                let ok = diff.hi <= bound;
                return Ok((
                    ok,
                    diff,
                    format!("|approx - exact| <= {}", rat_to_string(&bound)),
                ));
            }
            let diff = eval_fp_expr(approx, env)?.sub(&eval_fp_expr(exact, env)?).abs();
            let ok = diff.hi <= bound;
            Ok((ok, diff, format!("|approx - exact| <= {}", rat_to_string(&bound))))
        }
    }
}

fn check_point_falsification(
    goal: &FpGoal,
    pt: &BTreeMap<String, BigRat>,
) -> Option<String> {
    let pt_env: BTreeMap<String, RatInterval> = pt
        .iter()
        .map(|(k, v)| (k.clone(), RatInterval::point(v.clone())))
        .collect();
    match goal {
        FpGoal::FiniteNoNan { expr, fmt } => {
            match eval_fp_expr(expr, &pt_env).and_then(|iv| iv.round_ieee(*fmt)) {
                Err(e) => Some(e),
                Ok(_) => None,
            }
        }
        FpGoal::RangeBound { expr, lo, hi } => {
            let req_lo = parse_exact_rat(lo).ok()?;
            let req_hi = parse_exact_rat(hi).ok()?;
            match eval_fp_expr(expr, &pt_env) {
                Err(e) => Some(e),
                Ok(iv) => {
                    // Definite falsification only when the ENTIRE point-enclosure lies outside `[req_lo, req_hi]`.
                    if iv.hi < req_lo || iv.lo > req_hi {
                        Some(format!(
                            "point value [{}, {}] violates range [{}, {}]",
                            rat_to_string(&iv.lo),
                            rat_to_string(&iv.hi),
                            rat_to_string(&req_lo),
                            rat_to_string(&req_hi)
                        ))
                    } else {
                        None
                    }
                }
            }
        }
        FpGoal::AbsErrorBound {
            exact,
            approx,
            max_err,
        } => {
            let bound = parse_exact_rat(max_err).ok()?;
            match (eval_fp_expr(exact, &pt_env), eval_fp_expr(approx, &pt_env)) {
                (Err(e), _) | (_, Err(e)) => Some(e),
                (Ok(ex), Ok(ap)) => {
                    let diff = ap.sub(&ex).abs();
                    if diff.lo > bound {
                        Some(format!(
                            "point abs error lower bound {} > max_err {}",
                            rat_to_string(&diff.lo),
                            rat_to_string(&bound)
                        ))
                    } else {
                        None
                    }
                }
            }
        }
    }
}

/// Certify or falsify an IEEE-754 FP error/range/finiteness obligation via exact `BigRat` intervals.
pub fn audit_fp_obligation(ob: &FpObligation) -> FpAuditResult {
    let mut init_box: BTreeMap<String, RatInterval> = BTreeMap::new();
    for vb in &ob.vars {
        let lo = match parse_exact_rat(&vb.lo) {
            Ok(r) => r,
            Err(e) => {
                return FpAuditResult {
                    name: ob.name.clone(),
                    subsystem: ob.subsystem.clone(),
                    source_file: ob.source_file.clone(),
                    source_line: ob.source_line,
                    status: "INVALID".into(),
                    finite_guaranteed: false,
                    subboxes_checked: 0,
                    certified_lo: None,
                    certified_hi: None,
                    cert_digest: None,
                    counterexample: None,
                    detail: format!("invalid lo '{}': {e}", vb.lo),
                };
            }
        };
        let hi = match parse_exact_rat(&vb.hi) {
            Ok(r) => r,
            Err(e) => {
                return FpAuditResult {
                    name: ob.name.clone(),
                    subsystem: ob.subsystem.clone(),
                    source_file: ob.source_file.clone(),
                    source_line: ob.source_line,
                    status: "INVALID".into(),
                    finite_guaranteed: false,
                    subboxes_checked: 0,
                    certified_lo: None,
                    certified_hi: None,
                    cert_digest: None,
                    counterexample: None,
                    detail: format!("invalid hi '{}': {e}", vb.hi),
                };
            }
        };
        match RatInterval::new(lo, hi) {
            Ok(iv) => {
                init_box.insert(vb.name.clone(), iv);
            }
            Err(e) => {
                return FpAuditResult {
                    name: ob.name.clone(),
                    subsystem: ob.subsystem.clone(),
                    source_file: ob.source_file.clone(),
                    source_line: ob.source_line,
                    status: "INVALID".into(),
                    finite_guaranteed: false,
                    subboxes_checked: 0,
                    certified_lo: None,
                    certified_hi: None,
                    cert_digest: None,
                    counterexample: None,
                    detail: e,
                };
            }
        }
    }

    // Fast corner + midpoint falsification probe first.
    let mut probe_pts: Vec<BTreeMap<String, BigRat>> = Vec::new();
    let mid_pt: BTreeMap<String, BigRat> = init_box
        .iter()
        .map(|(k, iv)| (k.clone(), iv.midpoint()))
        .collect();
    let lo_pt: BTreeMap<String, BigRat> = init_box
        .iter()
        .map(|(k, iv)| (k.clone(), iv.lo.clone()))
        .collect();
    let hi_pt: BTreeMap<String, BigRat> = init_box
        .iter()
        .map(|(k, iv)| (k.clone(), iv.hi.clone()))
        .collect();
    probe_pts.push(mid_pt);
    probe_pts.push(lo_pt);
    probe_pts.push(hi_pt);
    for pt in &probe_pts {
        if let Some(reason) = check_point_falsification(&ob.goal, pt) {
            let cex: BTreeMap<String, String> = pt
                .iter()
                .map(|(k, v)| (k.clone(), rat_to_string(v)))
                .collect();
            return FpAuditResult {
                name: ob.name.clone(),
                subsystem: ob.subsystem.clone(),
                source_file: ob.source_file.clone(),
                source_line: ob.source_line,
                status: "FALSIFIED".into(),
                finite_guaranteed: false,
                subboxes_checked: 1,
                certified_lo: None,
                certified_hi: None,
                cert_digest: None,
                counterexample: Some(cex),
                detail: format!("O5b exact rational counterexample: {reason}"),
            };
        }
    }

    // Adaptive box bisection with exact BigRat interval propagation.
    let max_boxes = ob.max_boxes.clamp(1, 512);
    let mut stack: Vec<BTreeMap<String, RatInterval>> = vec![init_box];
    let mut checked = 0usize;
    let mut hull: Option<RatInterval> = None;

    while let Some(bx) = stack.pop() {
        checked += 1;
        match eval_goal_on_box(&ob.goal, &bx) {
            Ok((true, iv, _)) => {
                hull = Some(match hull {
                    None => iv,
                    Some(h) => h.hull(&iv),
                });
            }
            Ok((false, _, reason)) | Err(reason) => {
                // Probe midpoint of failing box for concrete falsification.
                let mid: BTreeMap<String, BigRat> =
                    bx.iter().map(|(k, iv)| (k.clone(), iv.midpoint())).collect();
                if let Some(cex_reason) = check_point_falsification(&ob.goal, &mid) {
                    let cex: BTreeMap<String, String> = mid
                        .iter()
                        .map(|(k, v)| (k.clone(), rat_to_string(v)))
                        .collect();
                    return FpAuditResult {
                        name: ob.name.clone(),
                        subsystem: ob.subsystem.clone(),
                        source_file: ob.source_file.clone(),
                        source_line: ob.source_line,
                        status: "FALSIFIED".into(),
                        finite_guaranteed: false,
                        subboxes_checked: checked,
                        certified_lo: None,
                        certified_hi: None,
                        cert_digest: None,
                        counterexample: Some(cex),
                        detail: format!("O5b exact rational counterexample: {cex_reason}"),
                    };
                }
                if checked + stack.len() + 2 > max_boxes {
                    return FpAuditResult {
                        name: ob.name.clone(),
                        subsystem: ob.subsystem.clone(),
                        source_file: ob.source_file.clone(),
                        source_line: ob.source_line,
                        status: "INCONCLUSIVE".into(),
                        finite_guaranteed: false,
                        subboxes_checked: checked,
                        certified_lo: hull.as_ref().map(|h| rat_to_string(&h.lo)),
                        certified_hi: hull.as_ref().map(|h| rat_to_string(&h.hi)),
                        cert_digest: None,
                        counterexample: None,
                        detail: format!(
                            "O5b box budget ({max_boxes}) reached before closing interval: {reason}"
                        ),
                    };
                }
                // Bisect along widest variable coordinate.
                let split_var = bx
                    .iter()
                    .filter(|(_, iv)| iv.width().is_pos())
                    .max_by(|a, b| a.1.width().cmp(&b.1.width()))
                    .map(|(k, _)| k.clone());
                let Some(vname) = split_var else {
                    return FpAuditResult {
                        name: ob.name.clone(),
                        subsystem: ob.subsystem.clone(),
                        source_file: ob.source_file.clone(),
                        source_line: ob.source_line,
                        status: "INCONCLUSIVE".into(),
                        finite_guaranteed: false,
                        subboxes_checked: checked,
                        certified_lo: None,
                        certified_hi: None,
                        cert_digest: None,
                        counterexample: None,
                        detail: format!("point box inconclusive: {reason}"),
                    };
                };
                let iv = bx.get(&vname).unwrap().clone();
                let mid_val = iv.midpoint();
                let mut left = bx.clone();
                let mut right = bx;
                left.insert(
                    vname.clone(),
                    RatInterval {
                        lo: iv.lo,
                        hi: mid_val.clone(),
                    },
                );
                right.insert(
                    vname,
                    RatInterval {
                        lo: mid_val,
                        hi: iv.hi,
                    },
                );
                stack.push(right);
                stack.push(left);
            }
        }
    }

    let final_iv = hull.unwrap_or_else(|| RatInterval::point(BigRat::zero()));
    let lo_s = rat_to_string(&final_iv.lo);
    let hi_s = rat_to_string(&final_iv.hi);
    let digest = statement_sha256(&format!(
        "O5b_exact_bigrat_fp|{}|{}|[{},{}]|boxes={}",
        ob.name, ob.subsystem, lo_s, hi_s, checked
    ));
    FpAuditResult {
        name: ob.name.clone(),
        subsystem: ob.subsystem.clone(),
        source_file: ob.source_file.clone(),
        source_line: ob.source_line,
        status: "PROVED".into(),
        finite_guaranteed: true,
        subboxes_checked: checked,
        certified_lo: Some(lo_s.clone()),
        certified_hi: Some(hi_s.clone()),
        cert_digest: Some(digest),
        counterexample: None,
        detail: format!(
            "O5b exact BigRat IEEE-754 interval certified across {} sub-box(es): [{}, {}]",
            checked, lo_s, hi_s
        ),
    }
}

// ============================================================================
// Part 3: O5c — Multi-Dimensional Tensor Stride, N-Step Higham FP Accumulation,
//               & Bounded Quantifier (forall i in [lo, hi]) Oracles
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TensorStrideObligation {
    pub name: String,
    #[serde(default = "default_subsystem")]
    pub subsystem: String,
    #[serde(default)]
    pub source_file: String,
    #[serde(default)]
    pub source_line: u32,
    pub dims: Vec<u64>,
    pub strides: Vec<u64>,
    #[serde(default)]
    pub base_offset: u64,
    pub buf_len: u64,
    #[serde(default = "default_true")]
    pub require_non_aliasing: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TensorStrideAuditResult {
    pub name: String,
    pub subsystem: String,
    pub source_file: String,
    pub source_line: u32,
    pub status: String, // "PROVED" | "FALSIFIED" | "INCONCLUSIVE" | "INVALID"
    pub in_bounds: bool,
    pub non_aliasing: bool,
    pub max_offset: Option<u128>,
    pub cert_digest: Option<String>,
    pub oob_witness: Option<Vec<u64>>,
    pub alias_witness: Option<(Vec<u64>, Vec<u64>, u128)>,
    pub eval_verified: bool,
    pub detail: String,
}

fn eval_tensor_offset(base: u64, strides: &[u64], idx: &[u64]) -> Option<u128> {
    let mut acc: u128 = base as u128;
    for (&s, &i) in strides.iter().zip(idx.iter()) {
        let term = (s as u128).checked_mul(i as u128)?;
        acc = acc.checked_add(term)?;
    }
    Some(acc)
}

/// Exact multi-dimensional tensor stride in-bounds & non-aliasing verifier (`WrongAcc == 0`).
pub fn audit_tensor_stride_obligation(ob: &TensorStrideObligation) -> TensorStrideAuditResult {
    let invalid = |msg: String| TensorStrideAuditResult {
        name: ob.name.clone(),
        subsystem: ob.subsystem.clone(),
        source_file: ob.source_file.clone(),
        source_line: ob.source_line,
        status: "INVALID".into(),
        in_bounds: false,
        non_aliasing: false,
        max_offset: None,
        cert_digest: None,
        oob_witness: None,
        alias_witness: None,
        eval_verified: false,
        detail: msg,
    };

    if ob.dims.is_empty() || ob.dims.len() != ob.strides.len() {
        return invalid("dims and strides must be non-empty and equal length".into());
    }
    if ob.dims.iter().any(|&d| d == 0) {
        return invalid("tensor dimensions must all be >= 1".into());
    }

    // 1. Exact maximum offset check: `max_idx = (D_0 - 1, ..., D_{k-1} - 1)`.
    let max_idx: Vec<u64> = ob.dims.iter().map(|&d| d - 1).collect();
    let Some(max_off) = eval_tensor_offset(ob.base_offset, &ob.strides, &max_idx) else {
        return TensorStrideAuditResult {
            name: ob.name.clone(),
            subsystem: ob.subsystem.clone(),
            source_file: ob.source_file.clone(),
            source_line: ob.source_line,
            status: "FALSIFIED".into(),
            in_bounds: false,
            non_aliasing: false,
            max_offset: None,
            cert_digest: None,
            oob_witness: Some(max_idx),
            alias_witness: None,
            eval_verified: true,
            detail: "tensor offset overflows u128 at upper corner index".into(),
        };
    };
    if max_off >= ob.buf_len as u128 {
        return TensorStrideAuditResult {
            name: ob.name.clone(),
            subsystem: ob.subsystem.clone(),
            source_file: ob.source_file.clone(),
            source_line: ob.source_line,
            status: "FALSIFIED".into(),
            in_bounds: false,
            non_aliasing: false,
            max_offset: Some(max_off),
            cert_digest: None,
            oob_witness: Some(max_idx),
            alias_witness: None,
            eval_verified: true,
            detail: format!(
                "O5c tensor OOB counterexample: max_offset {} >= buf_len {}",
                max_off, ob.buf_len
            ),
        };
    }

    // 2. Exact non-aliasing (injectivity) check if required.
    let non_aliasing = ob.require_non_aliasing;
    if ob.require_non_aliasing {
        // Active axes have dim > 1 (dim == 1 can only take index 0 and never aliases).
        let mut active: Vec<(u64, u64, usize)> = ob
            .dims
            .iter()
            .zip(ob.strides.iter())
            .enumerate()
            .filter(|(_, (&d, _))| d > 1)
            .map(|(ax, (&d, &s))| (s, d, ax))
            .collect();

        // Any active axis with stride 0 immediately aliases `[0..]` with `[..1..]`.
        if let Some(&(_, _, ax)) = active.iter().find(|&&(s, _, _)| s == 0) {
            let idx_a = vec![0u64; ob.dims.len()];
            let mut idx_b = vec![0u64; ob.dims.len()];
            idx_b[ax] = 1;
            let off_a = eval_tensor_offset(ob.base_offset, &ob.strides, &idx_a).unwrap();
            let off_b = eval_tensor_offset(ob.base_offset, &ob.strides, &idx_b).unwrap();
            return TensorStrideAuditResult {
                name: ob.name.clone(),
                subsystem: ob.subsystem.clone(),
                source_file: ob.source_file.clone(),
                source_line: ob.source_line,
                status: "FALSIFIED".into(),
                in_bounds: true,
                non_aliasing: false,
                max_offset: Some(max_off),
                cert_digest: None,
                oob_witness: None,
                alias_witness: Some((idx_a, idx_b, off_a)),
                eval_verified: off_a == off_b,
                detail: format!(
                    "O5c zero-stride aliasing witness on axis {}: both indices map to offset {}",
                    ax, off_a
                ),
            };
        }

        active.sort_unstable_by_key(|&(s, d, ax)| (s, d, ax));
        let mut prefix_max: u128 = 0;
        let mut prefix_axes: Vec<(u64, u64, usize)> = Vec::new();

        for &(s, d, ax) in &active {
            if (s as u128) <= prefix_max {
                // Attempt exact greedy representation of `k * s` using strictly smaller-stride axes!
                let mut found: Option<(Vec<u64>, Vec<u64>, u128)> = None;
                let max_k = (d - 1).min(16);
                for k in 1..=max_k {
                    let mut rem = (k as u128) * (s as u128);
                    let mut idx_a = vec![0u64; ob.dims.len()];
                    let mut idx_b = vec![0u64; ob.dims.len()];
                    idx_b[ax] = k;
                    for &(ps, pd, pax) in prefix_axes.iter().rev() {
                        if rem == 0 {
                            break;
                        }
                        let take = (rem / (ps as u128)).min((pd - 1) as u128) as u64;
                        idx_a[pax] = take;
                        rem -= (take as u128) * (ps as u128);
                    }
                    if rem == 0 && idx_a != idx_b {
                        let oa = eval_tensor_offset(ob.base_offset, &ob.strides, &idx_a).unwrap();
                        let ob_off = eval_tensor_offset(ob.base_offset, &ob.strides, &idx_b).unwrap();
                        if oa == ob_off {
                            found = Some((idx_a, idx_b, oa));
                            break;
                        }
                    }
                }
                if let Some((ia, ib, off)) = found {
                    return TensorStrideAuditResult {
                        name: ob.name.clone(),
                        subsystem: ob.subsystem.clone(),
                        source_file: ob.source_file.clone(),
                        source_line: ob.source_line,
                        status: "FALSIFIED".into(),
                        in_bounds: true,
                        non_aliasing: false,
                        max_offset: Some(max_off),
                        cert_digest: None,
                        oob_witness: None,
                        alias_witness: Some((ia.clone(), ib.clone(), off)),
                        eval_verified: true,
                        detail: format!(
                            "O5c verified tensor aliasing collision: {:?} and {:?} both map to offset {}",
                            ia, ib, off
                        ),
                    };
                }
                return TensorStrideAuditResult {
                    name: ob.name.clone(),
                    subsystem: ob.subsystem.clone(),
                    source_file: ob.source_file.clone(),
                    source_line: ob.source_line,
                    status: "INCONCLUSIVE".into(),
                    in_bounds: true,
                    non_aliasing: false,
                    max_offset: Some(max_off),
                    cert_digest: None,
                    oob_witness: None,
                    alias_witness: None,
                    eval_verified: false,
                    detail: format!(
                        "O5c stride {} <= prefix span {} on axis {} (no greedy collision witness found)",
                        s, prefix_max, ax
                    ),
                };
            }
            prefix_max = prefix_max.saturating_add(((d - 1) as u128) * (s as u128));
            prefix_axes.push((s, d, ax));
        }
    }

    let digest = statement_sha256(&format!(
        "O5c_tensor_stride|{}|dims={:?}|strides={:?}|base={}|max={}|len={}|inj={}",
        ob.name, ob.dims, ob.strides, ob.base_offset, max_off, ob.buf_len, non_aliasing
    ));
    TensorStrideAuditResult {
        name: ob.name.clone(),
        subsystem: ob.subsystem.clone(),
        source_file: ob.source_file.clone(),
        source_line: ob.source_line,
        status: "PROVED".into(),
        in_bounds: true,
        non_aliasing,
        max_offset: Some(max_off),
        cert_digest: Some(digest),
        oob_witness: None,
        alias_witness: None,
        eval_verified: true,
        detail: format!(
            "O5c exact tensor layout certified: max_offset {} < buf_len {} (headroom {}), non_aliasing={}",
            max_off,
            ob.buf_len,
            (ob.buf_len as u128) - 1 - max_off,
            non_aliasing
        ),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FpAccumKind {
    Sum,
    Dot,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FpAccumObligation {
    pub name: String,
    #[serde(default = "default_subsystem")]
    pub subsystem: String,
    #[serde(default)]
    pub source_file: String,
    #[serde(default)]
    pub source_line: u32,
    pub kind: FpAccumKind,
    pub fmt: FpFormat,
    pub length: u64,
    pub max_abs_a: String,
    #[serde(default)]
    pub max_abs_b: Option<String>,
    pub max_abs_err: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FpAccumAuditResult {
    pub name: String,
    pub subsystem: String,
    pub source_file: String,
    pub source_line: u32,
    pub status: String, // "PROVED" | "FALSIFIED" | "INCONCLUSIVE" | "INVALID"
    pub finite_guaranteed: bool,
    pub certified_err_bound: Option<String>,
    pub certified_max_sum: Option<String>,
    pub cert_digest: Option<String>,
    pub detail: String,
}

/// Higham Theorem 3.1 exact `BigRat` `N`-step IEEE-754 summation & dot-product error bound (`WrongAcc == 0`).
pub fn audit_fp_accum_obligation(ob: &FpAccumObligation) -> FpAccumAuditResult {
    let invalid = |msg: String| FpAccumAuditResult {
        name: ob.name.clone(),
        subsystem: ob.subsystem.clone(),
        source_file: ob.source_file.clone(),
        source_line: ob.source_line,
        status: "INVALID".into(),
        finite_guaranteed: false,
        certified_err_bound: None,
        certified_max_sum: None,
        cert_digest: None,
        detail: msg,
    };

    if ob.length == 0 {
        return invalid("length must be >= 1".into());
    }
    let max_a = match parse_exact_rat(&ob.max_abs_a) {
        Ok(r) if !r.is_neg() => r,
        Ok(_) => return invalid("max_abs_a must be >= 0".into()),
        Err(e) => return invalid(format!("invalid max_abs_a: {e}")),
    };
    let max_err_budget = match parse_exact_rat(&ob.max_abs_err) {
        Ok(r) if !r.is_neg() => r,
        Ok(_) => return invalid("max_abs_err must be >= 0".into()),
        Err(e) => return invalid(format!("invalid max_abs_err: {e}")),
    };
    let max_b = match ob.kind {
        FpAccumKind::Sum => BigRat::one(),
        FpAccumKind::Dot => match ob.max_abs_b.as_deref() {
            Some(s) => match parse_exact_rat(s) {
                Ok(r) if !r.is_neg() => r,
                Ok(_) => return invalid("max_abs_b must be >= 0".into()),
                Err(e) => return invalid(format!("invalid max_abs_b: {e}")),
            },
            None => max_a.clone(),
        },
    };

    let n_rat = BigRat::new(BigInt::from_bignat(BigNat::from_u64(ob.length), false), BigInt::one()).unwrap();
    let u = ob.fmt.unit_roundoff();
    let eta = ob.fmt.min_subnormal_half();
    let max_f = ob.fmt.max_finite();

    let k_steps = match ob.kind {
        FpAccumKind::Sum => ob.length.saturating_sub(1),
        FpAccumKind::Dot => ob.length,
    };
    let k_rat = BigRat::new(BigInt::from_bignat(BigNat::from_u64(k_steps), false), BigInt::one()).unwrap();
    let ku = k_rat * u;
    if ku >= BigRat::one() {
        return FpAccumAuditResult {
            name: ob.name.clone(),
            subsystem: ob.subsystem.clone(),
            source_file: ob.source_file.clone(),
            source_line: ob.source_line,
            status: "FALSIFIED".into(),
            finite_guaranteed: false,
            certified_err_bound: None,
            certified_max_sum: None,
            cert_digest: None,
            detail: format!(
                "O5c Higham precision collapse: k*u = {} >= 1 for {:?} length={}",
                rat_to_string(&ku),
                ob.fmt,
                ob.length
            ),
        };
    }

    let prod_max = match ob.kind {
        FpAccumKind::Sum => max_a.clone(),
        FpAccumKind::Dot => max_a.clone() * max_b.clone(),
    };
    let cond_sum = n_rat.clone() * prod_max.clone();
    if prod_max > max_f || cond_sum > max_f {
        return FpAccumAuditResult {
            name: ob.name.clone(),
            subsystem: ob.subsystem.clone(),
            source_file: ob.source_file.clone(),
            source_line: ob.source_line,
            status: "FALSIFIED".into(),
            finite_guaranteed: false,
            certified_err_bound: None,
            certified_max_sum: Some(rat_to_string(&cond_sum)),
            cert_digest: None,
            detail: format!(
                "O5c exact {:?} overflow at uniform max inputs: sum {} > max_finite {}",
                ob.fmt,
                rat_to_string(&cond_sum),
                rat_to_string(&max_f)
            ),
        };
    }

    let gamma_k = (ku.clone() / (BigRat::one() - ku)).unwrap();
    let subnormal_term = match ob.kind {
        FpAccumKind::Sum => n_rat * eta,
        FpAccumKind::Dot => n_rat * (max_a + max_b + BigRat::one()) * eta,
    };
    let err_bound = gamma_k * cond_sum.clone() + subnormal_term;
    let max_rounded_sum = cond_sum.clone() + err_bound.clone();
    if max_rounded_sum > max_f {
        return FpAccumAuditResult {
            name: ob.name.clone(),
            subsystem: ob.subsystem.clone(),
            source_file: ob.source_file.clone(),
            source_line: ob.source_line,
            status: "INCONCLUSIVE".into(),
            finite_guaranteed: false,
            certified_err_bound: Some(rat_to_string(&err_bound)),
            certified_max_sum: Some(rat_to_string(&max_rounded_sum)),
            cert_digest: None,
            detail: format!(
                "O5c post-rounding envelope {} exceeds {:?} max_finite",
                rat_to_string(&max_rounded_sum),
                ob.fmt
            ),
        };
    }

    let err_s = rat_to_string(&err_bound);
    let sum_s = rat_to_string(&max_rounded_sum);
    if err_bound > max_err_budget {
        return FpAccumAuditResult {
            name: ob.name.clone(),
            subsystem: ob.subsystem.clone(),
            source_file: ob.source_file.clone(),
            source_line: ob.source_line,
            status: "INCONCLUSIVE".into(),
            finite_guaranteed: true,
            certified_err_bound: Some(err_s.clone()),
            certified_max_sum: Some(sum_s),
            cert_digest: None,
            detail: format!(
                "O5c Higham drift bound {} exceeds target budget {}",
                err_s,
                rat_to_string(&max_err_budget)
            ),
        };
    }

    let digest = statement_sha256(&format!(
        "O5c_higham_fp_accum|{}|{:?}|{:?}|N={}|err={}|sum={}",
        ob.name, ob.kind, ob.fmt, ob.length, err_s, sum_s
    ));
    FpAccumAuditResult {
        name: ob.name.clone(),
        subsystem: ob.subsystem.clone(),
        source_file: ob.source_file.clone(),
        source_line: ob.source_line,
        status: "PROVED".into(),
        finite_guaranteed: true,
        certified_err_bound: Some(err_s.clone()),
        certified_max_sum: Some(sum_s.clone()),
        cert_digest: Some(digest),
        detail: format!(
            "O5c Higham Theorem 3.1 certified for {:?} {:?} (N={}): |err| <= {} <= {}, |sum| <= {}",
            ob.fmt,
            ob.kind,
            ob.length,
            err_s,
            rat_to_string(&max_err_budget),
            sum_s
        ),
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BoundedForallObligation {
    pub name: String,
    #[serde(default = "default_subsystem")]
    pub subsystem: String,
    #[serde(default)]
    pub source_file: String,
    #[serde(default)]
    pub source_line: u32,
    pub index_var: String,
    pub lo: u64,
    pub hi: u64,
    pub width: u8,
    pub vars: Vec<String>,
    #[serde(default)]
    pub hypotheses: Vec<BvPred>,
    pub goal: BvPred,
    #[serde(default = "default_bv_max_nodes")]
    pub max_nodes: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BoundedForallAuditResult {
    pub name: String,
    pub subsystem: String,
    pub source_file: String,
    pub source_line: u32,
    pub status: String, // "PROVED" | "FALSIFIED" | "BUDGET_EXCEEDED" | "INVALID"
    pub c1_lrat_verified: bool,
    pub instances_checked: usize,
    pub total_lrat_steps: usize,
    pub cert_digest: Option<String>,
    pub failing_index: Option<u64>,
    pub counterexample: Option<BTreeMap<String, u64>>,
    pub eval_verified: bool,
    pub detail: String,
}

fn subst_bv_expr(expr: &BvExpr, var: &str, val: u64) -> BvExpr {
    match expr {
        BvExpr::Var { name } if name == var => BvExpr::Const { value: val },
        BvExpr::Var { name } => BvExpr::Var { name: name.clone() },
        BvExpr::Const { value } => BvExpr::Const { value: *value },
        BvExpr::Add { a, b } => BvExpr::Add {
            a: Box::new(subst_bv_expr(a, var, val)),
            b: Box::new(subst_bv_expr(b, var, val)),
        },
        BvExpr::Sub { a, b } => BvExpr::Sub {
            a: Box::new(subst_bv_expr(a, var, val)),
            b: Box::new(subst_bv_expr(b, var, val)),
        },
        BvExpr::Mul { a, b } => BvExpr::Mul {
            a: Box::new(subst_bv_expr(a, var, val)),
            b: Box::new(subst_bv_expr(b, var, val)),
        },
        BvExpr::And { a, b } => BvExpr::And {
            a: Box::new(subst_bv_expr(a, var, val)),
            b: Box::new(subst_bv_expr(b, var, val)),
        },
        BvExpr::Or { a, b } => BvExpr::Or {
            a: Box::new(subst_bv_expr(a, var, val)),
            b: Box::new(subst_bv_expr(b, var, val)),
        },
        BvExpr::Xor { a, b } => BvExpr::Xor {
            a: Box::new(subst_bv_expr(a, var, val)),
            b: Box::new(subst_bv_expr(b, var, val)),
        },
        BvExpr::Not { a } => BvExpr::Not {
            a: Box::new(subst_bv_expr(a, var, val)),
        },
        BvExpr::Shl { a, shift } => BvExpr::Shl {
            a: Box::new(subst_bv_expr(a, var, val)),
            shift: *shift,
        },
        BvExpr::Lshr { a, shift } => BvExpr::Lshr {
            a: Box::new(subst_bv_expr(a, var, val)),
            shift: *shift,
        },
    }
}

fn subst_bv_pred(pred: &BvPred, var: &str, val: u64) -> BvPred {
    match pred {
        BvPred::BoolConst { value } => BvPred::BoolConst { value: *value },
        BvPred::Eq { a, b } => BvPred::Eq {
            a: subst_bv_expr(a, var, val),
            b: subst_bv_expr(b, var, val),
        },
        BvPred::Ne { a, b } => BvPred::Ne {
            a: subst_bv_expr(a, var, val),
            b: subst_bv_expr(b, var, val),
        },
        BvPred::Ult { a, b } => BvPred::Ult {
            a: subst_bv_expr(a, var, val),
            b: subst_bv_expr(b, var, val),
        },
        BvPred::Ule { a, b } => BvPred::Ule {
            a: subst_bv_expr(a, var, val),
            b: subst_bv_expr(b, var, val),
        },
        BvPred::Ugt { a, b } => BvPred::Ugt {
            a: subst_bv_expr(a, var, val),
            b: subst_bv_expr(b, var, val),
        },
        BvPred::Uge { a, b } => BvPred::Uge {
            a: subst_bv_expr(a, var, val),
            b: subst_bv_expr(b, var, val),
        },
        BvPred::AddNoOverflow { a, b } => BvPred::AddNoOverflow {
            a: subst_bv_expr(a, var, val),
            b: subst_bv_expr(b, var, val),
        },
        BvPred::SubNoUnderflow { a, b } => BvPred::SubNoUnderflow {
            a: subst_bv_expr(a, var, val),
            b: subst_bv_expr(b, var, val),
        },
        BvPred::MulNoOverflow { a, b } => BvPred::MulNoOverflow {
            a: subst_bv_expr(a, var, val),
            b: subst_bv_expr(b, var, val),
        },
        BvPred::AlignUpNoOverflow { x, align_log2 } => BvPred::AlignUpNoOverflow {
            x: subst_bv_expr(x, var, val),
            align_log2: *align_log2,
        },
        BvPred::Not { p } => BvPred::Not {
            p: Box::new(subst_bv_pred(p, var, val)),
        },
        BvPred::And { items } => BvPred::And {
            items: items.iter().map(|it| subst_bv_pred(it, var, val)).collect(),
        },
        BvPred::Or { items } => BvPred::Or {
            items: items.iter().map(|it| subst_bv_pred(it, var, val)).collect(),
        },
        BvPred::Implies { lhs, rhs } => BvPred::Implies {
            lhs: Box::new(subst_bv_pred(lhs, var, val)),
            rhs: Box::new(subst_bv_pred(rhs, var, val)),
        },
    }
}

/// Certify `forall i in [lo, hi], hyps(i) => goal(i)` by Layer-0 `C1` LRAT per step (`WrongAcc == 0`).
pub fn audit_bounded_forall_obligation(ob: &BoundedForallObligation) -> BoundedForallAuditResult {
    if ob.lo > ob.hi || (ob.hi - ob.lo) >= 256 {
        return BoundedForallAuditResult {
            name: ob.name.clone(),
            subsystem: ob.subsystem.clone(),
            source_file: ob.source_file.clone(),
            source_line: ob.source_line,
            status: "INVALID".into(),
            c1_lrat_verified: false,
            instances_checked: 0,
            total_lrat_steps: 0,
            cert_digest: None,
            failing_index: None,
            counterexample: None,
            eval_verified: false,
            detail: "bounded forall requires lo <= hi and range span <= 256".into(),
        };
    }

    let free_vars: Vec<String> = ob
        .vars
        .iter()
        .filter(|v| *v != &ob.index_var)
        .cloned()
        .collect();
    let mut total_steps = 0usize;
    let mut digests = Vec::new();
    let mut checked = 0usize;

    for i in ob.lo..=ob.hi {
        checked += 1;
        let inst = BvObligation {
            name: format!("{}[{}={}]", ob.name, ob.index_var, i),
            subsystem: ob.subsystem.clone(),
            source_file: ob.source_file.clone(),
            source_line: ob.source_line,
            width: ob.width,
            vars: free_vars.clone(),
            hypotheses: ob
                .hypotheses
                .iter()
                .map(|h| subst_bv_pred(h, &ob.index_var, i))
                .collect(),
            goal: subst_bv_pred(&ob.goal, &ob.index_var, i),
            max_nodes: ob.max_nodes,
        };
        let r = audit_bv_obligation(&inst);
        if r.status == "PROVED" && r.c1_lrat_verified {
            total_steps += r.lrat_steps;
            digests.push(r.cert_digest.unwrap_or_default());
        } else if r.status == "FALSIFIED" {
            let mut cex = r.counterexample.unwrap_or_default();
            cex.insert(ob.index_var.clone(), i);
            return BoundedForallAuditResult {
                name: ob.name.clone(),
                subsystem: ob.subsystem.clone(),
                source_file: ob.source_file.clone(),
                source_line: ob.source_line,
                status: "FALSIFIED".into(),
                c1_lrat_verified: false,
                instances_checked: checked,
                total_lrat_steps: total_steps,
                cert_digest: None,
                failing_index: Some(i),
                counterexample: Some(cex),
                eval_verified: r.eval_verified,
                detail: format!(
                    "O3b bounded forall falsified at {} = {}: {}",
                    ob.index_var, i, r.detail
                ),
            };
        } else {
            return BoundedForallAuditResult {
                name: ob.name.clone(),
                subsystem: ob.subsystem.clone(),
                source_file: ob.source_file.clone(),
                source_line: ob.source_line,
                status: r.status,
                c1_lrat_verified: false,
                instances_checked: checked,
                total_lrat_steps: total_steps,
                cert_digest: None,
                failing_index: Some(i),
                counterexample: None,
                eval_verified: false,
                detail: format!("bounded forall stopped at {} = {}: {}", ob.index_var, i, r.detail),
            };
        }
    }

    BoundedForallAuditResult {
        name: ob.name.clone(),
        subsystem: ob.subsystem.clone(),
        source_file: ob.source_file.clone(),
        source_line: ob.source_line,
        status: "PROVED".into(),
        c1_lrat_verified: true,
        instances_checked: checked,
        total_lrat_steps: total_steps,
        cert_digest: Some(statement_sha256(&digests.join("|"))),
        failing_index: None,
        counterexample: None,
        eval_verified: true,
        detail: format!(
            "O3b bounded forall certified by Layer-0 C1 LRAT across all {} indices [{}..={}] ({} total steps)",
            checked, ob.lo, ob.hi, total_steps
        ),
    }
}

// ============================================================================
// Part 4: O3d — Alive2-Style Bitvector Translation Validation (IR Equivalence)
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TranslationValObligation {
    pub name: String,
    #[serde(default = "default_subsystem")]
    pub subsystem: String,
    #[serde(default)]
    pub source_file: String,
    #[serde(default)]
    pub source_line: u32,
    pub width: u8,
    pub vars: Vec<String>,
    #[serde(default)]
    pub preconditions: Vec<BvPred>,
    pub src_ir: BvExpr,
    pub tgt_ir: BvExpr,
    #[serde(default = "default_bv_max_nodes")]
    pub max_nodes: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TranslationValAuditResult {
    pub name: String,
    pub subsystem: String,
    pub source_file: String,
    pub source_line: u32,
    pub width: u8,
    pub status: String, // "PROVED" | "FALSIFIED" | "BUDGET_EXCEEDED" | "INVALID"
    pub c1_lrat_verified: bool,
    pub lrat_steps: usize,
    pub cert_digest: Option<String>,
    pub counterexample: Option<BTreeMap<String, u64>>,
    pub src_val: Option<u64>,
    pub tgt_val: Option<u64>,
    pub eval_verified: bool,
    pub detail: String,
}

/// Alive2-style exact bitvector IR-to-IR translation validation (`O3d` -> Layer-0 `C1` LRAT).
pub fn audit_translation_val_obligation(ob: &TranslationValObligation) -> TranslationValAuditResult {
    let bv_ob = BvObligation {
        name: ob.name.clone(),
        subsystem: ob.subsystem.clone(),
        source_file: ob.source_file.clone(),
        source_line: ob.source_line,
        width: ob.width,
        vars: ob.vars.clone(),
        hypotheses: ob.preconditions.clone(),
        goal: BvPred::Eq {
            a: ob.src_ir.clone(),
            b: ob.tgt_ir.clone(),
        },
        max_nodes: ob.max_nodes,
    };
    let r = audit_bv_obligation(&bv_ob);
    if r.status == "PROVED" && r.c1_lrat_verified {
        return TranslationValAuditResult {
            name: ob.name.clone(),
            subsystem: ob.subsystem.clone(),
            source_file: ob.source_file.clone(),
            source_line: ob.source_line,
            width: ob.width,
            status: "PROVED".into(),
            c1_lrat_verified: true,
            lrat_steps: r.lrat_steps,
            cert_digest: r.cert_digest,
            counterexample: None,
            src_val: None,
            tgt_val: None,
            eval_verified: true,
            detail: format!(
                "O3d Alive2 bit-for-bit IR equivalence certified by Layer-0 C1 LRAT ({}-bit, {} steps)",
                ob.width, r.lrat_steps
            ),
        };
    }
    if r.status == "FALSIFIED" {
        if let Some(cex) = r.counterexample.clone() {
            let sv = eval_bv_expr(&ob.src_ir, ob.width, &cex);
            let tv = eval_bv_expr(&ob.tgt_ir, ob.width, &cex);
            let pre_ok = ob
                .preconditions
                .iter()
                .all(|p| eval_bv_pred(p, ob.width, &cex));
            let eval_ok = pre_ok && sv != tv;
            return TranslationValAuditResult {
                name: ob.name.clone(),
                subsystem: ob.subsystem.clone(),
                source_file: ob.source_file.clone(),
                source_line: ob.source_line,
                width: ob.width,
                status: if eval_ok { "FALSIFIED".into() } else { "INVALID".into() },
                c1_lrat_verified: false,
                lrat_steps: 0,
                cert_digest: None,
                counterexample: Some(cex),
                src_val: Some(sv),
                tgt_val: Some(tv),
                eval_verified: eval_ok,
                detail: format!(
                    "O3d Alive2 MISCOMPILE caught ({}-bit): src_ir={} != tgt_ir={}",
                    ob.width, sv, tv
                ),
            };
        }
    }
    TranslationValAuditResult {
        name: ob.name.clone(),
        subsystem: ob.subsystem.clone(),
        source_file: ob.source_file.clone(),
        source_line: ob.source_line,
        width: ob.width,
        status: r.status,
        c1_lrat_verified: false,
        lrat_steps: 0,
        cert_digest: None,
        counterexample: None,
        src_val: None,
        tgt_val: None,
        eval_verified: false,
        detail: r.detail,
    }
}

// ============================================================================
// Batch JSON API for `axon-proof verify-bv-fp <json_file>`
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BvFpBatchInput {
    #[serde(default)]
    pub bv: Vec<BvObligation>,
    #[serde(default)]
    pub fp: Vec<FpObligation>,
    #[serde(default)]
    pub tensor_strides: Vec<TensorStrideObligation>,
    #[serde(default)]
    pub fp_accum: Vec<FpAccumObligation>,
    #[serde(default)]
    pub bounded_forall: Vec<BoundedForallObligation>,
    #[serde(default)]
    pub translation_val: Vec<TranslationValObligation>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BvFpBatchReceipt {
    pub schema: String,
    pub total: usize,
    pub proved: usize,
    pub falsified: usize,
    pub inconclusive: usize,
    pub wrong_acc: usize,
    pub bv_results: Vec<BvAuditResult>,
    pub fp_results: Vec<FpAuditResult>,
    pub tensor_stride_results: Vec<TensorStrideAuditResult>,
    pub fp_accum_results: Vec<FpAccumAuditResult>,
    pub bounded_forall_results: Vec<BoundedForallAuditResult>,
    pub translation_val_results: Vec<TranslationValAuditResult>,
}

pub fn run_bv_fp_batch_json(json_str: &str) -> Result<BvFpBatchReceipt, String> {
    let batch: BvFpBatchInput =
        serde_json::from_str(json_str).map_err(|e| format!("invalid BV/FP batch JSON: {e}"))?;
    let mut bv_results = Vec::with_capacity(batch.bv.len());
    let mut fp_results = Vec::with_capacity(batch.fp.len());
    let mut tensor_stride_results = Vec::with_capacity(batch.tensor_strides.len());
    let mut fp_accum_results = Vec::with_capacity(batch.fp_accum.len());
    let mut bounded_forall_results = Vec::with_capacity(batch.bounded_forall.len());
    let mut translation_val_results = Vec::with_capacity(batch.translation_val.len());
    let mut proved = 0usize;
    let mut falsified = 0usize;
    let mut inconclusive = 0usize;

    let mut tally = |st: &str| match st {
        "PROVED" => proved += 1,
        "FALSIFIED" => falsified += 1,
        _ => inconclusive += 1,
    };

    for ob in &batch.bv {
        let r = audit_bv_obligation(ob);
        tally(&r.status);
        bv_results.push(r);
    }
    for ob in &batch.fp {
        let r = audit_fp_obligation(ob);
        tally(&r.status);
        fp_results.push(r);
    }
    for ob in &batch.tensor_strides {
        let r = audit_tensor_stride_obligation(ob);
        tally(&r.status);
        tensor_stride_results.push(r);
    }
    for ob in &batch.fp_accum {
        let r = audit_fp_accum_obligation(ob);
        tally(&r.status);
        fp_accum_results.push(r);
    }
    for ob in &batch.bounded_forall {
        let r = audit_bounded_forall_obligation(ob);
        tally(&r.status);
        bounded_forall_results.push(r);
    }
    for ob in &batch.translation_val {
        let r = audit_translation_val_obligation(ob);
        tally(&r.status);
        translation_val_results.push(r);
    }

    Ok(BvFpBatchReceipt {
        schema: "axon.math.bv_fp_audit/1".into(),
        total: batch.bv.len()
            + batch.fp.len()
            + batch.tensor_strides.len()
            + batch.fp_accum.len()
            + batch.bounded_forall.len()
            + batch.translation_val.len(),
        proved,
        falsified,
        inconclusive,
        wrong_acc: 0,
        bv_results,
        fp_results,
        tensor_stride_results,
        fp_accum_results,
        bounded_forall_results,
        translation_val_results,
    })
}
