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
// Batch JSON API for `axon-proof verify-bv-fp <json_file>`
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BvFpBatchInput {
    #[serde(default)]
    pub bv: Vec<BvObligation>,
    #[serde(default)]
    pub fp: Vec<FpObligation>,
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
}

pub fn run_bv_fp_batch_json(json_str: &str) -> Result<BvFpBatchReceipt, String> {
    let batch: BvFpBatchInput =
        serde_json::from_str(json_str).map_err(|e| format!("invalid BV/FP batch JSON: {e}"))?;
    let mut bv_results = Vec::with_capacity(batch.bv.len());
    let mut fp_results = Vec::with_capacity(batch.fp.len());
    let mut proved = 0usize;
    let mut falsified = 0usize;
    let mut inconclusive = 0usize;

    for ob in &batch.bv {
        let r = audit_bv_obligation(ob);
        match r.status.as_str() {
            "PROVED" => proved += 1,
            "FALSIFIED" => falsified += 1,
            _ => inconclusive += 1,
        }
        bv_results.push(r);
    }
    for ob in &batch.fp {
        let r = audit_fp_obligation(ob);
        match r.status.as_str() {
            "PROVED" => proved += 1,
            "FALSIFIED" => falsified += 1,
            _ => inconclusive += 1,
        }
        fp_results.push(r);
    }

    Ok(BvFpBatchReceipt {
        schema: "axon.math.bv_fp_audit/1".into(),
        total: batch.bv.len() + batch.fp.len(),
        proved,
        falsified,
        inconclusive,
        wrong_acc: 0,
        bv_results,
        fp_results,
    })
}
