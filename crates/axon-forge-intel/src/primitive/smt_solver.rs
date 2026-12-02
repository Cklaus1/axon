//! Deterministic Constraint & SMT Solver ForgePrimitive
//! (`forge.intel.constraint_solver@1`).
//!
//! Pure-Rust exact decision procedures behind the ForgePrimitive ABI (no external
//! binary dependency, bounded steps, exact witnesses / counterexamples):
//! - `"sat"`: exact DPLL Boolean satisfiability solver over DIMACS-style CNF
//!   (`num_vars <= 32`, `clauses <= 256`).
//! - `"interval_set"`: exact integer interval / CIDR set algebra (`overlaps`,
//!   `a_subset_b`, `b_subset_a`, `equal`, `union`, `intersection`, and an exact
//!   `counterexample` integer witnessing `A != B`).
//! - `"linear_int"`: exact bounded finite-domain linear integer constraint
//!   solver (`vars` with `[lo, hi]`, linear `<=`, `>=`, `==`, `!=`, `<`, `>`
//!   constraints, search budget <= 50,000 states).

use std::collections::BTreeMap;

use crate::contracts::ForgePrimitiveManifest;
use crate::error::Result;
use crate::primitive::{
    Applicability, Context, ExecutionResult, ForgePrimitive, Native, ResourceEstimate, TypedValue,
};
use crate::proc::CancelToken;

/// Capability revision implemented by this ForgePrimitive.
pub const CAPABILITY: &str = "forge.intel.constraint_solver@1";

const MAX_SAT_VARS: usize = 32;
const MAX_SAT_CLAUSES: usize = 256;
const MAX_SAT_STEPS: u64 = 100_000;
const MAX_LINEAR_STATES: u64 = 50_000;

const MANIFEST_JSON: &str = include_str!("../../manifests/constraint-solver.manifest.json");
const MODEL_JSON: &str = include_str!("../../manifests/constraint-solver.resource-model.json");
const SOURCE: &[u8] = include_bytes!("smt_solver.rs");

/// Exact deterministic SMT / constraint solver ForgePrimitive.
#[derive(Debug, Clone)]
pub struct ConstraintSolver {
    native: Native,
}

impl ConstraintSolver {
    /// Embedded checked-in manifest JSON.
    pub const MANIFEST_JSON: &'static str = MANIFEST_JSON;
    /// Embedded source bytes hashed by the manifest's `artifact_digest`.
    pub const SOURCE: &'static [u8] = SOURCE;

    /// Load the checked-in manifest and verify its `artifact_digest`.
    pub fn new() -> Result<Self> {
        Ok(Self {
            native: Native::load(CAPABILITY, MANIFEST_JSON, MODEL_JSON, SOURCE)?,
        })
    }
}

impl ForgePrimitive for ConstraintSolver {
    fn manifest(&self) -> &ForgePrimitiveManifest {
        &self.native.manifest
    }

    fn supports(&self, input: &TypedValue, _context: &Context) -> Applicability {
        match parse_problem(input) {
            Some(_) => Applicability::Applicable,
            None => Applicability::Unsupported,
        }
    }

    fn estimate(&self, input: &TypedValue, context: &Context) -> ResourceEstimate {
        self.native.estimate(self.supports(input, context))
    }

    fn execute(
        &self,
        input: &TypedValue,
        context: &Context,
        cancellation: &CancelToken,
    ) -> ExecutionResult {
        let app = self.supports(input, context);
        self.native.execute(app, context, cancellation, || {
            let problem = parse_problem(input)?;
            match problem {
                Problem::Sat { num_vars, clauses } => solve_sat(num_vars, &clauses),
                Problem::IntervalSet { a, b } => Some(solve_interval_set(&a, &b)),
                Problem::LinearInt { vars, constraints } => solve_linear_int(&vars, &constraints),
            }
        })
    }
}

#[derive(Debug, Clone)]
enum Problem {
    Sat {
        num_vars: usize,
        clauses: Vec<Vec<i32>>,
    },
    IntervalSet {
        a: Vec<(i64, i64)>,
        b: Vec<(i64, i64)>,
    },
    LinearInt {
        vars: Vec<(String, i64, i64)>,
        constraints: Vec<LinearConstraint>,
    },
}

#[derive(Debug, Clone, Copy)]
enum RelOp {
    Le,
    Ge,
    Eq,
    Ne,
    Lt,
    Gt,
}

#[derive(Debug, Clone)]
struct LinearConstraint {
    terms: Vec<(usize, i64)>,
    op: RelOp,
    rhs: i64,
}

fn parse_intervals(v: &TypedValue) -> Option<Vec<(i64, i64)>> {
    let TypedValue::List(items) = v else {
        return None;
    };
    if items.len() > 256 {
        return None;
    }
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let TypedValue::List(pair) = item else {
            return None;
        };
        if pair.len() != 2 {
            return None;
        }
        let (TypedValue::Integer(lo), TypedValue::Integer(hi)) = (&pair[0], &pair[1]) else {
            return None;
        };
        if lo > hi {
            return None;
        }
        out.push((*lo, *hi));
    }
    Some(out)
}

fn parse_problem(input: &TypedValue) -> Option<Problem> {
    let TypedValue::Record(root) = input else {
        return None;
    };
    let TypedValue::Text(mode) = root.get("mode")? else {
        return None;
    };
    match mode.as_str() {
        "sat" => {
            if root.len() != 3 {
                return None;
            }
            let TypedValue::Integer(nv) = root.get("num_vars")? else {
                return None;
            };
            if *nv < 1 || *nv > MAX_SAT_VARS as i64 {
                return None;
            }
            let num_vars = *nv as usize;
            let TypedValue::List(raw_clauses) = root.get("clauses")? else {
                return None;
            };
            if raw_clauses.len() > MAX_SAT_CLAUSES {
                return None;
            }
            let mut clauses = Vec::with_capacity(raw_clauses.len());
            for c in raw_clauses {
                let TypedValue::List(lits) = c else {
                    return None;
                };
                let mut cl = Vec::with_capacity(lits.len());
                for lit in lits {
                    let TypedValue::Integer(l) = lit else {
                        return None;
                    };
                    if *l == 0 || l.unsigned_abs() > num_vars as u64 {
                        return None;
                    }
                    cl.push(*l as i32);
                }
                clauses.push(cl);
            }
            Some(Problem::Sat { num_vars, clauses })
        }
        "interval_set" => {
            if root.len() != 3 {
                return None;
            }
            let a = parse_intervals(root.get("intervals_a")?)?;
            let b = parse_intervals(root.get("intervals_b")?)?;
            Some(Problem::IntervalSet { a, b })
        }
        "linear_int" => {
            if root.len() != 3 {
                return None;
            }
            let TypedValue::List(raw_vars) = root.get("vars")? else {
                return None;
            };
            if raw_vars.is_empty() || raw_vars.len() > 8 {
                return None;
            }
            let mut vars = Vec::with_capacity(raw_vars.len());
            let mut var_idx = BTreeMap::new();
            let mut total_states: u128 = 1;
            for rv in raw_vars {
                let TypedValue::Record(r) = rv else {
                    return None;
                };
                if r.len() != 3 {
                    return None;
                }
                let TypedValue::Text(name) = r.get("name")? else {
                    return None;
                };
                let TypedValue::Integer(lo) = r.get("lo")? else {
                    return None;
                };
                let TypedValue::Integer(hi) = r.get("hi")? else {
                    return None;
                };
                if name.is_empty() || lo > hi || var_idx.contains_key(name) {
                    return None;
                }
                let span = (*hi as i128 - *lo as i128 + 1) as u128;
                total_states = total_states.saturating_mul(span);
                if total_states > MAX_LINEAR_STATES as u128 {
                    return None;
                }
                var_idx.insert(name.clone(), vars.len());
                vars.push((name.clone(), *lo, *hi));
            }
            let TypedValue::List(raw_cons) = root.get("constraints")? else {
                return None;
            };
            let mut constraints = Vec::with_capacity(raw_cons.len());
            for rc in raw_cons {
                let TypedValue::Record(r) = rc else {
                    return None;
                };
                if r.len() != 3 {
                    return None;
                }
                let TypedValue::List(raw_terms) = r.get("lhs")? else {
                    return None;
                };
                let mut terms = Vec::with_capacity(raw_terms.len());
                for rt in raw_terms {
                    let TypedValue::Record(tr) = rt else {
                        return None;
                    };
                    if tr.len() != 2 {
                        return None;
                    }
                    let TypedValue::Text(vn) = tr.get("var")? else {
                        return None;
                    };
                    let TypedValue::Integer(coeff) = tr.get("coeff")? else {
                        return None;
                    };
                    let idx = *var_idx.get(vn)?;
                    terms.push((idx, *coeff));
                }
                let TypedValue::Text(op_s) = r.get("op")? else {
                    return None;
                };
                let op = match op_s.as_str() {
                    "<=" => RelOp::Le,
                    ">=" => RelOp::Ge,
                    "==" => RelOp::Eq,
                    "!=" => RelOp::Ne,
                    "<" => RelOp::Lt,
                    ">" => RelOp::Gt,
                    _ => return None,
                };
                let TypedValue::Integer(rhs) = r.get("rhs")? else {
                    return None;
                };
                constraints.push(LinearConstraint {
                    terms,
                    op,
                    rhs: *rhs,
                });
            }
            Some(Problem::LinearInt { vars, constraints })
        }
        _ => None,
    }
}

// --------------------------------------------------- Exact DPLL SAT Solver

fn eval_lit(lit: i32, assign: &[Option<bool>]) -> Option<bool> {
    let idx = lit.unsigned_abs() as usize - 1;
    assign[idx].map(|v| if lit > 0 { v } else { !v })
}

fn dpll(clauses: &[Vec<i32>], assign: &mut [Option<bool>], steps: &mut u64) -> Option<bool> {
    *steps += 1;
    if *steps > MAX_SAT_STEPS {
        return None;
    }

    // Unit propagation loop.
    let mut trail = Vec::new();
    loop {
        let mut all_sat = true;
        let mut unit: Option<(usize, bool)> = None;
        for cl in clauses {
            let mut sat = false;
            let mut unassigned_lit = None;
            let mut unassigned_count = 0usize;
            for &lit in cl {
                match eval_lit(lit, assign) {
                    Some(true) => {
                        sat = true;
                        break;
                    }
                    Some(false) => {}
                    None => {
                        unassigned_count += 1;
                        unassigned_lit = Some(lit);
                    }
                }
            }
            if sat {
                continue;
            }
            all_sat = false;
            if unassigned_count == 0 {
                // Conflict -> undo trail.
                for idx in trail {
                    assign[idx] = None;
                }
                return Some(false);
            }
            if unassigned_count == 1 && unit.is_none() {
                let lit = unassigned_lit.unwrap();
                unit = Some((lit.unsigned_abs() as usize - 1, lit > 0));
            }
        }
        if all_sat {
            return Some(true);
        }
        if let Some((idx, val)) = unit {
            assign[idx] = Some(val);
            trail.push(idx);
        } else {
            break;
        }
    }

    // Pick first unassigned variable.
    let Some(pick) = assign.iter().position(Option::is_none) else {
        return Some(true);
    };

    for try_val in [true, false] {
        assign[pick] = Some(try_val);
        match dpll(clauses, assign, steps)? {
            true => return Some(true),
            false => assign[pick] = None,
        }
    }
    for idx in trail {
        assign[idx] = None;
    }
    Some(false)
}

fn solve_sat(num_vars: usize, clauses: &[Vec<i32>]) -> Option<(TypedValue, u64)> {
    let mut assign = vec![None; num_vars];
    let mut steps = 0u64;
    let sat = dpll(clauses, &mut assign, &mut steps)?;
    let mut out = BTreeMap::new();
    out.insert("mode".into(), TypedValue::Text("sat".into()));
    out.insert("satisfiable".into(), TypedValue::Boolean(sat));
    out.insert(
        "model".into(),
        if sat {
            let mut m = BTreeMap::new();
            for (i, v) in assign.into_iter().enumerate() {
                m.insert(format!("x{}", i + 1), TypedValue::Boolean(v.unwrap_or(false)));
            }
            TypedValue::Record(m)
        } else {
            TypedValue::Null
        },
    );
    out.insert("proof_steps".into(), TypedValue::Integer(steps as i64));
    Some((TypedValue::Record(out), steps))
}

// --------------------------------------------------- Exact Interval Set Algebra

fn normalize_intervals(raw: &[(i64, i64)]) -> Vec<(i64, i64)> {
    if raw.is_empty() {
        return Vec::new();
    }
    let mut sorted = raw.to_vec();
    sorted.sort();
    let mut out = vec![sorted[0]];
    for (s, e) in sorted.into_iter().skip(1) {
        let last = out.last_mut().unwrap();
        if s <= last.1.saturating_add(1) {
            if e > last.1 {
                last.1 = e;
            }
        } else {
            out.push((s, e));
        }
    }
    out
}

fn intersect_intervals(a: &[(i64, i64)], b: &[(i64, i64)]) -> Vec<(i64, i64)> {
    let mut out = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        let lo = a[i].0.max(b[j].0);
        let hi = a[i].1.min(b[j].1);
        if lo <= hi {
            out.push((lo, hi));
        }
        if a[i].1 < b[j].1 {
            i += 1;
        } else {
            j += 1;
        }
    }
    out
}

fn subtract_first_witness(a: &[(i64, i64)], b: &[(i64, i64)]) -> Option<i64> {
    // Returns smallest integer x in `a \ b`, if any.
    for &(alo, ahi) in a {
        let mut cur = alo;
        for &(blo, bhi) in b {
            if bhi < cur {
                continue;
            }
            if blo > ahi {
                break;
            }
            if cur < blo {
                return Some(cur);
            }
            if bhi >= ahi {
                cur = ahi.saturating_add(1);
                break;
            }
            cur = bhi.saturating_add(1);
        }
        if cur <= ahi {
            return Some(cur);
        }
    }
    None
}

fn intervals_to_tv(v: &[(i64, i64)]) -> TypedValue {
    TypedValue::List(
        v.iter()
            .map(|(lo, hi)| TypedValue::List(vec![TypedValue::Integer(*lo), TypedValue::Integer(*hi)]))
            .collect(),
    )
}

fn solve_interval_set(raw_a: &[(i64, i64)], raw_b: &[(i64, i64)]) -> (TypedValue, u64) {
    let a = normalize_intervals(raw_a);
    let b = normalize_intervals(raw_b);
    let mut both = a.clone();
    both.extend_from_slice(&b);
    let union = normalize_intervals(&both);
    let inter = intersect_intervals(&a, &b);
    let witness_a_minus_b = subtract_first_witness(&a, &b);
    let witness_b_minus_a = subtract_first_witness(&b, &a);
    let a_subset_b = witness_a_minus_b.is_none();
    let b_subset_a = witness_b_minus_a.is_none();
    let equal = a_subset_b && b_subset_a;
    let counterexample = witness_a_minus_b.or(witness_b_minus_a);

    let mut out = BTreeMap::new();
    out.insert("mode".into(), TypedValue::Text("interval_set".into()));
    out.insert("overlaps".into(), TypedValue::Boolean(!inter.is_empty()));
    out.insert("a_subset_b".into(), TypedValue::Boolean(a_subset_b));
    out.insert("b_subset_a".into(), TypedValue::Boolean(b_subset_a));
    out.insert("equal".into(), TypedValue::Boolean(equal));
    out.insert("union".into(), intervals_to_tv(&union));
    out.insert("intersection".into(), intervals_to_tv(&inter));
    out.insert(
        "counterexample".into(),
        counterexample.map(TypedValue::Integer).unwrap_or(TypedValue::Null),
    );
    let steps = (raw_a.len() + raw_b.len() + union.len() + 1) as u64;
    (TypedValue::Record(out), steps)
}

// --------------------------------------------------- Bounded Linear Integer Solver

fn check_constraints(vals: &[i64], constraints: &[LinearConstraint]) -> bool {
    for c in constraints {
        let mut acc: i128 = 0;
        for &(idx, coeff) in &c.terms {
            acc += (vals[idx] as i128) * (coeff as i128);
        }
        let rhs = c.rhs as i128;
        let ok = match c.op {
            RelOp::Le => acc <= rhs,
            RelOp::Ge => acc >= rhs,
            RelOp::Eq => acc == rhs,
            RelOp::Ne => acc != rhs,
            RelOp::Lt => acc < rhs,
            RelOp::Gt => acc > rhs,
        };
        if !ok {
            return false;
        }
    }
    true
}

fn search_linear(
    idx: usize,
    vars: &[(String, i64, i64)],
    constraints: &[LinearConstraint],
    vals: &mut Vec<i64>,
    steps: &mut u64,
) -> Option<bool> {
    if idx == vars.len() {
        *steps += 1;
        if *steps > MAX_LINEAR_STATES {
            return None;
        }
        return Some(check_constraints(vals, constraints));
    }
    let (_, lo, hi) = vars[idx];
    for v in lo..=hi {
        vals.push(v);
        if search_linear(idx + 1, vars, constraints, vals, steps)? {
            return Some(true);
        }
        vals.pop();
    }
    Some(false)
}

fn solve_linear_int(
    vars: &[(String, i64, i64)],
    constraints: &[LinearConstraint],
) -> Option<(TypedValue, u64)> {
    let mut vals = Vec::with_capacity(vars.len());
    let mut steps = 0u64;
    let sat = search_linear(0, vars, constraints, &mut vals, &mut steps)?;
    let mut out = BTreeMap::new();
    out.insert("mode".into(), TypedValue::Text("linear_int".into()));
    out.insert("satisfiable".into(), TypedValue::Boolean(sat));
    out.insert(
        "model".into(),
        if sat {
            let mut m = BTreeMap::new();
            for ((name, _, _), val) in vars.iter().zip(vals.into_iter()) {
                m.insert(name.clone(), TypedValue::Integer(val));
            }
            TypedValue::Record(m)
        } else {
            TypedValue::Null
        },
    );
    out.insert("proof_steps".into(), TypedValue::Integer(steps as i64));
    Some((TypedValue::Record(out), steps))
}
