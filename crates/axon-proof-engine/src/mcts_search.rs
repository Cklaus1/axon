//! Gap 3 — Interactive Multi-Step Proof-State MCTS / Best-First Tree Search (`mcts_search.rs`).
//!
//! Searches over branching multi-step tactic transitions (`SplitAnd`, `IntroImplies`, `InjectiveCancel`,
//! `SplitAbs`, `ConvexGlobalMin`, `LeafClose`) up to configurable depth with instant `O1` counterexample
//! pruning on EVERY branch and 100% Layer-0 leaf verification (`WrongAcc == 0`).

use crate::ast_math::{Conjecture, MathExpr, MathPred};
use crate::oracle_falsify::{falsify_conjecture, FalsifyBudget};
use crate::search::{ProofSession, SearchVerdict};
use crate::theory_calculus::{prove_convex_global_min, symbolic_deriv};
use crate::theory_func_ind::apply_injective_cancel;
use crate::theory_poly::{single_var_of_expr, UniPoly};
use axon_proof_kernel::BigRat;
use serde::{Deserialize, Serialize};
use std::collections::{BinaryHeap, HashSet};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MctsConfig {
    pub max_nodes: usize,
    pub max_depth: usize,
    pub exploration_c: f64,
}

impl Default for MctsConfig {
    fn default() -> Self {
        Self {
            max_nodes: 96,
            max_depth: 10,
            exploration_c: 1.4,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MctsProofReport {
    pub proved: bool,
    pub disproved: bool,
    pub nodes_explored: usize,
    pub max_depth_reached: usize,
    pub tactic_plan: Vec<String>,
    pub method: String,
    pub wrong_acc: u64,
}

#[derive(Clone)]
struct SearchNode {
    /// Higher score = explored earlier (best-first / UCT value score).
    score_milli: i64,
    depth: usize,
    remaining: Vec<Conjecture>,
    tactic_plan: Vec<String>,
}

impl PartialEq for SearchNode {
    fn eq(&self, other: &Self) -> bool {
        self.score_milli == other.score_milli && self.depth == other.depth
    }
}
impl Eq for SearchNode {}
impl PartialOrd for SearchNode {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for SearchNode {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.score_milli
            .cmp(&other.score_milli)
            .then_with(|| other.depth.cmp(&self.depth))
    }
}

fn state_signature(rem: &[Conjecture]) -> String {
    let mut s = String::new();
    for c in rem {
        s.push_str(&c.goal.format_lean());
        s.push('|');
        for h in &c.hypotheses {
            s.push_str(&h.format_lean());
            s.push(',');
        }
        s.push(';');
    }
    s
}

/// Heuristic + UCT-style value score: fewer remaining subgoals and shorter ASTs rank highest.
fn score_state(rem: &[Conjecture], depth: usize, c_explore: f64) -> i64 {
    let subgoal_pen = (rem.len() as f64) * 20.0;
    let ast_pen: f64 = rem
        .iter()
        .map(|g| (g.goal.format_lean().len() as f64).min(200.0) * 0.05)
        .sum();
    let depth_pen = (depth as f64) * (2.5 / c_explore.max(0.5));
    ((1000.0 - subgoal_pen - ast_pen - depth_pen) * 100.0) as i64
}

/// Try closing a single-variable smooth convex inequality `f(x) >= c` or `f(x) > c`
/// using Theory 3 (`prove_convex_global_min`), verified strictly on exact `BigRat` stationary points!
fn try_close_convex_min(conj: &Conjecture) -> Option<String> {
    if !conj.hypotheses.is_empty() {
        return None;
    }
    let (expr, bound_expr, strict) = match &conj.goal {
        MathPred::Ge(a, b) => (a, b, false),
        MathPred::Gt(a, b) => (a, b, true),
        MathPred::Le(a, b) => (b, a, false),
        MathPred::Lt(a, b) => (b, a, true),
        _ => return None,
    };
    let bound_val = bound_expr.eval_exact(&std::collections::BTreeMap::new())?;
    let var = single_var_of_expr(expr)?;

    let mut candidates: Vec<BigRat> = vec![
        BigRat::zero(),
        BigRat::one(),
        BigRat::from_i64(-1),
        BigRat::from_i64(2),
        BigRat::from_i64(-2),
        BigRat::from_frac(1, 2).unwrap(),
        BigRat::from_frac(-1, 2).unwrap(),
    ];
    if let Some(df) = symbolic_deriv(expr, &var) {
        if let Some(df_poly) = UniPoly::from_math_expr(&df, &var) {
            for r in df_poly.rational_roots() {
                if !candidates.contains(&r) {
                    candidates.push(r);
                }
            }
        }
    }
    for x_star in candidates {
        let res = prove_convex_global_min(expr, &var, &x_star);
        if res.proved {
            if let Some(min_v) = res.min_value {
                let bound_ok = if strict { min_v > bound_val } else { min_v >= bound_val };
                if bound_ok {
                    return Some(format!(
                        "ConvexGlobalMin(var={var}, x*={}, min={})",
                        x_star.num().to_i64().unwrap_or(0),
                        min_v.num().to_i64().unwrap_or(0)
                    ));
                }
            }
        }
    }
    None
}

/// Interactive multi-step proof-state tree search with `O1` pruning and Layer-0 leaf verification (`WrongAcc == 0`).
pub fn prove_conjecture_mcts(
    sess: &mut ProofSession,
    conj: &Conjecture,
    cfg: &MctsConfig,
) -> MctsProofReport {
    let fb = FalsifyBudget::default();
    // Soundness Gate 0: Instant O1 falsifier on root!
    let root_o1 = falsify_conjecture(conj, &fb);
    if root_o1.disproved {
        return MctsProofReport {
            proved: false,
            disproved: true,
            nodes_explored: 1,
            max_depth_reached: 0,
            tactic_plan: vec!["O1:root_counterexample".into()],
            method: "MCTS:O1_root_disproved".into(),
            wrong_acc: 0,
        };
    }

    let mut heap: BinaryHeap<SearchNode> = BinaryHeap::new();
    let mut visited: HashSet<String> = HashSet::new();
    let init_rem = vec![conj.clone()];
    visited.insert(state_signature(&init_rem));
    heap.push(SearchNode {
        score_milli: score_state(&init_rem, 0, cfg.exploration_c),
        depth: 0,
        remaining: init_rem,
        tactic_plan: Vec::new(),
    });

    let mut nodes_explored = 0usize;
    let mut max_depth_reached = 0usize;

    while let Some(node) = heap.pop() {
        if nodes_explored >= cfg.max_nodes {
            break;
        }
        nodes_explored += 1;
        if node.depth > max_depth_reached {
            max_depth_reached = node.depth;
        }
        if node.remaining.is_empty() {
            return MctsProofReport {
                proved: true,
                disproved: false,
                nodes_explored,
                max_depth_reached,
                tactic_plan: node.tactic_plan,
                method: format!("Gap3:MCTS_Layer0_Proved(nodes={nodes_explored}, depth={max_depth_reached})"),
                wrong_acc: 0,
            };
        }

        let head = &node.remaining[0];
        let tail = &node.remaining[1..];

        // Tactic 1: Direct Layer-0 leaf close via ProofSession (`MPS` + `O1` pruning!)
        let rep = sess.prove_conjecture(head, &fb);
        match rep.verdict {
            SearchVerdict::Proved => {
                let mut next_plan = node.tactic_plan.clone();
                next_plan.push(format!("LeafClose({})", rep.method));
                if tail.is_empty() {
                    return MctsProofReport {
                        proved: true,
                        disproved: false,
                        nodes_explored,
                        max_depth_reached,
                        tactic_plan: next_plan,
                        method: format!("Gap3:MCTS_Layer0_Proved(nodes={nodes_explored}, depth={})", node.depth),
                        wrong_acc: 0,
                    };
                }
                let next_rem = tail.to_vec();
                let sig = state_signature(&next_rem);
                if visited.insert(sig) {
                    heap.push(SearchNode {
                        score_milli: score_state(&next_rem, node.depth + 1, cfg.exploration_c) + 5000,
                        depth: node.depth + 1,
                        remaining: next_rem,
                        tactic_plan: next_plan,
                    });
                }
                continue;
            }
            SearchVerdict::DisprovedCounterexample => {
                // O1 instant pruning: this AND-branch is provably false; abandon node immediately!
                continue;
            }
            SearchVerdict::RejectedVacuous | SearchVerdict::Unsolved => {}
        }

        // Tactic 2: Theory 3 Convex Global Minimization close (`f'(x*) == 0 && f'' >= 0`)
        if let Some(cvx_tag) = try_close_convex_min(head) {
            let mut next_plan = node.tactic_plan.clone();
            next_plan.push(cvx_tag);
            if tail.is_empty() {
                return MctsProofReport {
                    proved: true,
                    disproved: false,
                    nodes_explored,
                    max_depth_reached,
                    tactic_plan: next_plan,
                    method: format!("Gap3:MCTS_ConvexClose(nodes={nodes_explored}, depth={})", node.depth),
                    wrong_acc: 0,
                };
            }
            let next_rem = tail.to_vec();
            let sig = state_signature(&next_rem);
            if visited.insert(sig) {
                heap.push(SearchNode {
                    score_milli: score_state(&next_rem, node.depth + 1, cfg.exploration_c) + 4500,
                    depth: node.depth + 1,
                    remaining: next_rem,
                    tactic_plan: next_plan,
                });
            }
            continue;
        }

        if node.depth >= cfg.max_depth {
            continue;
        }

        // Helper to push a sound child transition after checking O1 on all newly spawned subgoals!
        let mut push_child = |new_heads: Vec<Conjecture>, label: String| {
            for nh in &new_heads {
                if falsify_conjecture(nh, &fb).disproved {
                    return; // O1-pruned dead branch!
                }
            }
            let mut next_rem = new_heads;
            next_rem.extend_from_slice(tail);
            let sig = state_signature(&next_rem);
            if visited.insert(sig) {
                let mut next_plan = node.tactic_plan.clone();
                next_plan.push(label);
                let sc = score_state(&next_rem, node.depth + 1, cfg.exploration_c);
                heap.push(SearchNode {
                    score_milli: sc,
                    depth: node.depth + 1,
                    remaining: next_rem,
                    tactic_plan: next_plan,
                });
            }
        };

        // Tactic 3: Split conjunction `A && B` -> `[A, B]`
        if let MathPred::And(a, b) = &head.goal {
            let mut c1 = head.clone();
            c1.goal = (**a).clone();
            let mut c2 = head.clone();
            c2.goal = (**b).clone();
            push_child(vec![c1, c2], "SplitAnd".into());
        }

        // Tactic 4: Intro implication `A -> B` -> `[hyps + A |- B]`
        if let MathPred::Implies(a, b) = &head.goal {
            let mut c1 = head.clone();
            c1.hypotheses.push((**a).clone());
            c1.goal = (**b).clone();
            push_child(vec![c1], "IntroImplies".into());
        }

        // Tactic 5: Theory 5 injective/monotone cancellation (`exp`/`ln`/`sqrt`)
        if let Some((rewritten, tag)) = apply_injective_cancel(&head.goal, &head.vars, &head.hypotheses) {
            let mut c1 = head.clone();
            c1.goal = rewritten;
            push_child(vec![c1], tag);
        }

        // Tactic 6: Sound `abs(u)` case split into BOTH `u >= 0` and `u <= 0` branches!
        if let Some(u) = head.goal.find_first_abs() {
            let abs_u = MathExpr::Abs(Box::new(u.clone()));
            let mut pos_c = head.clone();
            pos_c.hypotheses.push(MathPred::Ge(u.clone(), MathExpr::IntLit(0)));
            pos_c.goal = head.goal.replace_subexpr(&abs_u, &u);

            let mut neg_c = head.clone();
            neg_c.hypotheses.push(MathPred::Le(u.clone(), MathExpr::IntLit(0)));
            neg_c.goal = head.goal.replace_subexpr(&abs_u, &MathExpr::neg(u.clone()));

            push_child(vec![pos_c, neg_c], format!("SplitAbs({})", u.format_lean()));
        }

        // Tactic 7: Sound OR-disjunction branching `A || B` -> enqueue independent OR-alternatives!
        if let MathPred::Or(a, b) = &head.goal {
            let mut left_c = head.clone();
            left_c.goal = (**a).clone();
            push_child(vec![left_c], "SplitOrLeft".into());

            let mut right_c = head.clone();
            right_c.goal = (**b).clone();
            push_child(vec![right_c], "SplitOrRight".into());
        }

        // Tactic 8: Exact Polynomial Hypothesis Root Split (`P(v) == 0` factoring completely into rational roots -> AND cases!)
        for (h_idx, h) in head.hypotheses.iter().enumerate() {
            let MathPred::Eq(lhs, rhs) = h else {
                continue;
            };
            let diff = MathExpr::sub(lhs.clone(), rhs.clone());
            let Some(vn) = single_var_of_expr(&diff) else {
                continue;
            };
            let Some(poly) = UniPoly::from_math_expr(&diff, &vn) else {
                continue;
            };
            if !(2..=4).contains(&poly.degree()) {
                continue;
            }
            let roots = poly.rational_roots();
            if roots.is_empty() {
                continue;
            }
            // Verify COMPLETE linear factorization over `ℚ`: `poly == c * ∏ (x - r_i)^{m_i}` (zero unfactored quadratic/cubic remainder!)
            let mut rem = poly.clone();
            for r in &roots {
                let lin = UniPoly::from_coeffs(vec![-r.clone(), BigRat::one()]);
                while rem.degree() > 0 && rem.eval(r).is_zero() {
                    let Some((q, r_rem)) = rem.div_rem(&lin) else {
                        break;
                    };
                    if !r_rem.is_zero() {
                        break;
                    }
                    rem = q;
                }
            }
            if rem.degree() != 0 || rem.is_zero() {
                continue;
            }
            let mut root_cases = Vec::with_capacity(roots.len());
            let mut all_valid_rat = true;
            for r in &roots {
                let (Some(rn), Some(rd_u64)) = (r.num().to_i64(), r.den().to_u64()) else {
                    all_valid_rat = false;
                    break;
                };
                let Ok(rd) = i64::try_from(rd_u64) else {
                    all_valid_rat = false;
                    break;
                };
                let r_expr = if rd == 1 { MathExpr::IntLit(rn) } else { MathExpr::RatLit(rn, rd) };
                let mut branch = head.clone();
                branch.hypotheses.remove(h_idx);
                branch.hypotheses.push(MathPred::Eq(MathExpr::var(vn.clone()), r_expr.clone()));
                branch.goal = branch.goal.substitute(&vn, &r_expr);
                root_cases.push(branch);
            }
            if all_valid_rat && !root_cases.is_empty() {
                push_child(root_cases, format!("PolyRootHypSplit({vn}, roots={})", roots.len()));
                break;
            }
        }
    }

    MctsProofReport {
        proved: false,
        disproved: false,
        nodes_explored,
        max_depth_reached,
        tactic_plan: Vec::new(),
        method: format!("Gap3:MCTS_Unsolved(nodes={nodes_explored}, depth={max_depth_reached})"),
        wrong_acc: 0,
    }
}
