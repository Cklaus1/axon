//! Layer-3 Bi-Level Frontier Proof-Search Engine (`ProofSessionApi`, `P-I11`, `U1`, `U3`).
//!
//! Incorporates NAS arXiv techniques:
//!   - **`U1` (`2609.02817` Cliff / `2510.22543` FAPO):** Emits exact first-mistake step-level
//!     `CliffPrmRecord`s pinpointing the first failing perspective/tactic + `ProofFixHint`.
//!   - **`U3` (`2601.08468` JudgeRLVR + `2505.10962` MPS-Prover + `2507.23726` Seed-Prover):**
//!     Judge-First triage (`O1` falsifier + `P-I11` vacuity + `amdb` retrieval FIRST) followed
//!     by 4 orthogonal proof perspectives over O(1)-forked `GoalStateId`s.

use crate::ast_math::{Conjecture, MathExpr, MathPred};
use crate::domains::statement_sha256;
use crate::oracle_falsify::{falsify_conjecture, FalsifyBudget, FalsifyOutcome};
use crate::tactics::{check_hypotheses_vacuous, run_tactic, ProofFixHint, TacticKind};
use axon_proof_db::{export_theorem_to_lean4, MathDb, PremiseHit, PremiseIndex};
use axon_proof_kernel::CertCheckReceipt;
use serde::{Deserialize, Serialize};
use std::time::Instant;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum SearchVerdict {
    Proved,
    DisprovedCounterexample,
    RejectedVacuous,
    Unsolved,
}

/// Five orthogonal proof search perspectives (`U3`: MPS-Prover `2505.10962` + `O5`/`O6`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum SearchPerspective {
    DirectNorm,       // Rfl, Exact, NormNum, Simp/Rw (e-graph + O6c subst)
    AlgebraicRing,    // Ring / O4 polynomial cofactor C3
    InequalitySos,    // Positivity, Linarith, Nlinarith / O2 exact Q SOS-Farkas C2 + O5 Real Analysis
    NumberTheory,     // Omega / O6 Modular Obstruction + Bounded Finite-Domain Decide
    PropositionalSat, // TautoDecide / O3 CDCL SAT C1 LRAT
}

impl SearchPerspective {
    pub fn tactics(self) -> &'static [TacticKind] {
        match self {
            SearchPerspective::DirectNorm => &[
                TacticKind::Rfl,
                TacticKind::Exact,
                TacticKind::NormNum,
                TacticKind::Simp,
            ],
            SearchPerspective::AlgebraicRing => &[TacticKind::Ring, TacticKind::FieldSimp],
            SearchPerspective::InequalitySos => &[
                TacticKind::Positivity,
                TacticKind::Linarith,
                TacticKind::Nlinarith,
            ],
            SearchPerspective::NumberTheory => &[TacticKind::Omega],
            SearchPerspective::PropositionalSat => &[TacticKind::TautoDecide],
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            SearchPerspective::DirectNorm => "MPS:DirectNorm",
            SearchPerspective::AlgebraicRing => "MPS:AlgebraicRing(C3)",
            SearchPerspective::InequalitySos => "MPS:InequalitySos(C2/O5)",
            SearchPerspective::NumberTheory => "MPS:NumberTheory(O6)",
            SearchPerspective::PropositionalSat => "MPS:PropositionalSat(C1)",
        }
    }
}

/// First-Mistake Step-Level Process Reward Record (`U1`: Cliff `arXiv 2609.02817`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CliffPrmRecord {
    pub conjecture_name: String,
    pub domain: String,
    pub statement: String,
    pub statement_sha256: String,
    pub valid_prefix: Vec<String>,
    pub first_mistake_step: usize,
    pub first_mistake_perspective: String,
    pub winning_perspective: Option<String>,
    pub fix_hints: Vec<ProofFixHint>,
    pub counterexample: Option<String>,
    pub step_reward: f64,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub struct GoalStateId(pub usize);

#[derive(Clone, Debug)]
pub struct GoalState {
    pub id: GoalStateId,
    pub parent: Option<GoalStateId>,
    pub remaining: Vec<Conjecture>,
    pub tactic_trace: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProofSearchReport {
    pub conjecture_name: String,
    pub domain: String,
    pub verdict: SearchVerdict,
    pub non_trivial: bool,
    pub winning_perspective: Option<SearchPerspective>,
    pub perspectives_tried: Vec<String>,
    pub tactic_script: String,
    pub method: String,
    pub falsify: FalsifyOutcome,
    pub retrieved_premises: Vec<PremiseHit>,
    pub cert_receipt: Option<CertCheckReceipt>,
    pub lean4_export: Option<String>,
    pub fix_hints: Vec<ProofFixHint>,
    pub cliff_prm: Option<CliffPrmRecord>,
    pub wall_us: u64,
}

/// Persistent Proof Session supporting O(1) state forking for MCTS/BFS/MPS/RLVR search.
pub struct ProofSession {
    pub db: MathDb,
    pub retriever: Option<PremiseIndex>,
    pub skip_retrieval: bool,
    states: Vec<GoalState>,
}

impl ProofSession {
    /// Standard session with lazy `PremiseIndex` (built on-demand ONLY when a goal is unsolved!).
    pub fn new(db: MathDb) -> Self {
        Self { db, retriever: None, skip_retrieval: false, states: Vec::new() }
    }

    /// Zero-overhead fast session for `prove-batch` / parallel workers (skips AMDB trigram indexing).
    pub fn new_fast(db: MathDb) -> Self {
        Self { db, retriever: None, skip_retrieval: true, states: Vec::new() }
    }

    /// Lightweight stateless session for multi-threaded `prove-batch` workers (zero AMDB clone!).
    pub fn new_stateless() -> Self {
        Self { db: MathDb::new(), retriever: None, skip_retrieval: true, states: Vec::new() }
    }

    pub fn init_goal(&mut self, conj: Conjecture) -> GoalStateId {
        let id = GoalStateId(self.states.len());
        self.states.push(GoalState {
            id,
            parent: None,
            remaining: vec![conj],
            tactic_trace: Vec::new(),
        });
        id
    }

    /// O(1) persistent fork of a proof state (immutable parent preserved!).
    pub fn fork_state(&mut self, parent: GoalStateId) -> Option<GoalStateId> {
        let orig = self.states.get(parent.0)?.clone();
        let id = GoalStateId(self.states.len());
        self.states.push(GoalState {
            id,
            parent: Some(parent),
            remaining: orig.remaining,
            tactic_trace: orig.tactic_trace,
        });
        Some(id)
    }

    pub fn get_state(&self, id: GoalStateId) -> Option<&GoalState> {
        self.states.get(id.0)
    }

    /// Apply one tactic to the head subgoal of `state_id`, producing a new persistent `GoalStateId`.
    pub fn step(&mut self, state_id: GoalStateId, tactic: TacticKind) -> Option<(GoalStateId, bool)> {
        let st = self.states.get(state_id.0)?.clone();
        let head = st.remaining.first()?;
        let out = run_tactic(head, tactic);
        if !out.proved {
            return Some((state_id, false));
        }
        let next_id = GoalStateId(self.states.len());
        let mut rem = st.remaining[1..].to_vec();
        let mut trace = st.tactic_trace;
        trace.push(out.lean4_tactic_script);
        let done = rem.is_empty();
        rem.shrink_to_fit();
        self.states.push(GoalState {
            id: next_id,
            parent: Some(state_id),
            remaining: rem,
            tactic_trace: trace,
        });
        Some((next_id, done))
    }

    /// Full Judge-First (`JudgeRLVR`) + Multi-Perspective (`MPS-Prover`) + `Cliff` PRM pipeline.
    pub fn prove_conjecture(&mut self, conj: &Conjecture, falsify_budget: &FalsifyBudget) -> ProofSearchReport {
        let t0 = Instant::now();
        // Zero-clone fast path when no Complex variables/operators appear (`WrongAcc == 0`).
        let conj_cow: std::borrow::Cow<'_, Conjecture> = if crate::ast_math::conjecture_has_complex(conj) {
            std::borrow::Cow::Owned(crate::ast_math::lower_complex_conjecture(conj))
        } else {
            std::borrow::Cow::Borrowed(conj)
        };
        let conj: &Conjecture = conj_cow.as_ref();

        // Judge-First Stage 1 (`JudgeRLVR` 2601.08468 + `P-I11`): O1 Falsifier FIRST!
        let falsify = falsify_conjecture(conj, falsify_budget);
        if falsify.disproved {
            let stmt_str = conj.goal.format_lean();
            let stmt_hash = statement_sha256(&stmt_str);
            let ce = falsify.counterexample.clone().unwrap_or_default();
            let ce_json = serde_json::to_string(&ce).ok();
            let hints = vec![ProofFixHint::CounterexampleFound { assignment: ce }];
            let cliff = CliffPrmRecord {
                conjecture_name: conj.name.clone(),
                domain: conj.domain.clone(),
                statement: stmt_str,
                statement_sha256: stmt_hash,
                valid_prefix: vec![],
                first_mistake_step: 0,
                first_mistake_perspective: "JudgeFirst:O1_Falsifier".into(),
                winning_perspective: None,
                fix_hints: hints.clone(),
                counterexample: ce_json,
                step_reward: -1.0,
            };
            return ProofSearchReport {
                conjecture_name: conj.name.clone(),
                domain: conj.domain.clone(),
                verdict: SearchVerdict::DisprovedCounterexample,
                non_trivial: true,
                winning_perspective: None,
                perspectives_tried: vec!["JudgeFirst:O1_Falsifier".into()],
                tactic_script: String::new(),
                method: "O1:counterexample_falsifier".into(),
                falsify,
                retrieved_premises: Vec::new(),
                cert_receipt: None,
                lean4_export: None,
                fix_hints: hints,
                cliff_prm: Some(cliff),
                wall_us: t0.elapsed().as_micros() as u64,
            };
        }

        // Judge-First Stage 2 (`P-I11` / `BP-3`): Anti-Vacuity Gate
        if !conj.hypotheses.is_empty() && check_hypotheses_vacuous(conj) {
            let stmt_str = conj.goal.format_lean();
            let stmt_hash = statement_sha256(&stmt_str);
            let hints = vec![ProofFixHint::VacuousHypotheses {
                detail: "hypotheses derive -1 >= 0 (contradictory assumptions)".into(),
            }];
            let cliff = CliffPrmRecord {
                conjecture_name: conj.name.clone(),
                domain: conj.domain.clone(),
                statement: stmt_str,
                statement_sha256: stmt_hash,
                valid_prefix: vec![],
                first_mistake_step: 0,
                first_mistake_perspective: "JudgeFirst:P-I11_Vacuity".into(),
                winning_perspective: None,
                fix_hints: hints.clone(),
                counterexample: None,
                step_reward: -1.0,
            };
            return ProofSearchReport {
                conjecture_name: conj.name.clone(),
                domain: conj.domain.clone(),
                verdict: SearchVerdict::RejectedVacuous,
                non_trivial: false,
                winning_perspective: None,
                perspectives_tried: vec!["JudgeFirst:P-I11_Vacuity".into()],
                tactic_script: String::new(),
                method: "P-I11:vacuous_hypotheses_rejected".into(),
                falsify,
                retrieved_premises: Vec::new(),
                cert_receipt: None,
                lean4_export: None,
                fix_hints: hints,
                cliff_prm: Some(cliff),
                wall_us: t0.elapsed().as_micros() as u64,
            };
        }

        // Stage 3: Macro-Blueprint Decomposition + `abs(u)` Case Splitting + MPS-Prover 5-Perspective Branching!
        // Zero-clone fast path when `conj.goal` is not a top-level `And` or `Implies`!
        let owned_subgoals: Vec<Conjecture>;
        let subgoal_refs: Vec<&Conjecture> = if matches!(conj.goal, MathPred::And(_, _) | MathPred::Implies(_, _)) {
            owned_subgoals = decompose_blueprint(conj);
            owned_subgoals.iter().collect()
        } else {
            vec![conj]
        };
        let perspectives = order_perspectives_for_goal(&conj.goal);

        let mut scripts = Vec::with_capacity(subgoal_refs.len());
        let mut last_receipt: Option<CertCheckReceipt> = None;
        let mut methods = Vec::with_capacity(subgoal_refs.len());
        let mut non_trivial = true;
        let mut winning_persp: Option<SearchPerspective> = None;
        let mut all_tried = Vec::with_capacity(5);
        let mut first_failed_persp: Option<(usize, String)> = None;

        for (sg_idx, &sg) in subgoal_refs.iter().enumerate() {
            let mut solved = false;
            for &persp in &perspectives {
                all_tried.push(persp.label().to_string());
                for &tac in persp.tactics() {
                    let out = run_tactic(sg, tac);
                    if out.proved {
                        if matches!(tac, TacticKind::Rfl) && sg.vars.is_empty() && matches!(sg.goal, MathPred::True) {
                            non_trivial = false;
                        }
                        scripts.push(out.lean4_tactic_script);
                        methods.push(format!("[{}] {}", persp.label(), out.detail));
                        winning_persp = Some(persp);
                        if out.cert_receipt.is_some() {
                            last_receipt = out.cert_receipt;
                        }
                        solved = true;
                        break;
                    }
                }
                if solved {
                    break;
                } else if first_failed_persp.is_none() {
                    first_failed_persp = Some((sg_idx, persp.label().to_string()));
                }
            }
            // Piecewise `abs(u)` case split (`u >= 0` and `u <= 0`) up to depth 3 when direct perspectives didn't close!
            if !solved {
                if let Some((script_abs, detail_abs, rcpt_abs)) = try_prove_by_abs_split(sg, &perspectives, 3) {
                    scripts.push(script_abs);
                    methods.push(format!("[MPS:AbsCaseSplit] {detail_abs}"));
                    winning_persp = Some(SearchPerspective::InequalitySos);
                    if rcpt_abs.is_some() {
                        last_receipt = rcpt_abs;
                    }
                    solved = true;
                }
            }
            if !solved {
                let stmt_str = conj.goal.format_lean();
                let stmt_hash = statement_sha256(&stmt_str);
                let goal_text = format!("{} {}", conj.description, stmt_str);
                // Lazy premise retrieval: skip completely in fast batch mode, otherwise build index on first miss!
                let retrieved = if self.skip_retrieval {
                    Vec::new()
                } else {
                    let idx = self.retriever.get_or_insert_with(|| PremiseIndex::build(&self.db));
                    idx.query(&goal_text, Some(&conj.domain), 5)
                };
                let suggested: Vec<String> = retrieved.iter().map(|h| h.name.clone()).collect();
                let hints = vec![ProofFixHint::NeedHypothesis { suggested_lemmas: suggested }];
                let cliff = CliffPrmRecord {
                    conjecture_name: conj.name.clone(),
                    domain: conj.domain.clone(),
                    statement: stmt_str,
                    statement_sha256: stmt_hash,
                    valid_prefix: scripts.clone(),
                    first_mistake_step: sg_idx,
                    first_mistake_perspective: first_failed_persp
                        .map(|(_, p)| p)
                        .unwrap_or_else(|| "MPS:AllPerspectives".into()),
                    winning_perspective: None,
                    fix_hints: hints.clone(),
                    counterexample: None,
                    step_reward: -0.5,
                };
                return ProofSearchReport {
                    conjecture_name: conj.name.clone(),
                    domain: conj.domain.clone(),
                    verdict: SearchVerdict::Unsolved,
                    non_trivial: true,
                    winning_perspective: None,
                    perspectives_tried: all_tried,
                    tactic_script: String::new(),
                    method: "Layer3:MPS_unsolved".into(),
                    falsify,
                    retrieved_premises: retrieved,
                    cert_receipt: None,
                    lean4_export: None,
                    fix_hints: hints,
                    cliff_prm: Some(cliff),
                    wall_us: t0.elapsed().as_micros() as u64,
                };
            }
        }

        let stmt_str = conj.goal.format_lean();
        let export_stmt_str = conj.goal.format_lean_for_export(!conj.vars.is_empty());
        // Emit contrastive Cliff PRM whenever a cheaper perspective failed before the winning perspective succeeded!
        let cliff_prm = first_failed_persp.map(|(step_idx, failed_p)| {
            let stmt_hash = statement_sha256(&stmt_str);
            CliffPrmRecord {
                conjecture_name: conj.name.clone(),
                domain: conj.domain.clone(),
                statement: stmt_str.clone(),
                statement_sha256: stmt_hash,
                valid_prefix: scripts[..step_idx.min(scripts.len())].to_vec(),
                first_mistake_step: step_idx,
                first_mistake_perspective: failed_p,
                winning_perspective: winning_persp.map(|p| p.label().to_string()),
                fix_hints: vec![],
                counterexample: None,
                step_reward: 1.0,
            }
        });

        let raw_combined_script = if scripts.len() == 1 {
            scripts[0].clone()
        } else {
            format!("by constructor <;> [{}]", scripts.join(", "))
        };
        let combined_script = crate::tactics::wrap_implication_intro(&conj.goal, raw_combined_script);
        let mut params: Vec<(String, String)> = Vec::new();
        for (n, d) in &conj.vars {
            let ty = match d {
                crate::ast_math::VarDomain::Nat => "Nat",
                crate::ast_math::VarDomain::Int => "Int",
                crate::ast_math::VarDomain::BitVec64 => "UInt64",
                _ => "Real",
            };
            params.push((n.clone(), ty.to_string()));
        }
        // Emit explicit Lean 4 hypothesis binders for VarDomain constraints (`NonNegReal`, `PosReal`, `UnitInterval`)
        // and all `conj.hypotheses` so exported theorems are 100% mathematically faithful (`WrongAcc == 0`)!
        for (n, d) in &conj.vars {
            match d {
                crate::ast_math::VarDomain::NonNegReal => {
                    params.push((format!("h_{n}_nonneg"), format!("(0 : Real) ≤ {n}")));
                }
                crate::ast_math::VarDomain::PosReal => {
                    params.push((format!("h_{n}_pos"), format!("(0 : Real) < {n}")));
                }
                crate::ast_math::VarDomain::UnitInterval => {
                    params.push((format!("h_{n}_lo"), format!("(0 : Real) ≤ {n}")));
                    params.push((format!("h_{n}_hi"), format!("{n} ≤ 1")));
                }
                _ => {}
            }
        }
        for (h_idx, hyp) in conj.hypotheses.iter().enumerate() {
            params.push((format!("h_hyp{h_idx}"), hyp.format_lean()));
        }
        let cert_digest = last_receipt
            .as_ref()
            .map(|r| r.digest.clone())
            .unwrap_or_else(|| "kernel_direct".into());
        let lean4 = export_theorem_to_lean4(
            &conj.name,
            &params,
            &export_stmt_str,
            &combined_script,
            &cert_digest,
        );

        ProofSearchReport {
            conjecture_name: conj.name.clone(),
            domain: conj.domain.clone(),
            verdict: SearchVerdict::Proved,
            non_trivial,
            winning_perspective: winning_persp,
            perspectives_tried: all_tried,
            tactic_script: combined_script,
            method: methods.join(" + "),
            falsify,
            retrieved_premises: Vec::new(),
            cert_receipt: last_receipt,
            lean4_export: Some(lean4),
            fix_hints: vec![],
            cliff_prm,
            wall_us: t0.elapsed().as_micros() as u64,
        }
    }
}

/// Heuristic perspective ordering (MPS-Prover): try the highest-prior perspective first while keeping
/// all 5 perspectives available so multi-perspective fallback never misses a proof!
fn order_perspectives_for_goal(goal: &MathPred) -> [SearchPerspective; 5] {
    match goal {
        MathPred::Ge(_, _) | MathPred::Le(_, _) | MathPred::Gt(_, _) | MathPred::Lt(_, _) => [
            SearchPerspective::DirectNorm,
            SearchPerspective::InequalitySos,
            SearchPerspective::NumberTheory,
            SearchPerspective::AlgebraicRing,
            SearchPerspective::PropositionalSat,
        ],
        MathPred::Eq(_, _) => [
            SearchPerspective::DirectNorm,
            SearchPerspective::AlgebraicRing,
            SearchPerspective::NumberTheory,
            SearchPerspective::InequalitySos,
            SearchPerspective::PropositionalSat,
        ],
        MathPred::Ne(_, _) => [
            SearchPerspective::DirectNorm,
            SearchPerspective::NumberTheory,
            SearchPerspective::PropositionalSat,
            SearchPerspective::InequalitySos,
            SearchPerspective::AlgebraicRing,
        ],
        _ => [
            SearchPerspective::DirectNorm,
            SearchPerspective::PropositionalSat,
            SearchPerspective::NumberTheory,
            SearchPerspective::InequalitySos,
            SearchPerspective::AlgebraicRing,
        ],
    }
}

fn decompose_blueprint(conj: &Conjecture) -> Vec<Conjecture> {
    match &conj.goal {
        MathPred::And(a, b) => {
            let mut c1 = conj.clone();
            c1.goal = (**a).clone();
            let mut c2 = conj.clone();
            c2.goal = (**b).clone();
            let mut out = decompose_blueprint(&c1);
            out.extend(decompose_blueprint(&c2));
            out
        }
        MathPred::Implies(h, body) => {
            let mut c = conj.clone();
            c.hypotheses.push((**h).clone());
            c.goal = (**body).clone();
            decompose_blueprint(&c)
        }
        _ => vec![conj.clone()],
    }
}

/// Piecewise `abs(u)` case split (`u >= 0` -> `u`, `u <= 0` -> `-u`) up to `depth`.
/// Soundness: outer conjecture already passed `P-I11` non-vacuity; an impossible branch
/// (`check_hypotheses_vacuous(branch) == true`) is legitimately discharged by `ex falso`.
fn try_prove_by_abs_split(
    conj: &Conjecture,
    perspectives: &[SearchPerspective; 5],
    depth: usize,
) -> Option<(String, String, Option<CertCheckReceipt>)> {
    if depth == 0 {
        return None;
    }
    let inner = conj
        .goal
        .find_first_abs()
        .or_else(|| conj.hypotheses.iter().find_map(|h| h.find_first_abs()))?;
    let abs_node = MathExpr::Abs(Box::new(inner.clone()));

    let mut pos_branch = conj.clone();
    pos_branch.hypotheses = pos_branch
        .hypotheses
        .iter()
        .map(|h| h.replace_subexpr(&abs_node, &inner))
        .collect();
    pos_branch.hypotheses.push(MathPred::Ge(inner.clone(), MathExpr::IntLit(0)));
    pos_branch.goal = pos_branch.goal.replace_subexpr(&abs_node, &inner);

    let neg_inner = MathExpr::neg(inner.clone());
    let mut neg_branch = conj.clone();
    neg_branch.hypotheses = neg_branch
        .hypotheses
        .iter()
        .map(|h| h.replace_subexpr(&abs_node, &neg_inner))
        .collect();
    neg_branch.hypotheses.push(MathPred::Le(inner.clone(), MathExpr::IntLit(0)));
    neg_branch.goal = neg_branch.goal.replace_subexpr(&abs_node, &neg_inner);

    let r_pos = prove_branch_or_vacuous(&pos_branch, perspectives, depth - 1)?;
    let r_neg = prove_branch_or_vacuous(&neg_branch, perspectives, depth - 1)?;
    Some((
        format!("by cases le_total 0 ({}) <;> [({}), ({})]", inner.format_lean(), r_pos.0, r_neg.0),
        format!("abs_split({}): pos=[{}] | neg=[{}]", inner.format_lean(), r_pos.1, r_neg.1),
        r_pos.2.or(r_neg.2),
    ))
}

fn prove_branch_or_vacuous(
    branch: &Conjecture,
    perspectives: &[SearchPerspective; 5],
    depth: usize,
) -> Option<(String, String, Option<CertCheckReceipt>)> {
    if check_hypotheses_vacuous(branch) {
        return Some(("by linarith".into(), "impossible abs branch eliminated".into(), None));
    }
    for &persp in perspectives {
        for &tac in persp.tactics() {
            let out = run_tactic(branch, tac);
            if out.proved {
                return Some((out.lean4_tactic_script, out.detail, out.cert_receipt));
            }
        }
    }
    try_prove_by_abs_split(branch, perspectives, depth)
}
