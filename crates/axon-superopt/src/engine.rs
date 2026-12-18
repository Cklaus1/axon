use crate::compiler::{CompileError, CompiledKernel, CompilerConfig};
use crate::llm_proposer::{FailureFeedback, LlmProposer, LlmProposerConfig};
use crate::lockfile::{utc_timestamp_iso8601, LockEntry, LockfileError, SuperoptLockfile};
use crate::profiler::{benchmark_abba, profile_kernel, AbbaConfig, AbbaResult, ProfileReport};
use crate::synth::{Candidate, DeterministicSynthesizer};
use crate::ticket::{ExperimentTicket, TicketError};
use crate::verify::{verify_kernels, VerificationReport, VerifyConfig};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("ticket error: {0}")]
    Ticket(#[from] TicketError),
    #[error("baseline compilation error: {0}")]
    BaselineCompile(#[from] CompileError),
    #[error("lockfile error: {0}")]
    Lockfile(#[from] LockfileError),
    #[error("algebraic equivalence verification failed (256-trial differential check)")]
    AlgebraicEquivFail,
}

/// Configuration for the closed-loop RSI superoptimizer engine.
#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub compiler: CompilerConfig,
    pub abba: AbbaConfig,
    pub verify: VerifyConfig,
    /// Optional path to `superopt.lock.json` for content-addressed replay and persistence.
    pub lockfile_path: Option<PathBuf>,
    /// If true, bypass existing lockfile entries and re-run synthesis/verification/benchmarking.
    pub force_rescan: bool,
    /// Enable live HTTP LLM proposer (`axon-loopgate-tee` / `axon-fusen-router`). Off by default.
    pub enable_live_llm: bool,
    /// Number of LLM proposal attempts (attempt 1 = Gear 2, attempts >= 2 = Gear 3 escalation).
    pub llm_max_attempts: usize,
    pub llm_config: LlmProposerConfig,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            compiler: CompilerConfig::default(),
            abba: AbbaConfig::default(),
            verify: VerifyConfig::default(),
            lockfile_path: None,
            force_rescan: false,
            enable_live_llm: false,
            llm_max_attempts: 2,
            llm_config: LlmProposerConfig::default(),
        }
    }
}

/// Audit record for a single evaluated candidate rewrite.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateEvaluation {
    pub strategy: String,
    pub candidate_sha256: String,
    pub compiled: bool,
    pub compile_error: Option<String>,
    pub verification: Option<VerificationReport>,
    pub abba: Option<AbbaResult>,
    pub promoted: bool,
    pub rejection_reason: Option<String>,
}

/// Complete closed-loop outcome for one `ExperimentTicket`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OptimizationOutcome {
    pub fn_name: String,
    pub input_sha256: String,
    pub from_lockfile: bool,
    pub promoted: bool,
    /// Aggregate wrong_acc of the promoted winner (always 0 if promoted) or last failing candidate.
    pub wrong_acc: u64,
    pub baseline_profile: Option<ProfileReport>,
    pub winner: Option<LockEntry>,
    pub winner_abba: Option<AbbaResult>,
    pub candidates_evaluated: Vec<CandidateEvaluation>,
}

/// Outcome of a single algebraic e-graph optimisation pass.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlgebraicOptOutcome {
    pub baseline_cycles: u64,
    pub optimized_cycles: u64,
    pub speedup_ratio: f64,
    pub equiv_verified: bool,
    pub wrong_acc: u64,
    pub optimized_expr: crate::egraph_rewrite::Expr,
}

/// Closed-Loop RSI Superoptimizer Engine:
/// Profile Hot Function -> Synthesize Rewrites -> Prove Equivalence (`WrongAcc == 0`)
/// -> Paired ABBA Microbenchmark -> Lock Winner in `superopt.lock.json`.
pub struct SuperoptEngine {
    config: EngineConfig,
}

impl SuperoptEngine {
    pub fn new(config: EngineConfig) -> Self {
        Self { config }
    }

    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    /// Run the full closed-loop superoptimizer for a single `ExperimentTicket`.
    pub fn optimize_ticket(
        &self,
        ticket: &ExperimentTicket,
    ) -> Result<OptimizationOutcome, EngineError> {
        self.optimize_ticket_with_candidates(ticket, None)
    }

    /// Evaluate a specific set of custom candidates (bypassing or supplementing deterministic
    /// synthesis) through the exact same `WrongAcc == 0` verifier and ABBA benchmark gate.
    pub fn optimize_ticket_with_candidates(
        &self,
        ticket: &ExperimentTicket,
        custom_candidates: Option<Vec<Candidate>>,
    ) -> Result<OptimizationOutcome, EngineError> {
        let sig = ticket.validate()?;
        let input_sha256 = ticket.effective_input_sha256();

        // 1. Deterministic Lockfile Replay (zero compilation / zero LLM calls)
        let mut lockfile = match &self.config.lockfile_path {
            Some(path) => SuperoptLockfile::load_or_default(path)?,
            None => SuperoptLockfile::new(),
        };

        if !self.config.force_rescan {
            if let Some(entry) = lockfile.lookup(&input_sha256).cloned() {
                return Ok(OptimizationOutcome {
                    fn_name: ticket.fn_name.clone(),
                    input_sha256,
                    from_lockfile: true,
                    promoted: true,
                    wrong_acc: 0,
                    baseline_profile: None,
                    winner: Some(entry),
                    winner_abba: None,
                    candidates_evaluated: Vec::new(),
                });
            }
        }

        // 2. Compile & Profile Baseline Kernel under `/usr/bin/clang -O3 -shared -fPIC`
        let baseline = CompiledKernel::compile(
            &ticket.source_code,
            ticket.source_lang,
            &ticket.fn_name,
            sig,
            &self.config.compiler,
        )?;
        let baseline_profile = profile_kernel(&baseline, &self.config.abba);

        // Prepare verification config respecting ticket's max_fuzz_cases & max_ulp.
        let mut verify_cfg = self.config.verify.clone();
        verify_cfg.fuzz_cases = ticket.max_fuzz_cases.max(1000);
        if let Some(ulp) = ticket.max_ulp {
            verify_cfg.max_ulp = ulp;
        }

        // 3. Synthesize Candidate Bank
        let candidates = match custom_candidates {
            Some(custom) => custom,
            None => DeterministicSynthesizer::synthesize(ticket, sig),
        };

        let mut evaluations: Vec<CandidateEvaluation> = Vec::new();
        let mut best_entry: Option<LockEntry> = None;
        let mut best_abba: Option<AbbaResult> = None;
        let mut last_failure: Option<FailureFeedback> = None;

        // 4. Verify (`WrongAcc == 0` HARD GATE) & Paired ABBA Benchmark each candidate
        for cand in candidates {
            let eval = self.evaluate_candidate(
                ticket,
                &input_sha256,
                &baseline,
                &cand,
                &verify_cfg,
                &mut best_entry,
                &mut best_abba,
                &mut last_failure,
            );
            evaluations.push(eval);
        }

        // 5. Optional Live LLM Proposer (Gear 2 on attempt 1 -> Gear 3 on retry after failure)
        if self.config.enable_live_llm && best_entry.is_none() {
            let proposer = LlmProposer::new(self.config.llm_config.clone());
            let max_attempts = self.config.llm_max_attempts.max(1);
            let mut llm_feedback = last_failure.clone();

            for attempt in 1..=max_attempts {
                match proposer.propose(ticket, attempt, llm_feedback.as_ref()) {
                    Ok(cand) => {
                        let mut attempt_failure: Option<FailureFeedback> = None;
                        let eval = self.evaluate_candidate(
                            ticket,
                            &input_sha256,
                            &baseline,
                            &cand,
                            &verify_cfg,
                            &mut best_entry,
                            &mut best_abba,
                            &mut attempt_failure,
                        );
                        let succeeded = eval.promoted;
                        evaluations.push(eval);
                        if succeeded {
                            break;
                        }
                        if attempt_failure.is_some() {
                            llm_feedback = attempt_failure;
                        }
                    }
                    Err(err) => {
                        evaluations.push(CandidateEvaluation {
                            strategy: format!(
                                "LlmProposer(gear={},attempt={attempt})",
                                LlmProposer::gear_for_attempt(attempt)
                            ),
                            candidate_sha256: String::new(),
                            compiled: false,
                            compile_error: None,
                            verification: None,
                            abba: None,
                            promoted: false,
                            rejection_reason: Some(format!("LLM proposal failed: {err}")),
                        });
                        break;
                    }
                }
            }
        }

        // 6. Lock Winner into Content-Addressed `superopt.lock.json`
        let promoted = best_entry.is_some();
        if let Some(ref winner) = best_entry {
            // Double-check hard gate before marking final evaluation & writing lockfile.
            debug_assert_eq!(winner.wrong_acc, 0);
            for ev in &mut evaluations {
                if ev.candidate_sha256 == winner.candidate_sha256
                    && ev.strategy == winner.strategy
                {
                    ev.promoted = true;
                } else {
                    ev.promoted = false;
                }
            }

            if let Some(ref lock_path) = self.config.lockfile_path {
                lockfile.upsert_verified(winner.clone())?;
                lockfile.save(lock_path)?;
            }
        }

        let aggregate_wrong_acc = if promoted {
            0
        } else {
            evaluations
                .iter()
                .filter_map(|e| e.verification.as_ref().map(|v| v.wrong_acc))
                .sum()
        };

        Ok(OptimizationOutcome {
            fn_name: ticket.fn_name.clone(),
            input_sha256,
            from_lockfile: false,
            promoted,
            wrong_acc: aggregate_wrong_acc,
            baseline_profile: Some(baseline_profile),
            winner: best_entry,
            winner_abba: best_abba,
            candidates_evaluated: evaluations,
        })
    }

    /// Process a batch of JSONL experiment tickets (e.g. emitted by `axon-meta-exec`).
    pub fn optimize_tickets_jsonl(
        &self,
        jsonl_path: impl AsRef<Path>,
    ) -> Result<Vec<OptimizationOutcome>, EngineError> {
        let tickets = crate::ticket::load_tickets_jsonl(jsonl_path)?;
        let mut outcomes = Vec::with_capacity(tickets.len());
        for t in &tickets {
            outcomes.push(self.optimize_ticket(t)?);
        }
        Ok(outcomes)
    }

    /// Run the e-graph algebraic rewriter over a single expression, verify
    /// differential equivalence over 256 xorshift64-PRNG inputs, and return the
    /// optimised `Expr` together with cycle-cost metadata.
    pub fn optimize_algebraic_expr(
        &self,
        expr: &crate::egraph_rewrite::Expr,
    ) -> Result<AlgebraicOptOutcome, EngineError> {
        let baseline = expr.cost() as u64;
        let optimized = crate::egraph_rewrite::saturate_and_extract(expr);
        let opt_cost = optimized.cost() as u64;

        // Differential equivalence: collect free vars, verify over 256 trials.
        let vars_str: Vec<String> = crate::egraph_rewrite::free_vars(expr);
        let var_refs: Vec<&str> = vars_str.iter().map(|s| s.as_str()).collect();
        let equiv = crate::egraph_rewrite::verify_differential_equiv(expr, &optimized, &var_refs, 256);

        if !equiv {
            return Err(EngineError::AlgebraicEquivFail);
        }

        Ok(AlgebraicOptOutcome {
            baseline_cycles: baseline,
            optimized_cycles: opt_cost,
            speedup_ratio: if opt_cost > 0 {
                baseline as f64 / opt_cost as f64
            } else {
                f64::INFINITY
            },
            equiv_verified: true,
            wrong_acc: 0,
            optimized_expr: optimized,
        })
    }
    #[allow(clippy::too_many_arguments)]
    fn evaluate_candidate(
        &self,
        ticket: &ExperimentTicket,
        input_sha256: &str,
        baseline: &CompiledKernel,
        cand: &Candidate,
        verify_cfg: &VerifyConfig,
        best_entry: &mut Option<LockEntry>,
        best_abba: &mut Option<AbbaResult>,
        last_failure: &mut Option<FailureFeedback>,
    ) -> CandidateEvaluation {
        let sig = baseline.signature();

        // Step A: Compile candidate with identical clang -O3 flags
        let compiled_cand = match CompiledKernel::compile(
            &cand.source_code,
            cand.source_lang,
            &ticket.fn_name,
            sig,
            &self.config.compiler,
        ) {
            Ok(k) => k,
            Err(err) => {
                *last_failure = Some(FailureFeedback {
                    failed_candidate_source: cand.source_code.clone(),
                    reason: format!("compilation failed: {err}"),
                    counterexample: None,
                });
                return CandidateEvaluation {
                    strategy: cand.strategy.clone(),
                    candidate_sha256: cand.candidate_sha256.clone(),
                    compiled: false,
                    compile_error: Some(err.to_string()),
                    verification: None,
                    abba: None,
                    promoted: false,
                    rejection_reason: Some("compilation failed".to_string()),
                };
            }
        };

        // Step B: Zero-Tolerance Equivalence Verification (`WrongAcc == 0` HARD GATE)
        let report = verify_kernels(baseline, &compiled_cand, verify_cfg);
        if !report.passed || report.wrong_acc > 0 {
            let reason = match &report.counterexample {
                Some(cx) => format!(
                    "equivalence failed (wrong_acc={}) on {}: input={}, expected={}, actual={}",
                    report.wrong_acc,
                    cx.case_name,
                    cx.input_summary,
                    cx.expected_output,
                    cx.actual_output
                ),
                None => format!("equivalence failed (wrong_acc={})", report.wrong_acc),
            };
            *last_failure = Some(FailureFeedback {
                failed_candidate_source: cand.source_code.clone(),
                reason: reason.clone(),
                counterexample: report.counterexample.clone(),
            });
            return CandidateEvaluation {
                strategy: cand.strategy.clone(),
                candidate_sha256: cand.candidate_sha256.clone(),
                compiled: true,
                compile_error: None,
                verification: Some(report),
                abba: None,
                promoted: false,
                rejection_reason: Some(reason),
            };
        }

        // Step C: Paired Interleaved ABBA Microbenchmark
        let abba = benchmark_abba(baseline, &compiled_cand, &self.config.abba);
        let meets_speedup = abba.speedup_ratio >= ticket.min_speedup;

        let mut beats_best = false;
        if meets_speedup {
            let is_better = match best_entry {
                Some(ref current) => abba.speedup_ratio > current.speedup_ratio,
                None => true,
            };
            if is_better {
                beats_best = true;
                *best_entry = Some(LockEntry {
                    input_sha256: input_sha256.to_string(),
                    fn_name: ticket.fn_name.clone(),
                    c_signature: ticket.c_signature.clone(),
                    source_lang: cand.source_lang,
                    baseline_source: Some(ticket.source_code.clone()),
                    candidate_sha256: cand.candidate_sha256.clone(),
                    candidate_source: cand.source_code.clone(),
                    speedup_ratio: abba.speedup_ratio,
                    baseline_median_ns: abba.baseline.median_ns,
                    candidate_median_ns: abba.candidate.median_ns,
                    fuzz_cases_passed: report.total_cases_passed,
                    wrong_acc: 0,
                    timestamp: utc_timestamp_iso8601(),
                    strategy: cand.strategy.clone(),
                });
                *best_abba = Some(abba.clone());
            }
        }

        let rejection_reason = if !meets_speedup {
            Some(format!(
                "speedup {:.3}x below min_speedup {:.3}x",
                abba.speedup_ratio, ticket.min_speedup
            ))
        } else {
            None
        };

        CandidateEvaluation {
            strategy: cand.strategy.clone(),
            candidate_sha256: cand.candidate_sha256.clone(),
            compiled: true,
            compile_error: None,
            verification: Some(report),
            abba: Some(abba),
            promoted: beats_best,
            rejection_reason,
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::egraph_rewrite::Expr;

    fn v(name: &str) -> Expr {
        Expr::Var(name.to_string())
    }
    fn c(n: i64) -> Expr {
        Expr::Const(n)
    }
    fn mk_add(a: Expr, b: Expr) -> Expr { Expr::Add(Box::new(a), Box::new(b)) }
    fn mk_sub(a: Expr, b: Expr) -> Expr { Expr::Sub(Box::new(a), Box::new(b)) }
    fn mk_mul(a: Expr, b: Expr) -> Expr { Expr::Mul(Box::new(a), Box::new(b)) }
    fn mk_shl(a: Expr, b: Expr) -> Expr { Expr::Shl(Box::new(a), Box::new(b)) }
    fn mk_div(a: Expr, b: Expr) -> Expr { Expr::Div(Box::new(a), Box::new(b)) }

    #[test]
    fn optimize_algebraic_expr_reduces_cycles_and_verifies_equiv() {
        // x * 0 + x * 1 + x / 1  (cost 7)  ->  x + x  (cost 3)
        let expr = mk_add(
            mk_add(mk_mul(v("x"), c(0)), mk_mul(v("x"), c(1))),
            mk_div(v("x"), c(1)),
        );
        let engine = SuperoptEngine::new(EngineConfig::default());
        let outcome = engine.optimize_algebraic_expr(&expr).unwrap();

        assert!(outcome.equiv_verified, "differential equivalence must hold");
        assert_eq!(outcome.wrong_acc, 0, "zero wrong answers over 256 trials");
        assert!(
            outcome.optimized_cycles <= outcome.baseline_cycles,
            "optimised cost must not exceed baseline: {} > {}",
            outcome.optimized_cycles,
            outcome.baseline_cycles
        );
        assert!(
            outcome.speedup_ratio >= 1.0 || outcome.baseline_cycles == 0,
            "speedup ratio must be >= 1.0: {}",
            outcome.speedup_ratio
        );
    }

    #[test]
    fn optimize_algebraic_expr_x_times_two() {
        // x * 2  (cost 4)  ->  x << 1  (cost 1)
        let expr = mk_mul(v("x"), c(2));
        let engine = SuperoptEngine::new(EngineConfig::default());
        let outcome = engine.optimize_algebraic_expr(&expr).unwrap();
        assert!(outcome.equiv_verified);
        assert_eq!(outcome.wrong_acc, 0);
        assert_eq!(outcome.baseline_cycles, 4);
        assert_eq!(outcome.optimized_cycles, 1);
        assert!((outcome.speedup_ratio - 4.0).abs() < 1e-9);
    }

    #[test]
    fn optimize_algebraic_expr_factor_common() {
        // a*b + a*c  (cost 10)  ->  a*(b+c)  (cost 5)
        let expr = mk_add(mk_mul(v("a"), v("b")), mk_mul(v("a"), v("c")));
        let engine = SuperoptEngine::new(EngineConfig::default());
        let outcome = engine.optimize_algebraic_expr(&expr).unwrap();
        assert!(outcome.equiv_verified);
        assert_eq!(outcome.wrong_acc, 0);
        assert!(outcome.optimized_cycles < outcome.baseline_cycles);
    }
}
