//! `axon-proof-engine` — Phases 2–4 Frontier Math Discovery & Verification Engine (`AXON-PROOF-AI-0.2`).

pub mod ast_math;
pub mod axon_tla;
pub mod crypto_verifier;
pub mod domains;
pub mod ecosystem_verifier;
pub mod extract;
pub mod frontier_hunter;
pub mod mcts_search;
pub mod oracle_analysis;
pub mod oracle_bv_fp;
pub mod oracle_cas;
pub mod oracle_falsify;
pub mod oracle_gln_algebra;
pub mod oracle_number;
pub mod oracle_sat;
pub mod oracle_sos;
pub mod search;
pub mod synthesizer;
pub mod tactics;
pub mod theory_calculus;
pub mod theory_func_ind;
pub mod theory_linalg;
pub mod theory_poly;
pub mod theory_sets;

pub use ast_math::{
    lower_complex_conjecture, parse_expr, parse_pred, Conjecture, MathExpr, MathPred, VarDomain,
};
pub use axon_tla::{
    build_axon_tla_protocol_specs, check_tla_json_spec, check_tla_spec, run_axon_tla_suite,
    AxonTlaSuiteReceipt, TlaAction, TlaCheckResult, TlaExpr, TlaNamedPred, TlaPred, TlaSpec,
    TlaTraceStep, TlaVar,
};
pub use domains::{
    build_5domain_conjectures, grade_impact_tier, grade_impact_tier_with_artifact,
    run_frontier_math_bench, run_frontier_rsi_cycle, run_frontier_rsi_cycle_with_difficulty,
    score_interestingness, statement_sha256, DiscoveryRecord, ImpactGrade, ImpactTier,
    RsiCycleReceipt,
};
pub use ecosystem_verifier::{run_ecosystem_cert_suite, EcosystemCertItem, EcosystemCertReceipt};
pub use extract::{
    extract_verified_bounded_add_to_metal, extract_verified_chacha_arx_mix_to_metal,
    extract_verified_ct_crypto_mask_to_metal, extract_verified_ntt_butterfly_to_metal,
    verify_cute_swizzle_theorem, verify_tensorlean_bank_conflict_free, ExtractedMetalBundle,
};
pub use crypto_verifier::{
    audit_hnp_biased_nonce_lll, audit_multi_round_trails, audit_pqc_ntt_metal_verification,
    audit_present80_sbox_ddt, audit_r1cs_json_circuit, audit_zk_r1cs_circuits,
    certify_metal_kernel_suite, certify_multiround_trail_bound, certify_present80_4round_bound,
    chacha32_xdp_plus_weight, encode_multiround_active_sboxes, run_wave7_crypto_suite,
    simon16_and_diff_weight, speck16_xdp_plus_weight, verify_chacha20_quarter_round_diff,
    verify_simon32_differential_trail, verify_speck32_differential_trail, HnpLatticeAudit,
    MetalKernelCertReceipt, MultiRoundTrailBound, PqcMetalNttAudit, R1csExternalAudit,
    SpeckTrailCheck, Wave7CryptoReceipt, ZkCircuitAudit,
};
pub use frontier_hunter::{
    audit_rsa_fermat_close_primes, audit_rsa_wiener_weakness, audit_sbox5_uniformity,
    build_frontier_ecosystem_conjectures, canonical_tree_ahu_code, encode_graceful_tree,
    generate_prufer_tree, hunt_graceful_tree, hunt_schur_number_s2, hunt_sharp_extremal_constant,
    run_frontier_hunter_suite, verify_graceful_labeling, CryptoAuditDiscovery,
    ExtremalConstantDiscovery, FrontierHuntReceipt, GracefulTreeDiscovery,
};
pub use mcts_search::{prove_conjecture_mcts, MctsConfig, MctsProofReport};
pub use oracle_analysis::{eval_interval, prove_interval_inequality, AnalysisProofResult, Interval};
pub use oracle_bv_fp::{
    audit_bounded_forall_obligation, audit_bv_obligation, audit_fp_accum_obligation,
    audit_fp_obligation, audit_tensor_stride_obligation, audit_translation_val_obligation,
    eval_bv_expr, eval_bv_pred, parse_exact_rat, run_bv_fp_batch_json, BoundedForallAuditResult,
    BoundedForallObligation, BvAuditResult, BvExpr, BvFpBatchInput, BvFpBatchReceipt,
    BvObligation, BvPred, FpAccumAuditResult, FpAccumKind, FpAccumObligation, FpAuditResult,
    FpExpr, FpFormat, FpGoal, FpObligation, FpVarBox, TensorStrideAuditResult,
    TensorStrideObligation, TranslationValAuditResult, TranslationValObligation,
};
pub use oracle_cas::{
    bezout_witness, lll_probe_knapsack_weakness, lll_reduce_exact, prove_poly_ideal,
    prove_poly_ideal_groebner, CofactorProofResult, LllResult,
};
pub use oracle_falsify::{falsify_conjecture, FalsifyBudget, FalsifyOutcome};
pub use oracle_gln_algebra::prove_gln_algebraic_number_theorems;
pub use oracle_number::{
    clear_pos_denoms_ineq_target, eliminate_sqrt_subexprs, iroot_exact_bigrat,
    prove_bounded_nat_decide, prove_diophantine_mod_obstruction, prove_divisor_enum,
    prove_factored_poly_roots, prove_field_simp_or_linear_elim, prove_log_algebraic,
    prove_mod_congruence_ring, prove_mod_order_divisibility, prove_monotone_floor_sum,
    prove_periodic_mod_induction, prove_structural_nat_induction, try_equality_subst_and_simplify,
    NumberProofResult,
};
pub use oracle_sat::{
    encode_pigeonhole, encode_ramsey_r33, encode_sbox4_differential, encode_sbox5_differential,
    encode_spn_2round_differential, solve_cnf_certified, SatOutcome, ASCON_SBOX,
};
pub use oracle_sos::{exact_rational_ldlt, prove_sos_or_farkas, SosProofResult};
pub use search::{
    CliffPrmRecord, GoalState, GoalStateId, ProofSearchReport, ProofSession, SearchPerspective,
    SearchVerdict,
};
pub use synthesizer::{calibrate_next_difficulty, synthesize_frontier_conjectures, SynthMetrics};
pub use tactics::{
    check_hypotheses_vacuous, run_tactic, MiniEGraph, ProofFixHint, TacticKind, TacticOutcome,
};
pub use theory_calculus::{
    eval_definite_integral_poly, eval_exact_elementary, eval_rational_limit, exact_poly_antideriv,
    is_globally_nonneg_smooth, prove_convex_global_min, simplify_expr, symbolic_deriv,
    ConvexMinResult,
};
pub use theory_func_ind::{
    apply_injective_cancel, certify_primality, is_prime_u64, prove_peano_prod_identity,
    prove_peano_sum_identity, verify_primality_cert, AffineEquiv, PeanoInductionResult,
    PrimalityCert,
};
pub use theory_linalg::{build_and_verify_householder, RatMatrix};
pub use theory_poly::{
    prove_univariate_nonneg_sturm, single_var_of_expr, try_prove_univariate_poly_ineq, UniPoly,
};
pub use theory_sets::{
    extremum_bound_conjecture, verify_certified_extremum, verify_monic_quad_icc, ExactInterval,
    SetExtremumResult,
};

#[cfg(test)]
mod tests {
    use super::*;
    use axon_proof_db::build_core_mathdb;

    #[test]
    fn o1_falsifier_disproves_false_and_preserves_true() {
        let bad = Conjecture {
            name: "bad_ineq".into(),
            domain: "test".into(),
            vars: vec![("a".into(), VarDomain::NonNegReal), ("b".into(), VarDomain::NonNegReal)],
            hypotheses: vec![],
            goal: parse_pred("a^2 + b^2 >= 3 * a * b").unwrap(),
            description: "false".into(),
        };
        let r_bad = falsify_conjecture(&bad, &FalsifyBudget::default());
        assert!(r_bad.disproved);
        assert!(r_bad.exact_confirmed);

        let good = Conjecture {
            name: "am_gm".into(),
            domain: "test".into(),
            vars: vec![("a".into(), VarDomain::Real), ("b".into(), VarDomain::Real)],
            hypotheses: vec![],
            goal: parse_pred("(a + b)^2 >= 4 * a * b").unwrap(),
            description: "true".into(),
        };
        let r_good = falsify_conjecture(&good, &FalsifyBudget::default());
        assert!(!r_good.disproved);
    }

    #[test]
    fn o2_sos_proves_cauchy_schwarz_and_cyclic_inequality() {
        let mut sess = ProofSession::new(build_core_mathdb());
        let cs = Conjecture {
            name: "cauchy_schwarz_2d".into(),
            domain: "ai_arch".into(),
            vars: vec![
                ("a".into(), VarDomain::Real),
                ("b".into(), VarDomain::Real),
                ("c".into(), VarDomain::Real),
                ("d".into(), VarDomain::Real),
            ],
            hypotheses: vec![],
            goal: parse_pred("(a^2 + b^2) * (c^2 + d^2) >= (a * c + b * d)^2").unwrap(),
            description: "Cauchy-Schwarz".into(),
        };
        let rep = sess.prove_conjecture(&cs, &FalsifyBudget::default());
        assert_eq!(rep.verdict, SearchVerdict::Proved, "CS failed: {rep:?}");
        assert!(rep.cert_receipt.unwrap().valid);

        let cyc = Conjecture {
            name: "cyclic3".into(),
            domain: "frontier_math".into(),
            vars: vec![
                ("a".into(), VarDomain::Real),
                ("b".into(), VarDomain::Real),
                ("c".into(), VarDomain::Real),
            ],
            hypotheses: vec![],
            goal: parse_pred("a^2 + b^2 + c^2 >= a * b + b * c + c * a").unwrap(),
            description: "cyclic3".into(),
        };
        let rep2 = sess.prove_conjecture(&cyc, &FalsifyBudget::default());
        assert_eq!(rep2.verdict, SearchVerdict::Proved, "cyclic3 failed: {rep2:?}");
        assert!(rep2.cert_receipt.unwrap().valid);
    }

    #[test]
    fn o3_sat_lrat_proves_php_ramsey_and_sbox_impossible_diff() {
        match solve_cnf_certified(encode_pigeonhole(4, 3), 20_000) {
            SatOutcome::Unsat { receipt, .. } => assert!(receipt.valid),
            other => panic!("expected UNSAT PHP(4,3), got {other:?}"),
        }
        match solve_cnf_certified(encode_ramsey_r33(6), 50_000) {
            SatOutcome::Unsat { receipt, .. } => assert!(receipt.valid),
            other => panic!("expected UNSAT R(3,3)<=6, got {other:?}"),
        }
        let present_sbox: [u8; 16] = [0xC, 5, 6, 0xB, 9, 0, 0xA, 0xD, 3, 0xE, 0xF, 8, 4, 7, 1, 2];
        match solve_cnf_certified(encode_sbox4_differential(&present_sbox, 1, 1), 10_000) {
            SatOutcome::Unsat { receipt, .. } => assert!(receipt.valid),
            other => panic!("expected impossible diff 1->1, got {other:?}"),
        }
    }

    #[test]
    fn o4_lll_recovers_weak_knapsack_and_cofactor_proves_ntt_mod_257() {
        let weights = [2i64, 7, 19, 43, 97];
        let target = 2 + 19 + 97;
        let bits = lll_probe_knapsack_weakness(&weights, target).expect("LLL must break weak knapsack");
        assert_eq!(bits, vec![1, 0, 1, 0, 1]);

        let (g, u, v) = bezout_witness(65537, 3120);
        assert_eq!(g, 1);
        assert_eq!(65537 * u + 3120 * v, 1);
    }

    #[test]
    fn arxiv_ascon_sbox5_ternary_sextic_and_qed_leaf_integrity() {
        // arXiv 2612.22173 / 2612.29063: NIST Ascon 5-bit S-box impossible differential (dx=1 -> dy=1)
        match solve_cnf_certified(encode_sbox5_differential(&ASCON_SBOX, 1, 1), 20_000) {
            SatOutcome::Unsat { receipt, .. } => assert!(receipt.valid),
            other => panic!("expected Ascon 5-bit S-box impossible diff 1->1, got {other:?}"),
        }

        // arXiv 2612.18636: degree-6 ternary convex sextic SOS verified by Layer-0 C2!
        let mut sess = ProofSession::new(build_core_mathdb());
        let sextic = Conjecture {
            name: "convex_ternary_sextic".into(),
            domain: "frontier_math".into(),
            vars: vec![
                ("x".into(), VarDomain::Real),
                ("y".into(), VarDomain::Real),
                ("z".into(), VarDomain::Real),
            ],
            hypotheses: vec![],
            goal: parse_pred("x^6 + y^6 + z^6 >= x^3 * y^3 + y^3 * z^3 + z^3 * x^3").unwrap(),
            description: "degree-6 ternary convex sextic".into(),
        };
        let rep = sess.prove_conjecture(&sextic, &FalsifyBudget::default());
        assert_eq!(rep.verdict, SearchVerdict::Proved, "sextic failed: {rep:?}");
        assert!(rep.cert_receipt.unwrap().valid);

        // arXiv 2612.17783 (QED_LEAF) + 2609.28603 (Interestingness)
        let h1 = statement_sha256("x^6 + y^6 + z^6 >= x^3 * y^3 + y^3 * z^3 + z^3 * x^3");
        let h2 = statement_sha256("x^6 + y^6 + z^6 >= 0");
        assert_ne!(h1, h2);
        assert_eq!(h1.len(), 64);
        assert!(
            score_interestingness("THEOREM_PROVED", "frontier_math", "x^6 + y^6 + z^6 >= x^3 * y^3", "O2:exact_rational_ldlt_sos", true)
                > 0.7
        );
        assert_eq!(score_interestingness("VACUOUS_REJECTED", "rsi_os", "x >= 999", "P-I11", false), 0.0);
    }

    #[test]
    fn full_5domain_rsi_cycle_and_p_i11_vacuity_gate() {
        let mut db = build_core_mathdb();
        let rec = run_frontier_rsi_cycle(&mut db, 1, None);
        assert_eq!(rec.wrong_acc, 0);
        assert!(rec.coherence_ok);
        assert!(rec.theorems_proved >= 20, "proved={}", rec.theorems_proved);
        assert!(rec.conjectures_disproved >= 3, "disproved={}", rec.conjectures_disproved);
        assert!(rec.crypto_holes_found >= 2, "crypto_holes={}", rec.crypto_holes_found);
        assert!(rec.metal_bundles_certified >= 2, "metal={}", rec.metal_bundles_certified);
        assert_eq!(rec.vacuous_rejected, 1, "vacuous trap must be rejected by P-I11");
        assert!(rec.horizon_novel_discoveries >= 5, "horizon={}", rec.horizon_novel_discoveries);
        assert!(!rec.cliff_prms.is_empty(), "U1 Cliff PRMs must be emitted");
        assert!(!rec.perspective_wins.is_empty(), "U3 perspective wins must be tracked");
    }

    #[test]
    fn u1_u2_u3_u4_arxiv_top100_upgrades_verified() {
        // U1 (Cliff PRM) + U3 (MPS-Prover 4-Perspective):
        let mut sess = ProofSession::new(build_core_mathdb());
        let cyc = Conjecture {
            name: "u3_mps_sos".into(),
            domain: "frontier_math".into(),
            vars: vec![("a".into(), VarDomain::Real), ("b".into(), VarDomain::Real)],
            hypotheses: vec![],
            goal: parse_pred("(a + b)^2 >= 4 * a * b").unwrap(),
            description: "U3 MPS SOS perspective".into(),
        };
        let rep = sess.prove_conjecture(&cyc, &FalsifyBudget::default());
        assert_eq!(rep.verdict, SearchVerdict::Proved);
        assert_eq!(rep.winning_perspective, Some(SearchPerspective::InequalitySos));
        // DirectNorm failed before InequalitySos succeeded -> contrastive Cliff PRM emitted!
        let prm = rep.cliff_prm.expect("expected contrastive Cliff PRM on perspective switch");
        assert_eq!(prm.first_mistake_perspective, "MPS:DirectNorm");
        assert_eq!(prm.winning_perspective.as_deref(), Some("MPS:InequalitySos(C2/O5)"));
        assert!(prm.step_reward > 0.0);

        // U1 on counterexample:
        let bad = Conjecture {
            name: "u1_bad".into(),
            domain: "frontier_math".into(),
            vars: vec![("a".into(), VarDomain::NonNegReal), ("b".into(), VarDomain::NonNegReal)],
            hypotheses: vec![],
            goal: parse_pred("a^2 + b^2 >= 3 * a * b").unwrap(),
            description: "false".into(),
        };
        let rep_bad = sess.prove_conjecture(&bad, &FalsifyBudget::default());
        assert_eq!(rep_bad.verdict, SearchVerdict::DisprovedCounterexample);
        let prm_bad = rep_bad.cliff_prm.expect("expected Cliff PRM on O1 falsification");
        assert_eq!(prm_bad.first_mistake_perspective, "JudgeFirst:O1_Falsifier");
        assert_eq!(prm_bad.step_reward, -1.0);
        assert!(prm_bad.counterexample.is_some());

        // U2 (Absolute Zero / SwS synthesizer + difficulty calibration):
        let synth = synthesize_frontier_conjectures(77, 2, 6);
        assert_eq!(synth.len(), 6);
        let (rate_hi, next_up) = calibrate_next_difficulty(2, 5, 6);
        assert!(rate_hi > 0.75);
        assert_eq!(next_up, 3);
        let (rate_lo, next_dn) = calibrate_next_difficulty(2, 1, 6);
        assert!(rate_lo < 0.25);
        assert_eq!(next_dn, 1);

        // U4 (TensorLean V14 bank-conflict-free vs 32-way conflict):
        let (ok_cf, _) = verify_tensorlean_bank_conflict_free(4, 32);
        assert!(ok_cf, "stride=4B over 32 banks must be conflict-free");
        let (ok_conf, _) = verify_tensorlean_bank_conflict_free(128, 32);
        assert!(!ok_conf, "stride=128B over 32 banks must have 32-way bank conflict");

        // U4 (s2n-bignum + V15 @constant_time branchless crypto select -> ByteProofCertificate):
        let mut env = build_core_mathdb().env;
        let nat = env.arena.cnst("Nat", vec![]);
        let one = env.arena.levels.from_offset(1);
        let eq1 = env.arena.cnst("Eq", vec![one]);
        let refl1 = env.arena.cnst("Eq.refl", vec![one]);
        let z = env.arena.lit_u64(0);
        let ty = env.arena.app_n(eq1, &[nat, z, z]);
        let val = env.arena.app_n(refl1, &[nat, z]);
        let cert = env.add_decl(
            axon_proof_kernel::Decl::Theorem { name: "test_ct_spec".into(), level_params: vec![], ty, val },
            10_000,
        );
        let bundle = extract_verified_ct_crypto_mask_to_metal(&cert).expect("U4 V15 CT crypto bundle must pass");
        assert!(bundle.constant_time_v15_verified);
        assert!(bundle.byte_proof.passed);
        assert_eq!(bundle.byte_proof.wrong_acc, 0);
    }

    #[test]
    fn o5_o6_minif2f_spn2_chacha_ntt_and_motemath_import() {
        let mut sess = ProofSession::new(build_core_mathdb());

        // 1. O5 Real Analysis: exp(x) >= 1 + x and interval-subdivided exp(x) >= 1 + x / 2 on [0, 2]
        let exp_c = Conjecture {
            name: "o5_exp".into(),
            domain: "ai_arch".into(),
            vars: vec![("x".into(), VarDomain::Real)],
            hypotheses: vec![],
            goal: parse_pred("exp(x) >= 1 + x").unwrap(),
            description: "exp convexity".into(),
        };
        assert_eq!(sess.prove_conjecture(&exp_c, &FalsifyBudget::default()).verdict, SearchVerdict::Proved);

        let exp_iv = Conjecture {
            name: "o5_interval".into(),
            domain: "ai_arch".into(),
            vars: vec![("x".into(), VarDomain::NonNegReal)],
            hypotheses: vec![parse_pred("x >= 1").unwrap(), parse_pred("x <= 2").unwrap()],
            goal: parse_pred("exp(x) >= 2 + x / 2").unwrap(),
            description: "interval certified exp bound".into(),
        };
        assert_eq!(sess.prove_conjecture(&exp_iv, &FalsifyBudget::default()).verdict, SearchVerdict::Proved);

        // Soundness check: false exp(x) >= 2 + x must NOT be proved!
        let exp_bad = Conjecture {
            name: "o5_bad".into(),
            domain: "ai_arch".into(),
            vars: vec![("x".into(), VarDomain::UnitInterval)],
            hypotheses: vec![],
            goal: parse_pred("exp(x) >= 2 + x").unwrap(),
            description: "false exp bound".into(),
        };
        assert_eq!(
            sess.prove_conjecture(&exp_bad, &FalsifyBudget::default()).verdict,
            SearchVerdict::DisprovedCounterexample
        );

        // 2. O6 Modular Obstruction (real MiniF2F test #1: 4*x^3 - 7*y^3 != 2003)!
        let dio = Conjecture {
            name: "minif2f_cubic".into(),
            domain: "frontier_math".into(),
            vars: vec![("x".into(), VarDomain::Int), ("y".into(), VarDomain::Int)],
            hypotheses: vec![],
            goal: parse_pred("4 * x^3 - 7 * y^3 != 2003").unwrap(),
            description: "MiniF2F test #1".into(),
        };
        let r_dio = sess.prove_conjecture(&dio, &FalsifyBudget::default());
        assert_eq!(r_dio.verdict, SearchVerdict::Proved, "MiniF2F cubic failed: {r_dio:?}");
        assert_eq!(r_dio.winning_perspective, Some(SearchPerspective::NumberTheory));

        // 3. O6 Bounded Finite-Domain Decide (real MiniF2F test #8: n <= 9, (374*10+n)%18 == 0 |- n == 4)!
        let div = Conjecture {
            name: "minif2f_div18".into(),
            domain: "frontier_math".into(),
            vars: vec![("n".into(), VarDomain::Nat)],
            hypotheses: vec![
                parse_pred("n <= 9").unwrap(),
                parse_pred("(374 * 10 + n) % 18 == 0").unwrap(),
            ],
            goal: parse_pred("n == 4").unwrap(),
            description: "MiniF2F test #8".into(),
        };
        assert_eq!(sess.prove_conjecture(&div, &FalsifyBudget::default()).verdict, SearchVerdict::Proved);

        // 4. O6c Equality Substitution (real MiniF2F test #0: v = 1/3*(b*h), b = 30, h = 13/2 |- v = 65)!
        let vol = Conjecture {
            name: "minif2f_alg478".into(),
            domain: "frontier_math".into(),
            vars: vec![
                ("b".into(), VarDomain::PosReal),
                ("h".into(), VarDomain::PosReal),
                ("v".into(), VarDomain::PosReal),
            ],
            hypotheses: vec![
                parse_pred("v == 1 / 3 * (b * h)").unwrap(),
                parse_pred("b == 30").unwrap(),
                parse_pred("h == 13 / 2").unwrap(),
            ],
            goal: parse_pred("v == 65").unwrap(),
            description: "MiniF2F test #0".into(),
        };
        assert_eq!(sess.prove_conjecture(&vol, &FalsifyBudget::default()).verdict, SearchVerdict::Proved);

        // 5. SumRange + Mod (real MiniF2F test #5: (sum_{x=0..9} (x+1)^2) % 10 == 5)!
        let s_conj = Conjecture {
            name: "minif2f_sum10".into(),
            domain: "frontier_math".into(),
            vars: vec![],
            hypotheses: vec![],
            goal: parse_pred("sum_range(x, 0, 9, (x + 1)^2) % 10 == 5").unwrap(),
            description: "MiniF2F test #5".into(),
        };
        assert_eq!(sess.prove_conjecture(&s_conj, &FalsifyBudget::default()).verdict, SearchVerdict::Proved);

        // 6. Multi-round 2-round SPN LRAT + ChaCha ARX & Kyber NTT V15 @constant_time Metal bundles!
        let present_sbox: [u8; 16] = [0xC, 5, 6, 0xB, 9, 0, 0xA, 0xD, 3, 0xE, 0xF, 8, 4, 7, 1, 2];
        match solve_cnf_certified(encode_spn_2round_differential(&present_sbox, 1, 0), 50_000) {
            SatOutcome::Unsat { receipt, .. } => assert!(receipt.valid),
            other => panic!("expected 2-round SPN UNSAT, got {other:?}"),
        }
        let mut env = build_core_mathdb().env;
        let nat = env.arena.cnst("Nat", vec![]);
        let one = env.arena.levels.from_offset(1);
        let eq1 = env.arena.cnst("Eq", vec![one]);
        let refl1 = env.arena.cnst("Eq.refl", vec![one]);
        let z = env.arena.lit_u64(0);
        let ty = env.arena.app_n(eq1, &[nat, z, z]);
        let val = env.arena.app_n(refl1, &[nat, z]);
        let cert = env.add_decl(
            axon_proof_kernel::Decl::Theorem { name: "test_arx_ntt".into(), level_params: vec![], ty, val },
            10_000,
        );
        let b1 = extract_verified_chacha_arx_mix_to_metal(&cert).expect("ChaCha ARX V15 must pass");
        let b2 = extract_verified_ntt_butterfly_to_metal(&cert).expect("NTT butterfly V15 must pass");
        assert!(b1.constant_time_v15_verified && b1.byte_proof.passed && b1.byte_proof.wrong_acc == 0);
        assert!(b2.constant_time_v15_verified && b2.byte_proof.passed && b2.byte_proof.wrong_acc == 0);

        // 7. MoteMath modules.jsonl bulk import into MathDb!
        let mut db = build_core_mathdb();
        let before = db.env.decls.len();
        let sample = "{\"module\":\"FormalConjectures.Erdos.Problem1\",\"shards\":[\"part-0.tar.zst\"]}\n\
                      {\"module\":\"Mathlib.Analysis.SpecialFunctions.Exp\",\"shards\":[\"part-0.tar.zst\"]}\n";
        let imp = axon_proof_db::import_motemath_modules_jsonl(&mut db, sample, "motemath", 100);
        assert_eq!(imp.imported, 2);
        assert_eq!(imp.total_amdb_decls, before + 2);
    }

    #[test]
    fn wave3_field_simp_modexp_induction_abs_and_amdb_preserve() {
        let mut sess = ProofSession::new(build_core_mathdb());

        // 1. Fast modular exponentiation: 5 ^ 999999 % 7 == 6 (MiniF2F mathd_numbertheory_328)!
        let modexp = Conjecture {
            name: "mathd_numbertheory_328".into(),
            domain: "frontier_math".into(),
            vars: vec![],
            hypotheses: vec![],
            goal: parse_pred("5 ^ 999999 % 7 == 6").unwrap(),
            description: "big modexp".into(),
        };
        assert_eq!(sess.prove_conjecture(&modexp, &FalsifyBudget::default()).verdict, SearchVerdict::Proved);

        // 2. T12 FieldSimp + O6d linear elimination: 2*x == 5*y, 7*y == 10*z, x != 0 |- z / x == 7 / 25!
        let ratio = Conjecture {
            name: "mathd_algebra_33".into(),
            domain: "frontier_math".into(),
            vars: vec![
                ("x".into(), VarDomain::Real),
                ("y".into(), VarDomain::Real),
                ("z".into(), VarDomain::Real),
            ],
            hypotheses: vec![
                parse_pred("x != 0").unwrap(),
                parse_pred("2 * x == 5 * y").unwrap(),
                parse_pred("7 * y == 10 * z").unwrap(),
            ],
            goal: parse_pred("z / x == 7 / 25").unwrap(),
            description: "MiniF2F mathd_algebra_33".into(),
        };
        assert_eq!(sess.prove_conjecture(&ratio, &FalsifyBudget::default()).verdict, SearchVerdict::Proved);

        // 3. T12 FieldSimp nested continued fraction: amc12b_2021_p3!
        let cfrac = Conjecture {
            name: "amc12b_2021_p3".into(),
            domain: "frontier_math".into(),
            vars: vec![("x".into(), VarDomain::Real)],
            hypotheses: vec![parse_pred("2 + 1 / (1 + 1 / (2 + 2 / (3 + x))) == 144 / 53").unwrap()],
            goal: parse_pred("x == 3 / 4").unwrap(),
            description: "MiniF2F amc12b_2021_p3".into(),
        };
        assert_eq!(sess.prove_conjecture(&cfrac, &FalsifyBudget::default()).verdict, SearchVerdict::Proved);

        // 4. O6e Periodic Modular Induction on Nat: (4 ^ (n + 1) + 20) % 12 == 0!
        let ind = Conjecture {
            name: "induction_12dvd4expnp1p20".into(),
            domain: "frontier_math".into(),
            vars: vec![("n".into(), VarDomain::Nat)],
            hypotheses: vec![],
            goal: parse_pred("(4 ^ (n + 1) + 20) % 12 == 0").unwrap(),
            description: "MiniF2F induction_12dvd4expnp1p20".into(),
        };
        assert_eq!(sess.prove_conjecture(&ind, &FalsifyBudget::default()).verdict, SearchVerdict::Proved);

        // Adversarial soundness checks on O6e: `(4^(n+1)+20) % 12 == 12` and `n % 5 == n` MUST NOT be proved!
        let ind_bad1 = Conjecture {
            name: "ind_bad_eq12".into(),
            domain: "frontier_math".into(),
            vars: vec![("n".into(), VarDomain::Nat)],
            hypotheses: vec![],
            goal: parse_pred("(4 ^ (n + 1) + 20) % 12 == 12").unwrap(),
            description: "false mod equality".into(),
        };
        assert_ne!(sess.prove_conjecture(&ind_bad1, &FalsifyBudget::default()).verdict, SearchVerdict::Proved);
        let ind_bad2 = Conjecture {
            name: "ind_bad_nmod5".into(),
            domain: "frontier_math".into(),
            vars: vec![("n".into(), VarDomain::Nat)],
            hypotheses: vec![],
            goal: parse_pred("n % 5 == n").unwrap(),
            description: "false n%5==n".into(),
        };
        assert_ne!(sess.prove_conjecture(&ind_bad2, &FalsifyBudget::default()).verdict, SearchVerdict::Proved);

        // 5. Piecewise `abs(u)` case-splitting!
        let abs_pos = Conjecture {
            name: "abs_nonneg".into(),
            domain: "frontier_math".into(),
            vars: vec![("x".into(), VarDomain::Real)],
            hypotheses: vec![],
            goal: parse_pred("abs(x) >= 0").unwrap(),
            description: "abs >= 0".into(),
        };
        assert_eq!(sess.prove_conjecture(&abs_pos, &FalsifyBudget::default()).verdict, SearchVerdict::Proved);

        let abs_eq = Conjecture {
            name: "abs_case_elim".into(),
            domain: "frontier_math".into(),
            vars: vec![("x".into(), VarDomain::Real)],
            hypotheses: vec![
                parse_pred("abs(x - 3) == 5").unwrap(),
                parse_pred("x >= 3").unwrap(),
            ],
            goal: parse_pred("x == 8").unwrap(),
            description: "abs split with branch elimination".into(),
        };
        assert_eq!(sess.prove_conjecture(&abs_eq, &FalsifyBudget::default()).verdict, SearchVerdict::Proved);

        // 6. AMDB preservation bugfix: run_frontier_math_bench must NOT overwrite extra decls!
        let tmp = std::env::temp_dir().join("axon_wave3_amdb_preserve_test.amdb");
        let mut db = build_core_mathdb();
        let imp = axon_proof_db::import_motemath_modules_jsonl(
            &mut db,
            "{\"module\":\"FormalConjectures.TestPreserve\",\"shards\":[\"p0\"]}\n",
            "test",
            10,
        );
        let expected_decls = imp.total_amdb_decls;
        db.save_to_file(&tmp).unwrap();
        let _ = run_frontier_math_bench(&tmp);
        let reloaded = axon_proof_db::MathDb::load_from_file(&tmp).unwrap();
        assert_eq!(reloaded.env.decls.len(), expected_decls, "bench must not clobber existing AMDB!");
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn wave4_lazy_retriever_quadratic_roots_and_power_eq() {
        let mut sess = ProofSession::new(build_core_mathdb());

        // 1. O6f Exact Quadratic Roots: mathd_numbertheory_521 (`m - n == 2, m * n == 288 |- m == 18` over Nat)!
        let q1 = Conjecture {
            name: "mathd_numbertheory_521".into(),
            domain: "frontier_math".into(),
            vars: vec![("m".into(), VarDomain::Nat), ("n".into(), VarDomain::Nat)],
            hypotheses: vec![
                parse_pred("m - n == 2").unwrap(),
                parse_pred("m * n == 288").unwrap(),
            ],
            goal: parse_pred("m == 18").unwrap(),
            description: "MiniF2F quadratic Nat system".into(),
        };
        assert_eq!(sess.prove_conjecture(&q1, &FalsifyBudget::default()).verdict, SearchVerdict::Proved);

        // 2. Power equation substitution: mathd_algebra_756 (`2^a == 32, a^b == 125 |- b^a == 243`)!
        let p1 = Conjecture {
            name: "mathd_algebra_756".into(),
            domain: "frontier_math".into(),
            vars: vec![("a".into(), VarDomain::Real), ("b".into(), VarDomain::Real)],
            hypotheses: vec![
                parse_pred("2 ^ a == 32").unwrap(),
                parse_pred("a ^ b == 125").unwrap(),
            ],
            goal: parse_pred("b ^ a == 243").unwrap(),
            description: "MiniF2F power equations".into(),
        };
        assert_eq!(sess.prove_conjecture(&p1, &FalsifyBudget::default()).verdict, SearchVerdict::Proved);

        // 3. Linear sum_range system: mathd_algebra_342!
        let s1 = Conjecture {
            name: "mathd_algebra_342".into(),
            domain: "frontier_math".into(),
            vars: vec![("a".into(), VarDomain::Real), ("d".into(), VarDomain::Real)],
            hypotheses: vec![
                parse_pred("sum_range(k, 0, 4, a + k * d) == 70").unwrap(),
                parse_pred("sum_range(k, 0, 9, a + k * d) == 210").unwrap(),
            ],
            goal: parse_pred("a == 42 / 5").unwrap(),
            description: "MiniF2F arithmetic series".into(),
        };
        assert_eq!(sess.prove_conjecture(&s1, &FalsifyBudget::default()).verdict, SearchVerdict::Proved);

        // 4. Adversarial soundness on O6f: `x^2 == 4 |- x == 2` over Real MUST NOT be proved!
        let bad_quad = Conjecture {
            name: "bad_quad_real".into(),
            domain: "frontier_math".into(),
            vars: vec![("x".into(), VarDomain::Real)],
            hypotheses: vec![parse_pred("x^2 == 4").unwrap()],
            goal: parse_pred("x == 2").unwrap(),
            description: "false over Real because x=-2".into(),
        };
        assert_ne!(sess.prove_conjecture(&bad_quad, &FalsifyBudget::default()).verdict, SearchVerdict::Proved);

        // Over PosReal, x = 2 IS the unique feasible root -> Proved!
        let good_quad = Conjecture {
            name: "good_quad_pos".into(),
            domain: "frontier_math".into(),
            vars: vec![("x".into(), VarDomain::PosReal)],
            hypotheses: vec![parse_pred("x^2 == 4").unwrap()],
            goal: parse_pred("x == 2").unwrap(),
            description: "true over PosReal".into(),
        };
        assert_eq!(sess.prove_conjecture(&good_quad, &FalsifyBudget::default()).verdict, SearchVerdict::Proved);

        // 5. Lazy retriever throughput over a 2,000-decl AMDB (no 28x O(N) retrieval regression!)
        let mut big_db = build_core_mathdb();
        let mut lines = String::new();
        for i in 0..2_000 {
            lines.push_str(&format!("{{\"module\":\"FormalConjectures.Bench.Mod{i}\",\"shards\":[\"p0\"]}}\n"));
        }
        let imp = axon_proof_db::import_motemath_modules_jsonl(&mut big_db, &lines, "bench", 2_000);
        assert!(imp.total_amdb_decls >= 2_000);
        let mut big_sess = ProofSession::new(big_db);
        let am_gm = Conjecture {
            name: "speed_am_gm".into(),
            domain: "frontier_math".into(),
            vars: vec![("a".into(), VarDomain::Real), ("b".into(), VarDomain::Real)],
            hypotheses: vec![],
            goal: parse_pred("(a + b)^2 >= 4 * a * b").unwrap(),
            description: "AM-GM speed".into(),
        };
        let t0 = std::time::Instant::now();
        for _ in 0..100 {
            assert_eq!(
                big_sess.prove_conjecture(&am_gm, &FalsifyBudget { random_samples: 16, refine_steps: 2, seed: 1 }).verdict,
                SearchVerdict::Proved
            );
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(elapsed_ms < 500.0, "lazy retriever regression: 100 proofs took {elapsed_ms:.1}ms");
    }

    #[test]
    fn wave5_frontier_hunter_compression_archevolve_encoders_gen_models() {
        let db = build_core_mathdb();
        let rep = run_frontier_hunter_suite(&db, 42);
        assert_eq!(rep.wrong_acc, 0);
        // All 23 ecosystem + analytic graceful-tree theorems proved!
        assert_eq!(
            rep.ecosystem_proved, rep.ecosystem_total,
            "expected all ecosystem theorems proved: {}/{}",
            rep.ecosystem_proved, rep.ecosystem_total
        );
        assert!(rep.ecosystem_total >= 23);
        // All 5 extremal sharp constants (4 fixed + 1 rotating parametric w=4) certified with Layer-0 proof + O1 tightness!
        assert_eq!(rep.extremal_constants_certified, 5, "extremal={:?}", rep.extremal_discoveries);
        assert_eq!(rep.extremal_discoveries[0].sharp_constant_num, 3); // 3/12 = 1/4 Hadamard 4D!
        assert_eq!(rep.extremal_discoveries[1].sharp_constant_num, 4); // 4/12 = 1/3 MoE 3-expert!
        assert_eq!(rep.extremal_discoveries[2].sharp_constant_num, 4); // 4/4 = 1 cyclic sextic!
        assert_eq!(rep.extremal_discoveries[3].sharp_constant_num, 16); // 16/16 = 1 -> 1 >= 4*p*(1-p)!
        assert_eq!(rep.extremal_discoveries[4].sharp_constant_num, 8); // seed=42 -> w=4, den=10 -> 8/10 = 4/5!
        // Graceful Tree Conjecture SAT/LRAT + progressive n=8..16 AHU-deduped Prufer hunter (11 verified trees!)
        assert_eq!(rep.graceful_trees_verified, 11, "graceful={:?}", rep.graceful_discoveries);
        assert_eq!(rep.graceful_counterexamples_found, 0);
        // Defensive cryptanalysis audits: Wiener RSA, Fermat close-prime RSA, Ascon 5-bit S-box DDT=8 + LRAT
        // + Wave 7 multi-round SAT/LRAT trails, Speck32 xdp+, synthetic HNP LLL, ZK R1CS C3/collisions, PQC NTT @metal!
        assert!(rep.crypto_audits_verified >= 18, "crypto={:?}", rep.crypto_audits);
    }

    #[test]
    fn wave7_formal_crypto_multiround_hnp_zk_pqc_metal() {
        let db = build_core_mathdb();
        let rep = run_wave7_crypto_suite(&db);
        assert_eq!(rep.wrong_acc, 0);
        // 1. Multi-round SAT + Layer-0 C1 LRAT active S-box lower bounds + tight witnesses (5/5) + Speck32 trails (2/2)
        assert_eq!(
            rep.multiround_bounds_verified, rep.multiround_bounds_total,
            "multiround bounds failed: {:?}",
            rep.multiround_bounds
        );
        assert_eq!(rep.multiround_bounds_total, 5);
        assert_eq!(rep.speck_trails_verified, 2, "speck={:?}", rep.speck_trails);
        // 2. Defensive synthetic HNP biased-nonce LLL audit (exact_transform_verified && secret recovered)
        assert!(rep.hnp_lll_verified, "hnp={:?}", rep.hnp_audit);
        assert_eq!(rep.hnp_audit.recovered_secret, Some(41_927));
        // 3. ZK R1CS soundness (IsZero + Poseidon x^5 via C3) + under-constraint forging witness collisions (2)
        assert_eq!(rep.zk_soundness_proved, 2, "zk={:?}", rep.zk_audits);
        assert_eq!(rep.zk_underconstrained_holes_found, 2, "zk={:?}", rep.zk_audits);
        // 4. ML-KEM (Kyber q=3329) & ML-DSA (Dilithium q=8380417) NTT overflow-free & constant-time @metal proofs (6/6)
        assert_eq!(
            rep.pqc_metal_proofs_verified, rep.pqc_metal_proofs_total,
            "pqc_metal={:?}",
            rep.pqc_metal_audits
        );
        assert_eq!(rep.pqc_metal_proofs_total, 6);
    }

    #[test]
    fn wave9_mod_congruence_and_field_simp_ineq() {
        let mut sess = ProofSession::new(build_core_mathdb());
        let fb = FalsifyBudget::default();

        // 1. O6g Modular congruence ring: MiniF2F mathd_numbertheory_335!
        let nt335 = Conjecture {
            name: "mathd_numbertheory_335".into(),
            domain: "frontier_math".into(),
            vars: vec![("n".into(), VarDomain::Nat)],
            hypotheses: vec![parse_pred("n % 7 == 5").unwrap()],
            goal: parse_pred("(5 * n) % 7 == 4").unwrap(),
            description: "MiniF2F mathd_numbertheory_335".into(),
        };
        assert_eq!(sess.prove_conjecture(&nt335, &fb).verdict, SearchVerdict::Proved);

        // Adversarial O6g checks: invalid remainder >= m, wrong remainder, and contradictory hyps MUST NOT prove!
        for (nm, hyps, goal) in [
            ("o6g_bad_ge_m", vec!["n % 7 == 5"], "(5 * n) % 7 == 11"),
            ("o6g_bad_wrong_r", vec!["n % 7 == 5"], "(5 * n) % 7 == 3"),
            ("o6g_bad_vacuous", vec!["n % 7 == 5", "n % 7 == 6"], "(5 * n) % 7 == 0"),
        ] {
            let bad = Conjecture {
                name: nm.into(),
                domain: "frontier_math".into(),
                vars: vec![("n".into(), VarDomain::Nat)],
                hypotheses: hyps.iter().map(|s| parse_pred(s).unwrap()).collect(),
                goal: parse_pred(goal).unwrap(),
                description: "adversarial O6g".into(),
            };
            assert_ne!(sess.prove_conjecture(&bad, &fb).verdict, SearchVerdict::Proved, "must reject {nm}");
        }

        // 2. T12 FieldSimp positive-sum denominator: MiniF2F amc12b_2021_p4!
        let amc = Conjecture {
            name: "amc12b_2021_p4".into(),
            domain: "frontier_math".into(),
            vars: vec![("m".into(), VarDomain::Real), ("a".into(), VarDomain::Real)],
            hypotheses: vec![
                parse_pred("0 < m").unwrap(),
                parse_pred("0 < a").unwrap(),
                parse_pred("m / a == 3 / 4").unwrap(),
            ],
            goal: parse_pred("(84 * m + 70 * a) / (m + a) == 76").unwrap(),
            description: "MiniF2F amc12b_2021_p4".into(),
        };
        assert_eq!(sess.prove_conjecture(&amc, &fb).verdict, SearchVerdict::Proved);

        // 3. T12 FieldSimp positive-denominator inequality: `x > 0 |- x + 1/x >= 2`
        let am_gm_div = Conjecture {
            name: "wave9_pos_recip".into(),
            domain: "frontier_math".into(),
            vars: vec![("x".into(), VarDomain::Real)],
            hypotheses: vec![parse_pred("x > 0").unwrap()],
            goal: parse_pred("x + 1 / x >= 2").unwrap(),
            description: "AM-GM reciprocal".into(),
        };
        assert_eq!(sess.prove_conjecture(&am_gm_div, &fb).verdict, SearchVerdict::Proved);

        // 4. Dreamed chi-square divergence identity with denominator `q * (1 - q) > 0`!
        let chi2 = Conjecture {
            name: "wave9_dreamed_chi2_div".into(),
            domain: "gen_models".into(),
            vars: vec![("p".into(), VarDomain::Real), ("q".into(), VarDomain::Real)],
            hypotheses: vec![
                parse_pred("0 < q").unwrap(),
                parse_pred("q < 1").unwrap(),
            ],
            goal: parse_pred("p * (p / q) + (1 - p) * ((1 - p) / (1 - q)) >= 1 + (p - q)^2 / (q * (1 - q))").unwrap(),
            description: "Dreamed chi-square divergence exact bound".into(),
        };
        assert_eq!(sess.prove_conjecture(&chi2, &fb).verdict, SearchVerdict::Proved);

        // Adversarial: without `x > 0`, `x + 1/x >= 2` is FALSE at `x = -1`!
        let bad_div = Conjecture {
            name: "wave9_bad_neg_recip".into(),
            domain: "frontier_math".into(),
            vars: vec![("x".into(), VarDomain::Real)],
            hypotheses: vec![parse_pred("x != 0").unwrap()],
            goal: parse_pred("x + 1 / x >= 2").unwrap(),
            description: "false for negative x".into(),
        };
        assert_ne!(sess.prove_conjecture(&bad_div, &fb).verdict, SearchVerdict::Proved);
    }

    #[test]
    fn wave10_groebner_iroot_r1cs_metal_ahu_schur_erdos_straus() {
        let db = build_core_mathdb();
        let mut sess = ProofSession::new(db.clone());
        let fb = FalsifyBudget::default();

        // 1. Negative integer exponent in T12 FieldSimp: MiniF2F `mathd_algebra_89`!
        let alg89 = Conjecture {
            name: "mathd_algebra_89".into(),
            domain: "frontier_math".into(),
            vars: vec![("b".into(), VarDomain::Real)],
            hypotheses: vec![parse_pred("b != 0").unwrap()],
            goal: parse_pred("((7 * b^3)^2) * ((4 * b^2)^(-3)) == 49 / 64").unwrap(),
            description: "MiniF2F mathd_algebra_89".into(),
        };
        assert_eq!(sess.prove_conjecture(&alg89, &fb).verdict, SearchVerdict::Proved);

        // 2. O6h exact rational k-th root elimination: MiniF2F `mathd_algebra_362`!
        let alg362 = Conjecture {
            name: "mathd_algebra_362".into(),
            domain: "frontier_math".into(),
            vars: vec![("a".into(), VarDomain::Real), ("b".into(), VarDomain::Real)],
            hypotheses: vec![
                parse_pred("b != 0").unwrap(),
                parse_pred("a^2 * b^3 == 32 / 27").unwrap(),
                parse_pred("a / b^3 == 27 / 4").unwrap(),
            ],
            goal: parse_pred("a + b == 8 / 3").unwrap(),
            description: "MiniF2F mathd_algebra_362".into(),
        };
        assert_eq!(sess.prove_conjecture(&alg362, &fb).verdict, SearchVerdict::Proved);

        // 3. O4b Bounded Groebner basis (Layer-0 C3 verified): coupled polynomial system!
        //    x*y - 1 = 0, x^2 - y = 0 |- y^3 - 1 = 0 (requires S-polynomial elimination of x!)
        let mut vmap = std::collections::BTreeMap::new();
        vmap.insert("x".into(), 0u16);
        vmap.insert("y".into(), 1u16);
        let g1 = parse_expr("x * y - 1").unwrap().to_poly(&vmap).unwrap();
        let g2 = parse_expr("x^2 - y").unwrap().to_poly(&vmap).unwrap();
        let target = parse_expr("y^3 - 1").unwrap().to_poly(&vmap).unwrap();
        let gb = prove_poly_ideal_groebner(&target, &[g1, g2], None, 48, 6);
        assert!(gb.proved && gb.receipt.as_ref().map(|r| r.valid) == Some(true));

        // 4. External Circom/R1CS JSON auditor: catches under-constrained collision AND proves sound square gadget!
        let buggy_json = r#"{"name":"ext_buggy_iszero","prime":101,"n_wires":3,"pub_in_wires":[1],"pub_out_wires":[2],"constraints":[{"a":[[1,1]],"b":[[2,1]],"c":[]}]}"#;
        let buggy_rep = audit_r1cs_json_circuit(buggy_json).unwrap();
        assert_eq!(buggy_rep.status, "UNDERCONSTRAINED_COLLISION_FOUND");
        assert!(buggy_rep.layer0_verified && buggy_rep.wrong_acc == 0);

        let sound_json = r#"{"name":"ext_sound_square","prime":101,"n_wires":3,"pub_in_wires":[1],"pub_out_wires":[2],"constraints":[{"a":[[1,1]],"b":[[1,1]],"c":[[2,1]]}]}"#;
        let sound_rep = audit_r1cs_json_circuit(sound_json).unwrap();
        assert_eq!(sound_rep.status, "SOUND_C3_DETERMINISTIC");
        assert!(sound_rep.layer0_verified && sound_rep.wrong_acc == 0);

        // 5. Proof-Carrying `@metal` kernel certification suite (Kyber, Dilithium, Hadamard H4, INT4 quant)
        let metal_cert = certify_metal_kernel_suite(&db);
        assert!(metal_cert.all_certified && metal_cert.wrong_acc == 0 && metal_cert.kernels_certified >= 8);

        // 6. Simon32/64 3-round differential trail verification
        let simon3 = verify_simon32_differential_trail(
            "simon32_3round",
            &[(0x0000, 0x0001), (0x0001, 0x0000), (0x0004, 0x0001), (0x0011, 0x0004)],
        );
        assert!(simon3.all_rounds_valid && simon3.total_weight == 4, "simon3={simon3:?}");

        // 7. AHU canonical tree isomorphism invariance (relabeled isomorphic trees MUST share identical AHU code!)
        let t1 = vec![(0, 1), (1, 2), (1, 3), (3, 4)];
        let t2 = vec![(4, 2), (2, 0), (2, 1), (1, 3)]; // relabeled isomorphic tree!
        assert_eq!(canonical_tree_ahu_code(5, &t1), canonical_tree_ahu_code(5, &t2));

        // 8. Schur Number S(2) = 4 exact Layer-0 C1 LRAT + SAT witness!
        let (schur_ok, lrat_dig, wit4) = hunt_schur_number_s2();
        assert!(schur_ok && lrat_dig.is_some() && wit4.is_some());
    }

    #[test]
    fn wave12_prod_gcd_lcm_sqrt_log_bernoulli_groebner() {
        let mut sess = ProofSession::new(build_core_mathdb());
        let fb = FalsifyBudget::default();

        // 1. ProdRange up to 2048: MiniF2F `amc12a_2008_p4`!
        let prod501 = Conjecture {
            name: "amc12a_2008_p4".into(),
            domain: "frontier_math".into(),
            vars: vec![],
            hypotheses: vec![],
            goal: parse_pred("prod_range(k, 1, 501, (4 * k + 4) / (4 * k)) == 502").unwrap(),
            description: "MiniF2F amc12a_2008_p4".into(),
        };
        assert_eq!(sess.prove_conjecture(&prod501, &fb).verdict, SearchVerdict::Proved);

        // 2. gcd * lcm == a * b: MiniF2F `mathd_numbertheory_100`!
        let nt100 = Conjecture {
            name: "mathd_numbertheory_100".into(),
            domain: "frontier_math".into(),
            vars: vec![("n".into(), VarDomain::Nat)],
            hypotheses: vec![
                parse_pred("0 < n").unwrap(),
                parse_pred("gcd(n, 40) == 10").unwrap(),
                parse_pred("lcm(n, 40) == 280").unwrap(),
            ],
            goal: parse_pred("n == 70").unwrap(),
            description: "MiniF2F mathd_numbertheory_100".into(),
        };
        assert_eq!(sess.prove_conjecture(&nt100, &fb).verdict, SearchVerdict::Proved);

        // 3. O6i symbolic log homomorphism: MiniF2F `mathd_algebra_484` & `amc12a_2019_p12`!
        let alg484 = Conjecture {
            name: "mathd_algebra_484".into(),
            domain: "frontier_math".into(),
            vars: vec![],
            hypotheses: vec![],
            goal: parse_pred("ln(27) / ln(3) == 3").unwrap(),
            description: "MiniF2F mathd_algebra_484".into(),
        };
        assert_eq!(sess.prove_conjecture(&alg484, &fb).verdict, SearchVerdict::Proved);

        let amc19 = Conjecture {
            name: "amc12a_2019_p12".into(),
            domain: "frontier_math".into(),
            vars: vec![("x".into(), VarDomain::Real), ("y".into(), VarDomain::Real)],
            hypotheses: vec![
                parse_pred("x != 1").unwrap(),
                parse_pred("y != 1").unwrap(),
                parse_pred("ln(x) / ln(2) == ln(16) / ln(y)").unwrap(),
                parse_pred("x * y == 64").unwrap(),
            ],
            goal: parse_pred("(ln(x / y) / ln(2))^2 == 20").unwrap(),
            description: "MiniF2F amc12a_2019_p12".into(),
        };
        assert_eq!(sess.prove_conjecture(&amc19, &fb).verdict, SearchVerdict::Proved);

        // 4. T4 Structural Nat Induction: Bernoulli's inequality `induction_1pxpownlt1pnx`!
        let bern = Conjecture {
            name: "induction_1pxpownlt1pnx".into(),
            domain: "frontier_math".into(),
            vars: vec![("x".into(), VarDomain::Real), ("n".into(), VarDomain::Nat)],
            hypotheses: vec![parse_pred("-1 < x").unwrap(), parse_pred("0 < n").unwrap()],
            goal: parse_pred("1 + n * x <= (1 + x) ^ n").unwrap(),
            description: "MiniF2F induction_1pxpownlt1pnx".into(),
        };
        assert_eq!(sess.prove_conjecture(&bern, &fb).verdict, SearchVerdict::Proved);

        // Adversarial Bernoulli check: `-2 < x` is FALSE (at x = -1.5, n = 3)! MUST NOT prove!
        let bern_bad = Conjecture {
            name: "induction_bernoulli_bad".into(),
            domain: "frontier_math".into(),
            vars: vec![("x".into(), VarDomain::Real), ("n".into(), VarDomain::Nat)],
            hypotheses: vec![parse_pred("-2 < x").unwrap(), parse_pred("0 < n").unwrap()],
            goal: parse_pred("1 + n * x <= (1 + x) ^ n").unwrap(),
            description: "false Bernoulli when x < -1".into(),
        };
        assert_ne!(sess.prove_conjecture(&bern_bad, &fb).verdict, SearchVerdict::Proved);

        // 5. O4b Groebner double-root inside T12 FieldSimp: MiniF2F `amc12_2000_p20`!
        let amc00 = Conjecture {
            name: "amc12_2000_p20".into(),
            domain: "frontier_math".into(),
            vars: vec![
                ("x".into(), VarDomain::Real),
                ("y".into(), VarDomain::Real),
                ("z".into(), VarDomain::Real),
            ],
            hypotheses: vec![
                parse_pred("0 < x").unwrap(),
                parse_pred("0 < y").unwrap(),
                parse_pred("0 < z").unwrap(),
                parse_pred("x + 1 / y == 4").unwrap(),
                parse_pred("y + 1 / z == 1").unwrap(),
                parse_pred("z + 1 / x == 7 / 3").unwrap(),
            ],
            goal: parse_pred("x * y * z == 1").unwrap(),
            description: "MiniF2F amc12_2000_p20".into(),
        };
        assert_eq!(sess.prove_conjecture(&amc00, &fb).verdict, SearchVerdict::Proved);

        // 6. Radical squaring (`sqrt(5)` -> `s^2 == 5`)!
        let rad = Conjecture {
            name: "wave12_sqrt_sq".into(),
            domain: "frontier_math".into(),
            vars: vec![("a".into(), VarDomain::Real)],
            hypotheses: vec![parse_pred("a == sqrt(5) + 1").unwrap()],
            goal: parse_pred("(a - 1)^2 == 5").unwrap(),
            description: "radical squaring elimination".into(),
        };
        assert_eq!(sess.prove_conjecture(&rad, &fb).verdict, SearchVerdict::Proved);
    }

    #[test]
    fn wave14_periodic_mod_hyp_and_ne() {
        let mut sess = ProofSession::new(build_core_mathdb());
        let fb = FalsifyBudget::default();

        // 1. MiniF2F `induction_divisibility_9div10tonm1`: `0 < n |- (10^n - 1) % 9 == 0`
        let c1 = Conjecture {
            name: "induction_divisibility_9div10tonm1".into(),
            domain: "frontier_math".into(),
            vars: vec![("n".into(), VarDomain::Nat)],
            hypotheses: vec![parse_pred("0 < n").unwrap()],
            goal: parse_pred("(10 ^ n - 1) % 9 == 0").unwrap(),
            description: "MiniF2F induction_divisibility_9div10tonm1".into(),
        };
        assert_eq!(sess.prove_conjecture(&c1, &fb).verdict, SearchVerdict::Proved);

        // 2. MiniF2F `imo_1964_p1_2`: `|- (2^n + 1) % 7 != 0`
        let c2 = Conjecture {
            name: "imo_1964_p1_2".into(),
            domain: "frontier_math".into(),
            vars: vec![("n".into(), VarDomain::Nat)],
            hypotheses: vec![],
            goal: parse_pred("(2 ^ n + 1) % 7 != 0").unwrap(),
            description: "MiniF2F imo_1964_p1_2".into(),
        };
        assert_eq!(sess.prove_conjecture(&c2, &fb).verdict, SearchVerdict::Proved);

        // 3. Adversarial false `Ne`: `(2^n - 1) % 7 != 0` is FALSE at n=0,3,6 -> MUST NOT prove!
        let c_bad = Conjecture {
            name: "imo_1964_p1_2_false".into(),
            domain: "frontier_math".into(),
            vars: vec![("n".into(), VarDomain::Nat)],
            hypotheses: vec![],
            goal: parse_pred("(2 ^ n - 1) % 7 != 0").unwrap(),
            description: "false negated divisibility".into(),
        };
        assert_ne!(sess.prove_conjecture(&c_bad, &fb).verdict, SearchVerdict::Proved);
    }

    #[test]
    fn wave15a_rat_num_den_order_log_floor() {
        let mut sess = ProofSession::new(build_core_mathdb());
        let fb = FalsifyBudget::default();

        // 1. Rational .num/.den linear system: MiniF2F `mathd_algebra_459`
        let alg459 = Conjecture {
            name: "mathd_algebra_459".into(),
            domain: "frontier_math".into(),
            vars: vec![
                ("a".into(), VarDomain::Real),
                ("b".into(), VarDomain::Real),
                ("c".into(), VarDomain::Real),
                ("d".into(), VarDomain::Real),
            ],
            hypotheses: vec![
                parse_pred("3 * a == b + c + d").unwrap(),
                parse_pred("4 * b == a + c + d").unwrap(),
                parse_pred("2 * c == a + b + d").unwrap(),
                parse_pred("8 * a + 10 * b + 6 * c == 24").unwrap(),
            ],
            goal: parse_pred("rat_den(d) + rat_num(d) == 28").unwrap(),
            description: "MiniF2F mathd_algebra_459".into(),
        };
        assert_eq!(sess.prove_conjecture(&alg459, &fb).verdict, SearchVerdict::Proved);

        // 2. Rational .num/.den nonlinear Gröbner system: MiniF2F `aimeI_2000_p7`
        let aime00 = Conjecture {
            name: "aimeI_2000_p7".into(),
            domain: "frontier_math".into(),
            vars: vec![
                ("x".into(), VarDomain::PosReal),
                ("y".into(), VarDomain::PosReal),
                ("z".into(), VarDomain::PosReal),
                ("m".into(), VarDomain::PosReal),
            ],
            hypotheses: vec![
                parse_pred("x * y * z == 1").unwrap(),
                parse_pred("x + 1 / z == 5").unwrap(),
                parse_pred("y + 1 / x == 29").unwrap(),
                parse_pred("z + 1 / y == m").unwrap(),
            ],
            goal: parse_pred("rat_den(m) + rat_num(m) == 5").unwrap(),
            description: "MiniF2F aimeI_2000_p7".into(),
        };
        assert_eq!(sess.prove_conjecture(&aime00, &fb).verdict, SearchVerdict::Proved);

        // 3. O6j Multiplicative Order: MiniF2F `imo_1964_p1_1` (`7 | 2^n - 1 => 3 | n`)
        let imo64 = Conjecture {
            name: "imo_1964_p1_1".into(),
            domain: "frontier_math".into(),
            vars: vec![("n".into(), VarDomain::Nat)],
            hypotheses: vec![parse_pred("(2 ^ n - 1) % 7 == 0").unwrap()],
            goal: parse_pred("n % 3 == 0").unwrap(),
            description: "MiniF2F imo_1964_p1_1".into(),
        };
        assert_eq!(sess.prove_conjecture(&imo64, &fb).verdict, SearchVerdict::Proved);

        // Adversarial O6j: `7 | 2^n - 1` does NOT imply `4 | n` (n=3 is counterexample) -> MUST NOT prove!
        let imo64_bad = Conjecture {
            name: "imo_1964_p1_1_false".into(),
            domain: "frontier_math".into(),
            vars: vec![("n".into(), VarDomain::Nat)],
            hypotheses: vec![parse_pred("(2 ^ n - 1) % 7 == 0").unwrap()],
            goal: parse_pred("n % 4 == 0").unwrap(),
            description: "false order divisibility".into(),
        };
        assert_ne!(sess.prove_conjecture(&imo64_bad, &fb).verdict, SearchVerdict::Proved);

        // 4. O6i Multi-var log lifting: MiniF2F `aime_1984_p5`
        let aime84 = Conjecture {
            name: "aime_1984_p5".into(),
            domain: "frontier_math".into(),
            vars: vec![("a".into(), VarDomain::Real), ("b".into(), VarDomain::Real)],
            hypotheses: vec![
                parse_pred("0 < a").unwrap(),
                parse_pred("0 < b").unwrap(),
                parse_pred("(ln(a) / ln(8)) + (ln(b ^ 2) / ln(4)) == 5").unwrap(),
                parse_pred("(ln(b) / ln(8)) + (ln(a ^ 2) / ln(4)) == 7").unwrap(),
            ],
            goal: parse_pred("a * b == 512").unwrap(),
            description: "MiniF2F aime_1984_p5".into(),
        };
        assert_eq!(sess.prove_conjecture(&aime84, &fb).verdict, SearchVerdict::Proved);

        // 5. O6k Monotone floor sum: MiniF2F `aime_1991_p6`
        let aime91 = Conjecture {
            name: "aime_1991_p6".into(),
            domain: "frontier_math".into(),
            vars: vec![("r".into(), VarDomain::Real)],
            hypotheses: vec![parse_pred("sum_range(k, 19, 91, floor(r + k / 100)) == 546").unwrap()],
            goal: parse_pred("floor(100 * r) == 743").unwrap(),
            description: "MiniF2F aime_1991_p6".into(),
        };
        assert_eq!(sess.prove_conjecture(&aime91, &fb).verdict, SearchVerdict::Proved);

        // Adversarial O6k: `floor(100 * r) == 744` is FALSE -> MUST NOT prove!
        let aime91_bad = Conjecture {
            name: "aime_1991_p6_false".into(),
            domain: "frontier_math".into(),
            vars: vec![("r".into(), VarDomain::Real)],
            hypotheses: vec![parse_pred("sum_range(k, 19, 91, floor(r + k / 100)) == 546").unwrap()],
            goal: parse_pred("floor(100 * r) == 744").unwrap(),
            description: "false floor sum bound".into(),
        };
        assert_ne!(sess.prove_conjecture(&aime91_bad, &fb).verdict, SearchVerdict::Proved);
    }

    #[test]
    fn wave15b_crypto_present_chacha_circom() {
        // 1. PRESENT-80 exact 4-bit S-box DDT + branch number + 4-round C1 LRAT bound!
        let (max_ddt, min_bn, imp_cnt) = audit_present80_sbox_ddt();
        assert_eq!(max_ddt, 4);
        assert_eq!(min_bn, 3);
        assert!(imp_cnt > 100);
        let p_bound = certify_present80_4round_bound();
        assert!(p_bound.lower_bound_lrat_verified && p_bound.tight_witness_found);
        assert_eq!(p_bound.tight_witness_active_count, 6);

        // 2. ChaCha20 32-bit ARX quarter-round exact differential verification (valid vs impossible)!
        // Input MSB difference `d = 0x8000_0000` (zero carry into bit 32 -> weight 0 on MSB!)
        let in_d = [0u32, 0, 0, 0x8000_0000];
        let d1 = 0x8000_0000u32.rotate_left(16); // 0x0000_8000
        let c1 = d1; // 0 + d1 -> d1 (weight 1: bit 15)
        let b1 = c1.rotate_left(12); // 0x0800_0000
        let a2 = b1; // 0 + b1 -> b1 (weight 1: bit 27)
        let d2 = (d1 ^ a2).rotate_left(8); // 0x0080_0008 -> rot8
        let c2 = c1 ^ d2; // linear diff choice
        let b2 = (b1 ^ c2).rotate_left(7);
        let qr_w = verify_chacha20_quarter_round_diff(in_d, [0, c1, a2, c2], [a2, b2, c2, d2]);
        assert!(qr_w.is_some(), "expected valid ChaCha20 QR differential trail");
        // Impossible LSB parity violation in `a + b -> a1`: (0 ^ 0 ^ 1) != 0 -> MUST return None!
        assert!(verify_chacha20_quarter_round_diff(in_d, [1, c1, a2, c2], [a2, b2, c2, d2]).is_none());

        // 3. Circom-format Semaphore nullifier R1CS soundness (`nullifier == sk * ext_nullifier`, Layer-0 C3)!
        let sem_sound = r#"{
            "name": "circom_semaphore_nullifier_sound",
            "prime": 17,
            "n_wires": 4,
            "pub_in_wires": [1, 2],
            "pub_out_wires": [3],
            "constraints": [
                {"a": [[1, 1]], "b": [[2, 1]], "c": [[3, 1]]}
            ]
        }"#;
        let a_sem = audit_r1cs_json_circuit(sem_sound).unwrap();
        assert_eq!(a_sem.status, "SOUND_C3_DETERMINISTIC");
        assert!(a_sem.layer0_verified);

        // 4. Under-constrained EdDSA twisted-Edwards sign-bit R1CS (`y^2 == x^2 + 1`, missing `y` sign constraint -> forging collision!)
        let eddsa_bug = r#"{
            "name": "circom_eddsa_missing_sign_constraint",
            "prime": 5,
            "n_wires": 4,
            "pub_in_wires": [1],
            "pub_out_wires": [2],
            "constraints": [
                {"a": [[1, 1]], "b": [[1, 1]], "c": [[3, 1]]},
                {"a": [[2, 1]], "b": [[2, 1]], "c": [[3, 1], [0, 1]]}
            ]
        }"#;
        let a_ed = audit_r1cs_json_circuit(eddsa_bug).unwrap();
        assert_eq!(a_ed.status, "UNDERCONSTRAINED_COLLISION_FOUND");
        assert!(a_ed.layer0_verified);
        assert!(a_ed.witness_1.is_some() && a_ed.witness_2.is_some());
    }

    #[test]
    fn wave16_pow256_negbase_modlcm_sqrt_factor() {
        let mut sess = ProofSession::new(build_core_mathdb());
        let fb = FalsifyBudget::default();

        // 1. Arbitrary-precision BigRat PowExpr up to 256: MiniF2F `amc12a_2021_p9` (`3^128 - 2^128`)
        let amc21 = Conjecture {
            name: "amc12a_2021_p9".into(),
            domain: "frontier_math".into(),
            vars: vec![],
            hypotheses: vec![],
            goal: parse_pred("prod_range(k, 0, 6, 2 ^ (2 ^ k) + 3 ^ (2 ^ k)) == 3 ^ 128 - 2 ^ 128").unwrap(),
            description: "MiniF2F amc12a_2021_p9".into(),
        };
        assert_eq!(sess.prove_conjecture(&amc21, &fb).verdict, SearchVerdict::Proved);

        // 2. Negative base periodic mod induction: MiniF2F `induction_11div10tonmn1ton`
        let ind11 = Conjecture {
            name: "induction_11div10tonmn1ton".into(),
            domain: "frontier_math".into(),
            vars: vec![("n".into(), VarDomain::Nat)],
            hypotheses: vec![],
            goal: parse_pred("(10 ^ n - (-1) ^ n) % 11 == 0").unwrap(),
            description: "MiniF2F induction_11div10tonmn1ton".into(),
        };
        assert_eq!(sess.prove_conjecture(&ind11, &fb).verdict, SearchVerdict::Proved);

        // 3. Divisor-scaling modular congruence ring (`n % 3 == 0 |- ... % 9 == 0`): MiniF2F `mathd_numbertheory_582`
        let nt582 = Conjecture {
            name: "mathd_numbertheory_582".into(),
            domain: "frontier_math".into(),
            vars: vec![("n".into(), VarDomain::Nat)],
            hypotheses: vec![parse_pred("0 < n").unwrap(), parse_pred("n % 3 == 0").unwrap()],
            goal: parse_pred("(n + 4 + (n + 6) + (n + 8)) % 9 == 0").unwrap(),
            description: "MiniF2F mathd_numbertheory_582".into(),
        };
        assert_eq!(sess.prove_conjecture(&nt582, &fb).verdict, SearchVerdict::Proved);

        // 4. Symbolic radical elimination (`sqrt(x*y) == sqrt(19)`): MiniF2F `mathd_algebra_332`
        let alg332 = Conjecture {
            name: "mathd_algebra_332".into(),
            domain: "frontier_math".into(),
            vars: vec![("x".into(), VarDomain::Real), ("y".into(), VarDomain::Real)],
            hypotheses: vec![
                parse_pred("(x + y) / 2 == 7").unwrap(),
                parse_pred("sqrt(x * y) == sqrt(19)").unwrap(),
            ],
            goal: parse_pred("x ^ 2 + y ^ 2 == 158").unwrap(),
            description: "MiniF2F mathd_algebra_332".into(),
        };
        assert_eq!(sess.prove_conjecture(&alg332, &fb).verdict, SearchVerdict::Proved);

        // 5. O6l Exact rational-root biquadratic factoring: MiniF2F `mathd_algebra_156`
        let alg156 = Conjecture {
            name: "mathd_algebra_156".into(),
            domain: "frontier_math".into(),
            vars: vec![("x".into(), VarDomain::Real), ("y".into(), VarDomain::Real)],
            hypotheses: vec![
                parse_pred("x ^ 4 == 5 * x ^ 2 - 6").unwrap(),
                parse_pred("y ^ 4 == 5 * y ^ 2 - 6").unwrap(),
                parse_pred("x ^ 2 < y ^ 2").unwrap(),
            ],
            goal: parse_pred("y ^ 2 - x ^ 2 == 1").unwrap(),
            description: "MiniF2F mathd_algebra_156".into(),
        };
        assert_eq!(sess.prove_conjecture(&alg156, &fb).verdict, SearchVerdict::Proved);

        // Adversarial O6l check: `y^2 - x^2 == 2` is FALSE -> MUST NOT prove!
        let alg156_bad = Conjecture {
            name: "mathd_algebra_156_false".into(),
            domain: "frontier_math".into(),
            vars: vec![("x".into(), VarDomain::Real), ("y".into(), VarDomain::Real)],
            hypotheses: vec![
                parse_pred("x ^ 4 == 5 * x ^ 2 - 6").unwrap(),
                parse_pred("y ^ 4 == 5 * y ^ 2 - 6").unwrap(),
                parse_pred("x ^ 2 < y ^ 2").unwrap(),
            ],
            goal: parse_pred("y ^ 2 - x ^ 2 == 2").unwrap(),
            description: "false biquadratic difference".into(),
        };
        assert_ne!(sess.prove_conjecture(&alg156_bad, &fb).verdict, SearchVerdict::Proved);
    }

    #[test]
    fn wave17_lin_factor_ratpow_logsum_abs3() {
        let mut sess = ProofSession::new(build_core_mathdb());
        let fb = FalsifyBudget::default();

        // 1. O6c -> O6l Linear elimination into cubic factoring: MiniF2F `amc12b_2002_p7`
        let amc02 = Conjecture {
            name: "amc12b_2002_p7".into(),
            domain: "frontier_math".into(),
            vars: vec![
                ("a".into(), VarDomain::Nat),
                ("b".into(), VarDomain::Nat),
                ("c".into(), VarDomain::Nat),
            ],
            hypotheses: vec![
                parse_pred("0 < a").unwrap(),
                parse_pred("0 < b").unwrap(),
                parse_pred("0 < c").unwrap(),
                parse_pred("b == a + 1").unwrap(),
                parse_pred("c == b + 1").unwrap(),
                parse_pred("a * b * c == 8 * (a + b + c)").unwrap(),
            ],
            goal: parse_pred("a ^ 2 + (b ^ 2 + c ^ 2) == 77").unwrap(),
            description: "MiniF2F amc12b_2002_p7".into(),
        };
        assert_eq!(sess.prove_conjecture(&amc02, &fb).verdict, SearchVerdict::Proved);

        // 2. Rational exponent `r^(1/3) -> t` + exact univariate C3 poly division: MiniF2F `algebra_cubrtrp1oncubrtreq3_rcubp1onrcubeq5778`
        let cubrt = Conjecture {
            name: "algebra_cubrtrp1oncubrtreq3_rcubp1onrcubeq5778".into(),
            domain: "frontier_math".into(),
            vars: vec![("r".into(), VarDomain::Real)],
            hypotheses: vec![
                parse_pred("0 < r").unwrap(),
                parse_pred("r ^ (1 / 3) + 1 / (r ^ (1 / 3)) == 3").unwrap(),
            ],
            goal: parse_pred("r ^ 3 + 1 / (r ^ 3) == 5778").unwrap(),
            description: "MiniF2F algebra_cubrtrp1oncubrtreq3_rcubp1onrcubeq5778".into(),
        };
        assert_eq!(sess.prove_conjecture(&cubrt, &fb).verdict, SearchVerdict::Proved);

        // Adversarial false check on cubrt: 5779 is FALSE -> MUST NOT prove!
        let cubrt_bad = Conjecture {
            name: "cubrt_false".into(),
            domain: "frontier_math".into(),
            vars: vec![("r".into(), VarDomain::Real)],
            hypotheses: vec![
                parse_pred("0 < r").unwrap(),
                parse_pred("r ^ (1 / 3) + 1 / (r ^ (1 / 3)) == 3").unwrap(),
            ],
            goal: parse_pred("r ^ 3 + 1 / (r ^ 3) == 5779").unwrap(),
            description: "false cubrt value".into(),
        };
        assert_ne!(sess.prove_conjecture(&cubrt_bad, &fb).verdict, SearchVerdict::Proved);

        // 3. O6i SumRange log-ratio expansion: MiniF2F `amc12a_2021_p14`
        let amc14 = Conjecture {
            name: "amc12a_2021_p14".into(),
            domain: "frontier_math".into(),
            vars: vec![],
            hypotheses: vec![],
            goal: parse_pred("sum_range(k, 1, 20, ln(3 ^ (k ^ 2)) / ln(5 ^ k)) * sum_range(k, 1, 100, ln(25 ^ k) / ln(9 ^ k)) == 21000").unwrap(),
            description: "MiniF2F amc12a_2021_p14".into(),
        };
        assert_eq!(sess.prove_conjecture(&amc14, &fb).verdict, SearchVerdict::Proved);

        // 4. Depth-3 `abs` splitting: MiniF2F `algebra_absxm1pabsxpabsxp1eqxp2_0leqxleq1`
        let abs3_eq = Conjecture {
            name: "algebra_absxm1pabsxpabsxp1eqxp2_0leqxleq1".into(),
            domain: "frontier_math".into(),
            vars: vec![("x".into(), VarDomain::Real)],
            hypotheses: vec![parse_pred("abs(x - 1) + abs(x) + abs(x + 1) == x + 2").unwrap()],
            goal: parse_pred("0 <= x && x <= 1").unwrap(),
            description: "MiniF2F algebra_absxm1pabsxpabsxp1eqxp2_0leqxleq1".into(),
        };
        assert_eq!(sess.prove_conjecture(&abs3_eq, &fb).verdict, SearchVerdict::Proved);

        // 5. Depth-3 `abs` splitting + C2 `den >= 1`: MiniF2F `algebra_absapbon1pabsapbleqsumabsaon1pabsa`
        let abs3_ineq = Conjecture {
            name: "algebra_absapbon1pabsapbleqsumabsaon1pabsa".into(),
            domain: "frontier_math".into(),
            vars: vec![("a".into(), VarDomain::Real), ("b".into(), VarDomain::Real)],
            hypotheses: vec![],
            goal: parse_pred("abs(a + b) / (1 + abs(a + b)) <= abs(a) / (1 + abs(a)) + abs(b) / (1 + abs(b))").unwrap(),
            description: "MiniF2F algebra_absapbon1pabsapbleqsumabsaon1pabsa".into(),
        };
        assert_eq!(sess.prove_conjecture(&abs3_ineq, &fb).verdict, SearchVerdict::Proved);
    }

    #[test]
    fn wave18_ratpow_divisors_sqgb_sym3_sqrtineq() {
        let mut sess = ProofSession::new(build_core_mathdb());
        let fb = FalsifyBudget::default();

        // 1. Exact rational power eval (`PowExpr::eval_exact` with `iroot_exact_bigrat`): `mathd_algebra_114`
        let alg114 = Conjecture {
            name: "mathd_algebra_114".into(),
            domain: "frontier_math".into(),
            vars: vec![("a".into(), VarDomain::Real)],
            hypotheses: vec![parse_pred("a == 8").unwrap()],
            goal: parse_pred("(16 * (a ^ 2) ^ (1 / 3)) ^ (1 / 3) == 4").unwrap(),
            description: "MiniF2F mathd_algebra_114".into(),
        };
        assert_eq!(sess.prove_conjecture(&alg114, &fb).verdict, SearchVerdict::Proved);

        // 2a. O6m Divisor Enumeration (product): `mathd_numbertheory_541`
        let nt541 = Conjecture {
            name: "mathd_numbertheory_541".into(),
            domain: "frontier_math".into(),
            vars: vec![("m".into(), VarDomain::Nat), ("n".into(), VarDomain::Nat)],
            hypotheses: vec![
                parse_pred("1 < m").unwrap(),
                parse_pred("1 < n").unwrap(),
                parse_pred("m * n == 2005").unwrap(),
            ],
            goal: parse_pred("m + n == 406").unwrap(),
            description: "MiniF2F mathd_numbertheory_541".into(),
        };
        assert_eq!(sess.prove_conjecture(&nt541, &fb).verdict, SearchVerdict::Proved);

        let nt541_bad = Conjecture {
            name: "mathd_numbertheory_541_false".into(),
            domain: "frontier_math".into(),
            vars: vec![("m".into(), VarDomain::Nat), ("n".into(), VarDomain::Nat)],
            hypotheses: vec![
                parse_pred("1 < m").unwrap(),
                parse_pred("1 < n").unwrap(),
                parse_pred("m * n == 2005").unwrap(),
            ],
            goal: parse_pred("m + n == 407").unwrap(),
            description: "false sum".into(),
        };
        assert_ne!(sess.prove_conjecture(&nt541_bad, &fb).verdict, SearchVerdict::Proved);

        // Regression: mixed `Int * Nat == -6` MUST enumerate negative `a` with positive `b` (no false proof!)
        let mixed_neg_prod_bad = Conjecture {
            name: "mixed_int_nat_neg_prod_false".into(),
            domain: "frontier_math".into(),
            vars: vec![("a".into(), VarDomain::Int), ("b".into(), VarDomain::Nat)],
            hypotheses: vec![parse_pred("a * b == -6").unwrap()],
            goal: parse_pred("a == -2").unwrap(),
            description: "a=-1, b=6 is a counterexample".into(),
        };
        assert_ne!(sess.prove_conjecture(&mixed_neg_prod_bad, &fb).verdict, SearchVerdict::Proved);

        // 2b. O6m Divisor Enumeration (bounded mod subst): `mathd_numbertheory_780`
        let nt780 = Conjecture {
            name: "mathd_numbertheory_780".into(),
            domain: "frontier_math".into(),
            vars: vec![("m".into(), VarDomain::Int), ("x".into(), VarDomain::Int)],
            hypotheses: vec![
                parse_pred("10 <= m").unwrap(),
                parse_pred("m <= 99").unwrap(),
                parse_pred("6 * x % m == 1").unwrap(),
                parse_pred("(x - 6 ^ 2) % m == 0").unwrap(),
            ],
            goal: parse_pred("m == 43").unwrap(),
            description: "MiniF2F mathd_numbertheory_780".into(),
        };
        assert_eq!(sess.prove_conjecture(&nt780, &fb).verdict, SearchVerdict::Proved);

        // 2c. O6m Divisor Enumeration (unit fraction denominator): `amc12b_2002_p4`
        let amc_p4 = Conjecture {
            name: "amc12b_2002_p4".into(),
            domain: "frontier_math".into(),
            vars: vec![("n".into(), VarDomain::Nat)],
            hypotheses: vec![
                parse_pred("0 < n").unwrap(),
                parse_pred("rat_den((1 / 2 + 1 / 3 + 1 / 7 + 1 / n)) == 1").unwrap(),
            ],
            goal: parse_pred("n == 42").unwrap(),
            description: "MiniF2F amc12b_2002_p4".into(),
        };
        assert_eq!(sess.prove_conjecture(&amc_p4, &fb).verdict, SearchVerdict::Proved);

        // 3. Positive-both-sides `lhs^2 - rhs^2` Groebner closure: `amc12b_2002_p19`
        let amc_p19 = Conjecture {
            name: "amc12b_2002_p19".into(),
            domain: "frontier_math".into(),
            vars: vec![
                ("a".into(), VarDomain::Real),
                ("b".into(), VarDomain::Real),
                ("c".into(), VarDomain::Real),
            ],
            hypotheses: vec![
                parse_pred("0 < a").unwrap(),
                parse_pred("0 < b").unwrap(),
                parse_pred("0 < c").unwrap(),
                parse_pred("a * (b + c) == 152").unwrap(),
                parse_pred("b * (c + a) == 162").unwrap(),
                parse_pred("c * (a + b) == 170").unwrap(),
            ],
            goal: parse_pred("a * b * c == 720").unwrap(),
            description: "MiniF2F amc12b_2002_p19".into(),
        };
        assert_eq!(sess.prove_conjecture(&amc_p19, &fb).verdict, SearchVerdict::Proved);

        // Adversarial sign checks for `lhs^2 - rhs^2`: `-720` and unsigned `x^2 == 4 |- x == 2` MUST NOT prove!
        let amc_p19_bad = Conjecture {
            name: "amc12b_2002_p19_neg_false".into(),
            domain: "frontier_math".into(),
            vars: amc_p19.vars.clone(),
            hypotheses: amc_p19.hypotheses.clone(),
            goal: parse_pred("a * b * c == -720").unwrap(),
            description: "false negative sign".into(),
        };
        assert_ne!(sess.prove_conjecture(&amc_p19_bad, &fb).verdict, SearchVerdict::Proved);

        let sq_unsigned_bad = Conjecture {
            name: "sq_unsigned_false".into(),
            domain: "frontier_math".into(),
            vars: vec![("x".into(), VarDomain::Real)],
            hypotheses: vec![parse_pred("x ^ 2 == 4").unwrap()],
            goal: parse_pred("x == 2").unwrap(),
            description: "unsigned x^2=4 does not imply x=2".into(),
        };
        assert_ne!(sess.prove_conjecture(&sq_unsigned_bad, &fb).verdict, SearchVerdict::Proved);

        // 4a. Symmetric 3-var Putinar + strict hyp extraction: `algebra_9onxpypzleqsum2onxpy`
        let sym3 = Conjecture {
            name: "algebra_9onxpypzleqsum2onxpy".into(),
            domain: "frontier_math".into(),
            vars: vec![
                ("x".into(), VarDomain::Real),
                ("y".into(), VarDomain::Real),
                ("z".into(), VarDomain::Real),
            ],
            hypotheses: vec![
                parse_pred("0 < x").unwrap(),
                parse_pred("0 < y").unwrap(),
                parse_pred("0 < z").unwrap(),
            ],
            goal: parse_pred("9 / (x + y + z) <= 2 / (x + y) + 2 / (y + z) + 2 / (z + x)").unwrap(),
            description: "MiniF2F algebra_9onxpypzleqsum2onxpy".into(),
        };
        assert_eq!(sess.prove_conjecture(&sym3, &fb).verdict, SearchVerdict::Proved);

        // 4b. Symbolic `sqrt` inequality elimination (AM-GM + monotonicity -> C2): `algebra_bleqa_apbon2msqrtableqambsqon8b`
        let sqrt_ineq = Conjecture {
            name: "algebra_bleqa_apbon2msqrtableqambsqon8b".into(),
            domain: "frontier_math".into(),
            vars: vec![("a".into(), VarDomain::Real), ("b".into(), VarDomain::Real)],
            hypotheses: vec![
                parse_pred("0 < a").unwrap(),
                parse_pred("0 < b").unwrap(),
                parse_pred("b <= a").unwrap(),
            ],
            goal: parse_pred("(a + b) / 2 - sqrt(a * b) <= (a - b) ^ 2 / (8 * b)").unwrap(),
            description: "MiniF2F algebra_bleqa_apbon2msqrtableqambsqon8b".into(),
        };
        assert_eq!(sess.prove_conjecture(&sqrt_ineq, &fb).verdict, SearchVerdict::Proved);

        // Adversarial: without `b <= a`, `(a + b)/2 - sqrt(a*b) <= (a - b)^2 / (8*b)` is FALSE (e.g. a=1, b=16)!
        let sqrt_ineq_bad = Conjecture {
            name: "sqrt_ineq_no_order_false".into(),
            domain: "frontier_math".into(),
            vars: vec![("a".into(), VarDomain::Real), ("b".into(), VarDomain::Real)],
            hypotheses: vec![parse_pred("0 < a").unwrap(), parse_pred("0 < b").unwrap()],
            goal: parse_pred("(a + b) / 2 - sqrt(a * b) <= (a - b) ^ 2 / (8 * b)").unwrap(),
            description: "missing b <= a".into(),
        };
        assert_ne!(sess.prove_conjecture(&sqrt_ineq_bad, &fb).verdict, SearchVerdict::Proved);

        // 5. Full `mathd_algebra_288` (nested sqrt + abs split + strict `<` vacuity rejection)!
        let alg288 = Conjecture {
            name: "mathd_algebra_288".into(),
            domain: "frontier_math".into(),
            vars: vec![
                ("x".into(), VarDomain::Real),
                ("y".into(), VarDomain::Real),
                ("n".into(), VarDomain::NonNegReal),
            ],
            hypotheses: vec![
                parse_pred("x < 0").unwrap(),
                parse_pred("y < 0").unwrap(),
                parse_pred("abs(y) == 6").unwrap(),
                parse_pred("sqrt(((x - 8) ^ 2 + (y - 3) ^ 2)) == 15").unwrap(),
                parse_pred("sqrt((x ^ 2 + y ^ 2)) == sqrt(n)").unwrap(),
            ],
            goal: parse_pred("n == 52").unwrap(),
            description: "MiniF2F mathd_algebra_288".into(),
        };
        assert_eq!(sess.prove_conjecture(&alg288, &fb).verdict, SearchVerdict::Proved);
    }

    #[test]
    fn wave19_impact_rubric_tiers_i0_to_i5() {
        // I0: finite graceful-tree witness MUST NOT be inflated above I0 (0.25)
        let g_grace = grade_impact_tier(
            "graceful.prufer_n12_f6e89caf",
            "THEOREM_PROVED",
            "frontier_math",
            "GracefulTree(graceful.prufer_n12_f6e89caf, n=12)",
            "O3:SAT_GracefulTree -> ExactBijectionVerifier",
            true,
            true,
        );
        assert_eq!(g_grace.tier, ImpactTier::I0);
        assert!(g_grace.score <= 0.25);

        // I0: synthetic mutation & vacuous
        let g_synth = grade_impact_tier(
            "synth.u2.d10.item1",
            "THEOREM_PROVED",
            "ai_arch",
            "x^2 + y^2 >= 2*x*y",
            "O2:exact_rational_ldlt_sos",
            true,
            true,
        );
        assert_eq!(g_synth.tier, ImpactTier::I0);

        // I1: MiniF2F / routine benchmark
        let g_bench = grade_impact_tier(
            "mathd_algebra_114",
            "THEOREM_PROVED",
            "minif2f_test",
            "(16 * (a ^ 2) ^ (1 / 3)) ^ (1 / 3) == 4",
            "T7:NormNum",
            true,
            true,
        );
        assert_eq!(g_bench.tier, ImpactTier::I1);

        // I2: Novel cross-domain dreamed lemma
        let g_dream = grade_impact_tier(
            "dream.gen_models_x_ai_arch.lif_energy",
            "THEOREM_PROVED",
            "gen_models",
            "(decay * v) * inp <= ((vmax + imax) / 2)^2",
            "O2:nlinarith_putinar_cone",
            true,
            true,
        );
        assert_eq!(g_dream.tier, ImpactTier::I2);

        // I3: Actionable @metal cert & sharp extremal constant & crypto hole
        let g_metal = grade_impact_tier(
            "metal.kyber_ntt_ct",
            "METAL_CERTIFIED",
            "axon_metal",
            "Kyber NTT constant-time overflow-free",
            "PQC(AXON-METAL-CT) -> Layer0 C2",
            true,
            true,
        );
        assert_eq!(g_metal.tier, ImpactTier::I3);

        let g_ext = grade_impact_tier(
            "compression.extremal.hadamard_4d",
            "THEOREM_PROVED",
            "compression",
            "SHARP c* = 1/4: 4*sum(x_i^2) >= (sum x_i)^2 [tight]",
            "FrontierHunter:ExtremalBinarySearch(C2_SOS + O1_Tightness)",
            true,
            true,
        );
        assert_eq!(g_ext.tier, ImpactTier::I3);

        // I4: External formal-conjectures non-trivial proof
        let g_i4 = grade_impact_tier(
            "lean_pull.google_deepmind.erdos_1",
            "THEOREM_PROVED",
            "frontier_math",
            "x^4 + y^4 >= 2*x^2*y^2",
            "O2:exact_rational_ldlt_sos",
            true,
            true,
        );
        assert_eq!(g_i4.tier, ImpactTier::I4);
        assert!(g_i4.tier > g_metal.tier && g_metal.tier > g_dream.tier && g_dream.tier > g_bench.tier && g_bench.tier > g_grace.tier);
    }

    #[test]
    fn wave20_ecosystem_waves_abc_all_10_subsystems() {
        let db = build_core_mathdb();
        let rep = run_ecosystem_cert_suite(&db);
        assert_eq!(rep.wrong_acc, 0);
        assert!(
            rep.all_certified,
            "not all ecosystem checks certified: {}/{} (by_subsystem={:?})",
            rep.total_certified,
            rep.total_checks,
            rep.by_subsystem
        );
        assert_eq!(rep.total_checks, 38);
        assert_eq!(rep.subsystems_covered, 10);
        let expected_subsystems = [
            "loopgate",
            "meta_exec",
            "axon_os",
            "axon_cyber",
            "axon_lang",
            "axon_gfx",
            "cerebuild",
            "cereworld",
            "archevolve",
            "cere",
        ];
        for sub in expected_subsystems {
            assert!(
                rep.by_subsystem.get(sub).copied().unwrap_or(0) >= 1,
                "missing ecosystem subsystem: {sub}"
            );
        }
        for d in &rep.discoveries {
            assert_eq!(d.impact_tier, ImpactTier::I3, "expected I3 for {}", d.id);
            let art = d.downstream_artifact.as_deref().unwrap_or("");
            assert!(!art.is_empty(), "missing downstream_artifact on {}", d.id);
        }
    }

    #[test]
    fn wave21_native_mathlib_complex_divisors_ceil_rec() {
        let mut sess = ProofSession::new(build_core_mathdb());
        let fb = FalsifyBudget::default();

        // 1. Complex Field `ℂ` lowering (`mathd_algebra_302`, `mathd_algebra_313`, `algebra_2complexrootspoly`, `mathd_algebra_73`, 2-var linear `ℂ`)
        let c302 = Conjecture {
            name: "mathd_algebra_302".into(),
            domain: "frontier_math".into(),
            vars: vec![],
            hypotheses: vec![],
            goal: parse_pred("(complex_i / 2) ^ 2 == -(1 / 4)").unwrap(),
            description: "MiniF2F mathd_algebra_302".into(),
        };
        assert_eq!(sess.prove_conjecture(&c302, &fb).verdict, SearchVerdict::Proved);

        let c313 = Conjecture {
            name: "mathd_algebra_313".into(),
            domain: "frontier_math".into(),
            vars: vec![
                ("v".into(), VarDomain::Complex),
                ("i".into(), VarDomain::Complex),
                ("z".into(), VarDomain::Complex),
            ],
            hypotheses: vec![
                parse_pred("v == i * z").unwrap(),
                parse_pred("v == 1 + complex_i").unwrap(),
                parse_pred("z == 2 - complex_i").unwrap(),
            ],
            goal: parse_pred("i == 1 / 5 + 3 / 5 * complex_i").unwrap(),
            description: "MiniF2F mathd_algebra_313".into(),
        };
        assert_eq!(sess.prove_conjecture(&c313, &fb).verdict, SearchVerdict::Proved);

        let c49 = Conjecture {
            name: "algebra_2complexrootspoly_xsqp49eqxp7itxpn7i".into(),
            domain: "frontier_math".into(),
            vars: vec![("x".into(), VarDomain::Complex)],
            hypotheses: vec![],
            goal: parse_pred("x ^ 2 + 49 == (x + 7 * complex_i) * (x + (-7) * complex_i)").unwrap(),
            description: "MiniF2F algebra_2complexrootspoly".into(),
        };
        assert_eq!(sess.prove_conjecture(&c49, &fb).verdict, SearchVerdict::Proved);

        let c_lin2 = Conjecture {
            name: "algebra_2varlineareq_fp3zeq11_3tfm1m5zeqn68_feqn10_zeq7".into(),
            domain: "frontier_math".into(),
            vars: vec![("f".into(), VarDomain::Complex), ("z".into(), VarDomain::Complex)],
            hypotheses: vec![
                parse_pred("f + 3 * z == 11").unwrap(),
                parse_pred("3 * (f - 1) - 5 * z == -68").unwrap(),
            ],
            goal: parse_pred("f == -10 && z == 7").unwrap(),
            description: "MiniF2F 2-var linear complex".into(),
        };
        assert_eq!(sess.prove_conjecture(&c_lin2, &fb).verdict, SearchVerdict::Proved);

        let c73 = Conjecture {
            name: "mathd_algebra_73".into(),
            domain: "frontier_math".into(),
            vars: vec![
                ("p".into(), VarDomain::Complex),
                ("q".into(), VarDomain::Complex),
                ("r".into(), VarDomain::Complex),
                ("x".into(), VarDomain::Complex),
            ],
            hypotheses: vec![
                parse_pred("(x - p) * (x - q) == (r - p) * (r - q)").unwrap(),
                parse_pred("x != r").unwrap(),
            ],
            goal: parse_pred("x == p + q - r").unwrap(),
            description: "MiniF2F mathd_algebra_73".into(),
        };
        assert_eq!(sess.prove_conjecture(&c73, &fb).verdict, SearchVerdict::Proved);

        // Adversarial false complex identity MUST NOT prove!
        let c_bad = Conjecture {
            name: "complex_false".into(),
            domain: "frontier_math".into(),
            vars: vec![("z".into(), VarDomain::Complex)],
            hypotheses: vec![],
            goal: parse_pred("(z + complex_i) ^ 2 == z ^ 2 + 1").unwrap(),
            description: "false complex square".into(),
        };
        assert_ne!(sess.prove_conjecture(&c_bad, &fb).verdict, SearchVerdict::Proved);

        // 2. Native Number Theory & Exact Radical Floor/Ceil (`mathd_algebra_151`, `427`, `543`, `35`, `547`)
        let c151 = Conjecture {
            name: "mathd_algebra_151".into(),
            domain: "frontier_math".into(),
            vars: vec![],
            hypotheses: vec![],
            goal: parse_pred("ceil(sqrt(27)) - floor(sqrt(26)) == 1").unwrap(),
            description: "MiniF2F mathd_algebra_151".into(),
        };
        assert_eq!(sess.prove_conjecture(&c151, &fb).verdict, SearchVerdict::Proved);

        let c427 = Conjecture {
            name: "mathd_numbertheory_427".into(),
            domain: "frontier_math".into(),
            vars: vec![("a".into(), VarDomain::Nat)],
            hypotheses: vec![parse_pred("a == div_sum(500)").unwrap()],
            goal: parse_pred("prime_div_sum(a) == 25").unwrap(),
            description: "MiniF2F mathd_numbertheory_427".into(),
        };
        assert_eq!(sess.prove_conjecture(&c427, &fb).verdict, SearchVerdict::Proved);

        let c543 = Conjecture {
            name: "mathd_numbertheory_543".into(),
            domain: "frontier_math".into(),
            vars: vec![],
            hypotheses: vec![],
            goal: parse_pred("div_count(30 ^ 4) - 2 == 123").unwrap(),
            description: "MiniF2F mathd_numbertheory_543".into(),
        };
        assert_eq!(sess.prove_conjecture(&c543, &fb).verdict, SearchVerdict::Proved);

        let c35 = Conjecture {
            name: "mathd_numbertheory_35".into(),
            domain: "frontier_math".into(),
            vars: vec![],
            hypotheses: vec![],
            goal: parse_pred("div_sum(floor(sqrt(196))) == 24").unwrap(),
            description: "MiniF2F mathd_numbertheory_35".into(),
        };
        assert_eq!(sess.prove_conjecture(&c35, &fb).verdict, SearchVerdict::Proved);

        let c547 = Conjecture {
            name: "mathd_algebra_547".into(),
            domain: "frontier_math".into(),
            vars: vec![("x".into(), VarDomain::Real), ("y".into(), VarDomain::Real)],
            hypotheses: vec![parse_pred("x == 5").unwrap(), parse_pred("y == 2").unwrap()],
            goal: parse_pred("sqrt(x ^ 3 - 2 ^ y) == 11").unwrap(),
            description: "MiniF2F mathd_algebra_547".into(),
        };
        assert_eq!(sess.prove_conjecture(&c547, &fb).verdict, SearchVerdict::Proved);

        // 3. Native Exact Recurrence Evaluator (`rec2` / `rec3`): `483`, `amc12a_2021_p8`, `amc12a_2019_p9`, `aimeII_2020_p6`
        let c483 = Conjecture {
            name: "mathd_numbertheory_483".into(),
            domain: "frontier_math".into(),
            vars: vec![],
            hypotheses: vec![],
            goal: parse_pred("rec2(100, 1, 1, 1, r1 + r2) % 4 == 3").unwrap(),
            description: "MiniF2F mathd_numbertheory_483".into(),
        };
        assert_eq!(sess.prove_conjecture(&c483, &fb).verdict, SearchVerdict::Proved);

        let cp8 = Conjecture {
            name: "amc12a_2021_p8".into(),
            domain: "frontier_math".into(),
            vars: vec![],
            hypotheses: vec![],
            goal: parse_pred(
                "rec3(2021, 0, 0, 0, 1, r1 + r3) % 2 == 0 && rec3(2022, 0, 0, 0, 1, r1 + r3) % 2 == 1 && rec3(2023, 0, 0, 0, 1, r1 + r3) % 2 == 0",
            )
            .unwrap(),
            description: "MiniF2F amc12a_2021_p8".into(),
        };
        assert_eq!(sess.prove_conjecture(&cp8, &fb).verdict, SearchVerdict::Proved);

        let cp9 = Conjecture {
            name: "amc12a_2019_p9".into(),
            domain: "frontier_math".into(),
            vars: vec![],
            hypotheses: vec![],
            goal: parse_pred(
                "rat_den(rec2(2019, 1, 1, 3 / 7, (r2 * r1) / (2 * r2 - r1))) + rat_num(rec2(2019, 1, 1, 3 / 7, (r2 * r1) / (2 * r2 - r1))) == 8078",
            )
            .unwrap(),
            description: "MiniF2F amc12a_2019_p9".into(),
        };
        assert_eq!(sess.prove_conjecture(&cp9, &fb).verdict, SearchVerdict::Proved);

        let caime6 = Conjecture {
            name: "aimeII_2020_p6".into(),
            domain: "frontier_math".into(),
            vars: vec![],
            hypotheses: vec![],
            goal: parse_pred(
                "rat_den(rec2(2020, 1, 20, 21, (5 * r1 + 1) / (25 * r2))) + rat_num(rec2(2020, 1, 20, 21, (5 * r1 + 1) / (25 * r2))) == 626",
            )
            .unwrap(),
            description: "MiniF2F aimeII_2020_p6".into(),
        };
        assert_eq!(sess.prove_conjecture(&caime6, &fb).verdict, SearchVerdict::Proved);

        // Adversarial false recurrence check MUST NOT prove!
        let rec_bad = Conjecture {
            name: "rec_false".into(),
            domain: "frontier_math".into(),
            vars: vec![],
            hypotheses: vec![],
            goal: parse_pred("rec2(100, 1, 1, 1, r1 + r2) % 4 == 2").unwrap(),
            description: "false Fibonacci mod 4".into(),
        };
        assert_ne!(sess.prove_conjecture(&rec_bad, &fb).verdict, SearchVerdict::Proved);
    }

    #[test]
    fn persistent_goal_state_o1_fork_and_egraph_simp() {
        let mut sess = ProofSession::new(build_core_mathdb());
        let g = Conjecture {
            name: "egraph_trans".into(),
            domain: "logic".into(),
            vars: vec![("x".into(), VarDomain::Int), ("y".into(), VarDomain::Int), ("z".into(), VarDomain::Int)],
            hypotheses: vec![parse_pred("x == y").unwrap(), parse_pred("y == z").unwrap()],
            goal: parse_pred("x == z").unwrap(),
            description: "transitivity".into(),
        };
        let root = sess.init_goal(g);
        let branch_a = sess.fork_state(root).unwrap();
        let branch_b = sess.fork_state(root).unwrap();
        let (_, ok_rfl) = sess.step(branch_a, TacticKind::Rfl).unwrap();
        assert!(!ok_rfl);
        let (_, ok_simp) = sess.step(branch_b, TacticKind::Simp).unwrap();
        assert!(ok_simp);
        // Root remains untouched (persistent immutable state)
        assert_eq!(sess.get_state(root).unwrap().remaining.len(), 1);
    }

    #[test]
    fn wave22_bv_sat_lrat_and_exact_fp_interval_oracles() {
        // 1. O3b Bitvector-SAT: ring-buffer power-of-2 wraparound `(head + 1) & 15 < 16` (C1 LRAT)
        let rb_ok = BvObligation {
            name: "ringbuf_mask_bound".into(),
            subsystem: "loopgate".into(),
            source_file: "crates/axon-loopgate-tee/src/tap.rs".into(),
            source_line: 136,
            width: 8,
            vars: vec!["head".into()],
            hypotheses: vec![],
            goal: BvPred::Ult {
                a: BvExpr::And {
                    a: Box::new(BvExpr::Add {
                        a: Box::new(BvExpr::Var { name: "head".into() }),
                        b: Box::new(BvExpr::Const { value: 1 }),
                    }),
                    b: Box::new(BvExpr::Const { value: 15 }),
                },
                b: BvExpr::Const { value: 16 },
            },
            max_nodes: 100_000,
        };
        let r_rb = audit_bv_obligation(&rb_ok);
        assert_eq!(r_rb.status, "PROVED");
        assert!(r_rb.c1_lrat_verified);
        assert!(r_rb.cert_digest.is_some());

        // 2. O3b Adversarial FALSE: unguarded align_up(x, 8) overflows u16 for x >= 65529!
        let align_bug = BvObligation {
            name: "unguarded_align_bug".into(),
            subsystem: "axon_os".into(),
            source_file: "crates/axon-guest-kernel/src/bump.rs".into(),
            source_line: 40,
            width: 16,
            vars: vec!["x".into()],
            hypotheses: vec![],
            goal: BvPred::AlignUpNoOverflow {
                x: BvExpr::Var { name: "x".into() },
                align_log2: 3,
            },
            max_nodes: 100_000,
        };
        let r_bug = audit_bv_obligation(&align_bug);
        assert_eq!(r_bug.status, "FALSIFIED");
        assert!(r_bug.eval_verified);
        let cex_x = r_bug.counterexample.as_ref().unwrap()["x"];
        assert!(cex_x >= 65529, "expected overflow witness >= 65529, got {cex_x}");

        // 3. O5b Exact BigRat IEEE-754 FP16 dequantization error bound:
        //    |fl_fp16(q * s) - (q * s)| <= 1/1000 for q in [-127, 127], s in [0, 1/64]
        let dequant_ok = FpObligation {
            name: "int8_fp16_dequant_err".into(),
            subsystem: "axon_metal".into(),
            source_file: "crates/axon-metal/src/smallmodel_infer.rs".into(),
            source_line: 10,
            vars: vec![
                FpVarBox { name: "q".into(), lo: "-127".into(), hi: "127".into() },
                FpVarBox { name: "s".into(), lo: "0".into(), hi: "1/64".into() },
            ],
            goal: FpGoal::AbsErrorBound {
                exact: FpExpr::Mul {
                    a: Box::new(FpExpr::Var { name: "q".into() }),
                    b: Box::new(FpExpr::Var { name: "s".into() }),
                },
                approx: FpExpr::Round {
                    fmt: FpFormat::Fp16,
                    inner: Box::new(FpExpr::Mul {
                        a: Box::new(FpExpr::Var { name: "q".into() }),
                        b: Box::new(FpExpr::Var { name: "s".into() }),
                    }),
                },
                max_err: "1/1000".into(),
            },
            max_boxes: 64,
        };
        let r_dq = audit_fp_obligation(&dequant_ok);
        assert_eq!(r_dq.status, "PROVED", "detail={}", r_dq.detail);
        assert!(r_dq.finite_guaranteed);

        // 4. O5b Adversarial FALSE: FP16 overflow (x + y with x, y in [40000, 50000] > 65504)!
        let fp16_ovf = FpObligation {
            name: "fp16_overflow_bug".into(),
            subsystem: "cere".into(),
            source_file: "test.rs".into(),
            source_line: 1,
            vars: vec![
                FpVarBox { name: "x".into(), lo: "40000".into(), hi: "50000".into() },
                FpVarBox { name: "y".into(), lo: "40000".into(), hi: "50000".into() },
            ],
            goal: FpGoal::FiniteNoNan {
                expr: FpExpr::Add {
                    a: Box::new(FpExpr::Var { name: "x".into() }),
                    b: Box::new(FpExpr::Var { name: "y".into() }),
                },
                fmt: FpFormat::Fp16,
            },
            max_boxes: 16,
        };
        let r_ovf = audit_fp_obligation(&fp16_ovf);
        assert_eq!(r_ovf.status, "FALSIFIED");
        assert!(!r_ovf.finite_guaranteed);

        // 5. O5b Adversarial FALSE: unguarded rsqrt(x + 0) at x = 0 triggers NaN!
        let rsqrt_nan = FpObligation {
            name: "rsqrt_zero_nan".into(),
            subsystem: "axon_metal".into(),
            source_file: "test.rs".into(),
            source_line: 2,
            vars: vec![FpVarBox { name: "x".into(), lo: "0".into(), hi: "4".into() }],
            goal: FpGoal::FiniteNoNan {
                expr: FpExpr::RsqrtEps {
                    arg: Box::new(FpExpr::Var { name: "x".into() }),
                    eps: "0".into(),
                },
                fmt: FpFormat::Fp32,
            },
            max_boxes: 16,
        };
        assert_eq!(audit_fp_obligation(&rsqrt_nan).status, "FALSIFIED");

        // 6. Batch JSON CLI entrypoint round-trip
        let batch_json = serde_json::to_string(&BvFpBatchInput {
            bv: vec![rb_ok, align_bug],
            fp: vec![dequant_ok, fp16_ovf],
            tensor_strides: vec![],
            fp_accum: vec![],
            bounded_forall: vec![],
            translation_val: vec![],
        })
        .unwrap();
        let batch_rep = run_bv_fp_batch_json(&batch_json).unwrap();
        assert_eq!(batch_rep.total, 4);
        assert_eq!(batch_rep.proved, 2);
        assert_eq!(batch_rep.falsified, 2);
        assert_eq!(batch_rep.wrong_acc, 0);
    }

    #[test]
    fn wave23_tensor_stride_higham_fp_accum_and_bounded_forall() {
        // 1. Tensor stride PROVED (3D contiguous layout)
        let ok_t = TensorStrideObligation {
            name: "ok_3d_tensor".into(),
            subsystem: "axon_lang".into(),
            source_file: "test.rs".into(),
            source_line: 1,
            dims: vec![4, 8, 16],
            strides: vec![128, 16, 1],
            base_offset: 0,
            buf_len: 512,
            require_non_aliasing: true,
        };
        let r_ok = audit_tensor_stride_obligation(&ok_t);
        assert_eq!(r_ok.status, "PROVED");
        assert!(r_ok.in_bounds && r_ok.non_aliasing);
        assert_eq!(r_ok.max_offset, Some(511));

        // 2. Tensor stride FALSIFIED (aliasing bug: stride 8 < dim 16 -> [0, 1] collides with [8, 0]!)
        let alias_t = TensorStrideObligation {
            name: "aliasing_2d_bug".into(),
            subsystem: "axon_gfx".into(),
            source_file: "test.rs".into(),
            source_line: 2,
            dims: vec![16, 4],
            strides: vec![1, 8],
            base_offset: 0,
            buf_len: 64,
            require_non_aliasing: true,
        };
        let r_al = audit_tensor_stride_obligation(&alias_t);
        assert_eq!(r_al.status, "FALSIFIED");
        assert!(r_al.eval_verified && !r_al.non_aliasing);
        let (ia, ib, off) = r_al.alias_witness.unwrap();
        assert_ne!(ia, ib);
        assert_eq!(off, 8);

        // 3. Tensor stride FALSIFIED (OOB bug: max_offset 511 >= buf_len 500)
        let oob_t = TensorStrideObligation { buf_len: 500, ..ok_t.clone() };
        let r_oob = audit_tensor_stride_obligation(&oob_t);
        assert_eq!(r_oob.status, "FALSIFIED");
        assert!(!r_oob.in_bounds && r_oob.oob_witness == Some(vec![3, 7, 15]));

        // 4. Higham N-step FP32 dot-product PROVED
        let dot_ok = FpAccumObligation {
            name: "fp32_dot_256".into(),
            subsystem: "cere".into(),
            source_file: "test.py".into(),
            source_line: 10,
            kind: FpAccumKind::Dot,
            fmt: FpFormat::Fp32,
            length: 256,
            max_abs_a: "1".into(),
            max_abs_b: Some("1".into()),
            max_abs_err: "1/100".into(),
        };
        let r_dot = audit_fp_accum_obligation(&dot_ok);
        assert_eq!(r_dot.status, "PROVED", "detail={}", r_dot.detail);
        assert!(r_dot.finite_guaranteed);

        // 5. Higham N-step FP16 overflow FALSIFIED (length=1000, max_a=100 -> sum=100,000 > 65504!)
        let fp16_ovf = FpAccumObligation {
            name: "fp16_sum_overflow".into(),
            subsystem: "cere".into(),
            source_file: "test.py".into(),
            source_line: 11,
            kind: FpAccumKind::Sum,
            fmt: FpFormat::Fp16,
            length: 1000,
            max_abs_a: "100".into(),
            max_abs_b: None,
            max_abs_err: "10".into(),
        };
        let r_fp16 = audit_fp_accum_obligation(&fp16_ovf);
        assert_eq!(r_fp16.status, "FALSIFIED");
        assert!(!r_fp16.finite_guaranteed);

        // 6. Bounded Forall PROVED & FALSIFIED
        let bf_ok = BoundedForallObligation {
            name: "forall_add_no_ovf".into(),
            subsystem: "axon_os".into(),
            source_file: "test.rs".into(),
            source_line: 20,
            index_var: "i".into(),
            lo: 0,
            hi: 7,
            width: 8,
            vars: vec!["x".into()],
            hypotheses: vec![BvPred::Ule {
                a: BvExpr::Var { name: "x".into() },
                b: BvExpr::Const { value: 248 },
            }],
            goal: BvPred::AddNoOverflow {
                a: BvExpr::Var { name: "x".into() },
                b: BvExpr::Var { name: "i".into() },
            },
            max_nodes: 50_000,
        };
        let r_bf = audit_bounded_forall_obligation(&bf_ok);
        assert_eq!(r_bf.status, "PROVED");
        assert!(r_bf.c1_lrat_verified && r_bf.instances_checked == 8);

        let bf_bad = BoundedForallObligation { hi: 8, ..bf_ok };
        let r_bf_bad = audit_bounded_forall_obligation(&bf_bad);
        assert_eq!(r_bf_bad.status, "FALSIFIED");
        assert_eq!(r_bf_bad.failing_index, Some(8));
        assert!(r_bf_bad.eval_verified);
    }

    #[test]
    fn wave26_axon_tla_protocols_and_alive2_translation_validation() {
        // 1. Built-in Axon-TLA production protocol suite (4/4 PROVED exhaustively, WrongAcc == 0)
        let suite = run_axon_tla_suite();
        assert_eq!(suite.wrong_acc, 0);
        assert_eq!(suite.total_specs, 4);
        assert!(suite.all_proved, "expected 4/4 TLA protocols proved: {suite:?}");

        // 2. Adversarial TLA safety bug: buggy A/B updater erases ACTIVE slot -> brick trace caught!
        let buggy_ab = TlaSpec {
            name: "buggy_ab_brick".into(),
            subsystem: "axon_os".into(),
            source_file: "test.rs".into(),
            vars: vec![
                TlaVar { name: "a".into(), lo: 0, hi: 1 },
                TlaVar { name: "b".into(), lo: 0, hi: 1 },
            ],
            init: TlaPred::And {
                items: vec![
                    TlaPred::Eq { a: TlaExpr::Var { name: "a".into() }, b: TlaExpr::Const { value: 1 } },
                    TlaPred::Eq { a: TlaExpr::Var { name: "b".into() }, b: TlaExpr::Const { value: 0 } },
                ],
            },
            actions: vec![TlaAction {
                name: "erase_active_slot_a".into(),
                guard: TlaPred::Eq { a: TlaExpr::Var { name: "a".into() }, b: TlaExpr::Const { value: 1 } },
                updates: vec![("a".into(), TlaExpr::Const { value: 0 })],
            }],
            invariants: vec![TlaNamedPred {
                name: "not_bricked".into(),
                pred: TlaPred::Or {
                    items: vec![
                        TlaPred::Eq { a: TlaExpr::Var { name: "a".into() }, b: TlaExpr::Const { value: 1 } },
                        TlaPred::Eq { a: TlaExpr::Var { name: "b".into() }, b: TlaExpr::Const { value: 1 } },
                    ],
                },
            }],
            liveness_goals: vec![],
            check_deadlock: true,
            max_states: 1000,
        };
        let r_brick = check_tla_spec(&buggy_ab);
        assert_eq!(r_brick.status, "FALSIFIED");
        assert!(r_brick.eval_verified);
        assert_eq!(r_brick.violated_property.as_deref(), Some("safety:not_bricked"));
        assert_eq!(r_brick.counterexample_trace.as_ref().unwrap().len(), 2);

        // 3. Adversarial TLA deadlock check
        let dead_spec = TlaSpec {
            name: "deadlock_test".into(),
            subsystem: "loopgate".into(),
            source_file: "test.rs".into(),
            vars: vec![TlaVar { name: "s".into(), lo: 0, hi: 1 }],
            init: TlaPred::Eq { a: TlaExpr::Var { name: "s".into() }, b: TlaExpr::Const { value: 0 } },
            actions: vec![TlaAction {
                name: "go_stuck".into(),
                guard: TlaPred::Eq { a: TlaExpr::Var { name: "s".into() }, b: TlaExpr::Const { value: 0 } },
                updates: vec![("s".into(), TlaExpr::Const { value: 1 })],
            }],
            invariants: vec![],
            liveness_goals: vec![],
            check_deadlock: true,
            max_states: 100,
        };
        let r_dead = check_tla_spec(&dead_spec);
        assert_eq!(r_dead.status, "FALSIFIED");
        assert_eq!(r_dead.violated_property.as_deref(), Some("deadlock_freedom"));
        assert!(r_dead.eval_verified);

        // 4. Alive2 O3d PROVED (`x ^ x == 0` 32-bit C1 LRAT)
        let tv_ok = TranslationValObligation {
            name: "xor_self_zero_bv32".into(),
            subsystem: "axon_lang".into(),
            source_file: "test.rs".into(),
            source_line: 1,
            width: 32,
            vars: vec!["x".into()],
            preconditions: vec![],
            src_ir: BvExpr::Xor {
                a: Box::new(BvExpr::Var { name: "x".into() }),
                b: Box::new(BvExpr::Var { name: "x".into() }),
            },
            tgt_ir: BvExpr::Const { value: 0 },
            max_nodes: 50_000,
        };
        let r_tv = audit_translation_val_obligation(&tv_ok);
        assert_eq!(r_tv.status, "PROVED");
        assert!(r_tv.c1_lrat_verified);

        // 5. Alive2 O3d MISCOMPILE caught: buggy strength reduction `x * 6` rewritten as `x << 2`!
        let tv_bad = TranslationValObligation {
            name: "buggy_mul6_as_shl2".into(),
            subsystem: "axon_lang".into(),
            source_file: "test.rs".into(),
            source_line: 2,
            width: 8,
            vars: vec!["x".into()],
            preconditions: vec![],
            src_ir: BvExpr::Mul {
                a: Box::new(BvExpr::Var { name: "x".into() }),
                b: Box::new(BvExpr::Const { value: 6 }),
            },
            tgt_ir: BvExpr::Shl {
                a: Box::new(BvExpr::Var { name: "x".into() }),
                shift: 2,
            },
            max_nodes: 50_000,
        };
        let r_tv_bad = audit_translation_val_obligation(&tv_bad);
        assert_eq!(r_tv_bad.status, "FALSIFIED");
        assert!(r_tv_bad.eval_verified);
        assert_ne!(r_tv_bad.src_val, r_tv_bad.tgt_val);
    }

    #[test]
    fn wave31b_filter_sum_exact_layer0_verification() {
        let mut sess = ProofSession::new(build_core_mathdb());
        let fb = FalsifyBudget::default();

        // 1. Filtered Finset sum: MiniF2F `test/8f95c8938a0788e9` (`∑ k ∈ Icc 1 49 with 3 ∣ k, k % 10 = 78`)
        let c1 = Conjecture {
            name: "minif2f_filter_sum_mod10".into(),
            domain: "frontier_math".into(),
            vars: vec![],
            hypotheses: vec![],
            goal: parse_pred("filter_sum(k, 1, 49, k % 3 == 0, k % 10) == 78").unwrap(),
            description: "Wave 31B FilterSum exact sum".into(),
        };
        assert_eq!(sess.prove_conjecture(&c1, &fb).verdict, SearchVerdict::Proved);

        // 2. Filtered Finset cardinality: MiniF2F `validation/ed97b12e80195484`
        let c2 = Conjecture {
            name: "minif2f_filter_card_mod19".into(),
            domain: "frontier_math".into(),
            vars: vec![],
            hypotheses: vec![],
            goal: parse_pred("filter_sum(x, 100, 999, x % 19 == 7, 1) == 48").unwrap(),
            description: "Wave 31B FilterSum exact card".into(),
        };
        assert_eq!(sess.prove_conjecture(&c2, &fb).verdict, SearchVerdict::Proved);

        // 3. Adversarial false FilterSum: 49 != 48 MUST NOT prove!
        let c_bad = Conjecture {
            name: "minif2f_filter_card_false".into(),
            domain: "frontier_math".into(),
            vars: vec![],
            hypotheses: vec![],
            goal: parse_pred("filter_sum(x, 100, 999, x % 19 == 7, 1) == 49").unwrap(),
            description: "adversarial wrong filter_sum count".into(),
        };
        assert_ne!(sess.prove_conjecture(&c_bad, &fb).verdict, SearchVerdict::Proved);
    }

    #[test]
    fn wave32a_nonneg_factor_sos_and_level16_synth() {
        let mut sess = ProofSession::new(build_core_mathdb());
        let fb = FalsifyBudget::default();

        // 1. Exact neural cut-lemma from live trace: `w >= 0 |- w * (dx * fz - dz * fx)^2 >= 0`
        let c_ok = Conjecture {
            name: "wave32a_nonneg_weighted_sq".into(),
            domain: "cereworld".into(),
            vars: vec![
                ("w".into(), VarDomain::NonNegReal),
                ("dx".into(), VarDomain::Real),
                ("fz".into(), VarDomain::Real),
                ("dz".into(), VarDomain::Real),
                ("fx".into(), VarDomain::Real),
            ],
            hypotheses: vec![],
            goal: parse_pred("w * (dx * fz - dz * fx) ^ 2 >= 0").unwrap(),
            description: "Wave 32A NonNeg*SOS factor extraction".into(),
        };
        let rep_ok = sess.prove_conjecture(&c_ok, &fb);
        assert_eq!(rep_ok.verdict, SearchVerdict::Proved, "expected Proved, got {rep_ok:?}");

        // 2. Adversarial check: WITHOUT `w >= 0` (`VarDomain::Real`), `w * (dx*fz - dz*fx)^2 >= 0` is FALSE!
        let c_bad = Conjecture {
            name: "wave32a_signed_w_false".into(),
            domain: "cereworld".into(),
            vars: vec![
                ("w".into(), VarDomain::Real),
                ("dx".into(), VarDomain::Real),
                ("fz".into(), VarDomain::Real),
                ("dz".into(), VarDomain::Real),
                ("fx".into(), VarDomain::Real),
            ],
            hypotheses: vec![],
            goal: parse_pred("w * (dx * fz - dz * fx) ^ 2 >= 0").unwrap(),
            description: "adversarial signed w must NOT prove".into(),
        };
        assert_ne!(sess.prove_conjecture(&c_bad, &fb).verdict, SearchVerdict::Proved);

        // 3. Level 16..=20 synthesizer generates 15 diverse conjectures cleanly
        let conjs = synthesize_frontier_conjectures(42, 18, 15);
        assert_eq!(conjs.len(), 15);
    }

    #[test]
    fn wave33_native_theory_sets_and_theory_poly() {
        use axon_proof_kernel::BigRat;
        use std::collections::BTreeMap;

        let db = build_core_mathdb();
        let mut sess = ProofSession::new(db);
        let fb = FalsifyBudget::default();

        // Theory 1a: FilterProd exact Layer-0 evaluation (product of odd integers in [1, 7] = 1*3*5*7 = 105)
        let fp_ok = Conjecture {
            name: "wave33_filter_prod_odds".into(),
            domain: "theory_sets".into(),
            vars: vec![],
            hypotheses: vec![],
            goal: parse_pred("filter_prod(k, 1, 7, k % 2 == 1, k) == 105").unwrap(),
            description: "Wave 33 FilterProd exact".into(),
        };
        assert_eq!(sess.prove_conjecture(&fp_ok, &fb).verdict, SearchVerdict::Proved);
        let fp_bad = Conjecture {
            name: "wave33_filter_prod_false".into(),
            domain: "theory_sets".into(),
            vars: vec![],
            hypotheses: vec![],
            goal: parse_pred("filter_prod(k, 1, 7, k % 2 == 1, k) == 106").unwrap(),
            description: "adversarial FilterProd".into(),
        };
        assert_ne!(sess.prove_conjecture(&fp_bad, &fb).verdict, SearchVerdict::Proved);

        // Theory 1b: ExactInterval algebra (subset, intersection, disjointness)
        let i1 = ExactInterval::icc(BigRat::from_i64(-2), BigRat::from_i64(7));
        let i2 = ExactInterval::ioo(BigRat::from_i64(0), BigRat::from_i64(5));
        let i3 = ExactInterval::icc(BigRat::from_i64(8), BigRat::from_i64(10));
        assert!(i2.is_subset_of(&i1));
        assert!(!i1.is_subset_of(&i2));
        assert!(i1.is_disjoint(&i3));
        assert!(i1.contains(&BigRat::from_i64(-2)));
        assert!(!i2.contains(&BigRat::from_i64(0)));

        // Theory 1c: Certified extremum (`IsLeast {y | ∃ x, y = x^2 - 6*x + 13} 4`) + adversarial false bound `5`
        let quad = parse_expr("x^2 - 6*x + 13").unwrap();
        let mut wit = BTreeMap::new();
        wit.insert("x".into(), BigRat::from_i64(3));
        let r_ok = verify_certified_extremum(
            &quad,
            &[("x".into(), VarDomain::Real)],
            &BigRat::from_i64(4),
            &wit,
            true,
            &[],
        );
        assert!(r_ok.proved && r_ok.witness_verified);
        let r_bad = verify_certified_extremum(
            &quad,
            &[("x".into(), VarDomain::Real)],
            &BigRat::from_i64(5),
            &wit,
            true,
            &[],
        );
        assert!(!r_bad.proved);

        // Theory 1d: Monic quadratic Set.Icc `{x | x^2 - 5*x - 14 <= 0} = Set.Icc (-2) 7`
        let q_icc = parse_expr("x^2 - 5*x - 14").unwrap();
        assert!(verify_monic_quad_icc(&q_icc, "x", &BigRat::from_i64(-2), &BigRat::from_i64(7)));
        assert!(!verify_monic_quad_icc(&q_icc, "x", &BigRat::from_i64(-2), &BigRat::from_i64(6)));

        // Theory 2a: Exact UniPoly discriminant, Vieta, Rational Root Theorem, and Sturm root counting
        // p(x) = (x - 1)(x - 2)(2x + 3) = 2x^3 - 3x^2 - 5x + 6
        let p_expr = parse_expr("2*x^3 - 3*x^2 - 5*x + 6").unwrap();
        let p = UniPoly::from_math_expr(&p_expr, "x").unwrap();
        assert_eq!(p.degree(), 3);
        let (v_sum, v_prod) = p.vieta_sum_prod().unwrap();
        assert_eq!(v_sum, BigRat::from_frac(3, 2).unwrap());
        assert_eq!(v_prod, BigRat::from_i64(-3));
        assert!(p.discriminant().unwrap().is_pos()); // 3 distinct real roots => disc > 0
        let roots = p.rational_roots();
        assert_eq!(
            roots,
            vec![
                BigRat::from_frac(-3, 2).unwrap(),
                BigRat::from_i64(1),
                BigRat::from_i64(2),
            ]
        );
        assert_eq!(p.sturm_total_real_roots(), 3);
        assert_eq!(p.sturm_real_root_count(&BigRat::from_i64(0), &BigRat::from_i64(3)), 2);

        // Theory 2b: Exact Sturm univariate nonnegativity (strict & double-root non-strict & adversarial false!)
        let p_pos = UniPoly::from_math_expr(&parse_expr("x^6 - x^5 + x^4 - x^3 + x^2 - x + 1").unwrap(), "x").unwrap();
        assert!(prove_univariate_nonneg_sturm(&p_pos, true));
        assert!(prove_univariate_nonneg_sturm(&p_pos, false));
        let p_double = UniPoly::from_math_expr(&parse_expr("(x - 3)^2 * (x^2 + 1)").unwrap(), "x").unwrap();
        assert!(prove_univariate_nonneg_sturm(&p_double, false));
        assert!(!prove_univariate_nonneg_sturm(&p_double, true)); // vanishes at x = 3!
        let p_indef = UniPoly::from_math_expr(&parse_expr("(x - 1)^3 * (x + 2)").unwrap(), "x").unwrap();
        assert!(!prove_univariate_nonneg_sturm(&p_indef, false)); // negative at x = 0!

        // End-to-end tactic integration via ProofSession (`WrongAcc == 0`)
        let c_sturm = Conjecture {
            name: "wave33_sturm_sextic".into(),
            domain: "theory_poly".into(),
            vars: vec![("x".into(), VarDomain::Real)],
            hypotheses: vec![],
            goal: parse_pred("x^6 - x^5 + x^4 - x^3 + x^2 - x + 1 > 0").unwrap(),
            description: "Wave 33 Sturm exact sextic positivity".into(),
        };
        assert_eq!(sess.prove_conjecture(&c_sturm, &fb).verdict, SearchVerdict::Proved);
    }

    #[test]
    fn wave34_native_theory_calculus_and_theory_linalg() {
        use axon_proof_kernel::BigRat;

        // Theory 3a: Symbolic derivative & convex global minimization (`exp(x) - x >= 1` at `x* = 0`,
        // AND quartic `x^4 - 4*x + 5 >= 2` at `x* = 1`, plus adversarial non-convex `x^3 - 3*x` MUST FAIL!)
        let exp_minus_x = parse_expr("exp(x) - x").unwrap();
        let cvx_exp = prove_convex_global_min(&exp_minus_x, "x", &BigRat::zero());
        assert!(cvx_exp.proved && cvx_exp.deriv_zero_at_xstar && cvx_exp.second_deriv_nonneg);
        assert_eq!(cvx_exp.min_value, Some(BigRat::one()));

        let quartic = parse_expr("x^4 - 4*x + 5").unwrap();
        let cvx_q = prove_convex_global_min(&quartic, "x", &BigRat::one());
        assert!(cvx_q.proved);
        assert_eq!(cvx_q.min_value, Some(BigRat::from_i64(2)));

        // Adversarial non-convex: `x^3 - 3*x` has `f'(1) == 0` but `f''(x) = 6*x` is NOT globally `>= 0`!
        let non_cvx = parse_expr("x^3 - 3*x").unwrap();
        let r_bad_cvx = prove_convex_global_min(&non_cvx, "x", &BigRat::one());
        assert!(!r_bad_cvx.proved && r_bad_cvx.deriv_zero_at_xstar && !r_bad_cvx.second_deriv_nonneg);

        // Theory 3b: Fundamental Theorem of Calculus exact integral `∫_0^2 (3*x^2 + 2*x) dx = 8 + 4 = 12`
        let f_int = parse_expr("3*x^2 + 2*x").unwrap();
        let (ival, ftc_ok) =
            eval_definite_integral_poly(&f_int, "x", &BigRat::zero(), &BigRat::from_i64(2)).unwrap();
        assert!(ftc_ok);
        assert_eq!(ival, BigRat::from_i64(12));

        // Theory 3c: Exact L'Hôpital limit `lim_{x -> 2} (x^3 - 8) / (x - 2) = 12` (1 L'Hôpital step)
        // and double-root `lim_{x -> 1} (x^3 - 3*x + 2) / (x - 1)^2 = 3` (2 L'Hôpital steps), plus divergent pole = None!
        let (lim1, s1) = eval_rational_limit(
            &parse_expr("x^3 - 8").unwrap(),
            &parse_expr("x - 2").unwrap(),
            "x",
            &BigRat::from_i64(2),
        )
        .unwrap();
        assert_eq!(lim1, BigRat::from_i64(12));
        assert_eq!(s1, 1);
        let (lim2, s2) = eval_rational_limit(
            &parse_expr("x^3 - 3*x + 2").unwrap(),
            &parse_expr("(x - 1)^2").unwrap(),
            "x",
            &BigRat::one(),
        )
        .unwrap();
        assert_eq!(lim2, BigRat::from_i64(3));
        assert_eq!(s2, 2);
        assert!(eval_rational_limit(
            &parse_expr("x + 1").unwrap(),
            &parse_expr("x - 2").unwrap(),
            "x",
            &BigRat::from_i64(2),
        )
        .is_none());

        // Theory 4a: Exact determinant, trace, Frobenius norm, PSD, Gershgorin, Rayleigh
        let psd_m = RatMatrix::from_i64_rows(&[&[4, 2], &[2, 3]]).unwrap();
        assert_eq!(psd_m.det(), Some(BigRat::from_i64(8)));
        assert_eq!(psd_m.trace(), Some(BigRat::from_i64(7)));
        assert_eq!(psd_m.frobenius_norm_sq(), BigRat::from_i64(33));
        assert!(psd_m.is_psd());
        let (g_lo, g_hi) = psd_m.gershgorin_bounds().unwrap();
        assert_eq!(g_lo, BigRat::from_i64(1));
        assert_eq!(g_hi, BigRat::from_i64(6));
        let rq = psd_m.rayleigh_quotient(&[BigRat::one(), BigRat::one()]).unwrap();
        assert_eq!(rq, BigRat::from_frac(11, 2).unwrap());
        assert!(rq >= g_lo && rq <= g_hi);

        // Adversarial non-PSD symmetric matrix (`det = 1*1 - 4 = -3 < 0`) MUST FAIL `is_psd`!
        let non_psd = RatMatrix::from_i64_rows(&[&[1, 2], &[2, 1]]).unwrap();
        assert_eq!(non_psd.det(), Some(BigRat::from_i64(-3)));
        assert!(!non_psd.is_psd());

        // Theory 4b: Axon @metal 4x4 Hadamard scaled orthogonality (`H4^T * H4 == 4 * I_4`, `det == 16`)
        let h4 = RatMatrix::from_i64_rows(&[
            &[1, 1, 1, 1],
            &[1, -1, 1, -1],
            &[1, 1, -1, -1],
            &[1, -1, -1, 1],
        ])
        .unwrap();
        assert!(h4.verify_scaled_orthogonal(&BigRat::from_i64(4)));
        assert_eq!(h4.det(), Some(BigRat::from_i64(16)));

        // Theory 4c: Exact rational Householder reflection `H = I - 2/(v^T v) v v^T` (`H^T = H`, `H^2 = I`, `det = -1`)
        let hh = build_and_verify_householder(&[
            BigRat::from_i64(1),
            BigRat::from_i64(2),
            BigRat::from_i64(-2),
        ])
        .unwrap();
        assert_eq!(hh.det(), Some(BigRat::from_i64(-1)));
    }

    #[test]
    fn wave35_theory_func_ind_mcts_and_perf() {
        use axon_proof_kernel::BigRat;

        let mut sess = ProofSession::new_stateless();
        let fb = FalsifyBudget::default();

        // Theory 5a: Exact certified primality + Layer-0 `is_prime(...)` AST evaluation (`FilterSum` prime counting π(30) = 10!)
        assert!(is_prime_u64(97));
        assert!(is_prime_u64(1_000_000_007));
        assert!(!is_prime_u64(91));
        assert!(verify_primality_cert(&certify_primality(1_000_000_007)));
        let comp_cert = certify_primality(91);
        assert!(verify_primality_cert(&comp_cert));
        assert_eq!(
            comp_cert,
            PrimalityCert::Composite { n: 91, factor_a: 7, factor_b: 13 }
        );
        let pi30 = Conjecture {
            name: "wave35_prime_count_30".into(),
            domain: "theory_func_ind".into(),
            vars: vec![],
            hypotheses: vec![],
            goal: parse_pred("filter_sum(p, 1, 30, is_prime(p) == 1, 1) == 10").unwrap(),
            description: "Exact prime count pi(30) == 10 via Theory 5 IsPrime".into(),
        };
        assert_eq!(sess.prove_conjecture(&pi30, &fb).verdict, SearchVerdict::Proved);

        // Theory 5b: AffineEquiv exact bijection + native Rust symbolic Peano sum induction (`∑_{k<n} k^2 = n*(n-1)*(2*n-1)/6`)
        let eqv = AffineEquiv::new(BigRat::from_i64(3), BigRat::from_i64(-5)).unwrap();
        assert!(eqv.verify_bijection(&BigRat::from_frac(7, 4).unwrap()));
        assert!(AffineEquiv::new(BigRat::zero(), BigRat::one()).is_none());

        let sum_sq = prove_peano_sum_identity(
            &mut sess,
            "k",
            "n",
            &parse_expr("k^2").unwrap(),
            &parse_expr("n * (n - 1) * (2 * n - 1) / 6").unwrap(),
        );
        assert!(sum_sq.proved && sum_sq.base_proved && sum_sq.step_proved);
        // Adversarial false sum identity MUST NOT prove!
        let sum_bad = prove_peano_sum_identity(
            &mut sess,
            "k",
            "n",
            &parse_expr("k^2").unwrap(),
            &parse_expr("n * (n - 1) * (2 * n + 1) / 6").unwrap(),
        );
        assert!(!sum_bad.proved);

        // Gap 3: Interactive multi-step MCTS proof-state tree search (`exp` cancel + `And` + `ConvexGlobalMin` + `abs` split)
        let mcts_goal = Conjecture {
            name: "wave35_mcts_multistep_exp_and_convex".into(),
            domain: "mcts_search".into(),
            vars: vec![("x".into(), VarDomain::Real), ("y".into(), VarDomain::Real)],
            hypotheses: vec![],
            goal: parse_pred("(exp(x^2 + y^2) >= exp(2 * x * y)) && (exp(x) - x >= 1)").unwrap(),
            description: "Multi-step SplitAnd + exp injective cancel + ConvexGlobalMin".into(),
        };
        let rep_ok = prove_conjecture_mcts(&mut sess, &mcts_goal, &MctsConfig::default());
        assert!(rep_ok.proved && !rep_ok.disproved && rep_ok.wrong_acc == 0, "MCTS failed: {rep_ok:?}");

        // Adversarial false goal MUST be pruned/disproved by O1 (`proved == false`, `disproved == true`)!
        let mcts_bad = Conjecture {
            name: "wave35_mcts_false".into(),
            domain: "mcts_search".into(),
            vars: vec![("x".into(), VarDomain::Real)],
            hypotheses: vec![],
            goal: parse_pred("exp(x) - x >= 2").unwrap(),
            description: "Adversarial false convex bound".into(),
        };
        let rep_bad = prove_conjecture_mcts(&mut sess, &mcts_bad, &MctsConfig::default());
        assert!(!rep_bad.proved && rep_bad.disproved && rep_bad.wrong_acc == 0);
    }

    #[test]
    fn wave37a_linalg_ecosystem_and_mcts_or_factor() {
        // 1. Wave G: Ecosystem cert suite includes all 3 Theory 4 exact BigRat matrix proofs (>= 38 certified, WrongAcc == 0)
        let db = build_core_mathdb();
        let eco = run_ecosystem_cert_suite(&db);
        assert!(eco.all_certified && eco.wrong_acc == 0 && eco.total_certified >= 38, "eco={eco:?}");
        assert!(eco.items.iter().any(|it| it.id == "axon_metal.hadamard4.scaled_orthogonal_exact"));
        assert!(eco.items.iter().any(|it| it.id == "cere.householder.reflection_involution_exact"));
        assert!(eco.items.iter().any(|it| it.id == "archevolve.metric.psd_gershgorin_spectrum_exact"));

        // 2. MCTS SplitOr: proves disjunction where right branch is true, rejects when both branches are false!
        let mut sess = ProofSession::new_stateless();
        let or_ok = Conjecture {
            name: "wave37a_mcts_or_ok".into(),
            domain: "mcts_search".into(),
            vars: vec![("x".into(), VarDomain::Real)],
            hypotheses: vec![],
            goal: parse_pred("(x^2 + 1 <= 0) || (exp(x) - x >= 1)").unwrap(),
            description: "MCTS SplitOr right branch convex close".into(),
        };
        let r_or_ok = prove_conjecture_mcts(&mut sess, &or_ok, &MctsConfig::default());
        assert!(r_or_ok.proved && !r_or_ok.disproved && r_or_ok.wrong_acc == 0, "r_or_ok={r_or_ok:?}");

        let or_bad = Conjecture {
            name: "wave37a_mcts_or_bad".into(),
            domain: "mcts_search".into(),
            vars: vec![("x".into(), VarDomain::Real)],
            hypotheses: vec![],
            goal: parse_pred("(x^2 + 1 <= 0) || (x^2 + 2 <= 0)").unwrap(),
            description: "Adversarial false disjunction".into(),
        };
        let r_or_bad = prove_conjecture_mcts(&mut sess, &or_bad, &MctsConfig::default());
        assert!(!r_or_bad.proved && r_or_bad.wrong_acc == 0);

        // 3. MCTS PolyRootHypSplit: `(x^2 - 5*x + 6 == 0) |- (x >= 2) && (x <= 3)` proves via roots {2, 3},
        //    while adversarial `(x^2 - 5*x + 6 == 0) |- (x == 2)` MUST NOT prove!
        let poly_ok = Conjecture {
            name: "wave37a_mcts_poly_root_split_ok".into(),
            domain: "mcts_search".into(),
            vars: vec![("x".into(), VarDomain::Real)],
            hypotheses: vec![parse_pred("x^2 - 5 * x + 6 == 0").unwrap()],
            goal: parse_pred("(x >= 2) && (x <= 3)").unwrap(),
            description: "MCTS PolyRootHypSplit complete factorization".into(),
        };
        let r_p_ok = prove_conjecture_mcts(&mut sess, &poly_ok, &MctsConfig::default());
        assert!(r_p_ok.proved && !r_p_ok.disproved && r_p_ok.wrong_acc == 0, "r_p_ok={r_p_ok:?}");

        let poly_bad = Conjecture {
            name: "wave37a_mcts_poly_root_split_bad".into(),
            domain: "mcts_search".into(),
            vars: vec![("x".into(), VarDomain::Real)],
            hypotheses: vec![parse_pred("x^2 - 5 * x + 6 == 0").unwrap()],
            goal: parse_pred("x == 2").unwrap(),
            description: "Adversarial single-root claim false at x=3".into(),
        };
        let r_p_bad = prove_conjecture_mcts(&mut sess, &poly_bad, &MctsConfig::default());
        assert!(!r_p_bad.proved && r_p_bad.wrong_acc == 0);
    }

    /// Step 4: lock-free atomic work-stealing multi-thread proving matches sequential proving with `WrongAcc == 0`.
    #[test]
    fn parallel_multi_thread_proving_matches_sequential_with_zero_false_acc() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let cases = [
            ("(x + y) ^ 2 >= 4 * x * y", true),
            ("(x - y) ^ 2 >= 0", true),
            ("x ^ 2 + y ^ 2 + 1 >= 1", true),
            ("x ^ 2 + y ^ 2 >= 3 * x * y", false),
            ("(x + y) ^ 2 == x ^ 2 + y ^ 2", false),
        ];
        let conjs: Vec<(Conjecture, bool)> = (0..50)
            .map(|i| {
                let (g, expected_true) = cases[i % cases.len()];
                (
                    Conjecture {
                        name: format!("par{i}"),
                        domain: "par".into(),
                        vars: vec![("x".into(), VarDomain::Real), ("y".into(), VarDomain::Real)],
                        hypotheses: vec![],
                        goal: parse_pred(g).unwrap(),
                        description: g.into(),
                    },
                    expected_true,
                )
            })
            .collect();

        let fb = FalsifyBudget::default();
        let mut seq = ProofSession::new_stateless();
        let seq_verdicts: Vec<SearchVerdict> = conjs
            .iter()
            .map(|(c, _)| seq.prove_conjecture(c, &fb).verdict)
            .collect();

        let n_workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(2, 16);
        let next = AtomicUsize::new(0);
        let mut indexed: Vec<(usize, SearchVerdict)> = Vec::with_capacity(conjs.len());
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_workers);
            for _ in 0..n_workers {
                let next = &next;
                let conjs_ref = &conjs;
                handles.push(s.spawn(move || {
                    let mut sess = ProofSession::new_stateless();
                    let fb_local = FalsifyBudget::default();
                    let mut local = Vec::new();
                    loop {
                        let idx = next.fetch_add(1, Ordering::Relaxed);
                        if idx >= conjs_ref.len() {
                            break;
                        }
                        local.push((idx, sess.prove_conjecture(&conjs_ref[idx].0, &fb_local).verdict));
                    }
                    local
                }));
            }
            for h in handles {
                indexed.extend(h.join().expect("worker thread"));
            }
        });
        indexed.sort_by_key(|(idx, _)| *idx);
        let par_verdicts: Vec<SearchVerdict> = indexed.into_iter().map(|(_, v)| v).collect();
        assert_eq!(par_verdicts, seq_verdicts, "parallel verdicts must match sequential exactly");
        // Verify WrongAcc == 0: zero false conjectures proved!
        for ((_, expected_true), v) in conjs.iter().zip(par_verdicts.iter()) {
            if *expected_true {
                assert_eq!(*v, SearchVerdict::Proved);
            } else {
                assert_ne!(*v, SearchVerdict::Proved, "WrongAcc violation: false conjecture proved!");
            }
        }
    }
}
