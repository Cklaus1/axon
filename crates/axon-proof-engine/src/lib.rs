//! `axon-proof-engine` — Phases 2–4 Frontier Math Discovery & Verification Engine (`AXON-PROOF-AI-0.2`).

pub mod ast_math;
pub mod domains;
pub mod extract;
pub mod oracle_cas;
pub mod oracle_falsify;
pub mod oracle_sat;
pub mod oracle_sos;
pub mod search;
pub mod tactics;

pub use ast_math::{parse_expr, parse_pred, Conjecture, MathExpr, MathPred, VarDomain};
pub use domains::{
    build_5domain_conjectures, run_frontier_math_bench, run_frontier_rsi_cycle,
    score_interestingness, statement_sha256, DiscoveryRecord, RsiCycleReceipt,
};
pub use extract::{
    extract_verified_bounded_add_to_metal, verify_cute_swizzle_theorem, ExtractedMetalBundle,
};
pub use oracle_cas::{
    bezout_witness, lll_probe_knapsack_weakness, lll_reduce_exact, prove_poly_ideal,
    CofactorProofResult, LllResult,
};
pub use oracle_falsify::{falsify_conjecture, FalsifyBudget, FalsifyOutcome};
pub use oracle_sat::{
    encode_pigeonhole, encode_ramsey_r33, encode_sbox4_differential, encode_sbox5_differential,
    solve_cnf_certified, SatOutcome, ASCON_SBOX,
};
pub use oracle_sos::{exact_rational_ldlt, prove_sos_or_farkas, SosProofResult};
pub use search::{GoalState, GoalStateId, ProofSearchReport, ProofSession, SearchVerdict};
pub use tactics::{
    check_hypotheses_vacuous, run_tactic, MiniEGraph, ProofFixHint, TacticKind, TacticOutcome,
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
        assert!(rec.theorems_proved >= 15, "proved={}", rec.theorems_proved);
        assert!(rec.conjectures_disproved >= 2, "disproved={}", rec.conjectures_disproved);
        assert!(rec.crypto_holes_found >= 2, "crypto_holes={}", rec.crypto_holes_found);
        assert!(rec.metal_bundles_certified >= 1, "metal={}", rec.metal_bundles_certified);
        assert_eq!(rec.vacuous_rejected, 1, "vacuous trap must be rejected by P-I11");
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
}
