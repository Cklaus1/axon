//! `axon-proof-kernel` — Layer-0 Tiny Trusted Proof Kernel (`AXON-PROOF-AI-0.2`).
//!
//! Zero external solver deps (`std` + `sha2` + `serde` only, `P-I1`).
//! Enforces `P-I1..P-I12` fail-closed.

pub mod bigint;
pub mod certs;
pub mod checker;
pub mod expr;
pub mod level;

pub use bigint::{BigInt, BigNat, BigRat};
pub use certs::{
    check_lrat, check_poly_cofactor, check_sos_farkas, CertCheckReceipt, Lit, LratProof, LratStep,
    Monomial, Poly, PolyCofactorCert, SosFarkasCert,
};
pub use checker::{
    CheckVerdict, CtorInfo, Decl, IndInfo, KernelEnv, KernelError, ProofCertificate, RecInfo,
    RecRule, ReducibilityHint, VerdictAxioms, BANNED_AXIOMS, PROOF_CERT_SCHEMA,
};
pub use expr::{BinderInfo, DeclHash, ExprArena, ExprNode, FVarId, TermId};
pub use level::{LevelArena, LevelId, LevelNode};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn p_i6_universe_level_algebra_and_impredicative_prop() {
        let mut la = LevelArena::new();
        let z = la.zero();
        let u = la.param("u");
        let u1 = la.succ(u);
        let one = la.from_offset(1);
        let imax_uz = la.imax(u, z);
        assert!(la.is_zero(imax_uz)); // Prop is impredicative
        let imax_u1 = la.imax(u, one);
        let max_u1 = la.max(u, one);
        assert_eq!(imax_u1, max_u1); // Type 0 is predicative
        assert!(la.is_geq(u1, u));
        assert!(!la.is_geq(u, u1));
        let max_uu = la.max(u, u);
        assert!(la.is_def_eq(max_uu, u));
    }

    #[test]
    fn polymorphic_identity_and_nat_kernel_reduction_proved() {
        let mut env = KernelEnv::new();
        env.init_primitives();

        // def id.{u} : (A : Type u) -> A -> A := fun A x => x
        let u = env.arena.levels.param("u");
        let type_u = {
            let su = env.arena.levels.succ(u);
            env.arena.sort(su)
        };
        let b0 = env.arena.bvar(0);
        let b1 = env.arena.bvar(1);
        let id_ty_inner = env.arena.pi("x", b0, b1, BinderInfo::Default);
        let id_ty = env.arena.pi("A", type_u, id_ty_inner, BinderInfo::Default);
        let id_val_inner = env.arena.lam("x", b0, b0, BinderInfo::Default);
        let id_val = env.arena.lam("A", type_u, id_val_inner, BinderInfo::Default);
        let cert = env.add_decl(
            Decl::Definition {
                name: "id".into(),
                level_params: vec!["u".into()],
                ty: id_ty,
                val: id_val,
                hint: ReducibilityHint::Abbrev,
            },
            10_000,
        );
        assert_eq!(cert.verdict, CheckVerdict::Proved, "id failed: {:?}", cert.error);
        assert!(cert.verdict_axioms.zero_axioms_constructive);
        assert!(cert.verdict_axioms.zero_banned_axioms);

        // theorem nat_arith_ok : Eq.{1} Nat (Nat.add 123456789012345 876543210987655) 1000000000000000 := Eq.refl Nat ...
        let one = env.arena.levels.from_offset(1);
        let nat = env.arena.cnst("Nat", vec![]);
        let eq_c = env.arena.cnst("Eq", vec![one]);
        let eq_refl = env.arena.cnst("Eq.refl", vec![one]);
        let nat_add = env.arena.cnst("Nat.add", vec![]);
        let lhs_a = env.arena.lit_u64(123_456_789_012_345);
        let lhs_b = env.arena.lit_u64(876_543_210_987_655);
        let lhs = env.arena.app_n(nat_add, &[lhs_a, lhs_b]);
        let rhs = env.arena.lit_u64(1_000_000_000_000_000);
        let thm_ty = env.arena.app_n(eq_c, &[nat, lhs, rhs]);
        let thm_val = env.arena.app_n(eq_refl, &[nat, rhs]);
        let cert2 = env.add_decl(
            Decl::Theorem { name: "nat_arith_ok".into(), level_params: vec![], ty: thm_ty, val: thm_val },
            10_000,
        );
        assert_eq!(cert2.verdict, CheckVerdict::Proved, "nat_arith_ok failed: {:?}", cert2.error);
        assert!(cert2.verdict_axioms.zero_axioms_constructive);
    }

    #[test]
    fn p_i10_adversarial_false_theorems_must_fail_closed() {
        let mut env = KernelEnv::new();
        env.init_primitives();

        let one = env.arena.levels.from_offset(1);
        let nat = env.arena.cnst("Nat", vec![]);
        let eq_c = env.arena.cnst("Eq", vec![one]);
        let eq_refl = env.arena.cnst("Eq.refl", vec![one]);

        // 1. False equality: 2 + 2 = 5 MUST fail
        let nat_add = env.arena.cnst("Nat.add", vec![]);
        let two = env.arena.lit_u64(2);
        let five = env.arena.lit_u64(5);
        let lhs = env.arena.app_n(nat_add, &[two, two]);
        let bad_eq_ty = env.arena.app_n(eq_c, &[nat, lhs, five]);
        let bad_eq_val = env.arena.app_n(eq_refl, &[nat, five]);
        let c1 = env.add_decl(
            Decl::Theorem { name: "false_2_plus_2_eq_5".into(), level_params: vec![], ty: bad_eq_ty, val: bad_eq_val },
            10_000,
        );
        assert_eq!(c1.verdict, CheckVerdict::TypeError);

        // 2. Nat saturating sub: 5 - 7 = 0 MUST pass, 5 - 7 = 1 MUST fail
        let nat_sub = env.arena.cnst("Nat.sub", vec![]);
        let zero = env.arena.lit_u64(0);
        let seven = env.arena.lit_u64(7);
        let sub_5_7 = env.arena.app_n(nat_sub, &[five, seven]);
        let ok_sub_ty = env.arena.app_n(eq_c, &[nat, sub_5_7, zero]);
        let ok_sub_val = env.arena.app_n(eq_refl, &[nat, zero]);
        assert_eq!(
            env.add_decl(
                Decl::Theorem { name: "nat_sub_sat".into(), level_params: vec![], ty: ok_sub_ty, val: ok_sub_val },
                10_000,
            ).verdict,
            CheckVerdict::Proved
        );

        // 3. Banned axiom `sorryAx` MUST be hard-rejected (P-I2)
        let false_c = env.arena.cnst("False", vec![]);
        let sorry_c = env.arena.cnst("sorryAx", vec![]);
        let c3 = env.add_decl(
            Decl::Theorem { name: "sneaky_false".into(), level_params: vec![], ty: false_c, val: sorry_c },
            10_000,
        );
        assert_eq!(c3.verdict, CheckVerdict::RejectedAxiom);
        assert!(!c3.verdict_axioms.zero_banned_axioms);

        // 4. `Type 0 : Type 0` (Girard paradox) MUST fail (P-I6)
        let type0 = env.arena.type0();
        let c4 = env.add_decl(
            Decl::Definition {
                name: "type_in_type".into(),
                level_params: vec![],
                ty: type0,
                val: type0,
                hint: ReducibilityHint::Regular(1),
            },
            10_000,
        );
        assert_eq!(c4.verdict, CheckVerdict::TypeError);

        // 5. Non-strictly-positive inductive `(Bad -> Prop) -> Bad` MUST fail (P-I5)
        let prop = env.arena.prop();
        let bad_ty = env.arena.cnst("Bad", vec![]);
        let neg_arg = env.arena.arrow(bad_ty, prop);
        let bad_ctor_ty = env.arena.arrow(neg_arg, bad_ty);
        let c5 = env.add_decl(
            Decl::Constructor(CtorInfo {
                name: "Bad.mk".into(),
                ind_name: "Bad".into(),
                ctor_idx: 0,
                num_params: 0,
                num_fields: 1,
                level_params: vec![],
                ty: bad_ctor_ty,
            }),
            10_000,
        );
        assert_eq!(c5.verdict, CheckVerdict::PositivityError);

        // 6. Theorem returning Type (not Prop) MUST fail
        let c6 = env.add_decl(
            Decl::Theorem { name: "bad_thm_type".into(), level_params: vec![], ty: nat, val: zero },
            10_000,
        );
        assert_eq!(c6.verdict, CheckVerdict::TypeError);
    }

    #[test]
    fn proof_irrelevance_holds_in_prop() {
        let mut env = KernelEnv::new();
        env.init_primitives();
        let zero = env.arena.levels.zero();
        let prop = env.arena.prop();
        let eq_p = env.arena.cnst("Eq", vec![zero]);
        let refl_p = env.arena.cnst("Eq.refl", vec![zero]);
        let b0 = env.arena.bvar(0);
        let b1 = env.arena.bvar(1);
        let b2 = env.arena.bvar(2);
        // theorem proof_irrel (P : Prop) (p q : P) : Eq.{0} P p q := Eq.refl.{0} P p
        let eq_p_q = env.arena.app_n(eq_p, &[b2, b1, b0]);
        let ty_q = env.arena.pi("q", b1, eq_p_q, BinderInfo::Default);
        let ty_p = env.arena.pi("p", b0, ty_q, BinderInfo::Default);
        let ty = env.arena.pi("P", prop, ty_p, BinderInfo::Default);
        let refl_body = env.arena.app_n(refl_p, &[b2, b1]);
        let val_q = env.arena.lam("q", b1, refl_body, BinderInfo::Default);
        let val_p = env.arena.lam("p", b0, val_q, BinderInfo::Default);
        let val = env.arena.lam("P", prop, val_p, BinderInfo::Default);
        let cert = env.add_decl(
            Decl::Theorem { name: "proof_irrel".into(), level_params: vec![], ty, val },
            10_000,
        );
        assert_eq!(cert.verdict, CheckVerdict::Proved, "proof_irrel failed: {:?}", cert.error);
    }

    #[test]
    fn c1_lrat_checker_verifies_valid_and_rejects_forged() {
        // Unsat formula: (1 v 2), (1 v -2), (-1 v 2), (-1 v -2)
        let valid_proof = LratProof {
            initial_clauses: vec![
                (1, vec![1, 2]),
                (2, vec![1, -2]),
                (3, vec![-1, 2]),
                (4, vec![-1, -2]),
            ],
            steps: vec![
                LratStep::Add { id: 5, literals: vec![1], rup_hints: vec![1, 2], rat_hints: vec![] },
                LratStep::Add { id: 6, literals: vec![-1], rup_hints: vec![3, 4], rat_hints: vec![] },
                LratStep::Add { id: 7, literals: vec![], rup_hints: vec![5, 6], rat_hints: vec![] },
            ],
        };
        let ok = check_lrat(&valid_proof);
        assert!(ok.valid, "valid LRAT failed: {:?}", ok.error);

        // Forged proof claiming empty clause from satisfiable formula MUST fail
        let forged = LratProof {
            initial_clauses: vec![(1, vec![1, 2]), (2, vec![-1, 2])],
            steps: vec![LratStep::Add { id: 3, literals: vec![], rup_hints: vec![1, 2], rat_hints: vec![] }],
        };
        assert!(!check_lrat(&forged).valid);
    }

    #[test]
    fn c2_sos_farkas_and_c3_cofactor_exact_verification() {
        // Prove AM-GM polynomial form: (a + b)^2 - 4ab = (a - b)^2 >= 0
        let a = Poly::var(0);
        let b = Poly::var(1);
        let target = a.add(&b).square().sub(&a.mul(&b).scale(&BigRat::from_i64(4)));
        let a_minus_b = a.sub(&b);

        let cert_ok = SosFarkasCert {
            target: target.clone(),
            hypotheses: vec![],
            hyp_weights: vec![],
            sos_terms: vec![(BigRat::one(), a_minus_b.clone())],
            const_nonneg: BigRat::zero(),
        };
        assert!(check_sos_farkas(&cert_ok).valid);

        // Adversarial negative SOS weight MUST be rejected!
        let cert_neg = SosFarkasCert {
            target: target.scale(&BigRat::from_i64(-1)),
            hypotheses: vec![],
            hyp_weights: vec![],
            sos_terms: vec![(BigRat::from_i64(-1), a_minus_b)],
            const_nonneg: BigRat::zero(),
        };
        assert!(!check_sos_farkas(&cert_neg).valid);

        // C3 cofactor: a^2 - b^2 = (a + b)(a - b)
        let a2_m_b2 = a.square().sub(&b.square());
        let cof_ok = PolyCofactorCert {
            target: a2_m_b2.clone(),
            generators: vec![a.sub(&b)],
            cofactors: vec![a.add(&b)],
            mod_p: None,
        };
        assert!(check_poly_cofactor(&cof_ok).valid);

        let cof_bad = PolyCofactorCert {
            target: a2_m_b2,
            generators: vec![a.sub(&b)],
            cofactors: vec![a.sub(&b)],
            mod_p: None,
        };
        assert!(!check_poly_cofactor(&cof_bad).valid);
    }

    #[test]
    fn wave3_parallel_kernel_verify_and_fxhash_parity() {
        let mut env = KernelEnv::new();
        env.init_primitives();
        let one = env.arena.levels.from_offset(1);
        let nat = env.arena.cnst("Nat", vec![]);
        let eq_c = env.arena.cnst("Eq", vec![one]);
        let eq_refl = env.arena.cnst("Eq.refl", vec![one]);
        let nat_add = env.arena.cnst("Nat.add", vec![]);

        let mut decls = Vec::with_capacity(64);
        for i in 0..64u64 {
            let a = env.arena.lit_u64(i);
            let b = env.arena.lit_u64(i + 1);
            let lhs = env.arena.app_n(nat_add, &[a, b]);
            let rhs = env.arena.lit_u64(2 * i + 1 + if i == 31 { 1 } else { 0 });
            let ty = env.arena.app_n(eq_c, &[nat, lhs, rhs]);
            let val = env.arena.app_n(eq_refl, &[nat, rhs]);
            decls.push(Decl::Theorem {
                name: format!("par_nat_{i}"),
                level_params: vec![],
                ty,
                val,
            });
        }
        let seq = env.verify_decls_parallel(&decls, 10_000, 1);
        let par = env.verify_decls_parallel(&decls, 10_000, 4);
        assert_eq!(seq.len(), 64);
        assert_eq!(par.len(), 64);
        for i in 0..64 {
            assert_eq!(seq[i].verdict, par[i].verdict, "parity mismatch at {i}");
            assert_eq!(seq[i].decl_hash, par[i].decl_hash, "hash mismatch at {i}");
            if i == 31 {
                assert_eq!(par[i].verdict, CheckVerdict::TypeError);
            } else {
                assert_eq!(par[i].verdict, CheckVerdict::Proved);
            }
        }
    }
}
