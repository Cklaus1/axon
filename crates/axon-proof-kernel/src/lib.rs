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
        // Complete IMax algebra: imax 1 u == u, imax 2 u != u, imax u (imax v w) == max (imax u w) (imax v w)
        let two = la.from_offset(2);
        let v = la.param("v");
        let w = la.param("w");
        let imax_1u = la.imax(one, u);
        assert!(la.is_def_eq(imax_1u, u));
        let imax_2u = la.imax(two, u);
        assert!(!la.is_def_eq(imax_2u, u));
        let imax_vw = la.imax(v, w);
        let lhs_nested = la.imax(u, imax_vw);
        let imax_uw = la.imax(u, w);
        let rhs_nested = la.max(imax_uw, imax_vw);
        assert!(la.is_def_eq(lhs_nested, rhs_nested));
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

    #[test]
    fn litnat_succ_k_reduction_and_struct_eta_soundness() {
        let mut env = KernelEnv::new();
        env.init_primitives();
        let one = env.arena.levels.from_offset(1);
        let nat = env.arena.cnst("Nat", vec![]);
        let eq_c = env.arena.cnst("Eq", vec![one]);
        let eq_refl = env.arena.cnst("Eq.refl", vec![one]);
        let nat_succ = env.arena.cnst("Nat.succ", vec![]);
        let nat_add = env.arena.cnst("Nat.add", vec![]);

        // 1. LitNat(3) == Nat.succ(LitNat(2)) MUST prove, LitNat(3) == Nat.succ(LitNat(1)) MUST fail!
        let three = env.arena.lit_u64(3);
        let two = env.arena.lit_u64(2);
        let one_lit = env.arena.lit_u64(1);
        let succ_two = env.arena.app(nat_succ, two);
        let succ_one = env.arena.app(nat_succ, one_lit);
        let ty_ok = env.arena.app_n(eq_c, &[nat, three, succ_two]);
        let val_ok = env.arena.app_n(eq_refl, &[nat, three]);
        let c1 = env.add_decl(
            Decl::Theorem { name: "litnat_eq_succ".into(), level_params: vec![], ty: ty_ok, val: val_ok },
            10_000,
        );
        assert_eq!(c1.verdict, CheckVerdict::Proved, "litnat_eq_succ failed: {:?}", c1.error);

        let ty_bad = env.arena.app_n(eq_c, &[nat, three, succ_one]);
        let c1_bad = env.add_decl(
            Decl::Theorem { name: "litnat_eq_succ_bad".into(), level_params: vec![], ty: ty_bad, val: val_ok },
            10_000,
        );
        assert_eq!(c1_bad.verdict, CheckVerdict::TypeError);

        // 2. Symbolic Nat.add x 1 == Nat.succ x (definitional in Lean 4 Init.Prelude)
        let b0 = env.arena.bvar(0);
        let x_plus_1 = env.arena.app_n(nat_add, &[b0, one_lit]);
        let succ_x = env.arena.app(nat_succ, b0);
        let eq_add1 = env.arena.app_n(eq_c, &[nat, x_plus_1, succ_x]);
        let ty_add1 = env.arena.pi("x", nat, eq_add1, BinderInfo::Default);
        let refl_succ_x = env.arena.app_n(eq_refl, &[nat, succ_x]);
        let val_add1 = env.arena.lam("x", nat, refl_succ_x, BinderInfo::Default);
        let c2 = env.add_decl(
            Decl::Theorem { name: "sym_nat_add_one".into(), level_params: vec![], ty: ty_add1, val: val_add1 },
            10_000,
        );
        assert_eq!(c2.verdict, CheckVerdict::Proved, "sym_nat_add_one failed: {:?}", c2.error);

        // 3. Register Eq.rec and verify Prop-safe K-reduction on an FVar `h : Eq Nat x x`,
        //    AND verify K-reduction DOES NOT fire on `h : Eq Nat x y` when x != y!
        let u = env.arena.levels.param("u");
        let v = env.arena.levels.param("v");
        let sort_u = env.arena.sort(u);
        let sort_v = env.arena.sort(v);
        let eq_u = env.arena.cnst("Eq", vec![u]);
        let eq_refl_u = env.arena.cnst("Eq.refl", vec![u]);
        let b1 = env.arena.bvar(1);
        let b2 = env.arena.bvar(2);
        let b3 = env.arena.bvar(3);
        let b4 = env.arena.bvar(4);
        // Eq.rec.{v, u} : {a : Sort u} -> {x : a} -> {m : (y : a) -> Eq.{u} a x y -> Sort v}
        //                 -> m x (Eq.refl a x) -> {y : a} -> (h : Eq.{u} a x y) -> m y h
        let eq_a_x_y_for_m = env.arena.app_n(eq_u, &[b2, b1, b0]);
        let m_inner = env.arena.pi("_", eq_a_x_y_for_m, sort_v, BinderInfo::Default);
        let m_ty = env.arena.pi("y", b1, m_inner, BinderInfo::Default);
        let refl_ax = env.arena.app_n(eq_refl_u, &[b2, b1]);
        let minor_ty = env.arena.app_n(b0, &[b1, refl_ax]);
        let eq_a_x_y_for_h = env.arena.app_n(eq_u, &[b4, b3, b0]);
        let ret_ty = env.arena.app_n(b3, &[b1, b0]);
        let s_h = env.arena.pi("h", eq_a_x_y_for_h, ret_ty, BinderInfo::Default);
        let s_y = env.arena.pi("y", b3, s_h, BinderInfo::Implicit);
        let s_refl = env.arena.pi("refl", minor_ty, s_y, BinderInfo::Default);
        let s_m = env.arena.pi("m", m_ty, s_refl, BinderInfo::Implicit);
        let s_x = env.arena.pi("x", b0, s_m, BinderInfo::Implicit);
        let eq_rec_ty = env.arena.pi("a", sort_u, s_x, BinderInfo::Implicit);
        // rhs : fun a x m refl => refl (bvar 0 under 4 params+motive+minor)
        let r_refl = env.arena.lam("refl", minor_ty, b0, BinderInfo::Default);
        let r_m = env.arena.lam("m", m_ty, r_refl, BinderInfo::Implicit);
        let r_x = env.arena.lam("x", b0, r_m, BinderInfo::Implicit);
        let eq_rec_rhs = env.arena.lam("a", sort_u, r_x, BinderInfo::Implicit);
        let c_rec = env.add_decl(
            Decl::Recursor(RecInfo {
                name: "Eq.rec".into(),
                ind_name: "Eq".into(),
                level_params: vec!["v".into(), "u".into()],
                num_params: 2,
                num_indices: 1,
                num_motives: 1,
                num_minors: 1,
                ty: eq_rec_ty,
                rules: vec![RecRule { ctor_name: "Eq.refl".into(), num_fields: 0, rhs: eq_rec_rhs }],
            }),
            10_000,
        );
        assert_eq!(c_rec.verdict, CheckVerdict::Proved, "Eq.rec failed: {:?}", c_rec.error);

        // theorem k_ok (x : Nat) (h : Eq Nat x x) : Eq Nat (Eq.rec Nat x (fun _ _ => Nat) x x h) x := Eq.refl Nat x
        let eq_rec_11 = env.arena.cnst("Eq.rec", vec![one, one]);
        let eq_nat_xx = env.arena.app_n(eq_c, &[nat, b0, b0]);
        let eq_nat_b2_b0 = env.arena.app_n(eq_c, &[nat, b2, b0]);
        let const_m_in = env.arena.lam("_h", eq_nat_b2_b0, nat, BinderInfo::Default);
        let const_m = env.arena.lam("_y", nat, const_m_in, BinderInfo::Default);
        let k_app = env.arena.app_n(eq_rec_11, &[nat, b1, const_m, b1, b1, b0]);
        let eq_k_ok = env.arena.app_n(eq_c, &[nat, k_app, b1]);
        let k_ok_h = env.arena.pi("h", eq_nat_xx, eq_k_ok, BinderInfo::Default);
        let k_ok_ty = env.arena.pi("x", nat, k_ok_h, BinderInfo::Default);
        let refl_b1 = env.arena.app_n(eq_refl, &[nat, b1]);
        let k_ok_val_h = env.arena.lam("h", eq_nat_xx, refl_b1, BinderInfo::Default);
        let k_ok_val = env.arena.lam("x", nat, k_ok_val_h, BinderInfo::Default);
        let c3 = env.add_decl(
            Decl::Theorem { name: "k_reduction_ok".into(), level_params: vec![], ty: k_ok_ty, val: k_ok_val },
            10_000,
        );
        assert_eq!(c3.verdict, CheckVerdict::Proved, "k_reduction_ok failed: {:?}", c3.error);

        // Negative control: (x y : Nat) (h : Eq Nat x y) must NOT K-reduce Eq.rec ... y h to x!
        let eq_nat_xy = env.arena.app_n(eq_c, &[nat, b1, b0]);
        let eq_nat_b3_b0 = env.arena.app_n(eq_c, &[nat, b3, b0]);
        let const_m_xy_in = env.arena.lam("_h", eq_nat_b3_b0, nat, BinderInfo::Default);
        let const_m_xy = env.arena.lam("_y", nat, const_m_xy_in, BinderInfo::Default);
        let k_app_bad = env.arena.app_n(eq_rec_11, &[nat, b2, const_m_xy, b2, b1, b0]);
        let eq_k_bad = env.arena.app_n(eq_c, &[nat, k_app_bad, b2]);
        let k_bad_h = env.arena.pi("h", eq_nat_xy, eq_k_bad, BinderInfo::Default);
        let k_bad_y = env.arena.pi("y", nat, k_bad_h, BinderInfo::Default);
        let k_bad_ty = env.arena.pi("x", nat, k_bad_y, BinderInfo::Default);
        let refl_b2 = env.arena.app_n(eq_refl, &[nat, b2]);
        let k_bad_vh = env.arena.lam("h", eq_nat_xy, refl_b2, BinderInfo::Default);
        let k_bad_vy = env.arena.lam("y", nat, k_bad_vh, BinderInfo::Default);
        let k_bad_val = env.arena.lam("x", nat, k_bad_vy, BinderInfo::Default);
        let c3_bad = env.add_decl(
            Decl::Theorem { name: "k_reduction_bad".into(), level_params: vec![], ty: k_bad_ty, val: k_bad_val },
            10_000,
        );
        assert_eq!(c3_bad.verdict, CheckVerdict::TypeError);

        // 4. Nat.rec on LitNat(0) and LitNat(3): define is_zero via Nat.rec and check is_zero 0 = 1, is_zero 3 = 0
        let nat_m_ty = env.arena.pi("_", nat, sort_u, BinderInfo::Default);
        let nat_zero = env.arena.cnst("Nat.zero", vec![]);
        let m_zero = env.arena.app(b0, nat_zero);
        let m_n = env.arena.app(b2, b0);
        let succ_b1 = env.arena.app(nat_succ, b1);
        let m_succ_n = env.arena.app(b3, succ_b1);
        let succ_ih = env.arena.pi("ih", m_n, m_succ_n, BinderInfo::Default);
        let succ_case_ty = env.arena.pi("n", nat, succ_ih, BinderInfo::Default);
        let m_t = env.arena.app(b3, b0);
        let nrec_t = env.arena.pi("t", nat, m_t, BinderInfo::Default);
        let nrec_s = env.arena.pi("succ", succ_case_ty, nrec_t, BinderInfo::Default);
        let nrec_z = env.arena.pi("zero", m_zero, nrec_s, BinderInfo::Default);
        let nat_rec_ty = env.arena.pi("m", nat_m_ty, nrec_z, BinderInfo::Implicit);
        // zero rule rhs: fun m z s => z (b1)
        let nz_s = env.arena.lam("succ", succ_case_ty, b1, BinderInfo::Default);
        let nz_z = env.arena.lam("zero", m_zero, nz_s, BinderInfo::Default);
        let nat_zero_rhs = env.arena.lam("m", nat_m_ty, nz_z, BinderInfo::Implicit);
        // succ rule rhs: fun m z s n => s n (Nat.rec m z s n)
        let nat_rec_u = env.arena.cnst("Nat.rec", vec![u]);
        let rec_call = env.arena.app_n(nat_rec_u, &[b3, b2, b1, b0]);
        let s_app = env.arena.app_n(b1, &[b0, rec_call]);
        let ns_n = env.arena.lam("n", nat, s_app, BinderInfo::Default);
        let ns_s = env.arena.lam("succ", succ_case_ty, ns_n, BinderInfo::Default);
        let ns_z = env.arena.lam("zero", m_zero, ns_s, BinderInfo::Default);
        let nat_succ_rhs = env.arena.lam("m", nat_m_ty, ns_z, BinderInfo::Implicit);
        let c_nrec = env.add_decl(
            Decl::Recursor(RecInfo {
                name: "Nat.rec".into(),
                ind_name: "Nat".into(),
                level_params: vec!["u".into()],
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                ty: nat_rec_ty,
                rules: vec![
                    RecRule { ctor_name: "Nat.zero".into(), num_fields: 0, rhs: nat_zero_rhs },
                    RecRule { ctor_name: "Nat.succ".into(), num_fields: 1, rhs: nat_succ_rhs },
                ],
            }),
            10_000,
        );
        assert_eq!(c_nrec.verdict, CheckVerdict::Proved, "Nat.rec failed: {:?}", c_nrec.error);

        let nat_rec_1 = env.arena.cnst("Nat.rec", vec![one]);
        let m_nat = env.arena.lam("_", nat, nat, BinderInfo::Default);
        let z_lit = env.arena.lit_u64(0);
        let s_fn_in = env.arena.lam("_ih", nat, z_lit, BinderInfo::Default);
        let s_fn = env.arena.lam("_n", nat, s_fn_in, BinderInfo::Default);
        let app0 = env.arena.app_n(nat_rec_1, &[m_nat, one_lit, s_fn, z_lit]);
        let app3 = env.arena.app_n(nat_rec_1, &[m_nat, one_lit, s_fn, three]);
        let ty_c4 = env.arena.app_n(eq_c, &[nat, app0, one_lit]);
        let val_c4 = env.arena.app_n(eq_refl, &[nat, one_lit]);
        let c4 = env.add_decl(
            Decl::Theorem { name: "nat_rec_lit0".into(), level_params: vec![], ty: ty_c4, val: val_c4 },
            10_000,
        );
        assert_eq!(c4.verdict, CheckVerdict::Proved, "nat_rec_lit0 failed: {:?}", c4.error);
        let ty_c5 = env.arena.app_n(eq_c, &[nat, app3, z_lit]);
        let val_c5 = env.arena.app_n(eq_refl, &[nat, z_lit]);
        let c5 = env.add_decl(
            Decl::Theorem { name: "nat_rec_lit3".into(), level_params: vec![], ty: ty_c5, val: val_c5 },
            10_000,
        );
        assert_eq!(c5.verdict, CheckVerdict::Proved, "nat_rec_lit3 failed: {:?}", c5.error);
    }

    #[test]
    fn let_bound_partial_app_spine_flattening_soundness() {
        let mut env = KernelEnv::new();
        env.init_primitives();
        let one = env.arena.levels.from_offset(1);
        let nat = env.arena.cnst("Nat", vec![]);
        let eq_c = env.arena.cnst("Eq", vec![one]);
        let eq_refl = env.arena.cnst("Eq.refl", vec![one]);
        let nat_add = env.arena.cnst("Nat.add", vec![]);
        let n2 = env.arena.lit_u64(2);
        let n3 = env.arena.lit_u64(3);
        let n5 = env.arena.lit_u64(5);
        let n6 = env.arena.lit_u64(6);
        // let f : Nat -> Nat := Nat.add 2 in f 3
        let f_ty = env.arena.arrow(nat, nat);
        let f_val = env.arena.app_n(nat_add, &[n2]);
        let b0 = env.arena.bvar(0);
        let f_body = env.arena.app(b0, n3);
        let let_expr = env.arena.let_expr("f", f_ty, f_val, f_body);
        // Positive: Eq Nat (let f := Nat.add 2 in f 3) 5 via Eq.refl 5
        let ty_pos = env.arena.app_n(eq_c, &[nat, let_expr, n5]);
        let val_pos = env.arena.app_n(eq_refl, &[nat, n5]);
        let pos = env.add_decl(
            Decl::Theorem { name: "let_partial_app_pos".into(), level_params: vec![], ty: ty_pos, val: val_pos },
            10_000,
        );
        assert_eq!(pos.verdict, CheckVerdict::Proved, "positive let partial-app failed: {:?}", pos.error);
        // Adversarial negative: Eq Nat (let f := Nat.add 2 in f 3) 6 must be rejected
        let ty_neg = env.arena.app_n(eq_c, &[nat, let_expr, n6]);
        let val_neg = env.arena.app_n(eq_refl, &[nat, n6]);
        let neg = env.add_decl(
            Decl::Theorem { name: "let_partial_app_neg".into(), level_params: vec![], ty: ty_neg, val: val_neg },
            10_000,
        );
        assert_eq!(neg.verdict, CheckVerdict::TypeError, "adversarial let partial-app must fail closed: {:?}", neg.error);
    }
}
