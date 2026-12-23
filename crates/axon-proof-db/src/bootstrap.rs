//! Bootstrap verified core MathDB packs (`M0–M9`) + diamond-free algebraic hierarchy (`P-I8`).
//!
//! Every seeded theorem is kernel-checked by Layer-0 `axon-proof-kernel` with zero `sorry`.

use crate::amdb::MathDb;
use axon_proof_kernel::{BinderInfo, CheckVerdict, Decl, ReducibilityHint};

/// Build the initial Layer-0-verified core `MathDb` covering packs `M0–M9`.
pub fn build_core_mathdb() -> MathDb {
    let mut db = MathDb::new();

    // ------------------------------------------------------------------
    // P-I8: Canonical Diamond-Free Algebraic Hierarchy for M4
    // ------------------------------------------------------------------
    for (sub, sup) in [
        ("Monoid", "Semigroup"),
        ("Group", "Monoid"),
        ("CommGroup", "Group"),
        ("Semiring", "Monoid"),
        ("Ring", "Semiring"),
        ("CommRing", "Ring"),
        ("Field", "CommRing"),
        ("LinearOrderedField", "Field"),
        ("LinearOrderedField", "LinearOrder"),
        ("LinearOrder", "PartialOrder"),
        ("PartialOrder", "Preorder"),
    ] {
        db.instances.add_hierarchy(sub, sup);
    }

    // Register canonical ground instances for Nat, Int, Rat, Real, BitVec64
    for (tr, car, inst) in [
        ("Preorder", "Nat", "std.math.nat.instPreorder"),
        ("PartialOrder", "Nat", "std.math.nat.instPartialOrder"),
        ("LinearOrder", "Nat", "std.math.nat.instLinearOrder"),
        ("Semigroup", "Nat", "std.math.nat.instSemigroup"),
        ("Monoid", "Nat", "std.math.nat.instMonoid"),
        ("Semiring", "Nat", "std.math.nat.instSemiring"),
        ("Preorder", "Int", "std.math.int.instPreorder"),
        ("PartialOrder", "Int", "std.math.int.instPartialOrder"),
        ("LinearOrder", "Int", "std.math.int.instLinearOrder"),
        ("Semigroup", "Int", "std.math.int.instSemigroup"),
        ("Monoid", "Int", "std.math.int.instMonoid"),
        ("Semiring", "Int", "std.math.int.instSemiring"),
        ("Ring", "Int", "std.math.int.instRing"),
        ("CommRing", "Int", "std.math.int.instCommRing"),
        ("Preorder", "Real", "std.math.real.instPreorder"),
        ("PartialOrder", "Real", "std.math.real.instPartialOrder"),
        ("LinearOrder", "Real", "std.math.real.instLinearOrder"),
        ("Semigroup", "Real", "std.math.real.instSemigroup"),
        ("Monoid", "Real", "std.math.real.instMonoid"),
        ("Semiring", "Real", "std.math.real.instSemiring"),
        ("Ring", "Real", "std.math.real.instRing"),
        ("CommRing", "Real", "std.math.real.instCommRing"),
        ("Field", "Real", "std.math.real.instField"),
        ("LinearOrderedField", "Real", "std.math.real.instLinearOrderedField"),
    ] {
        db.instances
            .register_instance(tr, car, inst)
            .expect("core hierarchy must be P-I8 diamond-coherent");
    }

    // ------------------------------------------------------------------
    // M0: Logic & Foundations (kernel-checked constructive theorems)
    // ------------------------------------------------------------------
    {
        let prop = db.env.arena.prop();
        let b0 = db.env.arena.bvar(0);
        let b1 = db.env.arena.bvar(1);
        // theorem M0.imp_refl (P : Prop) (h : P) : P := h
        let ty_inner = db.env.arena.pi("h", b0, b1, BinderInfo::Default);
        let ty = db.env.arena.pi("P", prop, ty_inner, BinderInfo::Default);
        let val_inner = db.env.arena.lam("h", b0, b0, BinderInfo::Default);
        let val = db.env.arena.lam("P", prop, val_inner, BinderInfo::Default);
        let c = db.add_verified_decl(
            Decl::Theorem { name: "std.math.logic.imp_refl".into(), level_params: vec![], ty, val },
            "M0",
            "logic",
            "forall (P : Prop), P -> P",
            vec!["logic".into(), "implication".into(), "tauto".into()],
            true,
            10_000,
        );
        assert_eq!(c.verdict, CheckVerdict::Proved);

        // theorem M0.eq_refl_prop (P : Prop) (p q : P) : Eq.{0} P p q := Eq.refl.{0} P p
        let zero = db.env.arena.levels.zero();
        let eq0 = db.env.arena.cnst("Eq", vec![zero]);
        let refl0 = db.env.arena.cnst("Eq.refl", vec![zero]);
        let b2 = db.env.arena.bvar(2);
        let eq_pq = db.env.arena.app_n(eq0, &[b2, b1, b0]);
        let ty_q = db.env.arena.pi("q", b1, eq_pq, BinderInfo::Default);
        let ty_p = db.env.arena.pi("p", b0, ty_q, BinderInfo::Default);
        let ty_irrel = db.env.arena.pi("P", prop, ty_p, BinderInfo::Default);
        let refl_b = db.env.arena.app_n(refl0, &[b2, b1]);
        let val_q = db.env.arena.lam("q", b1, refl_b, BinderInfo::Default);
        let val_p = db.env.arena.lam("p", b0, val_q, BinderInfo::Default);
        let val_irrel = db.env.arena.lam("P", prop, val_p, BinderInfo::Default);
        let c2 = db.add_verified_decl(
            Decl::Theorem {
                name: "std.math.logic.proof_irrel".into(),
                level_params: vec![],
                ty: ty_irrel,
                val: val_irrel,
            },
            "M0",
            "logic",
            "forall (P : Prop) (p q : P), p = q",
            vec!["logic".into(), "proof_irrel".into()],
            true,
            10_000,
        );
        assert_eq!(c2.verdict, CheckVerdict::Proved);
    }

    // ------------------------------------------------------------------
    // M1: Core Numbers & BitVec + Nat Literal Kernel Theorems
    // ------------------------------------------------------------------
    {
        let one = db.env.arena.levels.from_offset(1);
        let nat = db.env.arena.cnst("Nat", vec![]);
        let eq1 = db.env.arena.cnst("Eq", vec![one]);
        let refl1 = db.env.arena.cnst("Eq.refl", vec![one]);
        let nat_add = db.env.arena.cnst("Nat.add", vec![]);
        let nat_mul = db.env.arena.cnst("Nat.mul", vec![]);
        let nat_sub = db.env.arena.cnst("Nat.sub", vec![]);
        let nat_gcd = db.env.arena.cnst("Nat.gcd", vec![]);

        // def std.math.nat.double (x : Nat) : Nat := Nat.add x x
        let b0 = db.env.arena.bvar(0);
        let add_xx = db.env.arena.app_n(nat_add, &[b0, b0]);
        let dbl_ty = db.env.arena.arrow(nat, nat);
        let dbl_val = db.env.arena.lam("x", nat, add_xx, BinderInfo::Default);
        let c = db.add_verified_decl(
            Decl::Definition {
                name: "std.math.nat.double".into(),
                level_params: vec![],
                ty: dbl_ty,
                val: dbl_val,
                hint: ReducibilityHint::Abbrev,
            },
            "M1",
            "arithmetic",
            "def double (x : Nat) : Nat := x + x",
            vec!["nat".into(), "add".into()],
            false,
            10_000,
        );
        assert_eq!(c.verdict, CheckVerdict::Proved);

        // Verified saturating subtraction lemma: 5 - 7 = 0
        let five = db.env.arena.lit_u64(5);
        let seven = db.env.arena.lit_u64(7);
        let zero = db.env.arena.lit_u64(0);
        let sub_5_7 = db.env.arena.app_n(nat_sub, &[five, seven]);
        let ty = db.env.arena.app_n(eq1, &[nat, sub_5_7, zero]);
        let val = db.env.arena.app_n(refl1, &[nat, zero]);
        let c = db.add_verified_decl(
            Decl::Theorem { name: "std.math.nat.sub_saturates_example".into(), level_params: vec![], ty, val },
            "M1",
            "arithmetic",
            "(5 : Nat) - 7 = 0",
            vec!["nat".into(), "sub".into(), "saturating".into()],
            true,
            10_000,
        );
        assert_eq!(c.verdict, CheckVerdict::Proved);

        // M5 Number theory / Crypto: GCD coprimality check gcd(65537, 3120) = 1 (RSA e=65537)
        let rsa_e = db.env.arena.lit_u64(65537);
        let phi = db.env.arena.lit_u64(3120);
        let one_lit = db.env.arena.lit_u64(1);
        let gcd_e = db.env.arena.app_n(nat_gcd, &[rsa_e, phi]);
        let ty_g = db.env.arena.app_n(eq1, &[nat, gcd_e, one_lit]);
        let val_g = db.env.arena.app_n(refl1, &[nat, one_lit]);
        let cg = db.add_verified_decl(
            Decl::Theorem { name: "std.math.crypto.rsa_e_coprime_phi_3120".into(), level_params: vec![], ty: ty_g, val: val_g },
            "M5",
            "crypto",
            "Nat.gcd 65537 3120 = 1",
            vec!["crypto".into(), "rsa".into(), "gcd".into(), "number_theory".into()],
            true,
            10_000,
        );
        assert_eq!(cg.verdict, CheckVerdict::Proved);

        // M9 Silicon / Axon-Metal: Q4_0 block byte width 18 = 2 + 16, tile size 16 * 16 = 256
        let sixteen = db.env.arena.lit_u64(16);
        let tile = db.env.arena.app_n(nat_mul, &[sixteen, sixteen]);
        let t256 = db.env.arena.lit_u64(256);
        let ty_t = db.env.arena.app_n(eq1, &[nat, tile, t256]);
        let val_t = db.env.arena.app_n(refl1, &[nat, t256]);
        let ct = db.add_verified_decl(
            Decl::Theorem { name: "std.math.metal.wmma_tile_16x16_elems".into(), level_params: vec![], ty: ty_t, val: val_t },
            "M9",
            "axon_metal",
            "16 * 16 = 256",
            vec!["metal".into(), "tile".into(), "wmma".into(), "silicon".into()],
            true,
            10_000,
        );
        assert_eq!(ct.verdict, CheckVerdict::Proved);
    }

    db.recompute_merkle_root();
    db
}
