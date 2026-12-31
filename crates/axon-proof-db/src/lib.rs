//! `axon-proof-db` — Content-Addressed MathDB (`axon-math.amdb`), Lean 4 `lean4export`
//! Bridge, Diamond-Free Instance Coherence (`P-I8`), and Hybrid Premise Retriever.

pub mod amdb;
pub mod bootstrap;
pub mod lean4_export;
pub mod retriever;

pub use amdb::{
    CoherenceReport, DeclMeta, InstanceCoherenceTable, MathDb, SimpDiscTree, AMDB_MAGIC,
    DEFAULT_AMDB_PATH,
};
pub use bootstrap::build_core_mathdb;
pub use lean4_export::{
    emit_p2m_type_eq_check, export_theorem_to_lean4, export_theorem_to_lean4_with_imports,
    import_lean4_export, import_motemath_modules_jsonl, Lean4ImportReport, ModuleImportReport,
};
pub use retriever::{PremiseHit, PremiseIndex};

#[cfg(test)]
mod tests {
    use super::*;
    use axon_proof_kernel::{CheckVerdict, KernelEnv};

    #[test]
    fn amdb_roundtrip_integrity_and_coherence_gate() {
        let mut db = build_core_mathdb();
        let coh = db.instances.verify_coherence();
        assert!(coh.coherent, "core hierarchy conflicts: {:?}", coh.conflicts);
        assert!(coh.instances_checked >= 20);

        // Diamond conflict must fail closed under P-I8!
        let conflict = db.instances.register_instance("Field", "Real", "bad.duplicate.instField");
        assert!(conflict.is_err());

        let tmp = std::env::temp_dir().join("axon_proof_db_test.amdb");
        let nbytes = db.save_to_file(&tmp).expect("save amdb");
        assert!(nbytes > 40);

        let loaded = MathDb::load_from_file(&tmp).expect("load amdb");
        assert_eq!(loaded.merkle_root, db.merkle_root);
        assert_eq!(loaded.meta.len(), db.meta.len());

        // Corrupted payload byte must be rejected by SHA-256 integrity check!
        let mut corrupted = std::fs::read(&tmp).unwrap();
        let last = corrupted.len() - 1;
        corrupted[last] ^= 0xFF;
        assert!(MathDb::from_bytes(&corrupted).is_err());
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn lean4_export_importer_verifies_valid_and_rejects_sorry() {
        let mut env = KernelEnv::new();
        env.init_primitives();

        // Valid lean4export stream: `theorem imp_id : forall (P : Prop), P -> P := fun P h => h`
        // AND an adversarial `#THM` using `sorryAx` which MUST be rejected by Layer 0!
        let export = "\
3.1.0
1 #NS 0 imp_id
2 #NS 0 P
3 #NS 0 h
4 #NS 0 bad_sorry
5 #NS 0 sorryAx
6 #NS 0 False
1 #ES 0
2 #EV 0
3 #EV 1
4 #EP #BD 3 2 3
5 #EP #BD 2 1 4
6 #EL #BD 3 2 2
7 #EL #BD 2 1 6
8 #EC 6
9 #EC 5
#THM 1 5 7
#THM 4 8 9
";
        let rep = import_lean4_export(&mut env, export, 10_000);
        assert_eq!(rep.parsed_decls, 2);
        assert_eq!(rep.proved_decls, 1, "errors: {:?}", rep.errors);
        assert_eq!(rep.rejected_axioms, 1);
        assert_eq!(rep.certificates[0].verdict, CheckVerdict::Proved);
        assert_eq!(rep.certificates[1].verdict, CheckVerdict::RejectedAxiom);

        let lean_src = export_theorem_to_lean4(
            "imp_id",
            &[("P".into(), "Prop".into()), ("h".into(), "P".into())],
            "P",
            "h",
            &rep.certificates[0].decl_hash,
        );
        assert!(lean_src.contains("theorem imp_id"));
        let p2m = emit_p2m_type_eq_check("imp_id", &[("P".into(), "Prop".into()), ("h".into(), "P".into())], "P");
        assert!(p2m.contains("by exact imp_id P h"));
        assert!(p2m.contains("#p2m_type_eq imp_id _p2m_spec_imp_id"));
        let full = export_theorem_to_lean4_with_imports(
            "exp_bound",
            &[("x".into(), "Real".into())],
            "Real.exp x ≥ 1 + x",
            "by linarith [Real.add_one_le_exp x]",
            &rep.certificates[0].decl_hash,
        );
        assert!(full.contains("import Mathlib.Analysis.SpecialFunctions.ExpDeriv"));
    }

    #[test]
    fn lean4_export_importer_roundtrips_inductive_ctor_and_rec() {
        // 1. Valid inductive `MyBool : Type` with ctors `MyBool.ff`, `MyBool.tt`, recursor `MyBool.rec`,
        //    and an iota-reduced theorem `Eq MyBool (MyBool.rec (fun _ => MyBool) MyBool.tt MyBool.ff MyBool.ff) MyBool.tt`.
        let mut env = KernelEnv::new();
        env.init_primitives();
        let valid_export = "\
0.1.3
1 #NS 0 MyBool
2 #NS 1 ff
3 #NS 1 tt
4 #NS 1 rec
5 #NS 0 motive
6 #NS 0 hff
7 #NS 0 htt
8 #NS 0 t
9 #NS 0 u
10 #NS 0 Eq
11 #NS 10 refl
12 #NS 0 mybool_iota_thm
1 #US 0
2 #UP 9
1 #ES 1
2 #EC 1
3 #EC 2
4 #EC 3
5 #ES 2
6 #EP #BD 8 2 5
7 #EA 6 3
8 #EA 6 4
9 #EV 0
10 #EV 1
11 #EV 2
12 #EV 3
13 #EA 9 3
14 #EA 10 4
15 #EA 12 9
16 #EP #BD 8 2 15
17 #EP #BD 7 14 16
18 #EP #BD 6 13 17
19 #EP #BD 5 6 18
20 #EL #BD 7 14 10
21 #EL #BD 6 13 20
22 #EL #BD 5 6 21
23 #EL #BD 7 14 9
24 #EL #BD 6 13 23
25 #EL #BD 5 6 24
26 #EC 4 1
27 #EL #BD 8 2 2
28 #EA 26 27
29 #EA 28 4
30 #EA 29 3
31 #EA 30 3
32 #EC 10 1
33 #EA 32 2
34 #EA 33 31
35 #EA 34 4
36 #EC 11 1
37 #EA 36 2
38 #EA 37 4
#IND 1 1 0 0 0 2 2 3
#CTOR 2 1 2 0 0 0
#CTOR 3 1 2 1 0 0
#REC 4 1 19 0 0 1 2 2 2 0 22 3 0 25 9
#THM 12 35 38
";
        let rep = import_lean4_export(&mut env, valid_export, 50_000);
        assert_eq!(rep.parsed_decls, 5, "errors: {:?}", rep.errors);
        assert_eq!(rep.proved_decls, 5, "errors: {:?}", rep.errors);
        assert_eq!(rep.failed_decls, 0, "errors: {:?}", rep.errors);

        // 2. Non-strictly-positive inductive `Bad : Type` with `Bad.mk : (Bad -> Prop) -> Bad` MUST fail P-I5!
        let mut env_bad = KernelEnv::new();
        env_bad.init_primitives();
        let bad_export = "\
0.1.3
1 #NS 0 Bad
2 #NS 1 mk
3 #NS 0 f
4 #NS 0 b
1 #US 0
1 #ES 0
2 #ES 1
3 #EC 1
4 #EP #BD 4 3 1
5 #EP #BD 3 4 3
#IND 1 2 0 0 1 1 2
#CTOR 2 1 5 0 0 1
";
        let rep_bad = import_lean4_export(&mut env_bad, bad_export, 50_000);
        assert_eq!(rep_bad.parsed_decls, 2);
        assert_eq!(rep_bad.failed_decls, 1, "expected PositivityError: {:?}", rep_bad.certificates);
        assert_eq!(
            rep_bad.certificates.last().map(|c| c.verdict),
            Some(axon_proof_kernel::CheckVerdict::PositivityError)
        );
    }

    #[test]
    fn hybrid_premise_retriever_ranks_relevant_theorems() {
        let db = build_core_mathdb();
        let idx = PremiseIndex::build(&db);
        assert!(idx.len() >= 4);
        let hits = idx.query("Nat.gcd 65537 3120 = 1 rsa crypto", Some("crypto"), 3);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].name, "std.math.crypto.rsa_e_coprime_phi_3120");
    }
}
