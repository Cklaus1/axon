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
    fn hybrid_premise_retriever_ranks_relevant_theorems() {
        let db = build_core_mathdb();
        let idx = PremiseIndex::build(&db);
        assert!(idx.len() >= 4);
        let hits = idx.query("Nat.gcd 65537 3120 = 1 rsa crypto", Some("crypto"), 3);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].name, "std.math.crypto.rsa_e_coprime_phi_3120");
    }
}
