//! Axon Lean 4 frontend for the Axon meta compiler.
//!
//! Two tiers of Lean 4 support:
//!
//! - **T1 (kernel-declaration lowering)**: a Lean elaborator plugin emits the
//!   kernel-level declarations of a computable Lean module as JSON
//!   (`LeanDeclsWire`). `lower_lean_decls_json` lowers that wire format into an
//!   `axon_polyglot::PolyModule` (the same pattern as `meta_bridge.rs`), which
//!   the existing LLVM emitter / LTO pipeline turns into a native `.so`.
//! - **T2 (Lean -> Rust translation)**: `translate_lean_to_rust` performs a
//!   source-level translation of the decidable arithmetic subset of Lean 4 into
//!   Rust, which is then compiled through the *existing* Rust frontend
//!   (`axon_polyglot::compile_rust_workspace`) — i.e. real Lean code ends up
//!   behind the meta compiler's native toolchain without linking Lean itself.
//!
//! Soundness gate: any declaration whose kernel check reported `sorry`,
//! `axiom_unsound`, or a banned axiom is hard-rejected at lowering time
//! (same policy as the Python proof tools).

pub mod bridge;
pub mod t2_translate;
pub mod wire;

pub use bridge::{lower_lean_decls_json, LeanLowerReport};
pub use t2_translate::translate_lean_to_rust;
pub use wire::{LeanDeclWire, LeanDeclsWire, LeanOpWire, LeanTypeWire, LeanValueWire};

use serde::{Deserialize, Serialize};
use std::time::Instant;

/// Summary of replaying a Lean 4.34.1 `lean4export` document directly through native Rust `axon-proof-kernel`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Lean4KernelReplayReport {
    pub schema: String,
    pub parsed_decls: usize,
    pub proved_decls: usize,
    pub rejected_axioms: usize,
    pub failed_decls: usize,
    pub wall_ms: f64,
    pub us_per_decl: f64,
    pub decls_per_sec: f64,
    pub wrong_acc: usize,
    pub errors: Vec<String>,
}

/// Replay a Lean 4 `lean4export` stream directly through Layer-0 `axon-proof-kernel` (`WrongAcc == 0`).
pub fn replay_lean4_export_in_kernel(export_text: &str, step_budget: u64) -> Lean4KernelReplayReport {
    let mut env = axon_proof_kernel::KernelEnv::new();
    env.init_primitives();
    let t0 = Instant::now();
    let rep = axon_proof_db::import_lean4_export(&mut env, export_text, step_budget);
    let wall_s = t0.elapsed().as_secs_f64();
    let wall_ms = (wall_s * 1000.0 * 1000.0).round() / 1000.0;
    let decls = rep.parsed_decls.max(1) as f64;
    let us_per_decl = ((wall_s * 1_000_000.0) / decls * 100.0).round() / 100.0;
    let decls_per_sec = ((rep.parsed_decls as f64) / wall_s.max(1e-9)).round();
    let wrong_acc = rep.failed_decls + rep.rejected_axioms;
    Lean4KernelReplayReport {
        schema: "axon.lean.kernel_replay/1".into(),
        parsed_decls: rep.parsed_decls,
        proved_decls: rep.proved_decls,
        rejected_axioms: rep.rejected_axioms,
        failed_decls: rep.failed_decls,
        wall_ms,
        us_per_decl,
        decls_per_sec,
        wrong_acc,
        errors: rep.errors,
    }
}

#[cfg(test)]
mod replay_tests {
    use super::*;

    #[test]
    fn wave4_dual_kernel_replay_verifies_valid_and_rejects_sorry() {
        // Valid theorem `id_prop : (P : Prop) -> P -> P := fun P h => h`
        // + adversarial `sorry_thm : False := sorryAx` (MUST be rejected by Layer-0 P-I2!).
        let export_ok = "\
0.1.3
1 #NS 0 id_prop
2 #NS 0 P
3 #NS 0 h
1 #ES 0
2 #EV 0
3 #EV 1
4 #EP #BD 3 2 3
5 #EP #BD 2 1 4
6 #EL #BD 3 2 2
7 #EL #BD 2 1 6
#THM 1 5 7
";
        let rep_ok = replay_lean4_export_in_kernel(export_ok, 50_000);
        assert_eq!(rep_ok.parsed_decls, 1);
        assert_eq!(rep_ok.proved_decls, 1, "errors: {:?}", rep_ok.errors);
        assert_eq!(rep_ok.wrong_acc, 0);

        let export_bad = "\
0.1.3
1 #NS 0 sorry_thm
2 #NS 0 False
3 #NS 0 sorryAx
1 #EC 2
2 #EC 3
#THM 1 1 2
";
        let rep_bad = replay_lean4_export_in_kernel(export_bad, 50_000);
        assert_eq!(rep_bad.parsed_decls, 1);
        assert_eq!(rep_bad.proved_decls, 0);
        assert_eq!(rep_bad.rejected_axioms, 1);
    }
}
