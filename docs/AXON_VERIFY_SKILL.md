---
name: axon-verify
description: Write, contract, and down-to-bytes verify Axon (.ax) and Axon Metal (@metal) code with named requires/ensures clauses, bounds-check elision, BV64 SMT twin equivalence, and ByteProofCertificate.
---

# Axon Contract & Down-to-Bytes Verification Skill

Modeled after Anthropic Rattle's agent-proof loop (`requires`/`ensures`, reference twins, explicit axioms, mutation-kill vacuity checks), streamlined for Axon's `< 1 ms` zero-LLVM pipeline and multi-target silicon (`x86_64`, `gfx1151`, `sm_120`, `wasm32`).

## The Fast Verification Loop
1. **Write a simple Reference Twin** (clean scalar `.ax` or `MetalModule` spec).
2. **Attach named contracts (`ContractSpec`):**
   - `requires in_bounds { idx < len }` — proves slice access safe and elides runtime bounds checks (`prove_bounds_elision`).
   - `ensures matches_twin { result == twin(args) }` — links optimized SIMD/AVX-512/GPU kernels to the simple spec.
   - `is_total = true` — requires loop-free or bounded counted-loop CFG (no unproved infinite back-edges in emitted bytes).
3. **Run `certify_x86_64_module(module, contract, Some(twin))`:**
   - Runs `verify_module_strict` (V1–V15), zero-LLVM `emit_metal_x86_64`, independent raw-byte decode (`verify_x86_64_bytes`), pure-Rust BV64 SMT equivalence + CEGIS counterexamples, and live `VerifiedSandbox` parity (`WrongAcc == 0`).
4. **Never game a contract:**
   - Never weaken `ensures` to `AlwaysTrue` — the adversarial **mutation-kill check** (`vacuity_mutation_killed`) automatically rejects vacuous contracts.
   - Inspect `cert.verdict_axioms.axioms_used` (`zero_axioms_pure == true` for pure kernels).
5. **Apply `FixHint`s deterministically:**
   - `BOUNDS_PROOF_MISSING` → add `requires in_bounds { idx < len }`.
   - `AVX_DIRTY_AT_RET` → insert `MetalOp::VZeroUpper` before `MetalOp::Ret`.
   - `STACK_UNBALANCED` → balance callee-saved `push`/`pop` and `sub/add rsp`.
   - `TWIN_SMT_MISMATCH` → inspect `cert.cegis_counterexample` and align bit-width / wrapping semantics.
   - `VACUOUS_CONTRACT` → tighten `ensures` so mutating the output fails the postcondition.
