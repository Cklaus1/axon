# Axon Soundness Ledger (`axon.soundness_ledger/1`)

Modeled after Anthropic AnTT's `soundness-ledger.md` and Rattle's `THREAT_MODEL.md`. Every invariant listed below is **mechanically tested** in CI; every trusted assumption and known limitation is stated explicitly so nothing hides behind prose.

---

## 1. Mechanically Enforced Invariants

| Layer | ID | Invariant | Mechanical Gate | Primary Regression Test |
|---|---|---|---|---|
| **Axon Metal** | `V1–V15` | SSA-DAG typing, register alignment/constant-bus, FIFO `vmcnt`/`lgkmcnt`/`vscnt`, `noalias`+injectivity, SIMT uniform barriers, SysV ABI & `no_frame`, AVX `vzeroupper` lattice, safe div/shift, GFX11 `s_code_end`/256B align, KFD AQL backpressure, SASS `rd_bar`/`.reuse`, residency typing, CuTe bank conflicts, V15 `@constant_time` (forbids FP secrets & secret branches) | `verify_module_strict` (`crates/axon-metal/src/verify.rs`) | `cargo test -p axon-metal --lib` (`157` tests) |
| **Axon Metal** | `BP-1` | **Down-to-the-Bytes x86-64 Verification:** Independently decodes emitted raw bytes; rejects `syscall`/`int`/`hlt`/`rdmsr`/indirect branches, unbalanced `push`/`pop`/`rsp`, dirty YMM/ZMM at `ret`, invalid CFI targets, and unproved back-edges under `#[total]` | `verify_x86_64_bytes` (`crates/axon-metal/src/byte_verify.rs`) | `test_byte_verifier_rejects_forbidden_syscall_missing_vzeroupper_and_unbalanced_stack` |
| **Axon Metal** | `BP-2` | **BV64 Twin Equivalence & Bounds Elision:** Proves exact 64-bit bit-vector equivalence to reference twin + discharges `0 <= idx < len` from named `requires` clauses | `certify_x86_64_module`, `prove_bounds_elision` | `test_rattle_byte_proof_certificate_and_twin_smt_pass` |
| **Axon Metal** | `BP-3` | **Zero Vacuous / Misleading Contracts:** Rejects `AlwaysTrue`, duplicate clause names, contradictory `requires` bounds, `.new` in preconditions, unprefixed uppercase pattern shadowing (`Some LIMIT`), `#cfg`-toggled contracts, and any `ensures` surviving 10 adversarial output mutators | `lint_contract`, `redteam_contract_ensures` | `test_wave_r3a_opt_fallbacks_fuel_stack_depth_linter_redteam_and_build_env` |
| **Axon Metal** | `BP-4` | **Static Stack-Depth Freedom:** Sums frame bytes across the call graph; fails closed on unannotated recursion cycles or indirect calls; proves `max_stack_bytes <= stack_budget_bytes` | `prove_stack_depth` | `test_wave_r3a_opt_fallbacks_fuel_stack_depth_linter_redteam_and_build_env` |
| **Axon Metal** | `BP-5` | **Isolated Build Env & Specialization Fuel:** Rejects undeclared ambient host env reads; caps specialization copies/inlining/code growth with unified-ABI baseline fallback | `check_isolated_build_env`, `check_specialization_fuel` | `test_wave_r3a_opt_fallbacks_fuel_stack_depth_linter_redteam_and_build_env` |
| **Axon Core** | `AX-1..3` | **Surface Gradual Dialect & Safety Hierarchy:** `@[checked]` vs `@[verified]`, zero-cost `ghost` struct invariants, `requires`/`ensures` (`old`/`result`), and `@[total]` / `@[never_panics]` / `@[unconfined]` ambient-IO hierarchy | `crates/axon-core/src/{parser,checker,interp}.rs` | Wave R3B tests (`cargo test -p axon-core --no-default-features`) |
| **Axon OS** | `OS-I1..I9` | Immutable TCB, whole-device GPU-0 ⊥ GPU-1 isolation, immutable-gen CoW Worlds, single-use CAS promotion, daemon-derived epistemic routing, zero external toolchains, WAL ledger, authenticated capability socketpairs, taint-gated training harvest | `crates/axon-os` (`203` tests) | `cargo test -p axon-os --features metal --lib` |
| **Axon Proof** | `P-I1..P-I12` | Tiny Lean 4 CIC Layer-0 TCB (`< 4k LOC` + zero-solver `C1` LRAT / `C2` exact $\mathbb{Q}$ SOS-Farkas / `C3` cofactor checkers), transitive zero-sorry `VerdictAxioms`, synchronous per-decl verdicts, `P-I4` numeric extraction safety, strict positivity & termination, acyclic universes, persistent `/var/lib/axon-math/axon-math.amdb` RO `mmap`, diamond-free instance coherence, deterministic fuel, dual-kernel Lean 4 parity (`WrongAcc == 0`), `O1` falsification-first + anti-triviality gate, zero-trust compute oracles (`O1–O4`) | `crates/axon-proof-{kernel,db,engine}` (`docs/AXON_PROOF_AI_SPEC.md`) | `cargo test -p axon-proof-kernel -p axon-proof-db -p axon-proof-engine` |

---

## 2. Trusted Computing Base (TCB) & Explicit Assumptions

1. **Trusted:** Rust compiler (`rustc`) building `axon-metal`/`axon-core`/`axond`, Linux kernel syscalls (`Landlock`, `seccomp-bpf`, `cgroups v2`, KVM), CPU/GPU microarchitectural adherence to Intel/AMD/NVIDIA ISA manuals, and `VerifiedSandbox` `mmap`/`mprotect` transitions.
2. **FFI Boundary (`VerdictAxioms`):** Every foreign `Call` is explicitly recorded in `ByteProofCertificate.verdict_axioms.ffi_calls`; pure verified kernels assert `zero_axioms_pure == true`. Foreign code is isolated at runtime by `axond` Landlock or `< 15 ms` Firecracker KVM.
3. **Open / Tracked Edges (Honest Gaps):**
   - `verify_x86_64_bytes` covers the emitted x86-64 subset (unmodeled opcodes fail closed as `decode_failed = true`); raw RDNA 3.5 / SASS binary decoding is tracked under `V10`/`V12` rather than a full GPU ISA emulator.
   - Surface `.ax` `@[total]` proves static absence of IO/panics and enforces bounded runtime loop budgets in `interp.rs`; full inductive termination proofs for arbitrary general recursion remain future work.
