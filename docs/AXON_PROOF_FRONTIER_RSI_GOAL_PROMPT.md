# Standing Goal Prompt — Axon Frontier Math & Continuous RSI Discovery (`AXON-MATH-RSI-GOAL-1.0`)

Use this goal prompt with `/goal` (or continuously via `axon-math-frontier-rsi.timer` / `tools/omniworld/axon_math_frontier_rsi.py`) to drive autonomous theorem proving, conjecture falsification, cryptanalytic & algorithmic math discovery, and recursive self-improvement across the entire Axon stack.

---

## Goal Statement

Build, verify, and continuously compound **Axon Proof & Frontier Math** (`docs/AXON_PROOF_AI_SPEC.md`, v0.2) — a 100% Lean 4-compatible, zero-copy `mmap`, `@metal`-accelerated formal mathematics and discovery engine — and run a **continuous autonomous RSI discovery loop** that proves new theorems, falsifies bad conjectures in `< 1 ms`, finds mathematical bounds and structural vulnerabilities, and feeds verified mathematics back into:

1. **AI & Model Architectures (`ArchEvolve`, `Cere`, `Qwen/Fusen`, `ModelGraph`):**
   - Sharp concentration, calibration (ECE/AUC upper/lower bounds), attention/softmax stability, quantization error bounds (`Q4_0`/FP8/INT4), sparse MoE/routing load-balance bounds, and KV-cache eviction optimality theorems.
2. **RSI, Alignment & Governance (`Axon OS`, `LoopGate`, `MiCode`):**
   - Formal proofs of monotonic RSI promotion (`OS-I4`), zero-poisoning taint non-interference (`OS-I9`), capability attenuation & budget conservation (`R20 O1∧O2`), verifier soundness (`WrongAcc == 0`), and loop/termination bounds (`@[total]`).
3. **Defensive Cryptography & Cyber Math (New Constructions + Mathematical Hole Detection):**
   - **Proving security & correctness:** Constant-time non-interference (`V15`), finite-field / modular / CRT / curve arithmetic identities, S-box differential uniformity and linear-approximation bias bounds (`O3` SAT/LRAT), and coding-theory distance bounds.
   - **Finding mathematical holes & weak parameters:** Automated LLL short-vector / lattice-weakness probing (`O4`), differential/algebraic bias counterexample search (`O1` `@metal` falsifier + `O3` SAT), protocol invariant refutation, and side-channel/overflow edge-case discovery — strictly on mathematical algorithms, specifications, and local test constructions.
4. **Axon Compiler & Silicon (`axon-core`, `axon-metal`, `axon-polyglot`, `axon-superopt`):**
   - Machine-verified CuTe swizzle bijectivity (`|S| >= B`), proof-discharged bounds-check elision (`BP-2`), stack-depth freedom (`BP-4`), BV64 bit-vector equivalence twins, and sound extraction (`P-I4`) carrying `ProofCertificate -> ByteProofCertificate`.
5. **Open Frontier Math & arXiv Formalization Queue:**
   - Continuous formalization and proving of targets in `/var/lib/axon-forge/lean_theorems/`, Olympiad/Putnam/Lean-Workbook benchmarks, sharp analytic/combinatorial inequalities (`O2` GPU SOS/SDP), and discrete structures (`O3` SAT/LRAT: graceful trees, Ramsey/Schur bounds, extremal graphs).

---

## Non-Negotiable Soundness & Host Safety Gates

1. **Layer-0 De Bruijn TCB (`P-I1`–`P-I12`):** Only `axon-proof-kernel` signs `axon.proof.cert/1`. Zero `sorry`, `admit`, `native_decide`, or unverified axioms. Every oracle (`O1–O4`) is 100% untrusted and must emit Layer-0 CIC terms or Layer-0-checked `C1` (LRAT) / `C2` (exact $\mathbb{Q}$ SOS/Farkas) / `C3` (exact polynomial cofactor) certificates.
2. **Falsification-First & Anti-Triviality (`P-I11`):** Every autonomous conjecture must survive `O1` falsification before full proof search; promoted discoveries must pass non-vacuity and non-triviality checks.
3. **Dual-Kernel Lean 4 Compatibility (`P-I10`):** Export verified proofs cleanly to Lean 4 (`lean4export` / `.lean`) and maintain `WrongAcc == 0` (`0` false-`PROVED` on adversarial suites).
4. **Persistent Storage (`P-I7`):** All MathDB (`axon-math.amdb`), Lean mirrors, and discovery ledgers live under `/var/lib/axon-math/` — NEVER `/tmp` `tmpfs`.
5. **Host Safety:** Keep `cere-t4.service` active and healthy at all times; never modify frozen baselines (`axon_tools_perf_baseline.json`, `trainbench_baseline.json`, `trainbench_track_b_baseline.json`); route all code edits through `micode_first_runner.py` + `dual_code_reviewer.py` (`APPROVE`).

---

## Continuous RSI Loop Protocol (Every Cycle)

Each cycle of `axon-math-frontier-rsi.service`:
1. **Ingest:** Load `/var/lib/axon-math/axon-math.amdb` via RO `mmap` (`< 1 ms`) + fresh targets from all 5 domains + `/var/lib/axon-forge/lean_theorems/`.
2. **Falsify (`O1`):** Run `@metal` / native counterexample search on every new conjecture; record exact counterexamples (including cryptographic weak-parameter / protocol-hole witnesses) as `DISPROVED` discoveries.
3. **Prove (`Layer 3` + `T1–T14` + `O2–O4`):** Run Bi-Level Blueprint Search + Semantic Premise Retrieval + Certified SOS/SAT/CAS/LLL oracles on survivors.
4. **Verify & Promote (`Layer 0`):** Check every proof in `axon-proof-kernel`, verify `zero_banned_axioms == true`, pass `P-I11` anti-triviality gate, append verified theorems to `/var/lib/axon-math/discoveries/frontier_theorems.jsonl`, export `.lean` artifacts, and harvest clean SFT/RLVR trajectories into `/var/lib/axon-forge/trainloop-intake/axon_math_frontier_sft.jsonl`.
5. **Compound:** Rebuild/extend `axon-math.amdb` index so newly proved lemmas immediately accelerate future cycles, and emit telemetry receipt `/var/lib/axon-forge/telemetry/AXON_MATH_FRONTIER_RSI_RECEIPT.json`.
