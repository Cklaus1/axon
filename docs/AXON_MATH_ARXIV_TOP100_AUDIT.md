# Axon Math — Top 100 NAS arXiv Papers Audit & Diminishing-Returns Cutoff

**Date:** 2026-12-19  
**Corpus Scanned:** `/mnt/nas/AI-Dev/research/daily_papers/` (`10,287` cataloged papers: `2,962` `math.jsonl`, `671` `verifier.jsonl`, `57` `formal_prover.jsonl`, `303` scored relevant `>= 5`; full Top 100 audited).

---

## 1. Executive Verdict & Diminishing-Returns Cutoff

**Yes — selectively apply ONLY the 11 unapplied high-ROI papers (4 compact upgrade clusters `U1–U4`), and STOP there.**

Auditing all 100 ranked papers revealed a sharp empirical diminishing-returns curve:
- **Ranks `#1–#38` (score `11–26`):** High concentration of genuinely actionable formal-proving, kernel-safety, falsification, and discovery architectures.
- **Ranks `#39–#75` (score `9–11`):** ~70% redundant RLVR/PRM variants; only **6** standout non-redundant ideas (`HorizonMath`, `Evolution Fine-Tuning`, `Absolute Zero`, `SwS`, `Beyond Solver Verdicts`, `rStar-Math`).
- **Ranks `#76–#100` (score `7–8`):** ~85% diminishing returns / off-domain; only **4** distinct gems (`DeepSeekMath-V2`, `Numina-Lean-Agent`, `SwarmEvolve`, `Leakage Containment by Typing`).
- **Total Breakdown Across Top 100:**
  - **7 papers ALREADY applied** in `axon-proof` (`80bcaf042` + `31ca295df`).
  - **11 distinct high-ROI papers (`U1–U4`) WORTH applying next** (clean, compounding impact on discovery rate, crypto/GPU verification, and local RLVR sample efficiency).
  - **82 papers to SKIP** (generic RL optimizer tweaks, VLM/GUI/robotics, superseded surveys, or single-theorem formalizations that belong as benchmark inputs, not engine complexity).

---

## 2. Already Shipped in Axon Proof (7 Papers)

| Rank | arXiv ID | Paper | Shipped In |
|---:|---|---|---|
| 1 | `2410.16429` | *Pantograph: M2M Interaction Interface for Theorem Proving* | `crates/axon-proof-engine/src/search.rs` (O(1) persistent `GoalStateId` API) |
| 7 | `2611.17287` | *Negative-Only Policy Optimization for One-Sided Verifiable Rewards* | `tools/omniworld/axon_math_frontier_rsi.py` (`axon_math_negative_only_rlvr.jsonl` from `O1`) |
| 9 | `2609.28603` | *Learning to Discover Interesting Mathematics* | `crates/axon-proof-engine/src/domains.rs` (`score_interestingness` critic) |
| 23 | `2612.17783` | *QED_LEAF: Release Gate for Lean 4 with Proved Decision Policy* | `domains.rs` + `axon-proof-kernel` (`statement_sha256` + zero-sorry TCB gate) |
| 42 | `2612.22173` | *The Ascon S-box Needs Exactly 15 NCT Gates* (+ `2612.29063` CryptoBench-SC & `2612.22348` ALCHEMY) | `oracle_sat.rs` (NIST `ASCON_SBOX` 5-bit LRAT) + `domains.rs` (Kyber/NTT `F_q`) |
| 51 | `2609.11085` | *Beyond Solver Verdicts: Generative Reward Models for Autoformalization* | `axon_math_frontier_rsi.py` (`vpu_faithfulness_check` anti-VPU gate) |
| — | `2612.18636` | *Every Convex Ternary Sextic Is a Sum of Squares* | `domains.rs` + `oracle_sos.rs` (degree-6 ternary convex sextic `C2` SOS proof) |

---

## 3. Recommended to Apply Next — 4 High-ROI Clusters (11 Papers)

### `U1` — First-Mistake Step-Level Process Rewards & Flaw-Aware RLVR
- **Papers:** `#25` `2609.02817` (*Cliff: Learning Process Rewards from the First Mistake*), `#20` `2505.15960` (*Training Step-Level Reasoning Verifiers with Formal Verification Tools*), `#37` `2610.22448` (*Lean4AgenticRL: Multi-Level Process Rewards*), `#60` `2510.22543` (*FAPO: Flawed-Aware Policy Optimization*).
- **Exact Change in Axon Math:** Emit **first-mistake step-level PRM tuples** `(goal_state, valid_prefix, first_failing_tactic, ProofFixHint, counterexample)` from `ProofSession` into `/var/lib/axon-forge/trainloop-intake/axon_math_cliff_prm.jsonl`, giving local `micode`/`cere` trainers exact step attribution instead of sparse whole-proof 0/1 rewards.
- **ROI:** **Very High** — multiplies RLVR learning per trajectory without slowing the kernel.

### `U2` — Self-Play Weakness-Driven & Zero-Data Conjecture Synthesis
- **Papers:** `#74` `2505.03335` (*Absolute Zero: Reinforced Self-Play with Zero Data*), `#71` `2506.08989` (*SwS: Self-Aware Weakness-Driven Problem Synthesis*), `#67` `2508.14029` (*Beyond Pass@1: Variational Problem Synthesis*), `#8` `2507.02726` (*Bourbaki: Self-Generated Goal-Conditioned MDPs*).
- **Exact Change in Axon Math:** Add a **Weakness-Driven Conjecture Synthesizer** in `axon-proof-engine` that inspects `unsolved` / high-margin conjectures, mutates degree/variables/hypotheses toward the **25–50% learnability sweet spot** (Absolute Zero + SwS), filters out false mutations in `7 µs` via `O1` (feeding Negative-Only RLVR!), and proves survivors via `O2`/`O3`/`O4` to continuously expand `axon-math.amdb` without human seed prompts.
- **ROI:** **Very High** — turns our adaptive `BOOST` loop into a genuine infinite-horizon mathematical discovery engine.

### `U3` — Multi-Perspective Parallel Search & Judge-First Triage
- **Papers:** `#17` `2505.10962` (*MPS-Prover: Multi-Perspective Search*), `#19` `2507.06804` (*Decoupled IMO Reasoning & Proving*), `#33` `2507.23726` (*Seed-Prover*), `#30` `2601.08468` (*JudgeRLVR: Judge First, Generate Second*), `#89` `2601.14027` (*Numina-Lean-Agent*), `#90` `2511.22570` (*DeepSeekMath-V2: Self-Verifiable Math*).
- **Exact Change in Axon Math:** Upgrade `ProofSession::prove_conjecture` with:
  1. **Judge-First triage (`JudgeRLVR`):** Always run `7 µs` `O1` + `P-I11` vacuity + `amdb` retrieval *before* invoking heavy `O2`/`O3`/`O4` or LLM calls.
  2. **Multi-Perspective Blueprint Search (`MPS-Prover` / `Seed-Prover`):** Fan out parallel perspectives (algebraic cofactor `O4`, inequality SOS `O2`, discrete SAT `O3`, and case-split/lemma decomposition) over O(1)-forked `GoalStateId`s.
- **ROI:** **High** — solves harder multi-step Olympiad/research goals that single-order tactic cascades miss.

### `U4` — Verified Crypto Assembly, GPU Kernels, Typing Leakage & Cross-Domain Transfer
- **Papers:** `#4` `2612.05654` (*TensorLean: Production GPU Kernels*), `#2` `2603.14628` (*s2n-bignum-bench: Low-Level Crypto Assembly*), `#97` `2612.26404` (*Leakage Containment by Typing*), `#43` `2603.15617` (*HorizonMath: Discovery Benchmark*), `#5` `2611.21421` (*AuXSpec: Executable Postconditions*), `#52` `2606.29082` (*Evolution Fine-Tuning: 371 Opt Tasks Across GPU Kernels & Open Math*).
- **Exact Change in Axon Math:**
  1. **`s2n-bignum` Multi-Limb Crypto Verification Suite:** Formal carry-chain, Montgomery reduction, and constant-time masking proofs extracted to `axon-metal` `ByteProofCertificate` (`V15` `@constant_time` + `Leakage Containment by Typing`).
  2. **`TensorLean` GPU Kernel Suite:** Tile-stride injectivity, bank-conflict freedom (`V14`), and fused attention/GEMM layout proofs in `M9`.
  3. **`HorizonMath` Open-Discovery Tracking + `Evolution Fine-Tuning` Cross-Harvest:** Score genuine open-problem progress separately from routine regressions, and share verified SFT/RLVR pairs across `axon-metal` kernel evolution and `axon-proof` math discovery.
- **ROI:** **High** — directly targets your core pillars (AI/ArchEvolve, Cyber/Crypto, Axon Metal, Frontier Math).

---

## 4. Explicit Diminishing-Returns Cutoff — 82 Papers Skipped (Why)

| Category | Count | Representative Papers in Top 100 | Decision |
|---|---:|---|---|
| **Generic RLVR / PPO / GRPO Optimizer Tweaks** | ~35 | `S3AC` (`2610.35518`), `DiPO` (`2604.13902`), `GRAIL` (`2606.04889`), `Bellman PO` (`2609.15987`), `IFDECORATOR` (`2508.04632`), `DStreamer` (`2612.04814`), `PocketRL` (`2611.37942`), `MarsRL` (`2511.11373`), `Tree-Aware Posterior` (`2610.23181`) | **SKIP for Axon Math** (belongs in generic TrainLoop RL, not math engine) |
| **Multimodal / VLM / GUI / Robotics / Domain-Specific** | ~18 | `PixelProof` (`2612.04657`), `TrustGeoGen` (`2504.15780`), `CUA-Gym` (`2605.25624`), `LEAP` (`2611.36564`), `OpenPhysics-Bench` (`2612.18501`), `Symbolic Graphics` (`2509.05208`), `Econometrics in Lean` (`2612.25815`) | **SKIP** (outside core Axon Math domains) |
| **Superseded Baselines / Surveys / Diagnostic Warnings** | ~15 | `DeepSeek-Prover v1/v1.5`, `Goedel-Prover`, `Leanabell-Prover`, `miniF2F Revisited` (`2511.03108`), `False Lean 4 Reports` (`2612.02471`), `Pitfalls of Verifiers` (`2505.22203`), `One Token to Fool LLM-Judge` (`2507.08794`) | **SKIP code** (warnings already enforced by `WrongAcc == 0` Layer-0 TCB; use benchmarks only) |
| **Single-Theorem / Narrow Formalizations** | ~14 | `Flexible Atom Conjecture` (`2612.27020`), `Distance-hereditary graphs` (`2612.29324`), `Distributed Protocols` (`2612.22330`), `SystemVerilog RTL` (`2612.17179`), `Last-Iterate Regret` (`2612.22793`) | **FEED AS BENCHMARKS ONLY** via `axon-theorem-intake`, not new engine code |

---

## 5. Full Ranked Index Reference

The full machine-readable Top-100 dataset (titles, arXiv IDs, dates, scores, matched tags, and abstracts) was extracted from `/mnt/nas/AI-Dev/research/daily_papers/` (`303` total papers scored `>= 5`). Re-runnable any time against future NAS daily paper drops to catch genuinely novel breakthroughs without bloating the engine.
