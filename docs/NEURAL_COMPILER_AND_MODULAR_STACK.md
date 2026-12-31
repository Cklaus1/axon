# Axon Mixture of Modules (`MoM`) & Neural Compiler — Architecture, Usage & Empirical Lessons

**Date:** 2026-12-27 | **Architecture Name:** **Mixture of Modules (`MoM`)** (`MoE → MoM`) | **Scope:** Weight-Space Compilation (`axon neural-compile` / `NC-01–NC-06`), Unified Module Registry & Diversity Composer, 21-Axis Frontier Model Capability Extraction, Shard-Streaming NAS Extraction & `CereWorld-35B` `MoM` Decomposition, Trace-Driven OS Policy Lab, and Split-Tier Engram+IHC Scaling Findings.

---

## 1. Architecture Overview: From `MoE` to **Mixture of Modules (`MoM`)**

Classic Mixture-of-Experts (`MoE`) welds hundreds of anonymous, homogeneous SwiGLU FFN matrices permanently into one 100–500 GB monolith. **Axon Mixture of Modules (`MoM`)** generalizes `MoE` into a plug-and-play modular architecture: an intact, compact **Shared Generalist Core** (e.g., `Qwen4-35B`'s `2.43 GiB` attention/GDN spine) paired with sparse conditional routing over **hot-swappable, independently versioned, heterogeneous modules**:

1. **Exact deterministic code & compiled weight circuits** for hard rules, invariants, safety gates, and finite state machines (`axon-core`, `axon neural-compile`, `axon_neural_compiler.py`).
2. **Learned neural specialists, grafts & hidden-state critics** for perception, statistical prediction, and judgment (`CereWorld-35B`, ArchEvolve Stage-4 champions, DFly speculative drafter, 6-head critics).
3. **Search, optimization & verifier-gated offline dreaming** (`archevolve_code.py`, `archevolve_macro_genome.py`, `axon_os_policy_lab.py`, nightly verified dreamers).

```mermaid
flowchart TD
    AX[".ax Refinement-Typed Pure Fn"] --> NC["axon neural-compile (Rust)"]
    NC --> ST["weights.safetensors + SHA-256 manifest.json"]
    ST --> PY["axon_neural_compiler.py (NC-01..NC-06)"]
    PY --> HYB["HybridCompiledResidual / BatchCompiledTokenMixerSeed"]
    HYB --> AE["ArchEvolve / CereWorld Candidates"]
    NAS["Audited NAS Open-Weight Models (Ling-3.3 / Hy4.1)"] --> EXT["axon_capability_extractor.py (21-Axis Inventory)"]
    EXT --> REG["axon_module_composer.py (SQLite Registry + TIES + Pareto Gate)"]
    AE --> S4["archevolve_stage4_promoter.py"]
    S4 --> REG
    TEL["Live Host Telemetry (axon_rsi_guard_events.jsonl)"] --> LAB["axon_os_policy_lab.py (Zero-Mutation Simulators)"]
```

### Shipped Components

| Component | File(s) | Key Commits |
|---|---|---|
| **Native `.ax` → Fixed-Weight Neural Compiler** | `crates/axon-core/src/neural_compile.rs`, `crates/axon-core/src/lib.rs`, `crates/axon-core/src/main.rs`, `examples/neural_compile/shield_gpu_admission.ax` | `16a79a6f2`, `67c639139`, `320d0095b` |
| **Python Weight-Space Compiler & `NC-06` Hybrid Seeds** | `tools/forge_inkling_eval/axon_neural_compiler.py` | `74acec4d1`, `320d0095b` |
| **Unified SQLite Module Registry, Workspace V0 & TIES/Pareto Composer** | `tools/forge_inkling_eval/axon_module_composer.py`, `tools/forge_inkling_eval/archevolve_stage4_promoter.py` | `5e1b6c0ca`, `320d0095b` |
| **21-Axis Frontier Model Capability Inventory & MoE Extractor** | `tools/forge_inkling_eval/axon_capability_extractor.py` | `ffacc7d51`, `a282ce226`, `66a112b33`, `57fe57e36`, `7d4dc0332`, `7a9c14e39`, `229b7e2de`, `6a8d024fe` |
| **Trace-Driven OS Policy Lab, Kuhn CFR & Compositional Benchmark** | `tools/forge_inkling_eval/axon_os_policy_lab.py` | `feddb7ffc`, `a282ce226`, `66a112b33` |
| **ArchEvolve Reliability, Monotonic MAP-Elites & Macro Genome Timer** | `tools/forge_inkling_eval/archevolve_llm_topology_synth.py`, `tools/forge_inkling_eval/archevolve_code.py`, `tools/forge_inkling_eval/archevolve_macro_genome.py`, `/etc/systemd/system/axon-archevolve-macro-genome.{service,timer}` | `3f14a7d2b` |
| **Split-Tier CPU-Table / GPU-Gate Engram+IHC** | `tools/cere_intelligence/engram_ihc_cpu_sidecar.py`, `tools/forge_inkling_eval/axon_train_smallmodel.py` | `98de557a6`, `d9c4a8d81`, `f1c6cab10` |
| **Shard-Streaming NAS Extractor & `MoM` Slicer** | `tools/forge_inkling_eval/nas_safetensors_extractor.py`, `tools/forge_inkling_eval/cereworld_35b_modular_decomposer.py` | `1de80ff0b`, `12aa06cf1` |
| **Permanent Seam & Schema Invariant Suite (Selective D)** | `tests/test_neural_stack_invariants.py` | `6fef6f1e7` |
| **v4 Hadamard-64 Fleet Smelter + Rust AVX-512 FWHT-64 / INT4-g64 Packer & Fused INT8 Router GEMV** | `crates/axon-metal/src/ffi.rs`, `tools/forge_inkling_eval/axon_blueprint_hybrid_builder.py`, `tools/forge_inkling_eval/mom_v4_hadamard_fleet_smelter.py` | `ed9c00026`, `baef84db1`, `41bd8fae9`, `a69d6b93a` |
| **5-Family Residual-Gated Multi-Layer Chimera Suite & Optimal-Depth Task Eval** | `tools/forge_inkling_eval/mom_chimera_multilayer_suite.py`, `tools/forge_inkling_eval/mom_real_prompt_eval.py`, `tools/forge_inkling_eval/mom_chimera_depth_and_task_eval.py` | `faf4a6e57`, `14633ecbb`, `42a0a35e9` |
| **`MoMEvolve` Phylogenetic Niche League & Autonomous 6h CPU RSI Timer** | `tools/forge_inkling_eval/mom_niche_league_tournament.py`, `/etc/systemd/system/axon-momevolve.{service,timer}` | `3eba7a24c`, `0fcdf8e46` |
| **Zero-GPU `MoM` HTTP Sidecar + Online Contextual Bandit + Thermal Mixed-Precision `MoM`** | `tools/forge_inkling_eval/mom_http_sidecar.py`, `tools/forge_inkling_eval/mom_forge_bandit_router.py`, `tools/forge_inkling_eval/mom_thermal_mixed_precision.py` | `9dde6de5d`, `f3c391826` |
| **Fleet-Wide 40L `.ax` Circuit Crystallizer & `CX-36` Bidirectional Neural Compiler Hardening** | `tools/forge_inkling_eval/mom_circuit_crystallizer.py`, `crates/axon-core/src/neural_compile.rs`, `tools/forge_inkling_eval/axon_neural_compiler.py` | `8443ad4cc`, `95be64ae1` |

---

## 2. Quick CLI Usage

### Compile a Pure Refinement-Typed `.ax` Function to Exact Neural Weights
```bash
# Build fast interpreter + neural-compile CLI (sub-second, zero LLVM / zero new deps)
cargo build -p axon-core --no-default-features --bin axon

# Compile pure bounded .ax policy -> standard HuggingFace weights.safetensors + manifest.json
./target/debug/axon neural-compile examples/neural_compile/shield_gpu_admission.ax \
  --fn admit_gpu_job \
  --out /var/lib/axon-forge/telemetry/neural_compiled/shield_gpu_admission \
  --json

# Load & tamper-verify the Rust-emitted safetensors directly in PyTorch
python3 tools/forge_inkling_eval/axon_neural_compiler.py \
  --verify-artifact /var/lib/axon-forge/telemetry/neural_compiled/shield_gpu_admission
```

### Run All CPU-Hermetic Self-Tests & Live Analytics
```bash
# Weight-space compiler (NC-01..NC-04, NC-06 hybrid residual, batched [B,T,D] seed, BFS benchmark)
python3 tools/forge_inkling_eval/axon_neural_compiler.py --self-test

# Unified SQLite ModuleRegistry, SymbolicWorkspace V0, TIES-merge & strict Pareto gate
python3 tools/forge_inkling_eval/axon_module_composer.py --self-test

# 21-Axis capability inventory & micro-extractors + live NAS frontier audits
python3 tools/forge_inkling_eval/axon_capability_extractor.py --self-test
python3 tools/forge_inkling_eval/axon_capability_extractor.py \
  --full-inventory /mnt/nas/Models/hf-research/profiles/ling-3.3-flash.audit.json \
  --out /var/lib/axon-forge/telemetry/NAS_FULL_CAPABILITY_INVENTORY_LING33.json
python3 tools/forge_inkling_eval/axon_capability_extractor.py \
  --full-inventory /mnt/nas/Models/hf-research/profiles/tencent-hy4.1-flash.audit.json \
  --out /var/lib/axon-forge/telemetry/NAS_FULL_CAPABILITY_INVENTORY_HY41.json

# OS Policy Lab (cache/GPU broker simulators, Kuhn CFR exploitability, OOD compositional benchmark)
python3 tools/forge_inkling_eval/axon_os_policy_lab.py --self-test
python3 tools/forge_inkling_eval/axon_os_policy_lab.py \
  --replay-guard-jsonl /var/lib/axon-forge/telemetry/axon_rsi_guard_events.jsonl \
  --out /var/lib/axon-forge/telemetry/AXON_OS_POLICY_REAL_TRACE_REPORT.json
```

---

## 3. Canonical 21-Axis Frontier Model Capability Inventory

Every audited open-weight model is inventoried across 21 orthogonal extraction axes in `axon_capability_extractor.py` (`schema: axon.model_capability_inventory/1`):

| # | Axis | Primary Extraction Method | Extractability Class |
|---|---|---|---|
| 1 | `structural_subsystems` | Causal ablation + structured pruning | Direct weight harvest |
| 2 | `domain_skills` | Causal expert ablation + matched-budget RLVR recovery | Direct weight harvest |
| 3 | `reasoning_frameworks` | Verified trajectory distillation (decompose/verify, search, counterfactuals) | Behavioral distillation |
| 4 | `metacognition` | Controller + hidden-state calibration/abstention heads (NOT a weight slice) | Direct head harvest |
| 5 | `latent_verifiers_prm` | Hidden-state step-PRM & failure-mode probe heads | Direct head harvest |
| 6 | `memory_and_drafters` | Direct harvest of `per_layer_embedding` Engram tables & `speculative_drafter` | Direct weight harvest |
| 7 | `cross_modal_bridges` | Standalone `vision_encoder` / `audio_encoder` + Workspace V1 latent adapters | Direct weight harvest |
| 8 | `world_model_priors` | Counterfactual rollout & state-transition distillation | Behavioral distillation |
| 9 | `steering_and_refusal` | Low-rank activation steering vectors (`~16 KB` each) | Behavioral / activation |
| 10 | `symbolic_ax_circuits_and_curricula` | Causal circuit refactor → `.ax` → `axon neural-compile` + offline dreaming curricula | Symbolic refactor |
| 11 | `retrieval_and_sink_heads` | Long-context needle head ablation → KV-cache compression map | Direct metadata harvest |
| 12 | `moe_router_coactivation_graph` | Unsupervised MoE router-gate clustering across diverse corpora | Direct metadata harvest |
| 13 | `function_vectors_icl` | Normalized diff-of-means ICL head vector (`~8 KB` per skill) | Activation vector (`extract_function_vector`) |
| 14 | `outlier_channel_quant_map` | Per-channel kurtosis/max-abs AWQ mask (`1%` BF16 outliers, `99%` INT4/FP8) | Activation mask (`extract_outlier_channel_mask`) |
| 15 | `latent_reasoning_states` | Pre-solution residual distillation for continuous latent reasoning (`coconut`) | Behavioral distillation |
| 16 | `taste_and_reward_critics` | Log-prob ratio pairwise DPO critics (code cleanliness, UI/UX, security) | Behavioral distillation |
| 17 | `domain_subvocab_surgery` | Active domain token pruning on `token_embedding` + `lm_head` | Direct weight surgery (`estimate_subvocab_surgery`) |
| 18 | `sae_concept_dictionaries` | Sparse Autoencoder monosemantic feature dictionaries | Hidden-rep harvest |
| 19 | `depth_adaptive_early_exit` | Per-layer logit-lens KL convergence thresholds (`1.4–2×` easy-token speedup) | Direct profile (`estimate_early_exit_layers`) |
| 20 | `symbolic_knowledge_graphs` | Verifier-checked `(subject, relation, object)` distillation → `research_tkg.sqlite` | Symbolic refactor |
| 21 | `epistemic_boundary_maps` | Regularized hidden-space Mahalanobis OOD & semantic-entropy boundary | Hidden-rep harvest (`score_epistemic_boundary`) |

### Measured Live NAS Frontier Extraction Footprints (`12.5%` MoE Specialist Budget)
- **`Qwen4-35B-A3B` (`CereWorld-35B`) — LIVE BIT-EXACT SLICE COMPLETED:** `105.84 GiB` (`40` layers × `256` experts) → **`12.69 GiB`** 4-shard specialist (`k=32`, **`88.01%` compression**, `bit_exact_verified: true`, `WrongAcc == 0`, promoted in `axon_module_registry.sqlite` as `nas.qwen4_35b_a3b.specialist_k32`).
- **`DS-V4.1-flash-1017`** (`475.24 GiB`, `40` layers × `384` experts, `max |cos| = 0.9460`): → **`41.07 GiB`** GPU specialist (`91.36%` compression: `7.26 GiB` shared backbone + `12.5%` of `270.41 GiB` MoE + `189.13 GiB` CPU Engram).
- **`Hy4.1-flash`** (`410.28 GiB`, `41` layers × `512` experts, `max |cos| = 0.9215`): → **`45.76 GiB`** GPU specialist (`88.85%` compression) + **LIVE BIT-EXACT HARVESTS COMPLETED**: `1.59 GiB` DFly drafter (`nas.hy41_flash.dfly_drafter`) & `0.87 GiB` vision encoder (`nas.hy41_flash.vision_encoder`).
- **`Ling-3.3-flash`** (`527.74 GiB`, `68` layers × `512` experts, `max |cos| = 0.9051`): → **`75.45 GiB`** specialist (`85.7%` compression) + **LIVE BIT-EXACT HARVEST COMPLETED**: `0.84 GiB` vision encoder (`nas.ling33_flash.vision_encoder`).

### Lesson 8: Pretrained `MoE` Is Only `24.25%` Naturally Modular — `MoE → MoM` Needs Post-Slice Steering
- **Measured on all 40 real `Qwen4-35B-A3B` router gates** (`CEREWORLD_35B_DECOMPOSABILITY_CURVE.json`):
  - Overall single-domain routing overlap = **`0.7575`** (`overall_modularity_index = 0.2425`).
  - Depth gradient: early layers (`0–12`) are most modular (`0.2809`), mid layers (`13–25`) peak in mixing entropy (`0.7019`), and late layers (`26–39`) are most shared (`0.7849` overlap) with strongest cross-domain linear blend fidelity (**`0.7964` cosine**).
- **Why this matters:** Standard MoE load-balancing losses deliberately entangle domains across experts; raw zero-shot slicing captures `~24%` natural modularity, while keeping the `5.18 GiB` shared core intact + applying per-bank disjoint router steering & verified recovery converts `MoE` into true plug-and-play **Mixture of Modules (`MoM`)**.

### Lesson 9: Why Pretrained `MoE` Accumulates Massive Duplicate Weights (and How `MoM` Fixes It)
- **Measured live across 4 frontier MoE models:**
  - `CereWorld-35B` (`CEREWORLD_35B_MOM_OPTIMIZATION_AUDIT.json`): **`54` redundant router pairs (`|cos| > 0.85`)** across our 6 extracted `MoM` banks — concentrated overwhelmingly in high-traffic `hot_logic_code` (**`39` pairs, `max |cos| = 0.9849`**) and `human_edge` (`4` pairs, `0.9814`), vs. only `1` pair in niche `axon_blueprint` (`0.8623`).
  - Frontier NAS teachers: `DS-V4.1-flash-1017` (`max |cos| = 0.9460`), `Hy4.1-flash` (`0.9215`), `Ling-3.3-flash` (`0.9051`).
- **5 Root Causes of MoE Weight Duplication:**
  1. **Load-Balancing Loss (`L_aux`) Forces Hardware Clones:** Penalizing uneven token routing forbids a single expert from taking 30–40% high-frequency syntax/logic traffic — so SGD clones the same high-frequency expert 5–15× across different expert IDs.
  2. **Top-K Ensembling (`K = 6–8`) Rewards Twin Voting:** Summing `K` experts per token gives an easy variance-reduction win via 2–3 near-duplicate experts rather than `K` orthogonal specialists.
  3. **Co-Activation Symmetry Collapse:** Co-activated experts receive nearly identical backpropagated gradients and drift into twins.
  4. **Zero Orthogonality Penalty:** Standard MoE routers penalize uneven load, never collinear router hyperplanes (`cos(W_i, W_j) → 1.0`).
  5. **Post-Training Distribution Collapse:** SFT/RL narrows the target distribution, pulling formerly distinct pretraining experts onto the same high-reward coding/chat manifold.
- **How `MoM` Solves It Structurally:** Audit router cosine redundancy per bank, conservatively merge ultra-high twins (`|cos| >= 0.92`) with rollback preserved, offload high-frequency static lookups to `0`-VRAM **TKG** (`0.05–38 ms`) + CPU **Engram** (`0.31 ms` batch-64) and exact rules to **`.ax` `NC-06` compiled circuits**, and size each specialist bank elastically to actual domain complexity (compressing all 6 `CereWorld-35B` banks from `26.27 GiB` BF16 → `13.43 GiB` FP8 / `4.92 GiB` Smelted INT4-g64).

### Lesson 10: Frontier 384–512 Expert MoEs Suffer Spectral Rank Collapse (`8.6%–50%`), Not Just Pairwise Twins
- **Measured live across 4 frontier MoE families** (`FRONTIER_MOE_UNIQUE_MODULE_CENSUS.json`, 12 sampled layers/model, CPU-only):
  - `Qwen4-35B-A3B` (`256e`): SVD effective rank = **`22.0 / 256` (`8.6%`)** + heavy pairwise twins (`18,799` pairs `>= 0.70`).
  - `Ling-3.3-flash` (`512e`, `527.7 GiB`): SVD effective rank = **`186.3 / 512` (`36.4%`)**, yet **`0` pairwise twins `>= 0.85`**.
  - `DS-V4.1-flash-1017` (`384–512e`, `475.2 GiB`): SVD effective rank = **`212.6`** (`41.5%`), only `2` twins `>= 0.85`.
  - `Hy4.1-flash` (`512e`, `410.3 GiB`): SVD effective rank = **`255.3 / 512` (`49.9%`)** + `564` twins `>= 0.85`.
- **Decompilability scan across 84 real `CereWorld-35B` experts** (`MOM_DECOMPILE_SCAN_REPORT.json`): `84/84` pretrained experts are polysemantic `hybrid_split_candidate`s (`SVD eff-rank ratio = 0.572–0.575`, top-5% weight energy `= 0.306–0.310`) — confirming that deterministic rules and fuzzy semantics are superposed inside raw pretrained weights, so **Offload-First (FSM + verifier + TKG) → Prune/Shrink → Bank-Only RLVR** is mandatory.

### Lesson 11: **Smelted Modules** — Why `INT4-g64 + 1% BF16 Outliers` Beats Naive SVD-FP8 (`4.8×` Lower Error) & When QAT Is Required
- **Measured on real `axon_blueprint` & `formal_proof` banks with `shared_core`** (`PHASE1A_SMELTED_QUALITY_GATE_*.json`, `GENERAL_EXPERT_4WAY_BENCHMARK.json`):
  - **Naive intra-expert SVD + FP8** (`~0.72 GiB`): **`rel_l2 = 0.547`** (flat Marchenko-Pastur singular tail destroys half the Frobenius energy).
  - **Group-64 packed INT4 + top-1% BF16 outliers (`Smelted Module`)**: **`rel_l2 = 0.112–0.119`** (**`4.8×` lower error** at the same byte budget) and **`18.35×` faster** than eager Python unpack via our native AVX-512 / Rust `axon-metal` fused GEMV kernel (`axon_metal_mom_int4_g64_gemv_f32`, `max_abs_err = 1.07e-6`, `82.9 tok/s` projected CPU).
  - **Zero-shot quality ladder (`axon_blueprint` + `shared_core`):**
    1. **v2 FP8 (`12e`, `1.44 GiB`):** `cos = 0.951`, **`KL = 0.041`**, `90.6%` top-5 → **zero-shot production serving default**.
    2. **v3 INT4-g64 (`12e`, no pruning, `0.78 GiB`):** `cos = 0.786`, `KL = 0.176`, `53.1%` top-5 (`g32` only improves KL by `0.02` → `g64` wins on SIMD alignment).
    3. **v3 Smelted (`8e`, zero-shot pruned, `0.52 GiB`):** `cos = 0.513`, `KL = 0.405` → **requires guarded Wave-3 QAT/RLVR recovery** (`axon-mom-smelt-sharpen.timer`) before serving!
  - **General-expert 4-way proof:** Keep `shared_expert` (`0.235 GiB`) untouched in BF16 (`0.0` drift); smelt `144 → 16` unallocated general experts into `general_fallback` v2 FP8 (`33.77 → 1.97 GiB`, `17.17×`, **`KL = 0.0355`**, `96.9%` top-5); `shared_core` FP8 (`attn` + `embed/lm_head`) is near-lossless (**`lm_head` KL = `0.00029`**!); and **`0` routed general experts (`shared_expert` + TKG only) is falsified for general fluency** (`KL = 1.163`, `0%` top-5 — routed experts carry ~88% of residual variance; use TKG for `0.05 ms` facts and `general_fallback` for fluency).

### Lesson 12: Cross-Model "Late-Graft" Smelted `MoM` Assembly (`655.8×` Smaller Frontier Reasoning Modules)
- **Measured live** (`PHASE1E_CROSS_MODEL_BRIDGE_PILOT.json`, `PHASE3CE_HY41_LATE_GRAFT_SMELTED_REPORT.json`):
  - Grafting ONLY the top-8 late reasoning layers (`L34–41`) via low-rank Orthogonal Procrustes bridges (`20–28 MiB` BF16 for `2048D ↔ 3072D/4096D/5120D`, `0.0` `shared_core` drift, `eval_forward_cos = 0.911–0.943`, `roundtrip_cos = 0.960–0.961`) compressed **`410.3 GiB` `Hy4.1-flash`** into a **`0.6256 GiB` live hot-swappable Smelted Module** (`mom.hy41_flash.late_graft_l34_41_smelted`, **`655.8×` smaller**, `max_rel_l2 = 0.1086`, `1.23 ms` hot-swap onto `Qwen4-35B` `shared_core`).
  - **Key operational rule:** Never smelt entire `400–528 GiB` frontier checkpoints blindly; harvest & smelt **only** top-8 late reasoning layers + specialized subsystems (and leverage native MXFP4/FP8 expert weights on `DS-V4.1` and `Ling-3.3` for `0.0` extra quantization error), then promote exclusively via **swap-in / swap-out A/B tournaments** gated by `pareto_frontier` (`WrongAcc == 0`).

### Lesson 13: Zero-Shot Orthonormal Hadamard-64 (`v4`) Beats 24-Token QAT (`13.4×` Lower Held-Out KL, `+31.9 pp` Top-1, Zero Overfitting)
- **Wave C held-out catch** (`WAVE_C_HELDOUT_MULTITOKEN_EVAL.json`): 24-token QAT overfit (`0.8139 → 0.6359` held-out cosine) and was removed from `axon-mom-smelt-sharpen.service` `ExecStartPost` (replaced with 256-token held-out verification).
- **Live 8-prompt (`248`-token) proof** (`OPTION_A_REAL_PROMPT_EVAL.json`): Re-smelting all 6 `CereWorld-35B` banks to `v4.0.0-hadamard64` (`28.20 GB → 7.57 GB`, `3.73×`) jumped Top-1 exact token match from `50.4% → 82.3%` (`100%` Top-5), cut logit KL `9.6×` (`0.0034`), and accelerated CPU decode **`+21.5%`** over `v1 BF16` (`14.17` vs `11.66` tok/s).
- **Smelting pipeline optimization:** Moving Block-64 FWHT + 2-point `{0.92, 1.00}` clip-grid + INT4 nibble packing into multi-threaded Rust (`axon_metal_mom_fwht_block64_f32` + `axon_metal_mom_pack_int4_g64_f32`) + skipping unused `unpack` (`compute_err=False`) + 1-layer NAS SMB prefetch cut per-layer packing **`1,604.9 ms → 142.74 ms` (`11.24×`)** and full 40-layer bank smelting **`256.3 s → 47.93 s` (`5.35×`)**.

### Lesson 14: 5-Family Residual-Gated Chimera (`L24..39`) & Self-Healing Thermal `MoM`
- **5-Family Residual-Gated Chimera (`Nemotron-550B + GLM-5.4-FP8 + GLM-5.3 + Hy4.1 + DS-V4.1-1214`):** Achieved **`0.9006×` perplexity (`-9.9%` lower PPL than `v1 BF16`)** on real prompts (`OPTION_A_REAL_PROMPT_EVAL.json`). Our 5-depth sweep (`0L / 4L / 8L / 16L / 24L`, `STEP_D_CHIMERA_DEPTH_AND_TASK_EVAL.json`) confirmed **`0L` (`v4`)** and **`16L` (`L24..39`, `α_L ≈ 0.055`, highest 12-task executable discrimination `58.33%`)** form the Pareto frontier, while grafting earlier than `L24` saturates.
- **Self-Healing Thermal `MoM` (`STEP_E_THERMAL_MIXED_PRECISION.json`):** Promoting only **`2/48` (`4.17%`)** hottest/highest-residual experts per layer to BF16 (`1.11×` v4 RAM, still `3.33×` smaller than `v1 BF16`) lifted **Top-5 match `96.2% → 100.0%`** and cut logit KL **`-5.44%`** (`-7.66%` at `4/48` hot experts).

### Lesson 15: `MoMEvolve` Phylogenetic Niche League + 6-Hour Autonomous CPU RSI Loop
- Replaced static 7/8-bracket tournaments with **`MoMEvolve`** (`mom_niche_league_tournament.py` + `axon-momevolve.timer`), scoring `100` candidates across `61` auto-splitting phylogenetic niches (`frontier_coding`, `specialist_bank`, `specialist_llm`, `world_3d`) with Pareto frontier selection and a 7-day failure cooldown ledger.
- Autonomously smelted, verified (`WrongAcc == 0`), registered, and promoted **`nas.glm54_fp8.glm_loop_vision_24l_fp8`** (`1,251.1 → 627.3 MiB`, `1.994×`) in Epoch #1 and multi-shard **`nas.dit_video.pika_h3_turbo_lora_fp8`** (`19,247.0 → 9,710.3 MiB`, `1.982×`, `-9.54 GiB` saved) in Epoch #2, while preserving VAEs and audio vocoders untouched.
- Live zero-GPU sidecar `axon-mom-http-sidecar.service` (`127.0.0.1:18510`) serves `/v1/mom/execute-gemv` plus online `/v1/mom/bandit/select` & `/v1/mom/bandit/feedback` bootstrapped across `919` real Forge domains.

### Lesson 16: Full-Fleet `.ax` Router Crystallization (`99.62%` / `310×` Speedup), `379 µs` Fused Rust MoE, and `CX-36` Bidirectional Closure
- **Step C Fleet Crystallization (`STEP_C_FLEET_CRYSTALLIZED_ROUTERS.json`):** Crystallized **`263 / 264` (`99.62%`)** router layers across all 6 40L `CereWorld-35B` banks (`240/240`) + 3 8L Chimera banks (`23/24`) in `35.7 s` at **`93.66%` avg held-out accuracy** (`hot_logic_code`: `95.26%` avg, `98.05%` peak, `457.6×` speedup), **`309.99×` avg routing speedup**, `0` differential errors.
- **Fused `INT8` Router + Top-K Gate + Hadamard-64 GEMV (`axon_metal_mom_fused_int8_route_and_hadamard_gemv_f32`):** Executes an entire `16-expert × 2048×2048` (`top_k = 2`) MoE layer in **`0.379 ms` (`379 µs`, ~2,638 layers/sec on CPU)** in one panic-safe Rust C call, alongside native `axon_metal_nc_step1_forward_f64`.
- **Bidirectional Compiler & `CX-36` Fail-Closed Parity:** Added fixed-length `&[T]` (`requires len(xs) == K`) slice inputs, SSA register-liveness slot coloring (with exact residual `slot_dirty` cancellation and per-SSA `reg_abs_bound`), and bit-exact Rust↔Python `SHA256("AXON-NP\0v1\0" || canonical_core)` digests + `O_NOFOLLOW` symlink/undeclared-file/non-finite rejection (`load_artifact(..., strict_cx36=True)`, `verify_artifact_readiness`).

---

## 4. Empirical Failures, Root Causes & Engineering Lessons ("Why")

### Lesson 1: Short-Horizon Wins Can Reverse at Longer Horizons (150-Step vs. 500-Step GPU-0 A/B)
- **What happened:** At `150` steps on `gpu-sweetspot-50m` (`T=1024`), `evolved_macro_2_split_tier` beat `incumbent_gdn_v3` by **`-0.0556 bpb`** (`2.2546` vs. `2.3102`). When scaled to `500` steps (`MACRO_EVOLVED_50M_SPLIT_TIER_500STEP_AB.json`), **`incumbent_gdn_v3` overtook it by `-0.0413 bpb`** (`2.1087` vs. `2.1500` bpb, `100.1K` vs. `70.7K tok/s`, `2,088` vs. `2,554 MiB` VRAM).
- **Root cause:** Adding CPU Engram tables added `+19.4M` fast-memorizing lookup parameters (`93.4M` vs. `74.0M`), giving an immediate early-training shortcut that reduced backbone gradient signal and hurt 500-step generalization.
- **Invariant / Rule:** **Never promote a macro architecture on a short-horizon (`<= 150` step) win alone.** Always run a multi-horizon scaling proof (`>= 500` steps) and test late attachment (`--engram-cpu-attach-frac 0.8`) or stronger Engram regularization before replacing an incumbent backbone.

### Lesson 2: Split-Tier CPU-Table / GPU-Gate Hardware Placement (`+65.7%` Speedup)
- **What happened:** Naive full-CPU Engram sidecar execution caused a `3.9×` training slowdown (`40K` vs `157K tok/s`). Splitting `EngramIHCCPUSidecar.to_split_tier(gate_device)` kept `tables_2gram`/`tables_3gram` strictly pinned to CPU RAM (`0` GPU VRAM for tables) while placing the compact 4-stream IHC gating projections on GPU 0.
- **Why it worked:** Eliminated the per-step GPU→CPU→GPU `[B, T, 512]` activation copy AND automatically routed the 2D gate matrices into GPU Batched Polar Express NorMuon instead of plain CPU AdamW (`40K → 66.3K–70.7K tok/s`).
- **Pitfall caught by Dual Code Review:** Never reassign an `nn.Parameter` with `self.gamma = self.gamma.to(dev)` (raises `TypeError: cannot assign FloatTensor as parameter`); always use `self.gamma.data = self.gamma.data.to(dev)`.

### Lesson 3: Neural Compilation Is for Differentiable Hybrid Invariants (`NC-06`), Not Replacing Native Loops
- **Measured trade-off:** On 25 random 16-node graphs, compiled tensor BFS matched conventional Python queue-BFS with `0/25` errors, but Python BFS took **`0.076–0.137 ms`** vs. eager PyTorch tensor BFS **`3.09–3.60 ms`** (`~26×` slower unbatched).
- **Where neural compilation wins decisively:** Inside `HybridCompiledResidual` (`NC-06`) and `BatchCompiledTokenMixerSeed`, a frozen `.ax`-compiled exact circuit guarantees **`forbidden_max_leak == 0.0` and `WrongAcc == 0`** even under adversarial `+99.0` gradient targets while the trainable residual drops allowed-region MSE `7.235 → 0.110` (`0.0` compiled weight drift).
- **Rust-to-PyTorch interop proof:** Standard HuggingFace `safetensors` (`u64 LE header_len + JSON header + raw LE f64`) takes ~50 lines of zero-dependency Rust and achieved **`242/242`** (`clamped_policy`) and **`192/192`** (`shield_gpu_admission.ax`) bit-exact cross-verification (`max_abs_err: 0.0`) when loaded in PyTorch with `strict=True` and SHA-256 tamper verification.

### Lesson 4: Unclamped Intermediates Break Fixed-`M` ReLU `select` Under `--overflow reject`
- **Root cause:** In `neural_compile.rs`, sizing `big_m = max(|lo|, |hi|) + 1` works when `add`/`sub` clamp intermediates to `[lo, hi]`, but fails silently under `--overflow reject` if an intermediate sum (e.g., `x + y = 10` when `max_val = 5`) enters an `if`/`select` before returning to bounds (`(x + y) - 5 = 5`).
- **Fix:** Propagate exact per-register magnitude upper bounds `reg_abs_bound` across the SSA DAG and compute `big_m = max(reg_abs_bound[a], reg_abs_bound[b], base_bound) + 1` per `select` node, plus `saturating_add`/`saturating_sub` on `i64` refinement literals.

### Lesson 5: Synthetic Self-Tests Mask Real-Host Schema Drift
- **What happened:** Both `build_nas_moe_extraction_plan` (checked `name`/`bytes` instead of `cere-math`'s real `subsystem`/`total_bytes`) and `replay_guard_telemetry` (checked `lane == 'deferred_oom'` instead of `status == 'DEFERRED'`, double-counted `event_count`, and omitted `scorer=` on `learned_safe`) passed synthetic `--self-test` and immediately returned wrong/zero numbers on real host files.
- **Invariant / Rule:** Every analytics/ingestion tool must be validated against **at least one real host artifact** in addition to its hermetic synthetic self-test.

### Lesson 6: Non-Monotonic Archive Writes & Silent Regression Masking
- **What happened:** `archevolve_code.py` overwrote `ARCHEVOLVE_MAP_ELITES.json` directly, allowing `tabular_synth_gen` to regress `5.52 → 2.56`. Separately, naive average-score promotion can hide single-domain regressions.
- **Fixes:** Added strict monotonic `merge_elites_monotonic()` in `archevolve_code.py` (`new_iso > old_iso + 1e-9`) and independent per-domain regression gating + exact multi-objective dominance in `axon_module_composer.pareto_frontier()` (wired into `archevolve_stage4_promoter.py` + `axon_module_registry.sqlite`, syncing all `29/29` Stage-4 champions).

### Lesson 7: Bugs Caught by Dual Code Review & `micode` Local-First Discipline
- **High-signal catches before merge:**
  1. Null-pointer UB on zero-length slice in `crates/axon-metal/src/ffi.rs` (`axon_metal_engram_ngram_gather_f32`).
  2. Multi-shape `k_trim` shape bug and non-disjoint mean in `ties_merge_state_dicts` (fixed by per-tensor flattening + exact elementwise agreeing-sign mean).
  3. Inverted Pareto dominance condition (`olat <= lat or oram <= ram`) that dropped equal clones and dominated faster trade-offs (fixed to `ge_scores and le_cost and strict_better`).
  4. Broad `except Exception: pass` masking broken self-test assertions in `micode` drafts — always fail loudly in tests.
  5. `max_tokens=4096` truncation and missing `super().__init__` / `Conv1d` `[B, D, T]` transpose contracts caused `48%` of post-dynamic-shape ArchEvolve LLM synth failures — fixed by bumping `max_tokens → 6144` and adding explicit contract guards.
