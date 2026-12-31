# Axon Cyber Chimera MoM & CereWorld v5 Migration Specification

**Schema:** `axon.spec.cyber_chimera_mom/1`
**Date:** 2026-12-29
**Module ID (`ModuleRegistry`):** `mom.cyber.chimera_red_blue_v1`
**Invariants:** `WrongAcc == 0`, `clean_fp_pct == 0.0`, `source_mutated == False`, `v1_mutated == False`, `gpu1_untouched == True`, strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`, `cuda_allocated_bytes == 0`) for inventory, smelting, and gating.

---

## 1. Architecture Overview

The Cyber Chimera MoM stack consolidates Axon's **135 specialist cyber LoRAs** (`/root/cere/lora/`) and **multi-family frontier organs** (`/mnt/nas/Models/axon-extracted/`) into a unified, QR-orthogonalized Red-vs-Blue specialist Mixture-of-Modules (MoM) bank hosted inside CereWorld `v5` without mutating any source LoRA or `v1` checkpoint, while keeping live production cyber inference safely pinned to `v3_5_cyber_grpo_v17` until a paired 5-dimension base-realigned A/B gate passes with `0%` Clean False Positives.

### Core Modules & Telemetry Artifacts
| Component | Path | Responsibility |
|---|---|---|
| **7-Niche Inventory & Chimera Smelter** | `tools/forge_inkling_eval/cyber_chimera_mom_builder.py` | Inventories all 7 cyber niches, smelts top Red/Blue specialists into CoW `cyber_chimera_mom_v1.safetensors` with QR-orthogonal router, runs Red-vs-Blue `0%` Clean FP self-play gate, registers `mom.cyber.chimera_red_blue_v1`. |
| **Fail-Closed v5 Migration Gate & Hybrid Manifest** | `tools/forge_inkling_eval/axon_cyber_v5_migration_gate.py` | Enforces fail-closed 5-dim cyber migration criteria (`base_realigned`, `Clean FP == 0%`, non-regressing `SecBench-Pro`/`CWE-Bench-v2`/`IPI 2.0`) and emits the Hybrid MoM routing manifest. |
| **Smelted Chimera Bank (CoW)** | `/mnt/nas/Models/axon-extracted/cereworld-35b-mom-v5-pruned-int4/cyber_chimera/cyber_chimera_mom_v1.safetensors` | `95.831 MB`, `1,281` tensors, `4` orthogonal roles (`hunter`, `fixer`, `ipi_defender`, `verifier`), `router_offdiag_cos == 0.0`, `max_abs_drift == 0.0`, SHA-256 `89d4d4f7299b02628fbc52acda27bca1b59e01813ade944acc7a6df39bd4263c`. |
| **7-Niche Inventory Telemetry** | `/var/lib/axon-forge/telemetry/CYBER_FRONTIER_7NICHE_INVENTORY.json` | Schema `axon.cyber.frontier_7niche_inventory/1` — `7/7` niches covered across `135` cyber LoRAs + NAS frontier organs. |
| **Chimera Smelt & Gate Report** | `/var/lib/axon-forge/telemetry/CYBER_CHIMERA_MOM_REPORT.json` | Combined inventory, CoW safetensors smelt receipt, and Red-vs-Blue `0%` Clean FP gate summary. |
| **Hybrid MoM Routing Manifest** | `/var/lib/axon-forge/telemetry/AXON_CYBER_V5_HYBRID_MOM_MANIFEST.json` | Schema `axon.cyber.v5_hybrid_mom_manifest/1` — records `active_base`, `routing_policy`, `decompile_organ_ready`, `v5_core_ready`, and gate verdict. |
| **Red-vs-Blue Verified DPO Queue** | `/var/lib/axon-forge/trainloop-intake/cyber_chimera_redblue_dpo.jsonl` | Verified `(finding -> patch + IPI rule)` DPO pairs exported strictly from accepted `poc_verified && !critic_clean_fp && z3_or_test_passed` findings. |

---

## 2. The 7 Orthogonal Cyber Niches (Live Inventory: `7/7` Covered)

| # | Niche Key | Primary Specialists & Frontier Assets | Role in Hybrid MoM |
|---:|---|---|---|
| 1 | `vuln_detection` | `qwen4-35b-cyber-agent-rlvr-v17-v35-l10-grpo` (smelted as `hunter`), `cyber-finder-v83b..v86`, `cyber-hyperlora-detect-zero`, `uncensored-consensus-chimera-v1` | Red-Team Stage-1 diff & full-file vulnerability hunter |
| 2 | `fp_critic_verify` | `qwen4-35b-cyber-verify-lora-v5` (smelted as `verifier`), `qwen4-35b-cyber-critic-lora-v4..v6`, `Qwen--Qwen2.5-Math-PRM-7B-fp8`, `nvidia--NVIDIA-Nemotron-3.5-Decision-8B-BF16-fp8` | Blue-Team false-positive elimination & PoC verification |
| 3 | `patch_synthesis` | `qwen4-35b-cyber-fix-lora-v3` (smelted as `fixer`), `chimera-4family-coding-superbank-16e`, `nemotron3-ultra-550b-coding-late-graft-8l-16e-fp8` | Blue-Team CWE/CVE surgical patch generation |
| 4 | `binary_decompile` | `LLM4Binary--llm4decompile-9b-v2-fp8` (lazy organ) | Stripped binary decompilation & reverse engineering |
| 5 | `ipi_defense` | `qwen4-35b-cyber-ipi-defense-lora-v4-v17` (smelted as `ipi_defender`) | Runtime Indirect Prompt Injection & jailbreak defense |
| 6 | `formal_exploit_proof` | `Goedel-LM--Goedel-Prover-V2-8B-fp8` + `CereProof/Z3` + `formal_proof` v5 bank | Formal memory-safety, bounds, and exploit invariant proofs |
| 7 | `web_gui_surface` | `ByteDance-Seed--UI-TARS-1.5-7B-fp8` (lazy organ) | Web application, auth-flow, and GUI attack-surface testing |

---

## 3. CoW Chimera Bank Schema & Router Orthogonality

1. **Zero Source Mutation:** `smelt_cyber_chimera_mom_bank()` opens source `adapter_model.safetensors` read-only and namespaces every tensor as `{role}__{tensor_name}` inside `cyber_chimera_mom_v1.safetensors`.
2. **QR-Orthogonal Niche Router:** `chimera_router.weight` (`[n_roles, 64]`) is orthogonalized via reduced QR decomposition so mean absolute off-diagonal cosine similarity across roles is strictly `< 0.01` (live measured: **`0.0`**), preventing Red-Team (`hunter`) and Blue-Team (`fixer`, `ipi_defender`, `verifier`) routing interference.
3. **Atomic Publish & Drift Check:** Every safetensors and JSON artifact writes to a `.tmp` sibling and atomically commits via `os.replace`, followed by round-trip reload verifying `max_abs_drift == 0.0` and matching SHA-256 digest.

---

## 4. Red-vs-Blue Self-Play Gate & Fail-Closed `v5` Migration Contract

### Red-vs-Blue Adversarial Self-Play (`run_red_vs_blue_selfplay_gate`)
A Red-Team candidate finding is promoted ONLY when **all three** hold:
- `poc_verified is True`
- `critic_clean_fp is False`
- `z3_or_test_passed is True`

Any unverified or false-positive candidate is rejected so the accepted set maintains **`clean_fp_pct == 0.0`** (`WrongAcc == 0`), and every accepted finding exports a verified `(finding -> patch + IPI defense)` DPO training pair to `cyber_chimera_redblue_dpo.jsonl`.

### Fail-Closed 5-Dim Cyber Migration Gate (`evaluate_cyber_v5_migration_gate`)
Axon Cyber remains on `active_base = "v3_5_cyber_grpo_v17"` (`decision = "HOLD_ON_V35"`) until a base-realigned `v5` candidate passes **all** checks simultaneously:
- `base_realigned is True`
- `wrong_acc == 0`
- `clean_fp_pct == 0.0`
- `secbench_pass_rate >= baseline.secbench_pass_rate`
- `cwe_pass_rate >= baseline.cwe_pass_rate`
- `ipi_defense_score >= baseline.ipi_defense_score`

---

## 5. Verification & Operational Commands

```bash
# Hermetic self-tests (CPU-only, zero host/NAS mutation)
python3 tools/forge_inkling_eval/axon_cyber_v5_migration_gate.py --self-test
python3 tools/forge_inkling_eval/cyber_chimera_mom_builder.py --self-test

# Live inventory, CoW bank smelt, ModuleRegistry registration & manifest refresh
python3 tools/forge_inkling_eval/axon_cyber_v5_migration_gate.py --run-live
python3 tools/forge_inkling_eval/cyber_chimera_mom_builder.py --run-live
```
