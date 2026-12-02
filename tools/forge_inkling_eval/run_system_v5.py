#!/usr/bin/env python3
"""
Unified System v5 End-to-End Verification Driver:
  - Phase A Live Wiring Closure (PRM & World-Model JSON persistence round-trip,
    WeightLab `mode="auto"` real safetensors build)
  - Forge Primitives v5 (Whole-Graph Superoptimizer + unbounded symbolic proof
    + `.wasm` + `federated_bundle.json`, SIMD `cc -O3` + CUDA `.cu` batch kernel,
    Zero-Trust Federated Bundle verification + tamper rejection)
  - Cortex Wave v5 (Constrained Grammar/Type/Guard Mask, Speculative Subtree
    Co-Decoding, Latent Plan Refinement, cProfile/tracemalloc Telemetry Dossier,
    RL Search Controller with JSON persistence)
  - Cortex Loop v5 (Memory-Tier Routing, Formal Spec Consistency/Anti-Gaming,
    Multi-Day Milestone DAG Planner, Proxy Scaling-Law Architecture Evolution,
    and Zero-Trust Federated Bundle Import into `axon-loop` hash-chained ledger)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
AXON_ROOT = HERE.parents[1]
FORGE_INTEL_BIN = AXON_ROOT / "target" / "debug" / "forge-intel"
AXON_LOOP_BIN = AXON_ROOT / "target" / "debug" / "axon-loop"

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import cortex_loop_v4 as cl4  # noqa: E402
import cortex_wave_v4 as cw4  # noqa: E402
import cortex_wave_v5 as cw5  # noqa: E402


def run_json(cmd: list[str], expect_ok: bool = True) -> tuple[int, dict[str, Any]]:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if expect_ok and proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
        )
    text = proc.stdout.strip() or proc.stderr.strip()
    return proc.returncode, json.loads(text) if text.startswith("{") else {"raw": text}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/system-v5-e2e")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"schema": "forge.system-v5-e2e/5"}

    # ── 1. Phase A: Persistent PRM & World-Model + WeightLab mode="auto" ───
    prm = cw4.LearnedPrmModel()
    prm.fit(
        [
            ("def solve(xs):\n  if not xs: return 0\n  return sum(xs)\n", True),
            ("def solve(xs):\n  return eval(xs)\n", False),
        ]
    )
    prm_path = out_dir / "learned_prm.json"
    prm.save(prm_path)
    prm_reloaded = cw4.LearnedPrmModel.load(prm_path)
    assert prm_reloaded.trained_samples == prm.trained_samples
    assert prm_reloaded.weights == prm.weights

    wm = cl4.ExecutionWorldModel()
    wm.fit(
        [
            ("def f(a):\n  if not a: return 0\n  seen = set(a)\n  return len(seen)\n", True, 12.0),
            ("def f(a):\n  for x in a:\n    for y in a: pass\n", False, 1.0),
        ]
    )
    wm_path = out_dir / "execution_world_model.json"
    wm.save(wm_path)
    wm_reloaded = cl4.ExecutionWorldModel.load(wm_path)
    assert wm_reloaded.observations == wm.observations
    assert wm_reloaded.pass_w == wm.pass_w

    wl = cl4.run_real_weightlab_closure(
        trajectories=[
            {
                "task_id": "v5-persist-1",
                "prompt": "Return max subarray sum in O(n).",
                "failed_code": "def max_sub(a): return sum(a)",
                "verified_fix": "def max_sub(a):\n    best = cur = a[0]\n    for x in a[1:]:\n        cur = max(x, cur + x)\n        best = max(best, cur)\n    return best\n",
            }
        ],
        edit_name="inkling-v5-auto",
        out_dir=out_dir / "weightlab_auto",
        mode="auto",
    )
    assert wl["safetensors_bytes"] > 0 and wl["adapter_sha256"].startswith("sha256:")
    report["phase_a_live_wiring"] = {
        "prm_persisted_samples": prm_reloaded.trained_samples,
        "world_model_persisted_obs": wm_reloaded.observations,
        "torch_python_discovered": cl4.discover_torch_python(),
        "weightlab_mode_used": wl["mode"],
        "weightlab_adapter_sha256": wl["adapter_sha256"],
        "weightlab_safetensors_bytes": wl["safetensors_bytes"],
    }

    # ── 2. Forge Primitives v5 (CLI) ────────────────────────────────────────
    superopt_spec = out_dir / "superopt_spec.json"
    superopt_spec.write_text(
        json.dumps(
            {
                "id": "forge.intel.v5_fused_poly",
                "revision": "1",
                "origin_node_id": "peer-node-gpu0",
                "perf_speedup_ppm": 6_400_000,
                "params": ["x"],
                "nodes": [
                    {"node_id": "n1", "expr": "x + 2"},
                    {"node_id": "dead_unused", "expr": "x * 999"},
                    {"node_id": "n2", "expr": "n1 * n1"},
                    {"node_id": "out", "expr": "n2 - 4"},
                ],
                "output_node_id": "out",
                "test_cases": [
                    {"args": [0], "expected": 0},
                    {"args": [3], "expected": 21},
                    {"args": [-5], "expected": 5},
                ],
            }
        ),
        encoding="utf-8",
    )
    _, superopt_res = run_json(
        [str(FORGE_INTEL_BIN), "primitive", "superopt", str(superopt_spec), str(out_dir / "superopt_out")]
    )
    assert superopt_res["eliminated_dead_nodes"] == ["dead_unused"]
    assert superopt_res["fused_node_count"] == 1
    bundle_path = Path(superopt_res["bundle_path"])

    _, verify_res = run_json([str(FORGE_INTEL_BIN), "primitive", "bundle-verify", str(bundle_path)])
    assert verify_res["verified"] is True

    # Negative tamper test: mutating origin_node_id MUST be refused by zero-trust verifier!
    tampered_path = out_dir / "tampered_bundle.json"
    tampered = json.loads(bundle_path.read_text(encoding="utf-8"))
    tampered["origin_node_id"] = "evil-spoofer"
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
    tamper_rc, _ = run_json(
        [str(FORGE_INTEL_BIN), "primitive", "bundle-verify", str(tampered_path)],
        expect_ok=False,
    )
    assert tamper_rc == 3

    simd_spec = out_dir / "simd_spec.json"
    simd_spec.write_text(
        json.dumps(
            {
                "kernel_name": "v5_clamp_reflex",
                "slope": 3,
                "bias": -4,
                "lo": 0,
                "hi": 100,
                "verify_batch": [-20, 0, 1, 10, 50],
            }
        ),
        encoding="utf-8",
    )
    _, simd_res = run_json(
        [str(FORGE_INTEL_BIN), "primitive", "simd-cuda", str(simd_spec), str(out_dir / "simd_out")]
    )
    assert simd_res["batch_verified_len"] == 5
    assert simd_res["simd_binary_digest"].startswith("sha256:")
    assert simd_res["cuda_source_digest"].startswith("sha256:")

    report["forge_primitives_v5"] = {
        "superopt_fused_expression": superopt_res["fused_expression"],
        "superopt_dead_nodes_eliminated": superopt_res["eliminated_dead_nodes"],
        "bundle_digest": superopt_res["bundle_digest"],
        "bundle_zero_trust_verified": verify_res["verified"],
        "tampered_bundle_refused_exit_code": tamper_rc,
        "simd_batch_verified_len": simd_res["batch_verified_len"],
        "cuda_source_digest": simd_res["cuda_source_digest"],
    }

    # ── 3. Cortex Wave v5 ───────────────────────────────────────────────────
    masker = cw5.ConstrainedMaskEngine()
    mask_res = masker.filter_candidates(
        [
            "import math\ndef area(r): return math.pi * r * r\n",
            "import os\ndef bad(cmd): return os.system(cmd)\n",
            "def syntax_broken(x: return x\n",
        ]
    )
    assert mask_res["accepted_count"] == 1 and mask_res["masked_count"] == 2

    spec_res = cw5.run_speculative_subtree_decode(
        drafts=[
            cw5.SubtreeDraft("parse_input", "def parse(s): return [int(x) for x in s.split(',')]", 1.2, 60),
            cw5.SubtreeDraft("compute_core", "def core(xs): return sum(x for x in xs if x > 0)", 1.5, 80),
            cw5.SubtreeDraft("format_out", "def fmt(v): return eval(str(v))", 1.1, 40),
        ],
        verifier_fn=lambda d: (
            masker.check_program(d.code)["allowed"],
            "def fmt(v): return str(v)",
        ),
    )
    assert spec_res["accepted_subtrees"] == 2 and spec_res["patched_subtrees"] == 1

    latent_res = cw5.run_latent_plan_refinement(
        task_spec="Find maximum contiguous subarray sum in O(n) time.",
        required_invariants=["empty_input_guard", "all_negative_array", "linear_time_O_n", "no_unsafe_calls"],
    )
    assert latent_res["converged"] is True

    def _quadratic_hotspot() -> int:
        arr = list(range(300))
        acc = 0
        for i in range(len(arr)):
            for j in range(i, len(arr)):
                acc += arr[j] - arr[i]
        return acc

    telemetry_res = cw5.collect_perf_telemetry_dossier(_quadratic_hotspot, label="quadratic_scan")
    assert len(telemetry_res["top_hotspots"]) >= 1

    ctrl = cw5.LearnedSearchController()
    ctrl.update("primitive", True, 0.2, False, verified_pass=True, tokens_spent=0)
    ctrl.update("mcts", False, 0.9, True, verified_pass=True, tokens_spent=600)
    ctrl_path = out_dir / "search_controller.json"
    ctrl.save(ctrl_path)
    ctrl_reloaded = cw5.LearnedSearchController.load(ctrl_path)
    assert ctrl_reloaded.updates == 2
    act_prim = ctrl_reloaded.select_action(True, 0.2, False)["action"]
    assert act_prim == "primitive"

    report["cortex_wave_v5"] = {
        "constrained_mask": {"accepted": mask_res["accepted_count"], "masked": mask_res["masked_count"]},
        "speculative_subtree": {
            "accepted": spec_res["accepted_subtrees"],
            "patched": spec_res["patched_subtrees"],
            "effective_speedup_x": spec_res["effective_speedup_x"],
        },
        "latent_plan": {
            "converged": latent_res["converged"],
            "rounds_used": latent_res["rounds_used"],
            "final_confidence": latent_res["final_confidence"],
        },
        "perf_telemetry": {
            "wall_ms": telemetry_res["wall_ms"],
            "peak_mem_bytes": telemetry_res["peak_mem_bytes"],
            "top_hotspot": telemetry_res["top_hotspots"][0]["function"],
        },
        "rl_search_controller": {
            "persisted_updates": ctrl_reloaded.updates,
            "primitive_case_action": act_prim,
        },
    }

    # ── 4. Cortex Loop v5 (CLI + axon-loop federated ledger import) ─────────
    mem_req = out_dir / "mem_tier.json"
    mem_req.write_text(
        json.dumps(
            {
                "artifacts": [
                    {"artifact_id": "a_cache", "deterministic": True, "pure_computation": True, "call_frequency_per_day": 50, "distinct_inputs_ratio_bps": 400, "avg_tokens_burned": 200, "cross_repo_reusable": True},
                    {"artifact_id": "a_wasm", "deterministic": True, "pure_computation": True, "call_frequency_per_day": 120, "distinct_inputs_ratio_bps": 9200, "avg_tokens_burned": 500, "cross_repo_reusable": True},
                    {"artifact_id": "a_repo", "deterministic": False, "pure_computation": False, "call_frequency_per_day": 3, "distinct_inputs_ratio_bps": 9000, "avg_tokens_burned": 150, "cross_repo_reusable": False},
                    {"artifact_id": "a_lora", "deterministic": False, "pure_computation": False, "call_frequency_per_day": 40, "distinct_inputs_ratio_bps": 9800, "avg_tokens_burned": 1200, "cross_repo_reusable": True},
                ]
            }
        ),
        encoding="utf-8",
    )
    _, mem_res = run_json([str(FORGE_INTEL_BIN), "loop", "memory-tier", str(mem_req)])
    assert len(mem_res["counts"]) == 4

    spec_ok_file = out_dir / "spec_ok.json"
    spec_ok_file.write_text(
        json.dumps({"spec_id": "spec-ok", "constraints": {"mode": "sat", "num_vars": 2, "clauses": [[1, 2], [-1, 2]]}}),
        encoding="utf-8",
    )
    _, spec_ok_res = run_json([str(FORGE_INTEL_BIN), "loop", "check-spec", str(spec_ok_file)])
    assert spec_ok_res["status"] == "consistent_non_vacuous"

    spec_unsat_file = out_dir / "spec_unsat.json"
    spec_unsat_file.write_text(
        json.dumps({"spec_id": "spec-unsat", "constraints": {"mode": "sat", "num_vars": 1, "clauses": [[1], [-1]]}}),
        encoding="utf-8",
    )
    _, spec_unsat_res = run_json([str(FORGE_INTEL_BIN), "loop", "check-spec", str(spec_unsat_file)])
    assert spec_unsat_res["status"] == "contradictory_unsat"

    mile_file = out_dir / "milestones.json"
    mile_file.write_text(
        json.dumps(
            {
                "campaign_id": "camp-v5-week",
                "total_gpu_hours_x10": 60,
                "completed_ids": ["m1_primitives"],
                "milestones": [
                    {"milestone_id": "m1_primitives", "deps": [], "estimated_gpu_hours_x10": 15, "risk_bps": 500, "expected_value_score": 100},
                    {"milestone_id": "m2_kv_tree", "deps": ["m1_primitives"], "estimated_gpu_hours_x10": 35, "risk_bps": 1200, "expected_value_score": 180},
                    {"milestone_id": "m3_weightlab", "deps": ["m2_kv_tree"], "estimated_gpu_hours_x10": 40, "risk_bps": 1800, "expected_value_score": 240},
                ],
            }
        ),
        encoding="utf-8",
    )
    _, mile_res = run_json([str(FORGE_INTEL_BIN), "loop", "milestones", str(mile_file)])
    assert mile_res["topological_order"] == ["m1_primitives", "m2_kv_tree", "m3_weightlab"]

    arch_file = out_dir / "arch.json"
    arch_file.write_text(
        json.dumps(
            {
                "candidates": [
                    {"arch_id": "hybrid_ssm_v5", "family": "hybrid_ssm_attn", "proxy_params_m": 150, "target_params_m": 7000, "proxy_loss_milli": 2150, "scaling_alpha_milli": 95, "proxy_tok_per_sec": 4200, "wrong_accepted": 0},
                    {"arch_id": "dense_base", "family": "dense_transformer", "proxy_params_m": 150, "target_params_m": 7000, "proxy_loss_milli": 2100, "scaling_alpha_milli": 60, "proxy_tok_per_sec": 3100, "wrong_accepted": 0},
                    {"arch_id": "unsafe_cand", "family": "sparse_moe", "proxy_params_m": 150, "target_params_m": 7000, "proxy_loss_milli": 1800, "scaling_alpha_milli": 110, "proxy_tok_per_sec": 5000, "wrong_accepted": 1},
                ]
            }
        ),
        encoding="utf-8",
    )
    _, arch_res = run_json([str(FORGE_INTEL_BIN), "loop", "arch-evolve", str(arch_file)])
    assert arch_res["top_architecture_id"] == "hybrid_ssm_v5"
    assert arch_res["disqualified"] == ["unsafe_cand"]

    # Import verified FederatedSkillBundle into axon-loop hash-chained ledger!
    store_dir = out_dir / "loop_store_v5"
    import_req = out_dir / "federated_import_req.json"
    import_req.write_text(
        json.dumps(
            {
                "schema": "axon.loop.cortex-loop-federated-import/5",
                "campaign_id": "camp-v5-live",
                "expected_epoch": 0,
                "origin_node_id": verify_res["origin_node_id"],
                "capability": verify_res["capability"],
                "bundle_digest": verify_res["bundle_digest"],
                "proof_kind": verify_res["proof_kind"],
                "proof_verified": verify_res["verified"],
                "wrong_accepted": 0,
                "perf_speedup_ppm": 6400000,
                "issuer_ref": "op:system-v5-e2e",
                "receipt": {
                    "bundle_digest": verify_res["bundle_digest"],
                    "fused_expression": superopt_res["fused_expression"],
                    "verified": True,
                },
            }
        ),
        encoding="utf-8",
    )
    _, imp_res = run_json(
        [str(AXON_LOOP_BIN), "--store", str(store_dir), "cortex-loop", "import-bundle", "--in", str(import_req)]
    )
    assert imp_res["entry"]["campaign_epoch"] == 1

    _, arch_view = run_json(
        [str(AXON_LOOP_BIN), "--store", str(store_dir), "cortex-loop", "archive", "--campaign", "camp-v5-live"]
    )
    assert arch_view["campaign_epoch"] == 1
    assert len(arch_view["federated_imports"]) == 1

    report["cortex_loop_v5"] = {
        "memory_tier_counts": mem_res["counts"],
        "spec_ok_status": spec_ok_res["status"],
        "spec_unsat_status": spec_unsat_res["status"],
        "milestone_order": mile_res["topological_order"],
        "arch_evolve_winner": arch_res["top_architecture_id"],
        "federated_ledger_epoch": arch_view["campaign_epoch"],
        "federated_imports_recorded": len(arch_view["federated_imports"]),
    }

    summary_path = out_dir / "system_v5_summary.json"
    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("SYSTEM_V5_E2E_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
