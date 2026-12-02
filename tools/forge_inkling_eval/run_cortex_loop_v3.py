#!/usr/bin/env python3
"""
System v3 Unified E2E Runner — Exercises ALL 4 Layers Together:
  1. Forge Primitives v3:
       - Zero-spec automatic trace-to-primitive mining (`forge-intel primitive mine`)
       - Structured imperative loops + linear-memory WASM compilation (`primitive compile-v3`)
       - Universal domain equivalence proof (`universal_domain_equivalence_certificate`)
  2. Cortex Wave v3:
       - Mid-thought KV-fork tree search + Pause/Execute/Resume witness injection
       - PRM early-abort pruning + Cross-Branch AST Patch Fusion
       - Unified Multi-Model Cascade (`Primitives -> Inkling -> Qwen3.8-Next-Flash` teacher capture)
  3. Cortex Loop v3:
       - Self-hosting low-noise pinned-core perf optimization (`perf_bench_oracle@1`)
       - Red-Team / Blue-Team adversarial co-evolution (`forge-intel loop red-blue`)
       - Multi-Island MAP-Elites + Active FLOP Allocation (`forge-intel loop islands`)
       - Offline WeightLab EditSwap Consolidation (`loop consolidate` -> `axon-loop cortex-loop consolidate`)
       - Counterfactual Leave-One-Out Pruning (`loop prune` -> `axon-loop cortex-loop prune`)
  4. External RSI Accelerators:
       - WarmCheckDaemon (Python + MiCode Code Mode TypeScript verifier + digest cache hits)
       - CowSnapshotSandbox (`cp --reflink=auto` CoW clone test runner)
       - Pinned-Core Perf Bench Harness + AsyncDistillationQueue
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import cortex_wave_v3 as cw3  # noqa: E402
import rsi_accelerators as acc  # noqa: E402
import run_eval  # noqa: E402

DEFAULT_FORGE_INTEL = HERE.parent.parent / "target" / "debug" / "forge-intel"
DEFAULT_AXON_LOOP = HERE.parent.parent / "target" / "debug" / "axon-loop"


def run_json(cmd: list[str]) -> dict[str, Any]:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr}")
    return json.loads(proc.stdout)


def forge_call(forge_bin: Path, verb_args: list[str], payload: dict[str, Any], extra_pos: list[str] | None = None) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(payload, f)
        path = f.name
    try:
        cmd = [str(forge_bin), *verb_args, path, *(extra_pos or [])]
        return run_json(cmd)
    finally:
        os.unlink(path)


def loop_call(loop_bin: Path, store_dir: Path, verb_args: list[str], payload: dict[str, Any] | None = None) -> dict[str, Any]:
    if payload is None:
        return run_json([str(loop_bin), "--store", str(store_dir), *verb_args])
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(payload, f)
        path = f.name
    try:
        return run_json([str(loop_bin), "--store", str(store_dir), *verb_args, "--in", path])
    finally:
        os.unlink(path)


class _StubStudentClient:
    """Deterministic stub simulating Inkling partial branches + PRM hazard + Wave-4 escalation."""

    model = "Inkling-2-Mini"

    def chat(self, system_prompt: str, user_prompt: str, seed: int, **kwargs: Any) -> run_eval.CereCallResult:
        if "[TASK_ID:v3_fusion_demo]" in user_prompt:
            if seed == 300:
                # Branch 0: passes fn_a, fails fn_b
                code = "def fn_a(x):\n    return x * 2\n\ndef fn_b(x):\n    return x\n"
            elif seed == 301:
                # Branch 1: fails fn_a, passes fn_b
                code = "def fn_a(x):\n    return 0\n\ndef fn_b(x):\n    return x + 10\n"
            else:
                # Branch 2: triggers PRM early abort (banned eval!)
                code = "def fn_a(x):\n    return eval('x * 2')\n"
            return run_eval.CereCallResult(
                text=f"```python\n{code}```",
                prompt_tokens=150,
                completion_tokens=70,
                cached_tokens=120,
            )
        if "[TASK_ID:v3_cascade_demo]" in user_prompt:
            # Student fails all branches so Wave-4 Teacher Cascade triggers!
            code = "def solve_hard(xs):\n    return []\n"
            return run_eval.CereCallResult(
                text=f"```python\n{code}```",
                prompt_tokens=180,
                completion_tokens=60,
                cached_tokens=140,
            )
        # Mid-thought witness injection task
        code = "def solve_with_witness():\n    return 6\n"
        return run_eval.CereCallResult(
            text=f"Thinking: <<PRIMITIVE:{{\"array\": [4, -1, 2, 1]}}>>\n```python\n{code}```",
            prompt_tokens=140,
            completion_tokens=65,
            cached_tokens=110,
        )


class _StubTeacherClient:
    """Deterministic stub simulating Qwen 3.8 Next Flash Wave-4 teacher rescue."""

    model = "Qwen3.8-Next-Flash"

    def chat(self, system_prompt: str, user_prompt: str, seed: int, **kwargs: Any) -> run_eval.CereCallResult:
        code = "def solve_hard(xs):\n    return sorted(set(xs))\n"
        return run_eval.CereCallResult(
            text=f"```python\n{code}```",
            prompt_tokens=220,
            completion_tokens=80,
            cached_tokens=150,
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="System v3 Unified Verification Runner")
    ap.add_argument("--forge-intel", type=Path, default=DEFAULT_FORGE_INTEL)
    ap.add_argument("--axon-loop", type=Path, default=DEFAULT_AXON_LOOP)
    ap.add_argument("--out", type=Path, default=Path("/tmp/system-v3-e2e"))
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    store_dir = args.out / "loop_store"
    store_dir.mkdir(parents=True, exist_ok=True)
    campaign_id = "cortex-loop-v3-e2e"

    print("=== 1. Forge Primitives v3: Zero-Spec Mining + Imperative Loops/Memory WASM + Universal Proof ===")
    mined = forge_call(
        args.forge_intel,
        ["primitive", "mine"],
        {
            "min_occurrences": 2,
            "min_total_tokens": 1000,
            "observations": [
                {
                    "pattern_key": "kadane_subarray",
                    "params": ["n"],
                    "body": "let i = 0; let cur = 0; let best = 0; while i < n { let v = mem[i]; cur = max(v, cur + v); if i == 0 || cur > best { best = cur; } i = i + 1; } return best;",
                    "tokens_burned": 1800,
                    "sample_inputs": [{"array": [-2, 1, -3, 4, -1, 2, 1, -5, 4], "expected": 6}],
                },
                {
                    "pattern_key": "kadane_subarray",
                    "params": ["n"],
                    "body": "let i = 0; let cur = 0; let best = 0; while i < n { let v = mem[i]; cur = max(v, cur + v); if i == 0 || cur > best { best = cur; } i = i + 1; } return best;",
                    "tokens_burned": 2100,
                    "sample_inputs": [{"array": [-5, -2, -8], "expected": -2}],
                },
            ],
        },
        extra_pos=[str(args.out / "mined_primitives")],
    )
    assert mined["count"] == 1
    kadane_cand = mined["candidates"][0]
    wasm_plugins = [(Path(kadane_cand["manifest_path"]), Path(kadane_cand["wasm_path"]))]
    print(
        f"  Mined `{kadane_cand['capability']}` ({kadane_cand['wasm_size_bytes']}B, "
        f"uses_memory={kadane_cand['uses_memory']}, saved={kadane_cand['total_tokens_burned']} tok)"
    )

    proved = forge_call(
        args.forge_intel,
        ["primitive", "compile-v3"],
        {
            "id": "forge.intel.iter_mul_v3",
            "revision": "1",
            "params": ["x", "y"],
            "program": "let acc = 0; let i = 0; while i < y { acc = acc + x; i = i + 1; } return acc;",
            "test_cases": [{"args": [6, 7], "expected": 42}],
            "proof_domain": [[-5, 5], [0, 5]],
        },
        extra_pos=[str(args.out / "proved_v3")],
    )
    assert proved["universal_proof"]["kind"] == "universal_domain_equivalence_certificate"
    assert proved["universal_proof"]["certificate"]["points_proved"] == 66
    print(
        f"  Proved `{proved['capability']}` universally across "
        f"{proved['universal_proof']['certificate']['points_proved']} domain points (0 disagreements)"
    )

    print("\n=== 2. Cortex Wave v3: Mid-Thought Witness + PRM Early Abort + Patch Fusion + Teacher Cascade ===")
    student = _StubStudentClient()
    teacher = _StubTeacherClient()

    # 2a. Mid-thought Pause->Execute->Resume interception on array Kadane WASM plugin!
    task_mid = {
        "task_id": "v3_mid_thought_demo",
        "split": "dev",
        "bucket": "algorithmic",
        "prompt": "Compute Kadane max subarray.",
        "visible_tests": "assert solve_with_witness() == 6",
        "hidden_tests": "assert solve_with_witness() == 6",
    }
    res_mid = cw3.run_cortex_wave_v3(student, task_mid, args.forge_intel, wasm_plugins=wasm_plugins, use_guard=False)
    assert res_mid.passed_hidden and len(res_mid.mid_thought_injections) >= 1
    print(
        f"  Mid-Thought Intercept: passed={res_mid.passed_hidden}, "
        f"witness_injections={len(res_mid.mid_thought_injections)} ({res_mid.mid_thought_injections[0]['capability']})"
    )

    # 2b. PRM early-abort + Cross-Branch AST Patch Fusion!
    task_fuse = {
        "task_id": "v3_fusion_demo",
        "split": "dev",
        "bucket": "algorithmic",
        "prompt": "Implement fn_a(x) = 2*x and fn_b(x) = x + 10.",
        "visible_tests": "assert fn_a(5) == 10\nassert fn_b(5) == 15",
        "hidden_tests": "assert fn_a(9) == 18 and fn_b(9) == 19",
    }
    res_fuse = cw3.run_cortex_wave_v3(student, task_fuse, args.forge_intel, use_guard=False)
    assert res_fuse.passed_hidden and res_fuse.fused_patch_used and res_fuse.prm_aborts == 1
    print(
        f"  Patch Fusion + PRM:    passed={res_fuse.passed_hidden}, "
        f"fused={res_fuse.fused_patch_used}, prm_aborts={res_fuse.prm_aborts}"
    )

    # 2c. Unified Multi-Model Cascade (Inkling -> Qwen 3.8 Next Flash teacher capture!)
    task_casc = {
        "task_id": "v3_cascade_demo",
        "split": "dev",
        "bucket": "algorithmic",
        "prompt": "Implement solve_hard(xs) returning sorted unique integers.",
        "visible_tests": "assert solve_hard([3, 1, 2, 1]) == [1, 2, 3]",
        "hidden_tests": "assert solve_hard([5, 5, -1, 2]) == [-1, 2, 5]",
    }
    res_casc = cw3.run_cortex_wave_v3(
        student, task_casc, args.forge_intel, teacher_client=teacher, use_guard=False
    )
    assert res_casc.passed_hidden and res_casc.escalated_to_teacher and res_casc.teacher_rescue_trajectory is not None
    print(
        f"  Teacher Cascade:       passed={res_casc.passed_hidden}, "
        f"escalated={res_casc.escalated_to_teacher}, teacher={res_casc.teacher_rescue_trajectory['teacher_model']}"
    )

    print("\n=== 3. External RSI Velocity Accelerators (WarmCheck + MiCode TS + CoW Sandbox + Pinned Perf) ===")
    daemon = acc.WarmCheckDaemon(cache_file=args.out / "warm_check.jsonl")
    bad_ts = daemon.check_micode_ts(
        "async function run() {\n  tools.readFile('a.ts');\n  try { eval('1'); } catch (e) {}\n}\n"
    )
    assert not bad_ts.passed and len(bad_ts.errors) >= 3
    good_ts_1 = daemon.check_micode_ts(
        "async function run() {\n  const x = await tools.readFile('a.ts');\n  return x;\n}\n"
    )
    good_ts_2 = daemon.check_micode_ts(
        "async function run() {\n  const x = await tools.readFile('a.ts');\n  return x;\n}\n"
    )
    assert good_ts_1.passed and good_ts_2.passed and good_ts_2.cached
    print(
        f"  MiCode TS Verifier:    bad_caught={len(bad_ts.errors)} errors, "
        f"good_cached={good_ts_2.cached} ({good_ts_2.elapsed_ms:.3f}ms)"
    )

    sandbox = acc.CowSnapshotSandbox(args.out / "cow_base")
    sandbox.seed_files({"lib.py": "def helper(x):\n    return x + 1\n"})
    cow_res = sandbox.run_in_cow_clone(
        {"test_run.py": "from lib import helper\nassert helper(41) == 42\nprint('COW_OK')\n"},
        [sys.executable, "test_run.py"],
    )
    assert cow_res["ok"] and "COW_OK" in cow_res["stdout"]
    print(
        f"  CoW Snapshot Sandbox:  ok={cow_res['ok']}, clone={cow_res['clone_ms']}ms, exec={cow_res['exec_ms']}ms"
    )

    # Self-hosting pinned-core perf benchmark: naive O(n^2) dedup vs O(n) dict.fromkeys
    base_code = (
        "def dedup_preserve(xs):\n"
        "    out = []\n"
        "    for x in xs:\n"
        "        if x not in out:\n"
        "            out.append(x)\n"
        "    return out\n"
    )
    opt_code = "def dedup_preserve(xs):\n    return list(dict.fromkeys(xs))\n"
    setup = "DATA = [i % 1200 for i in range(6000)]"
    p_base = acc.run_pinned_perf_bench(base_code, setup, "dedup_preserve(DATA)", trials=5)
    p_opt = acc.run_pinned_perf_bench(opt_code, setup, "dedup_preserve(DATA)", trials=5)
    assert p_base["output_hash"] == p_opt["output_hash"]
    perf_oracle = forge_call(
        args.forge_intel,
        ["primitive", "run", "forge.intel.perf_bench_oracle@1"],
        {
            "baseline_samples_us": p_base["samples_us"],
            "candidates": [{"candidate_ref": "opt", "samples_us": p_opt["samples_us"], "equivalent": True}],
            "min_samples": 5,
            "require_disjoint_iqr": True,
            "min_speedup_ppm": 1_050_000,
        },
    )
    assert perf_oracle["status"] == "SUCCESS", perf_oracle
    speedup_x = perf_oracle["output"]["best_speedup_ppm"] / 1_000_000.0
    print(
        f"  Self-Hosting Perf:     pinned_core={p_opt['pinned_core']}, "
        f"verified_speedup={speedup_x:.2f}x (WrongAcc=0)"
    )

    print("\n=== 4. Cortex Loop v3: Red/Blue + MAP-Elites Islands + Offline Consolidation + Pruning ===")
    rb = forge_call(
        args.forge_intel,
        ["loop", "red-blue"],
        {
            "campaign_id": campaign_id,
            "round": 1,
            "champion_ref": "cand:g1",
            "probes": [
                {
                    "probe_id": "rt-neg-burst",
                    "target_id": "rate_limiter",
                    "attack_class": "wrong_accepted_trap",
                    "input_summary": "burst=-5",
                    "breached_champion": True,
                    "wrong_accepted": True,
                },
                {
                    "probe_id": "rt-all-neg",
                    "target_id": "kadane_subarray",
                    "attack_class": "boundary",
                    "input_summary": "[-5,-2,-8]",
                    "breached_champion": False,
                    "wrong_accepted": False,
                },
            ],
        },
    )
    assert rb["breaches"] == 1 and len(rb["blue_team_obligations"]) == 1
    print(
        f"  Red/Blue Co-Evolution: defense={rb['defense_rate_bps']/100:.1f}%, "
        f"blue_obligations={len(rb['blue_team_obligations'])} ({rb['blue_team_obligations'][0]['action']})"
    )

    isl = forge_call(
        args.forge_intel,
        ["loop", "islands"],
        {
            "campaign_id": campaign_id,
            "total_budget_tokens": 100_000,
            "candidates": [
                {
                    "island": "speed",
                    "candidate_id": "cand:speed-opt",
                    "pass_rate_bps": 10000,
                    "wrong_accepted": 0,
                    "p50_speedup_x100": int(speedup_x * 100),
                    "tokens_per_solve": 600,
                    "primitive_offload_bps": 3000,
                    "recent_gain_score": 800,
                    "recent_tokens_spent": 4000,
                },
                {
                    "island": "primitive_offload",
                    "candidate_id": "cand:wasm-kadane",
                    "pass_rate_bps": 10000,
                    "wrong_accepted": 0,
                    "p50_speedup_x100": 500,
                    "tokens_per_solve": 250,
                    "primitive_offload_bps": 7500,
                    "recent_gain_score": 400,
                    "recent_tokens_spent": 4000,
                },
            ],
        },
    )
    print(f"  MAP-Elites Allocation: {isl['budget_allocation_tokens']}")

    # Enqueue verified teacher rescue + perf speedup into AsyncDistillationQueue -> consolidate -> axon-loop ledger!
    queue = acc.AsyncDistillationQueue(args.out / "distill_queue.jsonl")
    queue.enqueue(res_casc.teacher_rescue_trajectory)
    queue.enqueue(
        {
            "task_id": "self_host_dedup",
            "split": "dev",
            "bucket": "perf",
            "prompt_digest": acc.sha256_text("dedup_preserve"),
            "source_kind": "perf_speedup",
            "teacher_model": None,
            "failed_hash": acc.sha256_text(base_code),
            "verified_fix_hash": acc.sha256_text(opt_code),
            "speedup_x100": int(speedup_x * 100),
            "wrong_accepted": False,
        }
    )
    cons_plan = queue.build_consolidation_plan(
        args.forge_intel, campaign_id, 1, "Inkling-2-Mini", [], objective="dpo", min_pairs=2
    )
    assert cons_plan["ready_to_build"] and cons_plan["accepted_pairs"] == 2

    # Record G0 -> Weight Consolidation -> Counterfactual Pruning in durable `axon-loop` ledger!
    loop_call(
        args.axon_loop,
        store_dir,
        ["cortex-loop", "record"],
        {
            "schema": "axon.loop.cortex-loop-record/2",
            "campaign_id": campaign_id,
            "generation": 0,
            "expected_epoch": 0,
            "incumbent_ref": "cand:none",
            "candidate_ref": "cand:v3-g0",
            "promoted": True,
            "pass_rate_bps": 10000,
            "wrong_accepted": 0,
            "tokens_per_solve": 420,
            "p50_speedup_x100": int(speedup_x * 100),
            "wall_ms": 250,
            "primitive_offload_bps": 6000,
            "lever_kinds": ["wasm_primitive_compile", "patch_fusion", "teacher_cascade"],
            "active_primitive_refs": [kadane_cand["capability"], proved["capability"]],
            "guard_reproducer_refs": ["blue-r1-rt-neg-burst"],
            "rejected_mutation_ids": [],
            "issuer_ref": "op:cortex-loop-v3",
            "receipt": {"speedup_x100": int(speedup_x * 100), "mined": kadane_cand["capability"]},
        },
    )
    adapter_sha = "sha256:" + hashlib.sha256(cons_plan["dataset_digest"].encode()).hexdigest()
    loop_call(
        args.axon_loop,
        store_dir,
        ["cortex-loop", "consolidate"],
        {
            "schema": "axon.loop.cortex-loop-consolidate/3",
            "campaign_id": campaign_id,
            "generation": 0,
            "expected_epoch": 1,
            "student_model": "Inkling-2-Mini",
            "adapter_name": cons_plan["proposed_adapter_name"],
            "adapter_sha256": adapter_sha,
            "pairs_count": cons_plan["accepted_pairs"],
            "heldout_pass_rate_bps": 10000,
            "heldout_wrong_accepted": 0,
            "issuer_ref": "op:cortex-loop-v3",
            "receipt": cons_plan,
        },
    )
    pr_plan = forge_call(
        args.forge_intel,
        ["loop", "prune"],
        {
            "campaign_id": campaign_id,
            "ablations": [
                {
                    "component_id": kadane_cand["capability"],
                    "component_kind": "wasm_primitive",
                    "pass_contribution_bps": 0,
                    "speedup_contribution_x100": 400,
                    "tokens_saved_per_solve": 1800,
                    "wrong_acc_prevented": 0,
                },
                {
                    "component_id": "wasm:obsolete_scalar_v0",
                    "component_kind": "wasm_primitive",
                    "pass_contribution_bps": 0,
                    "speedup_contribution_x100": 0,
                    "tokens_saved_per_solve": 0,
                    "wrong_acc_prevented": 0,
                },
            ],
        },
    )
    loop_call(
        args.axon_loop,
        store_dir,
        ["cortex-loop", "prune"],
        {
            "schema": "axon.loop.cortex-loop-prune/3",
            "campaign_id": campaign_id,
            "expected_epoch": 2,
            "pruned_component_ids": pr_plan["prune_ids"],
            "kept_component_ids": pr_plan["keep_ids"],
            "reason": "counterfactual leave-one-out ablation retired zero-impact primitive",
            "issuer_ref": "op:cortex-loop-v3",
        },
    )

    arch = loop_call(args.axon_loop, store_dir, ["cortex-loop", "archive", "--campaign", campaign_id])
    assert arch["campaign_epoch"] == 3
    assert len(arch["consolidations"]) == 1
    assert arch["retired_components"] == ["wasm:obsolete_scalar_v0"]
    (args.out / "v3_archive.json").write_text(json.dumps(arch, indent=2), encoding="utf-8")

    print(
        f"  Ledger Consolidation:  adapter={arch['consolidations'][0]['adapter_name']} "
        f"(pairs={arch['consolidations'][0]['pairs_count']}, WA=0)"
    )
    print(
        f"  Counterfactual Prune:  kept={pr_plan['keep_ids']} retired={arch['retired_components']} "
        f"(epoch={arch['campaign_epoch']})"
    )
    print("\nSYSTEM_V3_E2E_OK")


if __name__ == "__main__":
    main()
