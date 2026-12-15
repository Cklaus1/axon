#!/usr/bin/env python3
"""Safe off-peak distillation & teacher harness for DeepSeek-V4.1-Flash-1214.

Enforces:
  - Headroom guards: >=64 GB free RAM & >=20 GB free GPU-0 VRAM before live execution
  - Hard WrongAcc == 0 invariant: only verified teacher solutions are written
  - Strict parallel-tool prompt format compatible with V4.1-Flash-1214 encoding
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Optional

# Support both direct script execution (this file's directory on sys.path) and package
# import (tools.omniworld.deepseek_v41_offpeak_teacher). If the sibling tiered-runtime
# module or its numpy dependency is unavailable, fall back to None so the harness
# degrades gracefully rather than failing at import time.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

try:
    try:
        from .deepseek_v41_tiered_runtime import plan_3tier_placement  # type: ignore[attr-defined]
    except ImportError:
        from deepseek_v41_tiered_runtime import plan_3tier_placement  # noqa: F401
except Exception:  # numpy / import failure -> safe fallback
    plan_3tier_placement = None  # type: ignore[assignment]


def inspect_host_headroom(model_dir: Path) -> dict[str, Any]:
    """Read system headroom and recommend safe backend for model execution."""
    result = {
        "mem_available_gb": 0.0,
        "gpu0_free_vram_gb": 0.0,
        "config_json_exists": False,
        "shard_count": 0,
        "recommended_backend": "queue_only_insufficient_ram",
        "safe_to_execute": False,
    }
    
    # /proc/meminfo
    meminfo_path = Path("/proc/meminfo")
    if meminfo_path.exists():
        for line in meminfo_path.read_text().split("\n"):
            if line.startswith("MemAvailable:"):
                kb = int(line.split()[1])
                result["mem_available_gb"] = kb / (1024 * 1024)
                break
    
    # nvidia-smi GPU 0 free VRAM
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "--id=0"],
            capture_output=True, text=True, timeout=5
        )
        if out.returncode == 0 and out.stdout.strip():
            mb = float(out.stdout.strip().split("\n")[0])
            result["gpu0_free_vram_gb"] = mb / 1024
    except Exception:
        pass
    
    # model config.json & shard count
    config_path = model_dir / "config.json"
    result["config_json_exists"] = config_path.exists()
    
    shard_files = list(model_dir.glob("*.safetensors")) + list(model_dir.glob("pytorch_model-*.bin"))
    result["shard_count"] = len(shard_files)
    
    # Safety guardrails: require >=64 GB free RAM & >=20 GB free GPU-0 VRAM
    if result["mem_available_gb"] >= 64 and result["gpu0_free_vram_gb"] >= 20:
        result["safe_to_execute"] = True
        if result["shard_count"] == 0:
            result["recommended_backend"] = "mmap_cpu_gpu_offload"
        elif result["shard_count"] <= 8:
            result["recommended_backend"] = "multinode_torchrun_tp8"
        else:
            result["recommended_backend"] = "mmap_cpu_gpu_offload"
    else:
        result["safe_to_execute"] = False
        result["recommended_backend"] = "queue_only_insufficient_ram"

    # Attach a concise 3-tier placement summary when the planner is available and a
    # config.json exists. Non-fatal: preserve all existing keys/guards on any failure.
    if plan_3tier_placement is not None and config_path.exists():
        try:
            _plan = plan_3tier_placement(model_dir)
            _pl = _plan.get("placement", {})
            _fp = _plan.get("footprints_gb", {})
            _hr = _plan.get("host_headroom_gb", {})
            _b32 = _plan.get("batch_throughput_curve", {}).get("B=32", {})
            result["tiered_placement"] = {
                "tier0_nvme_engram_gb": _fp.get("tier0_nvme_engram_gb"),
                "tier1_vram_hot_experts_per_layer": _pl.get("tier1_vram_hot_experts_per_layer"),
                "tier2_ram_cold_experts_per_layer": _pl.get("tier2_ram_cold_experts_per_layer"),
                "est_zipf_vram_hit_rate": _pl.get("est_zipf_vram_hit_rate"),
                "safe_to_stage_engram": _hr.get("safe_to_stage_engram"),
                "b32_agg_tok_s": _b32.get("agg_tok_s"),
            }
        except Exception:
            pass

    return result


def harvest_teacher_queue(
    *,
    pending_dir: Path = Path("/var/lib/axon-forge/telemetry/micode_pending_escalations"),
    hard_tasks_path: Path = Path("/var/lib/axon-forge/looped_coder_data/auto_graduated_hard_tasks.jsonl"),
    theorem_queue_path: Path = Path("/var/lib/axon-forge/telemetry/cere_math_theorem_queue.jsonl"),
    max_items: int = 20,
) -> list[dict]:
    """Collect unresolved hard problems into deduplicated structured teacher tasks."""
    seen_ids = set()
    tasks = []
    
    # 1. Pending escalations
    if pending_dir.exists():
        for escalation_file in sorted(pending_dir.glob("*.json"))[:max_items]:
            try:
                data = json.loads(escalation_file.read_text())
                task_id = data.get("task_id") or escalation_file.stem
                if task_id not in seen_ids:
                    seen_ids.add(task_id)
                    tasks.append({
                        "id": task_id,
                        "source": "pending_escalation",
                        "domain": data.get("domain", "unknown"),
                        "prompt": data.get("prompt", data.get("message", "")),
                        "verify_cmd": data.get("verify_cmd", ""),
                        "system_instruction": "You are DeepSeek-V4.1-Flash-1214. Batch parallel tool calls where possible. Interleave verification. Output concise patches.",
                    })
            except Exception:
                pass
    
    # 2. Signal-9 hard tasks
    if hard_tasks_path.exists() and len(tasks) < max_items:
        for line in hard_tasks_path.read_text().split("\n"):
            if len(tasks) >= max_items:
                break
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                task_id = data.get("task_id") or data.get("id") or f"hard_{len(tasks)}"
                if task_id not in seen_ids:
                    seen_ids.add(task_id)
                    tasks.append({
                        "id": task_id,
                        "source": "signal9_hard_task",
                        "domain": data.get("domain", "unknown"),
                        "prompt": data.get("prompt", data.get("problem", "")),
                        "verify_cmd": data.get("verify_cmd", data.get("test_cmd", "")),
                        "system_instruction": "You are DeepSeek-V4.1-Flash-1214. Batch parallel tool calls where possible. Interleave verification. Output concise patches.",
                    })
            except Exception:
                pass
    
    # 3. Unproved theorems
    if theorem_queue_path.exists() and len(tasks) < max_items:
        for line in theorem_queue_path.read_text().split("\n"):
            if len(tasks) >= max_items:
                break
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                if data.get("proved", False):
                    continue
                task_id = data.get("theorem_id") or data.get("id") or f"thm_{len(tasks)}"
                if task_id not in seen_ids:
                    seen_ids.add(task_id)
                    tasks.append({
                        "id": task_id,
                        "source": "cere_math_theorem",
                        "domain": "formal_math",
                        "prompt": data.get("statement", data.get("theorem", "")),
                        "verify_cmd": data.get("verify_cmd", ""),
                        "system_instruction": "You are DeepSeek-V4.1-Flash-1214. Batch parallel tool calls where possible. Interleave verification. Output concise proofs.",
                    })
            except Exception:
                pass
    
    return tasks[:max_items]


def format_dsv41_parallel_tool_prompt(task: dict) -> dict:
    """Build DeepSeek-V4.1 native conversation payload for batched parallel tool calls."""
    system_msg = task.get("system_instruction", "You are DeepSeek-V4.1-Flash-1214.")
    
    return {
        "messages": [
            {"role": "system", "content": system_msg},
            {
                "role": "user",
                "content": task.get("prompt", ""),
            },
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "batched_tool_call",
                    "description": "Execute multiple tools in parallel. Use when solving multi-part problems.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "calls": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "verify_patch",
                    "description": "Run verification on candidate patch before outputting.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "patch": {"type": "string"},
                            "verify_cmd": {"type": "string"},
                        },
                    },
                },
            },
        ],
        "tool_choice": "auto",
        "stream": False,
    }


def distill_verified_solution(
    task: dict,
    *,
    teacher_response: str,
    rejected_response: str = "",
    verify_fn: Optional[Callable[[str], tuple[bool, str]]] = None,
    sft_out: Path,
    dpo_out: Path,
) -> dict:
    """Hard WrongAcc == 0 gate: only write verified teacher solutions.
    
    Refuses unverified writes (wrong_acc == 0 invariant).
    """
    result = {"written": False, "reason": "", "sft_rows": 0, "dpo_rows": 0}
    
    # Run verification if provided
    if verify_fn is not None:
        verify_ok, details = verify_fn(teacher_response)
        if not verify_ok:
            result["reason"] = f"Verification failed: {details}"
            return result
    else:
        result["reason"] = "No verify_fn provided; refusing unverified write"
        return result
    
    # SFT row schema: axon.dsv41_teacher_sft/1
    sft_row = {
        "schema": "axon.dsv41_teacher_sft/1",
        "task_id": task.get("id", "unknown"),
        "prompt": task.get("prompt", ""),
        "response": teacher_response,
        "domain": task.get("domain", "unknown"),
        "source": task.get("source", "unknown"),
    }
    
    # Dedup: check existing SFT rows
    existing_sft = set()
    if sft_out.exists():
        for line in sft_out.read_text().split("\n"):
            if line.strip():
                try:
                    row = json.loads(line)
                    existing_sft.add((row.get("task_id"), row.get("response")))
                except Exception:
                    pass
    
    if (sft_row["task_id"], sft_row["response"]) in existing_sft:
        result["reason"] = "Duplicate SFT row; skipped"
        return result
    
    # Write SFT row
    sft_out.parent.mkdir(parents=True, exist_ok=True)
    with sft_out.open("a") as f:
        f.write(json.dumps(sft_row) + "\n")
    result["sft_rows"] += 1
    
    # DPO pair schema: axon.dsv41_teacher_dpo/1 (only if rejected_response non-empty)
    if rejected_response:
        dpo_row = {
            "schema": "axon.dsv41_teacher_dpo/1",
            "task_id": task.get("id", "unknown"),
            "prompt": task.get("prompt", ""),
            "chosen": teacher_response,
            "rejected": rejected_response,
            "domain": task.get("domain", "unknown"),
            "source": task.get("source", "unknown"),
        }
        
        # Dedup: check existing DPO rows
        existing_dpo = set()
        if dpo_out.exists():
            for line in dpo_out.read_text().split("\n"):
                if line.strip():
                    try:
                        row = json.loads(line)
                        existing_dpo.add((row.get("task_id"), row.get("chosen"), row.get("rejected")))
                    except Exception:
                        pass
        
        if (dpo_row["task_id"], dpo_row["chosen"], dpo_row["rejected"]) not in existing_dpo:
            dpo_out.parent.mkdir(parents=True, exist_ok=True)
            with dpo_out.open("a") as f:
                f.write(json.dumps(dpo_row) + "\n")
            result["dpo_rows"] += 1
    
    result["written"] = True
    result["reason"] = "Verified and written"
    return result


def self_test() -> dict:
    """Run hermetic self-test in temporary directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        
        # Test 1: inspect_host_headroom guardrails
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        headroom = inspect_host_headroom(model_dir)
        assert "mem_available_gb" in headroom
        assert "recommended_backend" in headroom
        
        # Test 2: queue harvesting + dedup
        queue_tasks = harvest_teacher_queue(
            pending_dir=tmp_path / "pending",
            hard_tasks_path=tmp_path / "hard.jsonl",
            theorem_queue_path=tmp_path / "thm.jsonl",
            max_items=10,
        )
        assert isinstance(queue_tasks, list)
        
        # Test 3: DSV41 parallel-tool prompt formatting
        test_task = {"id": "test_1", "prompt": "Solve this", "system_instruction": "Test"}
        payload = format_dsv41_parallel_tool_prompt(test_task)
        assert "messages" in payload
        assert "tools" in payload
        
        # Test 4: verified SFT/DPO write on verify_ok=True
        sft_out = tmp_path / "sft.jsonl"
        dpo_out = tmp_path / "dpo.jsonl"
        
        def mock_verify(response: str) -> tuple[bool, str]:
            return (True, "All checks passed")
        
        distill_result = distill_verified_solution(
            test_task,
            teacher_response="Verified solution",
            rejected_response="Wrong solution",
            verify_fn=mock_verify,
            sft_out=sft_out,
            dpo_out=dpo_out,
        )
        assert distill_result["written"] == True
        assert sft_out.exists()
        assert dpo_out.exists()
        
        # Test 5: strict rejection when verify_ok=False
        sft_out2 = tmp_path / "sft2.jsonl"
        dpo_out2 = tmp_path / "dpo2.jsonl"
        
        def mock_verify_fail(response: str) -> tuple[bool, str]:
            return (False, "Verification failed")
        
        reject_result = distill_verified_solution(
            test_task,
            teacher_response="Bad solution",
            rejected_response="Also bad",
            verify_fn=mock_verify_fail,
            sft_out=sft_out2,
            dpo_out=dpo_out2,
        )
        assert reject_result["written"] == False
        assert not sft_out2.exists()
        assert not dpo_out2.exists()

        # Test 6: tiered_placement summary attached when config.json exists
        (model_dir / "config.json").write_text(
            json.dumps({
                "model_type": "deepseek_v41",
                "text_config": {
                    "num_hidden_layers": 40,
                    "n_routed_experts": 384,
                    "num_experts_per_tok": 6,
                    "hidden_size": 5120,
                    "moe_intermediate_size": 2304,
                },
            }),
            encoding="utf-8",
        )
        headroom_with_cfg = inspect_host_headroom(model_dir)
        assert headroom_with_cfg["config_json_exists"] is True
        if plan_3tier_placement is not None:
            tp = headroom_with_cfg.get("tiered_placement")
            assert isinstance(tp, dict), "Expected tiered_placement summary dict"
            for req_key in (
                "tier0_nvme_engram_gb",
                "tier1_vram_hot_experts_per_layer",
                "tier2_ram_cold_experts_per_layer",
                "est_zipf_vram_hit_rate",
                "safe_to_stage_engram",
                "b32_agg_tok_s",
            ):
                assert req_key in tp, f"Missing tiered_placement key: {req_key}"

        return {
            "status": "pass",
            "tests_run": 6,
            "headroom_check": headroom["recommended_backend"],
            "tiered_placement_available": plan_3tier_placement is not None,
            "queue_tasks_harvested": len(queue_tasks),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="DeepSeek-V4.1-Flash-1214 off-peak teacher harness")
    parser.add_argument("--inspect", action="store_true", help="Inspect host headroom for model execution")
    parser.add_argument("--build-queue", action="store_true", help="Harvest teacher queue")
    parser.add_argument("--out-queue", type=Path, default=Path("/var/lib/axon-forge/telemetry/deepseek_v41_teacher_queue.jsonl"))
    parser.add_argument("--self-test", action="store_true", help="Run hermetic self-test")
    args = parser.parse_args()
    
    if args.self_test:
        result = self_test()
        print(json.dumps(result, indent=2))
        return 0
    
    if args.inspect:
        model_dir = Path("/mnt/nas/AI-Dev/models/llms/DeepSeek-V4.1-Flash-1214")
        result = inspect_host_headroom(model_dir)
        print(json.dumps(result, indent=2))
        return 0
    
    if args.build_queue:
        tasks = harvest_teacher_queue()
        args.out_queue.parent.mkdir(parents=True, exist_ok=True)
        with args.out_queue.open("w") as f:
            for task in tasks:
                f.write(json.dumps(task) + "\n")
        print(f"Wrote {len(tasks)} tasks to {args.out_queue}")
        return 0
    
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
