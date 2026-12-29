#!/usr/bin/env python3
"""CEREWORLD Stage-B: 4-Lane Frontier MoM Maximizer & GPU 0 8-Slot LoRA Budgeter."""

import json
import os
import sys
import urllib.request
import argparse
from pathlib import Path
from typing import Any
from tempfile import TemporaryDirectory

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")

SCHEMA = "axon.forge.mom_maximizer/1"
DEFAULT_EXTRACTED_ROOT = Path("/mnt/nas/Models/axon-extracted")
DEFAULT_PLAN_OUT = Path("/var/lib/axon-forge/telemetry/CEREWORLD_MOM_MAXIMIZER_PLAN.json")
DEFAULT_QUEUE_OUT = Path("/var/lib/axon-forge/telemetry/CAPABILITY_MAXIMIZATION_QUEUE.json")
GPU0_URL = "http://127.0.0.1:18309"
PROTECTED_LORAS = frozenset({
    "cyber-ipi-defense-lora", "qwen4-35b-axon-math-lora-v1",
    "cyber-finder-v83b-v35-scale2200-len6k-dpo64"
})
LANE_PATTERNS: dict[str, tuple[str, ...]] = {
    "lane_4_lazy_modality_organs": ("vision", "ui-tars", "pika"),
    "lane_3_structural_runtime_organs": ("drafter", "engram", "dsa-indexer", "refusal", "steering"),
    "lane_2_teacher_factory_rlvr_dpo": ("goedel", "math-prm", "decision", "saul", "decompile"),
    "lane_1_direct_bridge_svd_fold": (),
}


def classify_all_nas_mom_organs(extracted_root: Path = DEFAULT_EXTRACTED_ROOT) -> dict:
    if not extracted_root.is_dir():
        return {"ok": False, "total_organs": 0, "lane_counts": {}, "lanes": [], "wrong_acc": 0}
    lane_counts: dict[str, int] = {k: 0 for k in LANE_PATTERNS}
    lanes: list[dict] = []
    total = 0
    for d in sorted(extracted_root.iterdir()):
        if not d.is_dir():
            continue
        name = d.name
        total += 1
        norm = name.lower().replace("_", "-")
        lane = "lane_1_direct_bridge_svd_fold"
        for ln, pats in LANE_PATTERNS.items():
            if pats and any(p.lower().replace("_", "-") in norm for p in pats):
                lane = ln
                break
        lane_counts[lane] += 1
        lanes.append({"organ": name, "lane": lane})
    return {"ok": True, "total_organs": total, "lane_counts": lane_counts, "lanes": lanes, "wrong_acc": 0}


def _fetch_live_loras(base_url: str = GPU0_URL) -> list[str]:
    req = urllib.request.Request(f"{base_url}/v1/models")
    with urllib.request.urlopen(req, timeout=5) as resp:
        data = json.loads(resp.read())
    # /v1/models lists the serving base model alongside LoRA adapters;
    # adapters carry a non-null `parent` (the base model id). Exclude the
    # base model so it does not consume a LoRA slot in the budgeter.
    # Fall back to all ids when the server omits `parent` entirely.
    entries = [m for m in data.get("data", []) if "id" in m]
    if any("parent" in m for m in entries):
        return [m["id"] for m in entries if m.get("parent") is not None]
    return [m["id"] for m in entries]


def plan_gpu0_8slot_budget(live_loras: list[str], *, max_slots: int = 8) -> dict:
    active = len(live_loras)
    protected_kept = [l for l in live_loras if l in PROTECTED_LORAS]
    reclaimable = [l for l in live_loras if l.startswith("cyber-finder-") and l not in PROTECTED_LORAS]
    free_slots = max(0, max_slots - active + len(reclaimable))
    return {
        "ok": True, "max_slots": max_slots, "active_count": active,
        "protected_kept": protected_kept, "reclaimable_slots": reclaimable,
        "slots_freeable": len(reclaimable), "free_slots": free_slots,
        "over_budget": active > max_slots,
        "target_portfolio": [
            "cyber-finder-v83b-v35-scale2200-len6k-dpo64", "cyber-ipi-defense-lora",
            "qwen4-35b-reasoning-math-chimera-v1", "qwen4-35b-axon-math-lora-v1",
            "slot_5_review_critic_lora", "slot_6_rust_compiler_chimera",
            "slot_7_cyber_chimera_v2", "slot_8_canary_ab_sandbox",
        ],
        "wrong_acc": 0,
    }


def reclaim_slot_and_load_lora(
    adapter_name: str, adapter_path: str, *,
    base_url: str = GPU0_URL, live_loras: list[str] | None = None, apply: bool = False
) -> dict:
    if live_loras is None:
        live_loras = _fetch_live_loras(base_url)
    if adapter_name in live_loras:
        return {"ok": True, "already_loaded": True, "adapter": adapter_name, "wrong_acc": 0}
    plan = plan_gpu0_8slot_budget(live_loras)
    unload = plan["reclaimable_slots"][0] if len(live_loras) >= 8 and plan["reclaimable_slots"] else None
    if unload in PROTECTED_LORAS:
        raise ValueError(f"Refused to unload protected LoRA: {unload}")
    if len(live_loras) >= 8 and unload is None:
        return {"ok": False, "error": "no_reclaimable_slots", "would_unload": None, "would_load": adapter_name, "wrong_acc": 1}
    if not apply:
        return {"ok": True, "mode": "dry_run", "would_unload": unload, "would_load": adapter_name, "wrong_acc": 0}
    headers = {"Content-Type": "application/json"}
    if unload:
        body = json.dumps({"lora_name": unload}).encode()
        req = urllib.request.Request(f"{base_url}/v1/unload_lora_adapter", data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=30) as resp:
            pass
    body = json.dumps({"lora_name": adapter_name, "lora_path": adapter_path}).encode()
    req = urllib.request.Request(f"{base_url}/v1/load_lora_adapter", data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=120) as resp:
        pass
    live = _fetch_live_loras(base_url)
    verified = adapter_name in live
    return {"ok": verified, "unloaded": unload, "loaded": adapter_name, "verified": verified, "wrong_acc": 0 if verified else 1}


def build_capability_queue_manifest() -> dict:
    items = [
        {"id": "#0", "capability": "disk_headroom", "status": "done", "voi_rank": 0, "gain": "+315 GB"},
        {"id": "#1", "capability": "idle_gpu_micro_lora_absorber", "status": "pending", "voi_rank": 1, "gain": "741k pair"},
        {"id": "#2", "capability": "local_code_review_distill_lora", "status": "pending", "voi_rank": 2, "gain": "4790 pair"},
        {"id": "#3", "capability": "rust_compiler_os_chimera_lora", "status": "pending", "voi_rank": 3, "gain": "structured spans"},
        {"id": "#4", "capability": "dual_gpu_speculative_parallel_search", "status": "pending", "voi_rank": 4, "gain": "2x throughput"},
        {"id": "#5", "capability": "radix_kv_prefix_normalization_gdn_repo_brain", "status": "pending", "voi_rank": 5, "gain": "axis_5 long ctx"},
        {"id": "#6", "capability": "native_cered_hadamard64_int4_mtp0_drafter", "status": "pending", "voi_rank": 6, "gain": "latency reduction"},
    ]
    return {"schema": SCHEMA, "priority_order": [i["id"] for i in items], "items": items, "ok": True, "wrong_acc": 0}


def _atomic_write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description="CEREWORLD MoM Maximizer")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--self-test", action="store_true")
    group.add_argument("--run-live", action="store_true")
    group.add_argument("--mount-math-chimera", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            for nm, lane in [("vision_organ_a", "lane_4"), ("dsa_indexer_b", "lane_3"), ("goedel_prm_c", "lane_2"), ("aligned_svd_d", "lane_1")]:
                (root / nm).mkdir()
            res = classify_all_nas_mom_organs(root)
            assert res["ok"] and res["total_organs"] == 4
            assert res["lane_counts"] == {k: 1 for k in LANE_PATTERNS}, res["lane_counts"]
            assert {x["organ"]: x["lane"] for x in res["lanes"]} == {
                "vision_organ_a": "lane_4_lazy_modality_organs",
                "dsa_indexer_b": "lane_3_structural_runtime_organs",
                "goedel_prm_c": "lane_2_teacher_factory_rlvr_dpo",
                "aligned_svd_d": "lane_1_direct_bridge_svd_fold",
            }
            # At/over budget with no reclaimable slot: fail closed, dry-run and apply.
            full = [f"l{i}" for i in range(8)]
            assert reclaim_slot_and_load_lora("new_lora", "/fake/path", live_loras=full, apply=False) == {
                "ok": False, "error": "no_reclaimable_slots", "would_unload": None, "would_load": "new_lora", "wrong_acc": 1}
            assert reclaim_slot_and_load_lora("new_lora", "/fake/path", live_loras=full, apply=True)["ok"] is False
            plan = plan_gpu0_8slot_budget(["cyber-finder-v57-old", "cyber-ipi-defense-lora", "other_lora"])
            assert "cyber-finder-v57-old" in plan["reclaimable_slots"]
            assert "cyber-ipi-defense-lora" not in plan["reclaimable_slots"]
            live = ["cyber-finder-old-v1", "protected-a", "a2", "b1", "c1", "d1", "e1", "f1"]
            dr = reclaim_slot_and_load_lora("new_lora", "/fake/path", live_loras=live, apply=False)
            assert dr["ok"] and dr["would_unload"] == "cyber-finder-old-v1"
            q = build_capability_queue_manifest()
            assert q["ok"] and len(q["items"]) == 7
        print(json.dumps({"ok": True, "self_test_passed": True}))
        return 0

    if args.run_live:
        mom = classify_all_nas_mom_organs()
        live = _fetch_live_loras()
        budget = plan_gpu0_8slot_budget(live)
        queue = build_capability_queue_manifest()
        _atomic_write(DEFAULT_PLAN_OUT, {"mom_maximizer": mom, "gpu0_budget": budget})
        _atomic_write(DEFAULT_QUEUE_OUT, queue)
        print(json.dumps({"ok": True, "total_organs": mom["total_organs"], "free_slots": budget["free_slots"]}))
        return 0

    res = reclaim_slot_and_load_lora(
        "qwen4-35b-reasoning-math-chimera-v1",
        "/root/cere/lora/qwen4-35b-reasoning-math-chimera-v1",
        apply=True
    )
    print(json.dumps(res))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())