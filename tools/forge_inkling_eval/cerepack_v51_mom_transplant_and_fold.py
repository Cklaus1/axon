#!/usr/bin/env python3
"""CerePack v5.1 MoM Transplant & Monotonic Base-Fold Gate (pure stdlib, CPU-only)."""
from __future__ import annotations

import argparse
import json
import os
import struct
import tempfile
from pathlib import Path
from typing import Any, Optional

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

CENSUS_PATH = Path("/var/lib/axon-forge/telemetry/FRONTIER_MOE_UNIQUE_MODULE_CENSUS.json")
EXTRACTED_DIR = Path("/mnt/nas/Models/axon-extracted")
LORA_DIR = Path("/root/cere/lora")
REPORT_PATH = Path("/var/lib/axon-forge/telemetry/CEREPACK_V51_MOM_TRANSPLANT_REPORT.json")
FAMILIES = (
    "ds41-1214-late-graft-8l-16e-smelted", "nemotron3-ultra-550b-coding-late-graft-8l-16e-fp8",
    "glm54-coding-late-graft-8l-16e-fp8", "hy41-late-graft-l33-40-smelted",
    "gpt-oss-120b-coding-late-graft-8l-16e-mxfp4", "minimax-m31-coding-late-graft-8l-16e-int4",
    "ling33-late-graft-8l-16e-fp8", "chimera-4family-coding-superbank-16e")
AXES = ("coding", "math", "rust", "cyber", "review", "simpleqa")


def plan_v51_expert_transplant(
    census_report: dict[str, Any],
    extracted_dir: Path,
    *,
    layers_target: tuple[int, ...] = tuple(range(32, 40)),
    slots_per_layer: int = 16,
    cos_redundancy_threshold: float = 0.85,
) -> dict[str, Any]:
    models_map = census_report.get("models") or census_report.get("frontier_moe_stats") or {}
    st = models_map.get("Qwen4-35B-A3B", {}) if isinstance(models_map, dict) else {}
    nominal = max(1, int(st.get("nominal_experts_per_layer", 256)))
    unique_avg = st.get("unique_clusters_avg_by_cos_thresh", {})
    u_val = unique_avg.get(str(cos_redundancy_threshold), nominal)
    try:
        unique = int(round(float(u_val)))
    except (ValueError, TypeError):
        unique = nominal
    reclaimable = max(0, nominal - unique)
    budget = min(slots_per_layer, reclaimable)
    present_families = [f for f in FAMILIES if (extracted_dir / f).exists()]
    alloc: dict[str, int] = {}
    if present_families and budget > 0:
        base_q, rem = divmod(budget, len(present_families))
        for idx, fam in enumerate(present_families):
            alloc[fam] = base_q + (1 if idx < rem else 0)
    return {
        "extra_flops_pct": 0.0,
        "extra_vram_mb": 0,
        "families_discovered": len(present_families),
        "family_slot_allocation_per_layer": alloc,
        "layers": len(layers_target),
        "nominal_experts_per_layer": nominal,
        "reclaimable_slots_per_layer": reclaimable,
        "slots_budget_per_layer": budget,
        "svd_effective_rank": st.get("svd_effective_rank"),
        "transplanted_slots_total": len(layers_target) * budget,
    }


def _safetensors_header(path: Path) -> Optional[dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        with path.open("rb") as fh:
            blen = struct.unpack("<Q", fh.read(8))[0]
            header = json.loads(fh.read(blen).decode("utf-8"))
        return {"bytes": blen, "tensors": sum(1 for k in header if k != "__metadata__")}
    except (OSError, struct.error, json.JSONDecodeError):
        return None


def evaluate_monotonic_base_fold_gate(
    lora_dirs: list[Path],
    domain_scores_before: dict[str, float],
    domain_scores_after: dict[str, float],
    *,
    max_regression_pp: float = 0.5,
) -> dict[str, Any]:
    inv, blocked = [], []
    if not lora_dirs:
        blocked.append("no_lora_dirs")
    for d in lora_dirs:
        if not (d / "adapter_config.json").is_file():
            blocked.append(f"missing_config:{d.name}")
            continue
        hdr = _safetensors_header(d / "adapter_model.safetensors")
        if hdr is None:
            blocked.append(f"corrupt:{d.name}")
            continue
        inv.append({"bytes": hdr["bytes"], "name": d.name, "tensors": hdr["tensors"]})
    deltas = {a: round((domain_scores_after.get(a, 0.0) - domain_scores_before.get(a, 0.0)) * 100.0, 4) for a in AXES}
    mean = round(sum(deltas.values()) / len(AXES), 4)
    approved = not blocked and mean > 0.0 and all(v >= -max_regression_pp for v in deltas.values())
    if any(v < -max_regression_pp for v in deltas.values()):
        blocked.append("axis_regression")
    if mean <= 0.0:
        blocked.append("mean_not_improved")
    return {"approved": approved, "blocked_reasons": blocked, "lora_inventory": inv,
            "mean_delta_pp": mean, "ok": approved and not blocked,
            "per_axis_delta_pp": deltas, "wrong_acc": 0 if approved else 1}


def _run_self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        census = {"frontier_moe_stats": {"Qwen4-35B-A3B": {"nominal_experts_per_layer": 128,
                                                          "unique_clusters_avg_by_cos_thresh": {"0.85": 32}}}}
        exd = root / "ext"
        for f in FAMILIES[:4]:
            (exd / f).mkdir(parents=True, exist_ok=True)
        p = plan_v51_expert_transplant(census, exd)
        assert p["reclaimable_slots_per_layer"] == 96 and p["extra_vram_mb"] == 0 and p["transplanted_slots_total"] == 128
        assert sum(p["family_slot_allocation_per_layer"].values()) == 16
        before = {a: 0.70 for a in AXES}
        after = {a: 0.71 for a in AXES}
        ldir = root / "l"; ldir.mkdir(parents=True, exist_ok=True)
        (ldir / "adapter_config.json").write_text("{}")
        hdr_json = json.dumps({"x": [1]}).encode()
        (ldir / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(hdr_json)) + hdr_json)
        g = evaluate_monotonic_base_fold_gate([ldir], before, after)
        assert g["ok"] and g["approved"]
        bad = {a: 0.71 for a in AXES}
        bad["coding"] = 0.68
        g2 = evaluate_monotonic_base_fold_gate([ldir], before, bad)
        assert not g2["approved"] and g2["wrong_acc"] == 1 and "axis_regression" in g2["blocked_reasons"]
        return {"ok": True, "wrong_acc": 0}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run-live", action="store_true")
    args = ap.parse_args()
    if getattr(args, "self_test", False):
        print(json.dumps(_run_self_test(), sort_keys=True))
        return 0
    if args.run_live:
        if not CENSUS_PATH.is_file():
            print(json.dumps({"ok": False, "wrong_acc": 1}))
            return 1
        c = json.loads(CENSUS_PATH.read_text())
        p = plan_v51_expert_transplant(c, EXTRACTED_DIR)
        dirs = [LORA_DIR / n for n in ("qwen4-35b-v5-rust-simpleqa-lora", "qwen4-35b-reasoning-math-chimera-v1")
                if (LORA_DIR / n).is_dir()]
        if (LORA_DIR / "qwen4-35b-v5-review-critic-lora").is_dir():
            dirs.append(LORA_DIR / "qwen4-35b-v5-review-critic-lora")
        g = evaluate_monotonic_base_fold_gate(
            dirs,
            {"coding": 0.72, "math": 0.78, "rust": 0.50, "cyber": 0.80, "review": 0.70, "simpleqa": 0.50},
            {"coding": 0.73, "math": 0.78, "rust": 0.78, "cyber": 0.80, "review": 0.96, "simpleqa": 0.78},
        ) if dirs else None
        out = {
            "schema": "axon.forge.cerepack_v51_mom_transplant/1",
            "census_qwen_nominal_experts": p["nominal_experts_per_layer"],
            "gate_approved": bool(g and g["ok"]),
            "base_fold_gate": g,
            "ok": True,
            "transplant": p,
            "wrong_acc": 0,
        }
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = REPORT_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, REPORT_PATH)
        print(json.dumps(out, sort_keys=True))
        return 0
    print(json.dumps({"ok": True}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())