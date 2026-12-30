#!/usr/bin/env python3
"""CerePack v5.1 Unified MoM + Super-LoRA Weight Materializer (CPU-only)."""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

SCHEMA = "axon.forge.cerepack_v51_weight_materializer/1"
DEFAULT_LORA_ROOT = Path("/root/cere/lora")
DEFAULT_OUT_DIR = DEFAULT_LORA_ROOT / "qwen4-35b-v51-mom-unified-superlora"
DEFAULT_RECEIPT = Path("/var/lib/axon-forge/telemetry/CEREPACK_V51_UNIFIED_SUPERLORA_RECEIPT.json")
ALIGNED_FAMILIES: tuple[str, ...] = (
    "ds41-1214-late-graft-8l-16e-smelted",
    "nemotron3-ultra-550b-coding-late-graft-8l-16e-fp8",
    "glm54-coding-late-graft-8l-16e-fp8",
    "hy41-late-graft-l33-40-smelted",
    "gpt-oss-120b-coding-late-graft-8l-16e-mxfp4",
    "minimax-m31-coding-late-graft-8l-16e-int4",
    "ling33-late-graft-8l-16e-fp8",
    "chimera-4family-coding-superbank-16e",
)


def _read_safetensors_header(path: Path) -> dict[str, Any]:
    with path.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError("truncated safetensors header length")
        hdr_len = struct.unpack("<Q", raw_len)[0]
        if hdr_len == 0 or hdr_len > (64 << 20):
            raise ValueError(f"invalid safetensors header length: {hdr_len}")
        hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
    if not isinstance(hdr, dict):
        raise ValueError("safetensors header is not a JSON object")
    return {k: v for k, v in hdr.items() if k != "__metadata__"}


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _extract_ab_prefixes(keys: set[str]) -> list[str]:
    prefixes = []
    for k in sorted(keys):
        if k.endswith(".lora_A.weight"):
            prefix = k[: -len(".lora_A.weight")]
            if f"{prefix}.lora_B.weight" in keys:
                prefixes.append(prefix)
    return prefixes


def compute_weighted_svd_soup_plan(
    lora_specs: list[dict[str, Any]],
    *,
    target_rank: int = 32,
) -> dict[str, Any]:
    if not lora_specs or target_rank <= 0:
        return {"ok": False, "wrong_acc": 1, "target_rank": target_rank, "normalized_weights": {},
                "common_pairs": [], "adapter_count": len(lora_specs), "error": "invalid_specs"}
    weights: list[float] = []
    for spec in lora_specs:
        w = float(spec.get("weight", 0.0))
        if not math.isfinite(w) or w <= 0.0:
            return {"ok": False, "wrong_acc": 1, "target_rank": target_rank, "normalized_weights": {},
                    "common_pairs": [], "adapter_count": len(lora_specs), "error": "non_positive_weight"}
        weights.append(w)
    total_w = sum(weights)
    normalized: dict[str, float] = {}
    prefix_sets: list[set[str]] = []
    for spec, w in zip(lora_specs, weights):
        d = Path(spec["dir"])
        cfg_p = d / "adapter_config.json"
        st_p = d / "adapter_model.safetensors"
        if not cfg_p.is_file() or not st_p.is_file():
            return {"ok": False, "wrong_acc": 1, "target_rank": target_rank, "normalized_weights": {},
                    "common_pairs": [], "adapter_count": len(lora_specs), "error": f"missing_files:{d.name}"}
        try:
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            if not isinstance(cfg, dict) or int(cfg.get("r", 0)) <= 0:
                raise ValueError("invalid adapter_config.json")
            hdr = _read_safetensors_header(st_p)
        except (OSError, ValueError, struct.error, json.JSONDecodeError) as exc:
            return {"ok": False, "wrong_acc": 1, "target_rank": target_rank, "normalized_weights": {},
                    "common_pairs": [], "adapter_count": len(lora_specs), "error": f"bad_adapter:{d.name}:{exc}"}
        pairs = set(_extract_ab_prefixes(set(hdr.keys())))
        if not pairs:
            return {"ok": False, "wrong_acc": 1, "target_rank": target_rank, "normalized_weights": {},
                    "common_pairs": [], "adapter_count": len(lora_specs), "error": f"no_lora_pairs:{d.name}"}
        prefix_sets.append(pairs)
        normalized[str(spec["name"])] = round(w / total_w, 8)
    common = sorted(set.intersection(*prefix_sets))
    if not common:
        return {"ok": False, "wrong_acc": 1, "target_rank": target_rank, "normalized_weights": normalized,
                "common_pairs": [], "adapter_count": len(lora_specs), "error": "no_common_pairs"}
    return {
        "ok": True,
        "wrong_acc": 0,
        "target_rank": int(target_rank),
        "normalized_weights": normalized,
        "common_pairs": common,
        "adapter_count": len(lora_specs),
    }


def build_l32_l39_transplant_table(
    layers: tuple[int, ...] = tuple(range(32, 40)),
    slots_per_layer: int = 16,
    families: tuple[str, ...] = ALIGNED_FAMILIES,
) -> list[dict[str, Any]]:
    if not families or slots_per_layer <= 0:
        return []
    n_f = len(families)
    table: list[dict[str, Any]] = []
    for layer in layers:
        for slot in range(slots_per_layer):
            fam_idx = slot % n_f
            donor_idx = slot // n_f
            table.append({
                "layer": int(layer),
                "target_redundant_slot": int(slot),
                "donor_family": families[fam_idx],
                "donor_expert_idx": int(donor_idx),
            })
    return table


def materialize_unified_superlora(
    lora_specs: list[dict[str, Any]],
    out_dir: Path,
    *,
    target_rank: int = 32,
    target_alpha: float = 64.0,
) -> dict[str, Any]:
    plan = compute_weighted_svd_soup_plan(lora_specs, target_rank=target_rank)
    if not plan["ok"]:
        return {**plan, "pairs_merged": 0, "mean_rel_recon_err": -1.0, "out_dir": str(out_dir)}
    import torch
    from safetensors.torch import load_file, save_file

    loaded: list[tuple[float, float, dict[str, Any]]] = []
    base_cfg: dict[str, Any] = {}
    for spec in lora_specs:
        d = Path(spec["dir"])
        cfg = json.loads((d / "adapter_config.json").read_text(encoding="utf-8"))
        if not base_cfg:
            base_cfg = dict(cfg)
        scale = float(cfg.get("lora_alpha", 32.0)) / float(cfg.get("r", 16))
        w = float(plan["normalized_weights"][str(spec["name"])])
        sd = load_file(str(d / "adapter_model.safetensors"), device="cpu")
        loaded.append((w, scale, sd))

    merged: dict[str, Any] = {}
    rel_errs: list[float] = []
    inv_scale = math.sqrt(float(target_rank) / float(target_alpha))
    out_scale = float(target_alpha) / float(target_rank)

    for prefix in plan["common_pairs"]:
        a_key = f"{prefix}.lora_A.weight"
        b_key = f"{prefix}.lora_B.weight"
        delta = None
        for w, scale, sd in loaded:
            term = (sd[b_key].float() @ sd[a_key].float()) * (w * scale)
            delta = term if delta is None else (delta + term)
        assert delta is not None
        u, s, vh = torch.linalg.svd(delta, full_matrices=False)
        r = min(int(target_rank), int(s.numel()))
        sq = torch.sqrt(s[:r].clamp_min(0.0))
        b_new = ((u[:, :r] * sq.unsqueeze(0)) * inv_scale).to(torch.bfloat16).contiguous()
        a_new = ((sq.unsqueeze(1) * vh[:r, :]) * inv_scale).to(torch.bfloat16).contiguous()
        recon = (b_new.float() @ a_new.float()) * out_scale
        denom = float(torch.linalg.norm(delta).item())
        err = float(torch.linalg.norm(recon - delta).item()) / max(denom, 1e-8)
        rel_errs.append(err)
        merged[a_key] = a_new
        merged[b_key] = b_new

    out_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp_st = tempfile.mkstemp(dir=str(out_dir), suffix=".safetensors.tmp")
    os.close(fd)
    tmp_path = Path(tmp_st)
    try:
        save_file(merged, str(tmp_path))
        os.replace(tmp_path, out_dir / "adapter_model.safetensors")
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    out_cfg = dict(base_cfg)
    out_cfg["r"] = int(target_rank)
    out_cfg["lora_alpha"] = float(target_alpha)
    _atomic_write_text(out_dir / "adapter_config.json", json.dumps(out_cfg, indent=2, sort_keys=True) + "\n")
    mean_err = round(sum(rel_errs) / max(1, len(rel_errs)), 6)
    return {
        "schema": SCHEMA,
        "ok": True,
        "wrong_acc": 0,
        "target_rank": int(target_rank),
        "target_alpha": float(target_alpha),
        "normalized_weights": plan["normalized_weights"],
        "pairs_merged": len(plan["common_pairs"]),
        "tensor_count": len(merged),
        "mean_rel_recon_err": mean_err,
        "max_rel_recon_err": round(max(rel_errs), 6) if rel_errs else 0.0,
        "out_dir": str(out_dir),
        "transplant_table_slots": len(build_l32_l39_transplant_table()),
    }


def _run_self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="v51_mat_") as td:
        root = Path(td)
        hdr = {
            "base_model.model.layers.35.self_attn.q_proj.lora_A.weight": {"dtype": "BF16", "shape": [16, 2048], "data_offsets": [0, 65536]},
            "base_model.model.layers.35.self_attn.q_proj.lora_B.weight": {"dtype": "BF16", "shape": [2048, 16], "data_offsets": [65536, 131072]},
        }
        hdr_bytes = json.dumps(hdr).encode("utf-8")
        specs = []
        for idx, w in enumerate((0.6, 0.4)):
            d = root / f"lora_{idx}"
            d.mkdir()
            (d / "adapter_config.json").write_text(json.dumps({"r": 16, "lora_alpha": 32.0}), encoding="utf-8")
            (d / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes)
            specs.append({"name": f"lora_{idx}", "dir": d, "weight": w})
        plan = compute_weighted_svd_soup_plan(specs, target_rank=32)
        assert plan["ok"] and plan["wrong_acc"] == 0 and len(plan["common_pairs"]) == 1
        assert abs(sum(plan["normalized_weights"].values()) - 1.0) < 1e-6
        bad = compute_weighted_svd_soup_plan([{"name": "bad", "dir": root / "missing", "weight": 1.0}])
        assert not bad["ok"] and bad["wrong_acc"] == 1
        table = build_l32_l39_transplant_table()
        assert len(table) == 128
        assert len({(r["layer"], r["target_redundant_slot"]) for r in table}) == 128
        fam_counts: dict[str, int] = {}
        for row in table:
            fam_counts[row["donor_family"]] = fam_counts.get(row["donor_family"], 0) + 1
        assert len(fam_counts) == 8 and all(v == 16 for v in fam_counts.values())
    return {"schema": SCHEMA, "ok": True, "self_test": "PASS", "transplant_slots": 128, "families": 8, "wrong_acc": 0}


def main() -> int:
    ap = argparse.ArgumentParser(description="CerePack v5.1 Unified MoM + Super-LoRA Materializer")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--materialize-superlora", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        print(json.dumps(_run_self_test(), sort_keys=True))
        return 0
    if args.materialize_superlora:
        specs = [
            {"name": "qwen4-35b-v5-lane2-5teacher-lora", "dir": DEFAULT_LORA_ROOT / "qwen4-35b-v5-lane2-5teacher-lora", "weight": 0.35},
            {"name": "qwen4-35b-v5-rust-simpleqa-lora", "dir": DEFAULT_LORA_ROOT / "qwen4-35b-v5-rust-simpleqa-lora", "weight": 0.25},
            {"name": "qwen4-35b-v5-review-critic-lora", "dir": DEFAULT_LORA_ROOT / "qwen4-35b-v5-review-critic-lora", "weight": 0.20},
            {"name": "qwen4-35b-reasoning-math-chimera-v1", "dir": DEFAULT_LORA_ROOT / "qwen4-35b-reasoning-math-chimera-v1", "weight": 0.20},
        ]
        res = materialize_unified_superlora(specs, DEFAULT_OUT_DIR, target_rank=32, target_alpha=64.0)
        _atomic_write_text(DEFAULT_RECEIPT, json.dumps(res, indent=2, sort_keys=True) + "\n")
        print(json.dumps(res, sort_keys=True))
        return 0 if res.get("ok") else 1
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
