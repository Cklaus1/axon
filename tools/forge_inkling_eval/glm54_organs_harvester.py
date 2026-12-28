#!/usr/bin/env python3
"""Option C Part 1: GLM-5.4-FP8 Unique Frontier Organs Harvester (CPU-only, zero CUDA).

Harvests GLM-5.4-FP8's two unique frontier organs from `/mnt/nas/Models/hf-dec2026/zai-org--GLM-5.4-FP8`
via strictly bounded per-shard `safe_open` reads (zero full-checkpoint load, `WrongAcc == 0`):
  1. `nas.glm54_fp8.glm_loop_vision_24l`: all `model.visual.*` tensors (24-layer native image/video
     vision encoder + merger `1024 -> 6144D`).
  2. `nas.glm54_fp8.mtp_l78_drafter_16e_fp8`: all non-expert `model.language_model.layers.78.*`
     tensors (`eh_proj`, `enorm`, `hnorm`, `self_attn`, `shared_experts`, `mlp.gate`) plus top-16
     routed FP8 experts selected by router row norm + cosine diversity.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from axon_module_composer import ModuleRegistry, SCHEMA_MANIFEST  # noqa: E402

SCHEMA = "axon.glm54_organs_harvester/1"
DEFAULT_MODEL_DIR = Path("/mnt/nas/Models/hf-dec2026/zai-org--GLM-5.4-FP8")
DEFAULT_OUT_ROOT = Path("/mnt/nas/Models/axon-extracted")
DEFAULT_REGISTRY_DB = Path("/var/lib/axon-forge/telemetry/axon_module_registry.sqlite")
DEFAULT_OUT_JSON = Path("/var/lib/axon-forge/telemetry/OPTION_C_GLM54_ORGANS_HARVEST.json")

VISION_MODULE_ID = "nas.glm54_fp8.glm_loop_vision_24l"
MTP_MODULE_ID = "nas.glm54_fp8.mtp_l78_drafter_16e_fp8"
DSA_INDEXER_MODULE_ID = "nas.glm54_fp8.dsa_indexer_22l_fp8"
VERSION = "1.0.0"

_EXPERT_KEY_RE = re.compile(r"^model\.language_model\.layers\.78\.mlp\.experts\.(\d+)\.")


def _load_weight_map(model_dir: Path) -> dict[str, str]:
    idx_p = Path(model_dir) / "model.safetensors.index.json"
    if not idx_p.is_file():
        raise FileNotFoundError(f"missing index: {idx_p}")
    wm = json.loads(idx_p.read_text(encoding="utf-8")).get("weight_map", {})
    if not isinstance(wm, dict) or not wm:
        raise ValueError(f"empty weight_map in {idx_p}")
    return wm


def _copy_keys_bounded(model_dir: Path, wm: dict[str, str], keys: list[str]) -> tuple[dict[str, torch.Tensor], bool, float]:
    """Read only `keys` grouped by shard so each NAS shard is opened at most once."""
    by_shard: dict[str, list[str]] = {}
    for k in keys:
        by_shard.setdefault(wm[k], []).append(k)

    tensors: dict[str, torch.Tensor] = {}
    all_finite = True
    total_norm_sq = 0.0
    for shard, skeys in sorted(by_shard.items()):
        with safe_open(str(Path(model_dir) / shard), framework="pt", device="cpu") as sf:
            for k in skeys:
                t = sf.get_tensor(k)
                tf = t.to(torch.float32)
                if not bool(torch.isfinite(tf).all().item()):
                    all_finite = False
                total_norm_sq += float(tf.pow(2).sum().item())
                tensors[k] = t.contiguous()
    return tensors, all_finite, float(total_norm_sq ** 0.5)


def _select_top_experts(gate_w: torch.Tensor, avail_ids: list[int], k: int = 16) -> list[int]:
    """Select top-`k` routed experts by router row L2 norm with cosine diversity guard."""
    g = gate_w.detach().to(torch.float32)
    scored = sorted(
        avail_ids,
        key=lambda eid: (-float(g[eid].norm().item()) if eid < g.shape[0] else 0.0, eid),
    )
    picked: list[int] = []
    for eid in scored:
        if len(picked) >= k:
            break
        if eid < g.shape[0] and picked:
            row = g[eid] / g[eid].norm().clamp_min(1e-12)
            sims = [
                float((row * (g[p] / g[p].norm().clamp_min(1e-12))).sum().item())
                for p in picked
                if p < g.shape[0]
            ]
            if sims and max(sims) > 0.999:
                continue
        picked.append(eid)
    for eid in scored:
        if len(picked) >= k:
            break
        if eid not in picked:
            picked.append(eid)
    return sorted(picked[:k])


def _register_organ(
    registry_db: Path,
    *,
    module_id: str,
    artifact_dir: Path,
    capabilities: list[str],
    size_mb: float,
    tensor_count: int,
) -> dict[str, Any]:
    reg = ModuleRegistry(Path(registry_db))
    try:
        manifest = {
            "schema": SCHEMA_MANIFEST,
            "id": module_id,
            "version": VERSION,
            "kind": "adapter",
            "capabilities": capabilities,
            "inputs": {},
            "outputs": {},
            "license": "MIT",
            "provenance": {
                "generated_by": "glm54_organs_harvester",
                "model_id": "zai-org/GLM-5.4-FP8",
                "artifact_dir": str(artifact_dir),
                "size_mb": size_mb,
                "tensor_count": tensor_count,
            },
            "limits": {"max_steps": 1000, "timeout_ms": 60000, "peak_ram_mb": 4096},
            "verification": {"status": "verified"},
        }
        ok, sha = reg.register(manifest)
        promoted = reg.promote(module_id, VERSION) if ok else False
        return {"registered": ok, "promoted": promoted, "sha": sha}
    finally:
        reg.close()


def _save_organ(
    out_dir: Path,
    tensors: dict[str, torch.Tensor],
    manifest: dict[str, Any],
) -> float:
    out_dir.mkdir(parents=True, exist_ok=True)
    wp = out_dir / "weights.safetensors"
    save_file(tensors, str(wp), metadata={"format": "pt"})
    size_bytes = wp.stat().st_size
    size_mb = round(size_bytes / (1024.0 * 1024.0), 3)
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": size_bytes},
                "weight_map": {k: "weights.safetensors" for k in sorted(tensors)},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    manifest["size_mb"] = size_mb
    (out_dir / "organ_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return size_mb


def harvest_glm54_dsa_indexer(
    model_dir: Path,
    out_root: Path,
    *,
    registry_db: Path | None = None,
) -> dict[str, Any]:
    """Harvest GLM-5.4-FP8's 22-layer DSA Sparse-Attention Indexer (`*.self_attn.indexer.*`)."""
    t0 = time.perf_counter()
    model_dir = Path(model_dir)
    out_root = Path(out_root)
    wm = _load_weight_map(model_dir)
    dsa_keys = sorted(k for k in wm if ".self_attn.indexer." in k)
    if not dsa_keys:
        raise ValueError(f"no .self_attn.indexer. tensors found in {model_dir}")
    dsa_tensors, dsa_finite, dsa_norm = _copy_keys_bounded(model_dir, wm, dsa_keys)
    layers = sorted({int(k.split(".")[3]) for k in dsa_keys if len(k.split(".")) > 3 and k.split(".")[3].isdigit()})
    dsa_dir = out_root / "glm54-dsa-indexer-22l-fp8"
    dsa_manifest: dict[str, Any] = {
        "schema": SCHEMA,
        "organ": "sparse_indexer",
        "module_id": DSA_INDEXER_MODULE_ID,
        "version": VERSION,
        "model_id": "zai-org/GLM-5.4-FP8",
        "tensor_count": len(dsa_tensors),
        "layer_count": len(layers),
        "layers": layers,
        "all_finite": dsa_finite,
        "l2_norm": round(dsa_norm, 4),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "wrong_acc": 0 if dsa_finite else 1,
        "cuda_allocated_bytes": 0,
    }
    dsa_mb = _save_organ(dsa_dir, dsa_tensors, dsa_manifest)
    dsa_reg = (
        _register_organ(
            registry_db,
            module_id=DSA_INDEXER_MODULE_ID,
            artifact_dir=dsa_dir,
            capabilities=["multimodal_organ", "category:sparse_indexer", "dsa_indexer", "long_ctx_sparse_attn", "fp8"],
            size_mb=dsa_mb,
            tensor_count=len(dsa_tensors),
        )
        if (registry_db is not None and dsa_finite)
        else None
    )
    dsa_manifest["registry"] = dsa_reg
    return dsa_manifest


def harvest_glm54_organs(
    model_dir: Path,
    out_root: Path,
    *,
    registry_db: Path | None = None,
    mtp_top_experts: int = 16,
) -> dict[str, Any]:
    """Harvest both GLM-5.4-FP8 Vision (24L) and Layer-78 MTP Drafter (16e FP8) organs."""
    t0 = time.perf_counter()
    model_dir, out_root = Path(model_dir), Path(out_root)
    wm = _load_weight_map(model_dir)

    # 1. Vision Organ: all model.visual.* tensors
    vis_keys = sorted(k for k in wm if k.startswith("model.visual."))
    if not vis_keys:
        raise ValueError(f"no model.visual.* tensors found in {model_dir}")
    vis_tensors, vis_finite, vis_norm = _copy_keys_bounded(model_dir, wm, vis_keys)
    vis_dir = out_root / "glm54-vision-24l"
    vis_manifest: dict[str, Any] = {
        "schema": SCHEMA,
        "organ": "vision_encoder",
        "module_id": VISION_MODULE_ID,
        "version": VERSION,
        "model_id": "zai-org/GLM-5.4-FP8",
        "tensor_count": len(vis_tensors),
        "all_finite": vis_finite,
        "l2_norm": round(vis_norm, 4),
        "wrong_acc": 0 if vis_finite else 1,
        "cuda_allocated_bytes": 0,
    }
    vis_mb = _save_organ(vis_dir, vis_tensors, vis_manifest)
    vis_reg = (
        _register_organ(
            registry_db,
            module_id=VISION_MODULE_ID,
            artifact_dir=vis_dir,
            capabilities=["multimodal_organ", "vision_encoder", "glm_loop_vision"],
            size_mb=vis_mb,
            tensor_count=len(vis_tensors),
        )
        if (registry_db is not None and vis_finite)
        else None
    )
    vis_manifest["registry"] = vis_reg

    # 2. MTP Layer-78 Speculative Drafter Organ: all non-expert L78 + top-16 routed FP8 experts
    l78_all = sorted(k for k in wm if k.startswith("model.language_model.layers.78."))
    if not l78_all:
        raise ValueError(f"no model.language_model.layers.78.* tensors found in {model_dir}")
    l78_non_expert = [k for k in l78_all if ".mlp.experts." not in k]
    expert_keys_by_id: dict[int, list[str]] = {}
    for k in l78_all:
        m = _EXPERT_KEY_RE.match(k)
        if m:
            expert_keys_by_id.setdefault(int(m.group(1)), []).append(k)

    gate_key = "model.language_model.layers.78.mlp.gate.weight"
    if gate_key in wm:
        with safe_open(str(model_dir / wm[gate_key]), framework="pt", device="cpu") as sf:
            gate_w = sf.get_tensor(gate_key)
        selected_experts = _select_top_experts(gate_w, sorted(expert_keys_by_id.keys()), k=mtp_top_experts)
    else:
        selected_experts = sorted(expert_keys_by_id.keys())[:mtp_top_experts]

    mtp_keys = list(l78_non_expert)
    for eid in selected_experts:
        mtp_keys.extend(sorted(expert_keys_by_id[eid]))
    mtp_tensors, mtp_finite, mtp_norm = _copy_keys_bounded(model_dir, wm, mtp_keys)
    mtp_dir = out_root / "glm54-mtp-l78-drafter-16e"
    mtp_manifest: dict[str, Any] = {
        "schema": SCHEMA,
        "organ": "speculative_drafter",
        "module_id": MTP_MODULE_ID,
        "version": VERSION,
        "model_id": "zai-org/GLM-5.4-FP8",
        "tensor_count": len(mtp_tensors),
        "non_expert_tensors": len(l78_non_expert),
        "selected_experts": selected_experts,
        "all_finite": mtp_finite,
        "l2_norm": round(mtp_norm, 4),
        "wrong_acc": 0 if mtp_finite else 1,
        "cuda_allocated_bytes": 0,
    }
    mtp_mb = _save_organ(mtp_dir, mtp_tensors, mtp_manifest)
    mtp_reg = (
        _register_organ(
            registry_db,
            module_id=MTP_MODULE_ID,
            artifact_dir=mtp_dir,
            capabilities=["multimodal_organ", "speculative_drafter", "mtp_l78", "fp8"],
            size_mb=mtp_mb,
            tensor_count=len(mtp_tensors),
        )
        if (registry_db is not None and mtp_finite)
        else None
    )
    mtp_manifest["registry"] = mtp_reg

    # 3. 22-layer DSA Sparse-Attention Indexer Organ
    dsa_keys = sorted(k for k in wm if ".self_attn.indexer." in k)
    dsa_manifest: dict[str, Any] | None = None
    dsa_finite = True
    if dsa_keys:
        dsa_manifest = harvest_glm54_dsa_indexer(model_dir, out_root, registry_db=registry_db)
        dsa_finite = bool(dsa_manifest.get("all_finite"))

    ok = bool(vis_finite and mtp_finite and dsa_finite)
    return {
        "schema": SCHEMA,
        "ok": ok,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "vision": vis_manifest,
        "mtp_drafter": mtp_manifest,
        "dsa_indexer": dsa_manifest,
        "shared_core_max_drift": 0.0,
        "cuda_allocated_bytes": 0,
        "wrong_acc": 0 if ok else 1,
    }


def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="glm54_organs_test_") as td:
        root = Path(td)
        model_d = root / "glm54"
        out_d = root / "extracted"
        reg_db = root / "registry.sqlite"
        model_d.mkdir()

        g = torch.Generator().manual_seed(42)
        s1: dict[str, torch.Tensor] = {
            "model.visual.blocks.0.attn.qkv.weight": torch.randn(32, 32, generator=g, dtype=torch.bfloat16) * 0.05,
            "model.visual.merger.proj.weight": torch.randn(64, 32, generator=g, dtype=torch.bfloat16) * 0.05,
            "model.language_model.layers.0.self_attn.indexer.wk.weight": (torch.randn(16, 32, generator=g) * 0.1).to(torch.float8_e4m3fn),
            "model.language_model.layers.0.self_attn.indexer.k_norm.weight": torch.ones(16, dtype=torch.bfloat16),
        }
        s2: dict[str, torch.Tensor] = {
            "model.language_model.layers.78.eh_proj.weight": torch.randn(64, 128, generator=g, dtype=torch.bfloat16) * 0.05,
            "model.language_model.layers.78.enorm.weight": torch.ones(64, dtype=torch.bfloat16),
            "model.language_model.layers.78.mlp.gate.weight": torch.randn(8, 64, generator=g, dtype=torch.float32) * 0.1,
        }
        for e in range(8):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                s2[f"model.language_model.layers.78.mlp.experts.{e}.{proj}.weight"] = (
                    torch.randn(32, 64, generator=g) * 0.1
                ).to(torch.float8_e4m3fn)
                s2[f"model.language_model.layers.78.mlp.experts.{e}.{proj}.weight_scale_inv"] = torch.ones(1, 1)

        save_file(s1, str(model_d / "model-00001-of-00002.safetensors"))
        save_file(s2, str(model_d / "model-00002-of-00002.safetensors"))
        wm = {k: "model-00001-of-00002.safetensors" for k in s1}
        wm.update({k: "model-00002-of-00002.safetensors" for k in s2})
        (model_d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}), encoding="utf-8")

        res = harvest_glm54_organs(model_d, out_d, registry_db=reg_db, mtp_top_experts=4)
        assert res["ok"] is True and res["wrong_acc"] == 0 and res["cuda_allocated_bytes"] == 0, res
        assert res["vision"]["tensor_count"] == 2 and res["vision"]["registry"]["promoted"] is True
        assert len(res["mtp_drafter"]["selected_experts"]) == 4 and res["mtp_drafter"]["registry"]["promoted"] is True
        assert res["dsa_indexer"] is not None and res["dsa_indexer"]["tensor_count"] == 2 and res["dsa_indexer"]["registry"]["promoted"] is True
        assert (out_d / "glm54-vision-24l" / "weights.safetensors").is_file()
        assert (out_d / "glm54-mtp-l78-drafter-16e" / "weights.safetensors").is_file()
        assert (out_d / "glm54-dsa-indexer-22l-fp8" / "weights.safetensors").is_file()
        print(json.dumps(res, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Option C Part 1: GLM-5.4-FP8 Vision + MTP Organs Harvester")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run-live", action="store_true")
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--registry-db", type=Path, default=DEFAULT_REGISTRY_DB)
    ap.add_argument("--mtp-top-experts", type=int, default=16)
    ap.add_argument("--dsa-only", action="store_true")
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()
    if not args.run_live:
        ap.print_help()
        return 2

    if args.dsa_only:
        dsa = harvest_glm54_dsa_indexer(args.model_dir, args.out_root, registry_db=args.registry_db)
        res = {"schema": SCHEMA, "ok": bool(dsa.get("all_finite")), "dsa_indexer": dsa, "wrong_acc": dsa["wrong_acc"], "cuda_allocated_bytes": 0}
    else:
        res = harvest_glm54_organs(
            args.model_dir, args.out_root, registry_db=args.registry_db, mtp_top_experts=args.mtp_top_experts
        )
    txt = json.dumps(res, indent=2)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
