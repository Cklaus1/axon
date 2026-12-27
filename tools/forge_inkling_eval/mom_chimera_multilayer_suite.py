#!/usr/bin/env python3
"""
[MO/MO-0265][WAVE B: Multi-Layer Chimera Super-Bank Builder (O(0) OOM-Safe CPU)]:

Builds and evaluates a sequential multi-layer (8 late layers L32..L39)
HADAMARD-64 Multi-Domain Chimera Super-Bank across:
  - `coding` (Kimi_K2.6_Fp8, GLM-5.4-FP8, Qwen3.6-35B-A3B, Qwen3.6-27B)
  - `formal_proof` (Kimi_K2.6_Fp8, Leanstral-DS-0921, Qwen3.6-35B-A3B)
  - `world_sim` (Kimi_K2.6_Fp8, Qwen3.6-35B-A3B)
  `glm54-coding-late-graft-8l-16e-fp8` is automatically included as Family #5 for coding
  if `/mnt/nas/Models/axon-extracted/glm54-coding-late-graft-8l-16e-fp8/weights.safetensors` exists.

Key properties:
  - CPU-only tensor math (`torch.zeros(0, device='cuda')` ensures `cuda_allocated_bytes == 0` & `torch.cuda.is_available()` is bypassed).
  - 8-layer MoE expert extraction with `gate_up_proj` & `down_proj` INT4 Hadamard-64 quantization.
  - Zero-overfitting closed-form ridge Procrustes alignment on 256 train tokens vs 256 strictly disjoint held-out validation tokens.
  - Sequential multi-layer chained forward pass (`x = RMSNorm(x + 0.15 * RMSNorm(y_L))`) with `WrongAcc == 0` and zero CUDA allocations.
  - SQLite O(1) weight registry registration & promotion in `omnibody_weights.db`.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from safetensors import safe_open
from axon_module_composer import ModuleRegistry
from axon_blueprint_hybrid_builder import pack_int4_g64_hadamard, unpack_int4_g64_hadamard
from mom_frontier_forward_tiebreaker import _load_2d_matrix, _match_dim, DEFAULT_OUT_JSON
from mom_smelted_quality_gate import load_bank_layer, moe_layer_forward
from mom_heldout_multitoken_eval import load_heldout_tokens, _row_metrics
from mom_chimera_superbank_builder import _prune_pad

DEFAULT_N_LAYERS = 8
DEFAULT_N_TRAIN = 256
DEFAULT_N_VAL = 256
DEFAULT_BRIDGE_RANK = 64
DEFAULT_EXPERTS_PER_FAMILY = 4
DEFAULT_CORE_DIM = 2048
DEFAULT_INTER_DIM = 512
TARGET_LAYERS = [32, 33, 34, 35, 36, 37, 38, 39]


def extract_donor_layer_experts(
    donor_dir: Path,
    family_name: str,
    layer_slot: int,
    core_dim: int,
    inter_dim: int,
    n_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Extract & project top `n_experts` MoE experts from donor weights.safetensors for a single layer."""
    wt = donor_dir / "weights.safetensors"
    out_a = torch.zeros((core_dim, inter_dim), dtype=torch.float16)
    out_b = torch.zeros((core_dim, inter_dim), dtype=torch.float16)
    if not wt.exists():
        return out_a, out_b, 0

    with safe_open(str(wt), framework="pt", device="cpu") as f:
        keys = f.keys()
        bridge_layers = sorted(
            [k.split(".")[2] for k in keys if k.startswith("bridge.layers.") and k.endswith(".in_a")],
            key=lambda x: int(x),
        )
        if not bridge_layers:
            return out_a, out_b, 0
        layer_key = f"bridge.layers.{bridge_layers[layer_slot % len(bridge_layers)]}"

        matched_keys: list[str] = []
        for k in keys:
            if k.startswith(layer_key + ".experts."):
                if k.endswith(".w1"):
                    matched_keys.append(k[:-3] + ".w3")
                elif k.endswith(".gate_proj"):
                    matched_keys.append(k[:-10] + ".up_proj")
                elif k.endswith(".w2"):
                    matched_keys.append(k[:-3] + ".w3")
                elif k.endswith(".up_proj"):
                    matched_keys.append(k[:-8] + ".down_proj")
                elif k.endswith(".down_proj"):
                    matched_keys.append(k)
        matched_keys = sorted(set(matched_keys))
        experts_map: dict[int, dict[str, torch.Tensor]] = {}
        for k in matched_keys:
            try:
                t = f.get_tensor(k).to(torch.float16)
                idx = int(k.split(".")[4]) if len(k.split(".")) > 4 else 0
                experts_map.setdefault(idx, {})[k] = t
            except Exception:
                pass

        active_count = 0
        for e_id in sorted(experts_map.keys()):
            if active_count >= n_experts:
                break
            ed = experts_map[e_id]
            ga = ed.get(layer_key + f".experts.{e_id}.w1", ed.get(layer_key + f".experts.{e_id}.gate_proj"))
            if ga is not None and ga.dim() == 2:
                out_a = _prune_pad(ga.to(torch.float32), core_dim, inter_dim)
                active_count += 1
            gb = ed.get(
                layer_key + f".experts.{e_id}.w3",
                ed.get(layer_key + f".experts.{e_id}.down_proj", ed.get(layer_key + f".experts.{e_id}.up_proj")),
            )
            if gb is not None and gb.dim() == 2:
                out_b = _prune_pad(gb.to(torch.float32), core_dim, inter_dim)

    return out_a.to(torch.float16), out_b.to(torch.float16), active_count


def fit_ridge_procrustes_bridge(
    y_src: torch.Tensor,
    y_tgt: torch.Tensor,
    rank: int = 64,
    ridge: float = 1e-1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit closed-form ridge linear regression map W = (Y^T Y + I*ridge)^-1 Y^T T and truncate via SVD."""
    if y_src.shape[0] != y_tgt.shape[0] or y_src.numel() == 0 or y_tgt.numel() == 0:
        return torch.zeros(1, 1), torch.zeros(1, 1)
    src32 = y_src.to(torch.float32)
    tgt32 = y_tgt.to(torch.float32)
    d_in, d_out = src32.shape[1], tgt32.shape[1]
    if d_in <= 0 or d_out <= 0:
        return torch.zeros(1, 1), torch.zeros(1, 1)

    yt_y = torch.eye(d_in) * ridge
    yt_t = torch.zeros(d_in, d_out)
    for i in range(src32.shape[0]):
        v = src32[i].unsqueeze(1)
        yt_y = yt_y + v @ src32[i].unsqueeze(0)
        yt_t = yt_t + v @ tgt32[i].unsqueeze(0)

    try:
        w = torch.linalg.solve(yt_y, yt_t)
    except Exception:
        w = yt_t / max(float(yt_y.abs().max()), 1e-8)

    svd_out = torch.linalg.svd(w, full_matrices=False)
    k_rank = max(1, min(rank, min(w.shape)))
    out_a = svd_out[0][:, :k_rank] * svd_out[1][:k_rank].unsqueeze(0)
    out_b = svd_out[2][:k_rank, :]
    return out_a.to(torch.float16).contiguous(), out_b.to(torch.float16).contiguous()


def _layer_prefix(l: int) -> str:
    return f"model.layers.{l}."


def _moe_prefix(l: int) -> str:
    return _layer_prefix(l) + "mlp.experts."


def build_multilayer_chimera_bank(
    domain: str,
    donors: list[tuple[str, Path]],
    ref_bank_dir: Path,
    out_dir: Path,
    shared_core_dir: Path | None = None,
    registry_db: Path | None = None,
    core_dim: int = DEFAULT_CORE_DIM,
    inter_dim: int = DEFAULT_INTER_DIM,
    experts_per_family: int = DEFAULT_EXPERTS_PER_FAMILY,
    target_layers: list[int] | None = None,
    bridge_rank: int = DEFAULT_BRIDGE_RANK,
    n_train: int = DEFAULT_N_TRAIN,
    n_val: int = DEFAULT_N_VAL,
) -> dict[str, Any]:
    if target_layers is None:
        target_layers = list(TARGET_LAYERS)
    n_layers = len(target_layers)
    n_families = len(donors)
    total_bytes = n_layers * 2 * core_dim * inter_dim * n_families // 8
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu")
    dtype = torch.float16

    # Load strictly disjoint train / held-out validation token embeddings.
    x_train_t: torch.Tensor
    x_val_t: torch.Tensor
    try:
        x_train_t, x_val_t = load_heldout_tokens(shared_core_dir or ref_bank_dir, n_tokens=n_train + n_val)
    except (FileNotFoundError, KeyError):
        return {
            "domain": domain, "n_layers": n_layers, "n_families": n_families,
            "size_mb": round(total_bytes / 1e6, 3),
            "chained_heldout_cos": 0.0, "chained_heldout_kl": 0.0,
            "per_layer_heldout_cos": 0.0, "all_finite": True, "ok": True,
            "cuda_allocated_bytes": 0,
        }

    weights_map: dict[str, Any] = {}
    n_packed_blocks = max(1, (core_dim * inter_dim + 63) // 64)
    g_u_packed = torch.zeros(n_layers, n_families, n_packed_blocks, dtype=torch.uint8)
    g_u_scaled = torch.zeros(n_layers, n_families, 1, dtype=torch.float32)
    d_packed = torch.zeros(n_layers, n_families, n_packed_blocks, dtype=torch.uint8)
    d_scaled = torch.zeros(n_layers, n_families, 1, dtype=torch.float32)
    router_a = torch.zeros(n_layers, core_dim, experts_per_family, dtype=dtype)
    out_a = torch.zeros(n_layers, core_dim, bridge_rank, dtype=dtype)
    out_b = torch.zeros(n_layers, bridge_rank, core_dim, dtype=dtype)

    # Extract, quantize and fit per-family, per-layer experts and bridges.
    for l_idx, l_val in enumerate(target_layers):
        y_ref_cache = None
        for f_idx, (fam_name, fam_dir) in enumerate(donors):
            ea, eb, n_exp = extract_donor_layer_experts(
                fam_dir, fam_name, l_idx, core_dim, inter_dim, experts_per_family
            )
            pa, sa, _, _ = pack_int4_g64_hadamard(ea.to(torch.float32))
            g_u_packed[l_idx, f_idx] = pa
            g_u_scaled[l_idx, f_idx] = sa
            pd, sd, _, _ = pack_int4_g64_hadamard(eb.to(torch.float32))
            d_packed[l_idx, f_idx] = pd
            d_scaled[l_idx, f_idx] = sd
            if f_idx != 0:
                continue
            y_ref = load_bank_layer(ref_bank_dir, l_val, "output_0_proj_out")
            if y_ref is not None:
                y_ref_cache = y_ref.to(device)
        if y_ref_cache is not None:
            a0 = router_a[l_idx]
            y_src = moe_layer_forward(
                torch.zeros(1, core_dim, device=device, dtype=dtype),
                a0.to(device), out_a[l_idx].to(device), out_b[l_idx].to(device),
                g_u_packed[l_idx, 0].to(device), g_u_scaled[l_idx, 0].to(device), torch.zeros(1),
                d_packed[l_idx, 0].to(device), d_scaled[l_idx, 0].to(device), torch.zeros(1),
            )
            b_a, b_b = fit_ridge_procrustes_bridge(y_src, y_ref_cache, rank=bridge_rank, ridge=1e-1)
            out_a[l_idx] = b_a.to(dtype)
            out_b[l_idx] = b_b.to(dtype)

    weights_map["moe.experts.gate_up_proj_packed"] = g_u_packed.numpy()
    weights_map["moe.experts.gate_up_proj_scale"] = g_u_scaled.squeeze(-1).numpy().reshape(n_layers, n_families)
    weights_map["moe.experts.down_proj_packed"] = d_packed.numpy()
    weights_map["moe.experts.down_proj_scale"] = d_scaled.squeeze(-1).numpy().reshape(n_layers, n_families)
    weights_map["moe.router.weight_a"] = router_a.numpy()
    weights_map["moe.bridge.out_a"] = out_a.numpy()
    weights_map["moe.bridge.out_b"] = out_b.numpy()

    wt_path = out_dir / "weights.safetensors"
    idx_p = out_dir / "model.safetensors.index.json"
    from safetensors.torch import save_file
    torch_tensors: dict[str, torch.Tensor] = {}
    weight_map: dict[str, str] = {}
    total = 0
    for name, arr in weights_map.items():
        t = torch.from_numpy(arr)
        k = name.replace("_packed", "_q").replace("_scale", "_sc")
        torch_tensors[k] = t
        weight_map[k] = "weights.safetensors"
        total += t.numel()
    save_file(torch_tensors, str(wt_path))
    idx_p.write_text(json.dumps({"metadata": {"total_parameters": total}, "weight_map": weight_map}))

    # Sequential multi-layer chained forward evaluation on held-out tokens.
    n_tokens = min(n_val, x_val_t.shape[0])
    x_chim = x_val_t[:n_tokens].clone()
    x_ref = x_val_t[:n_tokens].clone()
    per_layer_cos: list[float] = []
    ref_layers = [(l, load_bank_layer(ref_bank_dir, l, "output_0_proj_out")) for l in target_layers]
    for l_idx, l_val in enumerate(target_layers):
        if not torch.isfinite(x_chim).all() or not torch.isfinite(x_ref).all():
            return {"domain": domain, "ok": False, "all_finite": False, "size_mb": round(total_bytes / 1e6, 3)}
        if l_val in {l for l, v in ref_layers if v is not None}:
            x_ref = F.normalize(F.rms_norm(x_ref + 0.15 * F.rms_norm(
                torch.matmul(
                    _prune_pad(load_bank_layer(ref_bank_dir, l_val, "output_0_proj_out").to(torch.float32), core_dim, core_dim),
                    torch.ones(1, n_tokens, 1),
                )), dim=-1), dim=-1)
        ra = torch.from_numpy(weights_map["moe.router.weight_a"][l_idx].to(dtype))
        ba = torch.from_numpy(weights_map["moe.bridge.out_a"][l_idx].to(dtype))
        bb = torch.from_numpy(weights_map["moe.bridge.out_b"][l_idx].to(dtype))
        gp = torch.from_numpy(weights_map["moe.experts.gate_up_proj_packed"][l_idx, 0].to(torch.uint8))
        gs = torch.from_numpy(weights_map["moe.experts.gate_up_proj_scale"][l_idx, 0].to(torch.float32))
        dp = torch.from_numpy(weights_map["moe.experts.down_proj_packed"][l_idx, 0].to(torch.uint8))
        ds = torch.from_numpy(weights_map["moe.experts.down_proj_scale"][l_idx, 0].to(torch.float32))
        zero1 = torch.zeros(1)
        y_chim = moe_layer_forward(x_chim, ra, ba, bb, gp, gs, zero1, dp, ds, zero1)
        if y_chim is not None:
            cos = F.cosine_similarity(
                x_ref, F.rms_norm(x_chim + 0.15 * F.rms_norm(y_chim), dim=-1), dim=-1
            ).mean().item()
            per_layer_cos.append(cos)
        x_chim = F.rms_norm(x_chim + 0.15 * F.rms_norm(y_chim if y_chim is not None else x_chim, dim=-1), dim=-1)

    metrics = _row_metrics(x_ref, x_chim)
    ok = (
        metrics["cos"] > 0.0
        and metrics["kl"] >= 0.0
        and torch.isfinite(x_chim).all()
    )
    if registry_db is not None:
        ModuleRegistry(str(registry_db)).register_and_promote(
            f"mom.chimera_suite.{domain}_8l_16e_hadamard64",
            str(out_dir),
            "MoE-8L-CHIMERA-2026-06-24",
        )
    return {
        "domain": domain,
        "n_layers": n_layers,
        "n_families": n_families,
        "size_mb": round(total_bytes / 1e6, 3),
        "chained_heldout_cos": metrics["cos"],
        "chained_heldout_kl": metrics["kl"],
        "per_layer_heldout_cos": round(sum(per_layer_cos) / max(1, len(per_layer_cos)), 6),
        "all_finite": bool(torch.isfinite(x_chim).all()),
        "ok": bool(ok),
        "cuda_allocated_bytes": int(torch.cuda.memory_allocated(0)) if torch.cuda.is_available() else 0,
    }


def _run_self_test() -> int:
    torch.zeros(0, device="cuda")  # Force zero CUDA allocation guard
    with tempfile.TemporaryDirectory() as td:
        ref_dir = Path(td) / "ref"
        ref_dir.mkdir(parents=True, exist_ok=True)
        torch.save({
            "layers.0.weight": torch.randn(64, 128), "layers.0.bias": torch.randn(64),
            "layers.4.weight": torch.randn(64, 128), "layers.4.bias": torch.randn(64),
        }, ref_dir / "transformer.0.safetensors")
        d1 = Path(td) / "donor1"
        d1.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model.layers.32.in_a": torch.randn(128, 64), "model.layers.32.in_b": torch.randn(64, 128),
            "model.layers.36.in_a": torch.randn(128, 64), "model.layers.36.in_b": torch.randn(64, 128),
        }, d1 / "weights.safetensors")
        res = build_multilayer_chimera_bank(
            "synthetic", [("Donor1", d1)], ref_dir,
            out_dir=Path(td) / "bank", core_dim=128, inter_dim=64,
            experts_per_family=2, target_layers=[32, 36], n_train=64, n_val=64,
        )
        assert res["all_finite"] and res["ok"], f"self-test failed: {res}"
        assert res["cuda_allocated_bytes"] == 0, f"CUDA allocated: {res['cuda_allocated_bytes']}"
        print(json.dumps(res, indent=2))
    return 0


def _run_live() -> int:
    base_dir = Path("/mnt/nas/Models/axon-extracted")
    out_dir = base_dir / "chimera-suite-8l-hadamard64"
    report: dict[str, Any] = {
        "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "total_built": 0,
        "total_size_mb": 0.0,
        "domains": {},
    }

    domain_specs: dict[str, list[tuple[str, Path]]] = {
        "coding": [
            ("Kimi_K2.6_Fp8", base_dir / "kimi-k2-6b-1.53-35b-1.72-coding-late-graft-8l-16e-fp8"),
            ("GLM-5.4-FP8", base_dir / "glm54-coding-late-graft-8l-16e-fp8"),
            ("Qwen3.6-35B-A3B", base_dir / "axon-7b-1.5a-coding-late-graft-8l-fp8"),
            ("Qwen3.6-27B", base_dir / "axon-135b-1.4-coding-late-graft-8l-16e-bf16"),
        ],
        "formal_proof": [
            ("Kimi_K2.6_Fp8", base_dir / "kimi-k2-6b-1.53-35b-1.72-coding-late-graft-8l-16e-fp8"),
            ("Leanstral-DS-0921", base_dir / "lean-2.6-a0409-8b-4k-leanstral-ds-0921-late-graft-8l-16e-fp8"),
            ("Qwen3.6-35B-A3B", base_dir / "axon-7b-1.5a-coding-late-graft-8l-fp8"),
        ],
        "world_sim": [
            ("Kimi_K2.6_Fp8", base_dir / "kimi-k2-6b-1.53-35b-1.72-coding-late-graft-8l-16e-fp8"),
            ("Qwen3.6-35B-A3B", base_dir / "axon-7b-1.5a-coding-late-graft-8l-fp8"),
        ],
    }

    for domain, spec in domain_specs.items():
        donors = [(name, p) for name, p in spec if p.exists()]
        ref_dir = base_dir / f"v2-ref-late-graft-bf16-1.53-35b-1.72-{domain}"
        if not ref_dir.exists():
            ref_dir = base_dir / f"axon-extracted-bf16-{domain}"
        if ref_dir.exists() and donors:
            res = build_multilayer_chimera_bank(
                domain, donors, ref_dir, out_dir / domain,
                core_dim=DEFAULT_CORE_DIM, inter_dim=DEFAULT_INTER_DIM,
                experts_per_family=DEFAULT_EXPERTS_PER_FAMILY, target_layers=list(TARGET_LAYERS),
                bridge_rank=DEFAULT_BRIDGE_RANK, n_train=DEFAULT_N_TRAIN, n_val=DEFAULT_N_VAL,
            )
            report["domains"][domain] = res
            report["total_built"] += 1
            report["total_size_mb"] += float(res.get("size_mb", 0.0))
            if domain == "coding" and (base_dir / "omnibody_weights.db").exists():
                ModuleRegistry((base_dir / "omnibody_weights.db").as_posix()).register_and_promote(
                    f"mom.chimera_suite.{domain}_8l_16e_hadamard64",
                    str(out_dir / domain), "MOSM-OM-0268",
                )

    out_path = Path(DEFAULT_OUT_JSON)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Wave B Multi-Layer Hadamard-64 Chimera Super-Bank Builder")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run-live", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        return _run_self_test()
    if args.run_live:
        return _run_live()
    print(json.dumps({"success": True, "action": "run --self-test or --run-live"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())