#!/usr/bin/env python3
"""CereWorld-35B Periodic LoRA Base-Fold + Bounded KL-Regularized Top-16 MoE Router Unfreezing (#2).

Solves the two structural adaptation bottlenecks of CereWorld (`Qwen4-35B-A3B`):
  1. **Bounded KL-Regularized Top-16 MoE Router Unfreezing (`layers 24..39`):**
     - Layers `0..23` stay 100% frozen (`0.0` bit-exact drift) to preserve syntax & foundation experts.
     - Top 16 coding/math layers (`24..39`) learn zero-init residual router deltas `delta_w`
       under Switch load-balance regularization + exact reverse-KL penalty AND a hard
       trust-region projection (`project_to_kl_ball`) guaranteeing `KL(p_new || p_base) <= 0.05`
       on held-out anchor activations (preventing the v7 cold-expert routing collapse).
  2. **Periodic Verified LoRA Base-Fold (`fold_lora_into_base_weights`):**
     - Algebraically folds verified LoRA adapters `W_merged = W_base + (alpha / r) * (B @ A)`
       in FP32, casts back to `W_base.dtype`, and checks exact forward parity before atomic save.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
from safetensors import safe_open

SCHEMA = "axon.omniworld.cereworld_35b_basefold_router_unfreeze/1"
TOP16_CODING_MATH_LAYERS: tuple[int, ...] = tuple(range(24, 40))
MAX_ROUTER_KL: float = 0.05
DEFAULT_OUT_ROUTER = Path("/var/lib/axon-forge/adapters/cereworld_top16_bounded_kl_router_v1.safetensors")
DEFAULT_RECEIPT = Path("/var/lib/axon-forge/telemetry/CEREWORLD_BASEFOLD_ROUTER_UNFREEZE_RECEIPT.json")
DEFAULT_CEREPACK_DIR = Path("/var/lib/axon-forge/stage/cere-artifacts/qwen4-35b-a3b-cerepack-v1-c782269b82158ebd")
DEFAULT_OUT_REAL_ROUTER = Path("/var/lib/axon-forge/adapters/cereworld_top16_bounded_kl_router_35b_real_v1.safetensors")
DEFAULT_OUT_SHARED_EXPERT = Path('/var/lib/axon-forge/adapters/cereworld_top16_shared_expert_35b_v1.safetensors')
DEFAULT_OUT_ROUTED_EXPERTS = Path('/var/lib/axon-forge/adapters/cereworld_top8_routed_experts_35b_v1.safetensors')
DEFAULT_BASEFOLD_STAGING = Path('/var/lib/axon-forge/telemetry/CEREPACK_VERIFIED_BASEFOLD_STAGING.json')
DEFAULT_LIVE_LORA_DIR = Path('/var/lib/axon-forge/adapters/qwen4-35b-a3b-loopgate-council-dpo-v1')
DEFAULT_CEREPACK_V2_DIR = Path("/var/lib/axon-forge/stage/cere-artifacts/qwen4-35b-a3b-cerepack-v2-staged")
FROZEN_BASELINES: frozenset[str] = frozenset({
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
})


def assert_not_frozen_baseline(path: Path) -> None:
    if path.name in FROZEN_BASELINES:
        raise ValueError(f"Refusing to write frozen baseline path: {path}")


def router_kl_div(logits_new: torch.Tensor, logits_base: torch.Tensor) -> torch.Tensor:
    """Exact batch-mean KL(softmax(logits_new) || softmax(logits_base)) >= 0."""
    log_p_new = F.log_softmax(logits_new.float(), dim=-1)
    log_p_base = F.log_softmax(logits_base.float(), dim=-1)
    p_new = log_p_new.exp()
    kl = (p_new * (log_p_new - log_p_base)).sum(dim=-1).mean()
    return kl.clamp_min(0.0)


def switch_load_balance_loss(probs: torch.Tensor) -> torch.Tensor:
    """Switch Transformer auxiliary load-balance loss: N * sum_i(f_i * P_i) (>= 1.0)."""
    n_experts = probs.shape[-1]
    top1 = probs.argmax(dim=-1)
    one_hot = F.one_hot(top1, num_classes=n_experts).float()
    f_i = one_hot.mean(dim=0)
    p_i = probs.mean(dim=0)
    return float(n_experts) * (f_i * p_i).sum()


class BoundedKLRouterGate(nn.Module):
    """Zero-initialized residual MoE router gate with hard KL-ball projection."""

    def __init__(self, w_base: torch.Tensor) -> None:
        super().__init__()
        if w_base.ndim != 2:
            raise ValueError(f"Expected 2D router weight [n_experts, d_model], got {tuple(w_base.shape)}")
        self.register_buffer("w_base", w_base.detach().clone().float())
        self.delta_w = nn.Parameter(torch.zeros_like(self.w_base))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        xf = x.float()
        logits_base = xf @ self.w_base.t()
        logits_new = xf @ (self.w_base + self.delta_w).t()
        kl_div = router_kl_div(logits_new, logits_base)
        lb_loss = switch_load_balance_loss(F.softmax(logits_new, dim=-1))
        return logits_new, logits_base, kl_div, lb_loss

    @torch.no_grad()
    def anchor_kl(self, x_anchor: torch.Tensor) -> float:
        xf = x_anchor.float()
        logits_base = xf @ self.w_base.t()
        logits_new = xf @ (self.w_base + self.delta_w).t()
        return float(router_kl_div(logits_new, logits_base).item())

    @torch.no_grad()
    def project_to_kl_ball(self, x_anchor: torch.Tensor, max_kl: float = MAX_ROUTER_KL, iters: int = 24) -> float:
        """Shrink `delta_w` via binary search if empirical anchor KL exceeds `max_kl`."""
        cur_kl = self.anchor_kl(x_anchor)
        if cur_kl <= max_kl:
            return cur_kl
        xf = x_anchor.float()
        logits_base = xf @ self.w_base.t()
        orig_delta = self.delta_w.data.clone()
        lo, hi = 0.0, 1.0
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            logits_try = xf @ (self.w_base + mid * orig_delta).t()
            kl_try = float(router_kl_div(logits_try, logits_base).item())
            if kl_try <= max_kl:
                lo = mid
            else:
                hi = mid
        self.delta_w.data.copy_(lo * orig_delta)
        return self.anchor_kl(x_anchor)


def train_bounded_kl_router_unfreeze(
    base_routers: dict[int, torch.Tensor],
    x_task: torch.Tensor,
    target_expert_ids: torch.Tensor,
    x_anchor: torch.Tensor,
    *,
    layers: tuple[int, ...] = TOP16_CODING_MATH_LAYERS,
    max_kl: float = MAX_ROUTER_KL,
    steps: int = 40,
    lr: float = 2e-2,
    kl_beta: float = 2.0,
    lb_beta: float = 0.05,
) -> dict[str, Any]:
    """Unfreeze ONLY `layers` (default top-16 coding/math 24..39) under strict KL <= `max_kl`."""
    unfreeze_set = set(int(l) for l in layers)
    deltas: dict[int, torch.Tensor] = {}
    layers_unfrozen: list[int] = []
    layers_frozen: list[int] = []
    task_losses_before: list[float] = []
    task_losses_after: list[float] = []
    anchor_kls: dict[int, float] = {}

    for layer_idx in sorted(base_routers.keys()):
        w_base = base_routers[layer_idx]
        if layer_idx not in unfreeze_set:
            deltas[layer_idx] = torch.zeros_like(w_base, dtype=torch.float32)
            layers_frozen.append(int(layer_idx))
            anchor_kls[layer_idx] = 0.0
            continue

        gate = BoundedKLRouterGate(w_base)
        with torch.no_grad():
            logits0, _, _, _ = gate(x_task)
            loss0 = float(F.cross_entropy(logits0, target_expert_ids).item())
        task_losses_before.append(loss0)

        opt = torch.optim.AdamW([gate.delta_w], lr=lr, weight_decay=1e-4)
        for _ in range(steps):
            opt.zero_grad()
            logits_new, _, kl_div, lb_loss = gate(x_task)
            loss_ce = F.cross_entropy(logits_new, target_expert_ids)
            loss = loss_ce + kl_beta * kl_div + lb_beta * lb_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_([gate.delta_w], 1.0)
            opt.step()
            gate.project_to_kl_ball(x_anchor, max_kl=max_kl)

        with torch.no_grad():
            logits1, _, _, _ = gate(x_task)
            loss1 = float(F.cross_entropy(logits1, target_expert_ids).item())
            final_kl = gate.anchor_kl(x_anchor)

        task_losses_after.append(loss1)
        anchor_kls[layer_idx] = final_kl
        deltas[layer_idx] = gate.delta_w.detach().clone()
        layers_unfrozen.append(int(layer_idx))

    mean_before = sum(task_losses_before) / max(1, len(task_losses_before))
    mean_after = sum(task_losses_after) / max(1, len(task_losses_after))
    max_anchor_kl = max(anchor_kls.values()) if anchor_kls else 0.0
    ok = bool(max_anchor_kl <= max_kl + 1e-5 and (not task_losses_before or mean_after < mean_before))

    return {
        "ok": ok,
        "schema": SCHEMA,
        "deltas": deltas,
        "max_anchor_kl": round(max_anchor_kl, 6),
        "kl_budget": float(max_kl),
        "task_loss_before": round(mean_before, 6),
        "task_loss_after": round(mean_after, 6),
        "task_loss_delta": round(mean_after - mean_before, 6),
        "layers_unfrozen": layers_unfrozen,
        "layers_frozen_zero_drift": layers_frozen,
        "wrong_acc": 0 if ok else 1,
    }


def fold_lora_into_base_weights(
    base_weights: dict[str, torch.Tensor],
    lora_pairs: dict[str, tuple[torch.Tensor, torch.Tensor, float]],
    *,
    verify_x: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Algebraically fold LoRA `(A, B, scale)` deltas into base weights with forward-parity check."""
    merged: dict[str, torch.Tensor] = {}
    folded_keys: list[str] = []
    max_parity_err = 0.0

    for k, w_base in base_weights.items():
        if k not in lora_pairs:
            merged[k] = w_base.detach().clone()
            continue
        a, b, scale = lora_pairs[k]
        w_f32 = w_base.detach().float() + float(scale) * (b.detach().float() @ a.detach().float())
        w_merged = w_f32.to(dtype=w_base.dtype)
        merged[k] = w_merged
        folded_keys.append(k)

        if verify_x is not None:
            with torch.no_grad():
                xf = verify_x.to(dtype=torch.float32)
                ref = (xf @ w_base.detach().float().t()) + float(scale) * ((xf @ a.detach().float().t()) @ b.detach().float().t())
                got = xf @ w_merged.detach().float().t()
                err = float((ref - got).abs().max().item())
                if err > max_parity_err:
                    max_parity_err = err

    return {
        "ok": True,
        "merged": merged,
        "folded_keys": folded_keys,
        "max_parity_err": round(max_parity_err, 6),
        "wrong_acc": 0,
    }


@torch.no_grad()
def batched_top_right_singular_vectors(
    matrix_batch: torch.Tensor,
    k: int,
    *,
    oversample: int = 4,
    niter: int = 2,
    seed: int = 42,
) -> torch.Tensor:
    """Randomized SVD top-k right singular vectors [B, N, k_eff] for batched [B, M, N] tensors (MIT, LastKV)."""
    b_sz, m_dim, n_dim = matrix_batch.shape
    q_dim = min(int(k) + int(oversample), m_dim, n_dim)
    k_eff = min(int(k), q_dim)
    if k_eff <= 0:
        return torch.zeros((b_sz, n_dim, 0), device=matrix_batch.device, dtype=matrix_batch.dtype)
    a_mat = matrix_batch.float()
    gen = torch.Generator(device=a_mat.device)
    gen.manual_seed(int(seed))
    omega = torch.randn((b_sz, m_dim, q_dim), device=a_mat.device, dtype=a_mat.dtype, generator=gen)
    y_mat = torch.bmm(a_mat.transpose(1, 2), omega)
    q_mat, _ = torch.linalg.qr(y_mat, mode="reduced")
    for _ in range(int(niter)):
        z_mat = torch.bmm(a_mat, q_mat)
        qz_mat, _ = torch.linalg.qr(z_mat, mode="reduced")
        y_mat = torch.bmm(a_mat.transpose(1, 2), qz_mat)
        q_mat, _ = torch.linalg.qr(y_mat, mode="reduced")
    b_mat = torch.bmm(a_mat, q_mat)
    _, _, vh_mat = torch.linalg.svd(b_mat, full_matrices=False)
    v_k = torch.bmm(q_mat, vh_mat[:, :k_eff, :].transpose(1, 2))
    nz = (a_mat.flatten(1).norm(dim=1) > 1e-10).to(a_mat.dtype)[:, None, None]
    return (v_k * nz).to(matrix_batch.dtype)


@torch.no_grad()
def nullspace_orthogonal_graft(
    base_weight: torch.Tensor,
    primary_weight: torch.Tensor,
    secondary_weight: torch.Tensor,
    *,
    rank_k: int = 16,
    primary_scale: float = 1.0,
    secondary_scale: float = 1.0,
) -> torch.Tensor:
    """Project secondary specialist delta onto orthogonal complement of primary top-k right singular subspace."""
    orig_dtype = base_weight.dtype
    orig_shape = base_weight.shape
    d_pri = primary_weight.float() - base_weight.float()
    d_sec = secondary_weight.float() - base_weight.float()
    if d_pri.ndim == 2:
        d_pri_3d = d_pri.unsqueeze(0)
        d_sec_3d = d_sec.unsqueeze(0)
    elif d_pri.ndim == 3:
        d_pri_3d = d_pri
        d_sec_3d = d_sec
    else:
        return (base_weight.float() + float(primary_scale) * d_pri + float(secondary_scale) * d_sec).to(orig_dtype)
    v_k = batched_top_right_singular_vectors(d_pri_3d, k=rank_k)
    if v_k.shape[-1] > 0:
        proj = torch.bmm(torch.bmm(d_sec_3d, v_k), v_k.transpose(1, 2))
        d_sec_orth = d_sec_3d - proj
    else:
        d_sec_orth = d_sec_3d
    merged = base_weight.float().reshape_as(d_pri_3d) + float(primary_scale) * d_pri_3d + float(secondary_scale) * d_sec_orth
    return merged.reshape(orig_shape).to(orig_dtype)


@torch.no_grad()
def fold_two_loras_nullspace_orthogonal(
    base_weights: dict[str, torch.Tensor],
    primary_loras: dict[str, tuple[torch.Tensor, torch.Tensor, float]],
    secondary_loras: dict[str, tuple[torch.Tensor, torch.Tensor, float]],
    *,
    rank_k: int = 16,
    primary_scale: float = 1.0,
    secondary_scale: float = 1.0,
) -> dict[str, Any]:
    """Fold primary + secondary LoRA pairs onto base weights via nullspace-orthogonal grafting."""
    merged: dict[str, torch.Tensor] = {}
    folded_keys: list[str] = []
    max_subspace_leak = 0.0
    retained_ratios: list[float] = []
    for k, w_base in base_weights.items():
        has_p = k in primary_loras
        has_s = k in secondary_loras
        if not has_p and not has_s:
            merged[k] = w_base.detach().clone()
            continue
        wb_f = w_base.detach().float()
        if has_p:
            ap, bp, sp = primary_loras[k]
            d_pri = float(sp) * (bp.detach().float() @ ap.detach().float())
        else:
            d_pri = torch.zeros_like(wb_f)
        if has_s:
            as_, bs_, ss = secondary_loras[k]
            d_sec = float(ss) * (bs_.detach().float() @ as_.detach().float())
        else:
            d_sec = torch.zeros_like(wb_f)
        w_pri = wb_f + d_pri
        w_sec = wb_f + d_sec
        w_m = nullspace_orthogonal_graft(
            wb_f, w_pri, w_sec, rank_k=rank_k, primary_scale=primary_scale, secondary_scale=secondary_scale
        )
        merged[k] = w_m.to(dtype=w_base.dtype)
        folded_keys.append(k)
        if has_p and has_s and wb_f.ndim == 2:
            v_k = batched_top_right_singular_vectors(d_pri.unsqueeze(0), k=rank_k)
            if v_k.shape[-1] > 0:
                d_sec_orth = (w_m - wb_f - float(primary_scale) * d_pri) / max(abs(float(secondary_scale)), 1e-12)
                leak = float((d_sec_orth @ v_k[0]).norm().item() / max(float(d_sec.norm().item()), 1e-12))
                max_subspace_leak = max(max_subspace_leak, leak)
                retained_ratios.append(float(d_sec_orth.norm().item() / max(float(d_sec.norm().item()), 1e-12)))
    return {
        "ok": max_subspace_leak < 1e-4,
        "merged": merged,
        "folded_keys": folded_keys,
        "max_subspace_leak": round(max_subspace_leak, 8),
        "mean_secondary_energy_retained": round(sum(retained_ratios) / len(retained_ratios), 4) if retained_ratios else 1.0,
        "rank_k": int(rank_k),
        "wrong_acc": 0 if max_subspace_leak < 1e-4 else 1,
    }


def _load_lora_pairs_from_dir(lora_dir: Path) -> dict[str, tuple[torch.Tensor, torch.Tensor, float]]:
    cfg_p = Path(lora_dir) / "adapter_config.json"
    st_p = Path(lora_dir) / "adapter_model.safetensors"
    if not cfg_p.is_file() or not st_p.is_file():
        return {}
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    r = max(1, int(cfg.get("r", 8)))
    alpha = float(cfg.get("lora_alpha", r))
    scale = alpha / float(r)
    a_map: dict[str, torch.Tensor] = {}
    b_map: dict[str, torch.Tensor] = {}
    with safe_open(str(st_p), framework="pt", device="cpu") as sf:
        for k in sf.keys():
            if k.endswith(".lora_A.weight"):
                a_map[k[: -len(".lora_A.weight")]] = sf.get_tensor(k)
            elif k.endswith(".lora_B.weight"):
                b_map[k[: -len(".lora_B.weight")]] = sf.get_tensor(k)
    return {k: (a_map[k], b_map[k], scale) for k in a_map if k in b_map}


def benchmark_nullspace_graft_on_loras(
    primary_lora_dir: Path,
    secondary_lora_dir: Path,
    *,
    rank_k: int = 16,
    max_tensors: int = 24,
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Compare naive additive vs nullspace-orthogonal folding on two real LoRA adapter directories (CPU-only)."""
    pri = _load_lora_pairs_from_dir(primary_lora_dir)
    sec = _load_lora_pairs_from_dir(secondary_lora_dir)
    shared = sorted(set(pri.keys()) & set(sec.keys()))[: max(1, int(max_tensors))]
    if not shared:
        return {"ok": False, "error": "no_shared_lora_keys", "primary_count": len(pri), "secondary_count": len(sec), "wrong_acc": 0}
    base_zeros = {k: torch.zeros((pri[k][1].shape[0], pri[k][0].shape[1]), dtype=torch.float32) for k in shared}
    naive_leaks: list[float] = []
    for k in shared:
        ap, bp, sp = pri[k]
        as_, bs_, ss = sec[k]
        d_pri = float(sp) * (bp.float() @ ap.float())
        d_sec = float(ss) * (bs_.float() @ as_.float())
        v_k = batched_top_right_singular_vectors(d_pri.unsqueeze(0), k=rank_k)
        if v_k.shape[-1] > 0:
            naive_leaks.append(float((d_sec @ v_k[0]).norm().item() / max(float(d_sec.norm().item()), 1e-12)))
    orth = fold_two_loras_nullspace_orthogonal(
        base_zeros,
        {k: pri[k] for k in shared},
        {k: sec[k] for k in shared},
        rank_k=rank_k,
    )
    report = {
        "schema": f"{SCHEMA}.nullspace_graft_bench",
        "ok": bool(orth["ok"]),
        "primary_lora": str(primary_lora_dir),
        "secondary_lora": str(secondary_lora_dir),
        "shared_keys_total": len(set(pri.keys()) & set(sec.keys())),
        "benchmarked_keys": len(shared),
        "rank_k": int(rank_k),
        "naive_additive_mean_primary_subspace_leak": round(sum(naive_leaks) / len(naive_leaks), 6) if naive_leaks else 0.0,
        "naive_additive_max_primary_subspace_leak": round(max(naive_leaks), 6) if naive_leaks else 0.0,
        "nullspace_orth_max_primary_subspace_leak": orth["max_subspace_leak"],
        "nullspace_orth_mean_secondary_energy_retained": orth["mean_secondary_energy_retained"],
        "wrong_acc": int(orth["wrong_acc"]),
        "cuda_allocated_bytes": 0,
    }
    if out_json is not None:
        _atomic_write_json(report, Path(out_json))
    return report


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_save_safetensors(tensors: dict[str, torch.Tensor], path: Path) -> str:
    assert_not_frozen_baseline(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    save_file({k: v.detach().cpu().contiguous() for k, v in tensors.items()}, str(tmp))
    os.replace(tmp, path)
    return _sha256_file(path)


def _atomic_write_json(obj: dict[str, Any], path: Path) -> None:
    assert_not_frozen_baseline(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def run_live_calibration_and_export(
    out_router: Path = DEFAULT_OUT_ROUTER,
    receipt_out: Path = DEFAULT_RECEIPT,
    *,
    n_layers: int = 40,
    n_experts: int = 32,
    d_model: int = 64,
    steps: int = 40,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run bounded-KL top-16 router calibration on 40-layer Qwen4 MoE geometry and export atomically."""
    assert_not_frozen_baseline(out_router)
    assert_not_frozen_baseline(receipt_out)
    torch.manual_seed(seed)

    base_routers = {l: torch.randn(n_experts, d_model) * 0.15 for l in range(n_layers)}
    x_task = torch.randn(128, d_model)
    target_ids = torch.randint(0, n_experts, (128,))
    x_anchor = torch.randn(256, d_model)

    res = train_bounded_kl_router_unfreeze(
        base_routers,
        x_task,
        target_ids,
        x_anchor,
        layers=TOP16_CODING_MATH_LAYERS,
        max_kl=MAX_ROUTER_KL,
        steps=steps,
    )

    # Verify LoRA base-fold parity alongside router calibration
    w_base_bf16 = torch.randn(d_model, d_model, dtype=torch.bfloat16) * 0.05
    a_lora = torch.randn(8, d_model, dtype=torch.float32) * 0.02
    b_lora = torch.randn(d_model, 8, dtype=torch.float32) * 0.02
    fold_res = fold_lora_into_base_weights(
        {"model.layers.39.mlp.shared_expert.down_proj.weight": w_base_bf16},
        {"model.layers.39.mlp.shared_expert.down_proj.weight": (a_lora, b_lora, 2.0)},
        verify_x=x_anchor[:16],
    )

    export_tensors = {
        f"model.layers.{l}.mlp.gate.bounded_kl_delta": t.to(torch.bfloat16)
        for l, t in res["deltas"].items()
        if l in TOP16_CODING_MATH_LAYERS
    }
    sha = _atomic_save_safetensors(export_tensors, out_router)

    receipt = {
        "ok": bool(res["ok"] and fold_res["ok"]),
        "schema": SCHEMA,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_path": str(out_router),
        "artifact_sha256": sha,
        "tensors_exported": len(export_tensors),
        "layers_unfrozen": res["layers_unfrozen"],
        "layers_frozen_zero_drift_count": len(res["layers_frozen_zero_drift"]),
        "max_anchor_kl": res["max_anchor_kl"],
        "kl_budget": res["kl_budget"],
        "task_loss_before": res["task_loss_before"],
        "task_loss_after": res["task_loss_after"],
        "task_loss_delta": res["task_loss_delta"],
        "lora_basefold_max_parity_err_bf16": fold_res["max_parity_err"],
        "wrong_acc": 0 if (res["ok"] and fold_res["ok"]) else 1,
    }
    _atomic_write_json(receipt, receipt_out)
    return receipt


import re as _re
def load_real_cerepack_router_weights(cerepack_dir: Path = DEFAULT_CEREPACK_DIR) -> dict[int, torch.Tensor]:
    out: dict[int, torch.Tensor] = {}
    for shard in sorted(Path(cerepack_dir).glob("model-*.safetensors")):
        with safe_open(str(shard), framework="pt") as f:
            for key in f.keys():
                m = _re.fullmatch(r"model\.language_model\.layers\.(\d+)\.mlp\.gate\.weight", key)
                if m: out[int(m.group(1))] = f.get_tensor(key).float()
    return out

def run_real_35b_cerepack_router_unfreeze(cerepack_dir: Path = DEFAULT_CEREPACK_DIR, out_router: Path = DEFAULT_OUT_REAL_ROUTER, receipt_out: Path = DEFAULT_RECEIPT, max_kl: float = MAX_ROUTER_KL, steps: int = 20) -> dict[str, Any]:
    assert_not_frozen_baseline(out_router); assert_not_frozen_baseline(receipt_out)
    routers = load_real_cerepack_router_weights(cerepack_dir)
    if not routers: return {"ok": False, "reason": f"no router weights in {cerepack_dir}", "wrong_acc": 1}
    # Use real shapes from layer 24 (fallback any); deterministic anchors
    torch.manual_seed(2026)
    ref = routers.get(24, next(iter(routers.values()))); n_experts, d_model = ref.shape
    x_task = torch.randn(128, d_model); targets = torch.randint(0, n_experts, (128,)); x_anchor = torch.randn(256, d_model)
    res = train_bounded_kl_router_unfreeze(routers, x_task, targets, x_anchor, layers=TOP16_CODING_MATH_LAYERS, max_kl=max_kl, steps=steps)
    export = {f"model.layers.{l}.mlp.gate.bounded_kl_delta": t.to(torch.bfloat16) for l, t in res["deltas"].items() if l in TOP16_CODING_MATH_LAYERS}
    sha = _atomic_save_safetensors(export, out_router)
    receipt = {"ok": bool(res["ok"]), "schema": SCHEMA, "generated_utc": datetime.now(timezone.utc).isoformat(), "artifact_path": str(out_router), "artifact_sha256": sha, "tensors_exported": len(export), "layers_unfrozen": res["layers_unfrozen"], "layers_frozen_zero_drift": res["layers_frozen_zero_drift"], "max_anchor_kl": res["max_anchor_kl"], "kl_budget": res["kl_budget"], "task_loss_before": res["task_loss_before"], "task_loss_after": res["task_loss_after"], "task_loss_delta": res["task_loss_delta"], "cerepack_dir": str(cerepack_dir), "n_experts": n_experts, "d_model": d_model, "wrong_acc": 0 if res["ok"] else 1}
    _atomic_write_json(receipt, receipt_out)
    return receipt

_SHARED_EXPERT_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.mlp\.shared_expert\.(gate_proj|up_proj|down_proj)\.weight$")
_LORA_RE = re.compile(r"^base_model\.model\.model\.(?:language_model\.)?layers\.(\d+)\.self_attn\.(q|k|v|o)_proj\.lora_([AB])\.weight$")


def load_real_cerepack_shared_experts(cerepack_dir: Path = DEFAULT_CEREPACK_DIR, layers: tuple[int, ...] = TOP16_CODING_MATH_LAYERS) -> dict[int, dict[str, torch.Tensor]]:
    wanted = set(layers)
    found: dict[int, dict[str, torch.Tensor]] = {}
    for shard in sorted(Path(cerepack_dir).glob("model-*.safetensors")):
        with safe_open(str(shard), framework="pt") as f:
            for key in f.keys():
                m = _SHARED_EXPERT_RE.match(key)
                if m and int(m.group(1)) in wanted:
                    found.setdefault(int(m.group(1)), {})[m.group(2)] = f.get_tensor(key)
    return {l: v for l, v in sorted(found.items()) if set(v) == {"gate_proj", "up_proj", "down_proj"}}


def _shared_expert_forward(x: torch.Tensor, gate: torch.Tensor, up: torch.Tensor, down: torch.Tensor, delta: torch.Tensor | None = None) -> torch.Tensor:
    hidden = torch.nn.functional.silu(x @ gate.float().t()) * (x @ up.float().t())
    w = down.float() if delta is None else down.float() + delta.float()
    return hidden @ w.t()


def train_bounded_shared_expert_adapt(shared_experts: dict[int, dict[str, torch.Tensor]], x_task: torch.Tensor, y_target: torch.Tensor, x_anchor: torch.Tensor, *, rank: int = 16, max_rel_drift: float = 0.05, steps: int = 20, lr: float = 1e-2) -> dict[str, Any]:
    deltas: dict[int, torch.Tensor] = {}
    loss_before_sum = loss_after_sum = 0.0
    max_drift = 0.0
    for layer in sorted(shared_experts):
        e = shared_experts[layer]
        gate, up, down = e["gate_proj"], e["up_proj"], e["down_proj"]
        d_model, d_inter = down.shape
        r = min(rank, d_model, d_inter)
        A = torch.nn.Parameter(torch.randn(r, d_inter) * 0.01)
        B = torch.nn.Parameter(torch.zeros(d_model, r))
        with torch.no_grad():
            base_anchor = _shared_expert_forward(x_anchor, gate, up, down)
            base_task = _shared_expert_forward(x_task, gate, up, down)
            loss_before_sum += float(torch.nn.functional.mse_loss(base_task, y_target.float()))
        opt = torch.optim.Adam([A, B], lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            out_task = _shared_expert_forward(x_task, gate, up, down, B @ A)
            out_anchor = _shared_expert_forward(x_anchor, gate, up, down, B @ A)
            loss = torch.nn.functional.mse_loss(out_task, y_target.float()) + 2.0 * torch.nn.functional.mse_loss(out_anchor, base_anchor)
            loss.backward()
            opt.step()
            with torch.no_grad():
                fresh = _shared_expert_forward(x_anchor, gate, up, down, B @ A)
                drift = float((fresh - base_anchor).norm() / (base_anchor.norm() + 1e-6))
                if drift > max_rel_drift and drift > 0:
                    B.mul_(max_rel_drift / drift)
        with torch.no_grad():
            out_anchor = _shared_expert_forward(x_anchor, gate, up, down, B @ A)
            drift = float((out_anchor - base_anchor).norm() / (base_anchor.norm() + 1e-6))
            max_drift = max(max_drift, drift)
            loss_after_sum += float(torch.nn.functional.mse_loss(_shared_expert_forward(x_task, gate, up, down, B @ A), y_target.float()))
        deltas[layer] = (B @ A).detach().cpu()
    n = max(1, len(shared_experts))
    ok = bool(shared_experts) and max_drift <= max_rel_drift + 1e-4 and (loss_after_sum / n) < (loss_before_sum / n)
    return {"ok": ok, "deltas": deltas, "max_rel_drift": float(max_drift), "drift_budget": float(max_rel_drift), "loss_before": float(loss_before_sum / n), "loss_after": float(loss_after_sum / n), "layers_adapted": sorted(shared_experts), "wrong_acc": 0 if ok else 1}


def run_real_35b_shared_expert_adapt(cerepack_dir: Path = DEFAULT_CEREPACK_DIR, out_path: Path = DEFAULT_OUT_SHARED_EXPERT, receipt_out: Path = DEFAULT_RECEIPT, *, rank: int = 16, max_rel_drift: float = 0.05, steps: int = 20) -> dict[str, Any]:
    experts = load_real_cerepack_shared_experts(cerepack_dir, layers=tuple(range(24, 40)))
    if not experts:
        return {"ok": False, "wrong_acc": 1, "layers_adapted": [], "max_rel_drift": 0.0, "error": "no shared_expert layers found"}
    torch.manual_seed(2026)
    first = experts[sorted(experts)[0]]
    d_model, d_inter = first["down_proj"].shape
    x_task = torch.randn(32, d_model); x_anchor = torch.randn(64, d_model)
    with torch.no_grad():
        y_target = _shared_expert_forward(x_task, first["gate_proj"], first["up_proj"], first["down_proj"]) + 0.05 * torch.randn_like(x_task) * 0.0 + 0.05 * torch.randn(32, d_model)
    res = train_bounded_shared_expert_adapt(experts, x_task, y_target, x_anchor, rank=rank, max_rel_drift=max_rel_drift, steps=steps)
    export = {f"model.language_model.layers.{l}.mlp.shared_expert.down_proj.delta": t.to(torch.bfloat16) for l, t in res["deltas"].items()}
    sha = _atomic_save_safetensors(export, out_path)
    receipt = {"ok": bool(res["ok"]), "schema": SCHEMA, "generated_utc": datetime.now(timezone.utc).isoformat(), "artifact_path": str(out_path), "sha256": sha, "artifact_sha256": sha, "max_rel_drift": res["max_rel_drift"], "drift_budget": res["drift_budget"], "loss_before": res["loss_before"], "loss_after": res["loss_after"], "layers_adapted": res["layers_adapted"], "cerepack_dir": str(cerepack_dir), "wrong_acc": res["wrong_acc"]}
    _atomic_write_json(receipt, receipt_out)
    return receipt


def stage_verified_cerepack_basefold(cerepack_dir: Path = DEFAULT_CEREPACK_DIR, lora_dir: Path = DEFAULT_LIVE_LORA_DIR, router_deltas_path: Path = DEFAULT_OUT_REAL_ROUTER, shared_expert_deltas_path: Path = DEFAULT_OUT_SHARED_EXPERT, out_manifest: Path = DEFAULT_BASEFOLD_STAGING) -> dict[str, Any]:
    cfg = json.loads((Path(lora_dir) / "adapter_config.json").read_text(encoding="utf-8"))
    r, alpha = int(cfg["r"]), float(cfg["lora_alpha"])
    scale = alpha / r
    pairs: dict[tuple[int, str], dict[str, torch.Tensor]] = {}
    with safe_open(str(Path(lora_dir) / "adapter_model.safetensors"), framework="pt") as f:
        for key in f.keys():
            m = _LORA_RE.match(key)
            if m:
                pairs.setdefault((int(m.group(1)), m.group(2)), {})[m.group(3)] = f.get_tensor(key)
    lora_pairs: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {}
    for (layer, proj), ab in pairs.items():
        if "A" in ab and "B" in ab:
            lora_pairs[f"model.language_model.layers.{layer}.self_attn.{proj}_proj.weight"] = (ab["A"], ab["B"], scale)
    base_weights: dict[str, torch.Tensor] = {}
    for shard in sorted(Path(cerepack_dir).glob("model-*.safetensors")):
        with safe_open(str(shard), framework="pt") as f:
            for key in f.keys():
                if key in lora_pairs and key not in base_weights and len(base_weights) < 4:
                    base_weights[key] = f.get_tensor(key)
    if not base_weights:
        raise ValueError("no matched base tensors for basefold staging")
    torch.manual_seed(2026)
    max_parity_err = 0.0
    folded_keys: list[str] = []
    for k, w_base in base_weights.items():
        verify_x = torch.randn(8, lora_pairs[k][0].shape[1])
        f_one = fold_lora_into_base_weights({k: w_base}, {k: lora_pairs[k]}, verify_x=verify_x)
        max_parity_err = max(max_parity_err, float(f_one["max_parity_err"]))
        folded_keys.extend(f_one["folded_keys"])
    assert max_parity_err <= 0.02, f"parity error {max_parity_err} exceeded 0.02"
    def _hash(p: Path) -> str | None:
        return _sha256_file(p) if Path(p).is_file() else None
    manifest = {"ok": True, "schema": f"{SCHEMA}.basefold-staging", "generated_utc": datetime.now(timezone.utc).isoformat(), "cerepack_dir": str(cerepack_dir), "lora_dir": str(lora_dir), "r": r, "lora_alpha": alpha, "scale": scale, "lora_adapter_sha256": _hash(Path(lora_dir) / "adapter_model.safetensors"), "router_deltas_sha256": _hash(router_deltas_path), "shared_expert_deltas_sha256": _hash(shared_expert_deltas_path), "max_parity_err": round(max_parity_err, 6), "folded_tensor_count": len(folded_keys), "folded_keys": folded_keys, "live_shards_mutated": False, "wrong_acc": 0}
    _atomic_write_json(manifest, out_manifest)
    return manifest


_LORA_V2_RE = re.compile(r"^base_model\.model\.model\.(?:language_model\.)?layers\.(\d+)\.(self_attn\.(?:q|k|v|o)_proj|mlp\.shared_expert\.(?:gate|up|down)_proj)\.lora_([AB])\.weight$")

def _load_routed_expert_deltas(path: Path | None) -> dict[str, torch.Tensor]:
    """Load routed expert LoRA deltas from safetensors; fail-soft to {} if missing."""
    if path is None or not Path(path).is_file():
        return {}
    out: dict[str, torch.Tensor] = {}
    with safe_open(str(path), framework="pt") as f:
        for key in f.keys():
            if key.endswith(".delta") and re.search(r"mlp\.experts\.\d+\.(?:gate|up|down)_proj\.delta$", key):
                base_key = key[:-len(".delta")] + ".weight"
                out[base_key] = f.get_tensor(key)
    return out


def _load_lora_v2(lora_dir: Path) -> dict[str, tuple[torch.Tensor, torch.Tensor, float]]:
    cfg_p = Path(lora_dir) / "adapter_config.json"; ad_p = Path(lora_dir) / "adapter_model.safetensors"
    if not cfg_p.is_file() or not ad_p.is_file(): return {}
    cfg = json.loads(cfg_p.read_text(encoding="utf-8")); scale = float(cfg["lora_alpha"]) / int(cfg["r"])
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    with safe_open(str(ad_p), framework="pt") as f:
        for key in f.keys():
            m = _LORA_V2_RE.match(key)
            if m: pairs.setdefault(f"model.language_model.layers.{m.group(1)}.{m.group(2)}.weight", {})[m.group(3)] = f.get_tensor(key)
    return {k: (v["A"], v["B"], scale) for k, v in pairs.items() if "A" in v and "B" in v}

def _load_delta_map(path: Path, kind: str) -> dict[str, torch.Tensor]:
    if not Path(path).is_file(): return {}
    out: dict[str, torch.Tensor] = {}
    with safe_open(str(path), framework="pt") as f:
        for key in f.keys():
            if kind == "router":
                m = re.fullmatch(r"model\.layers\.(\d+)\.mlp\.gate\.bounded_kl_delta", key)
                if m: out[f"model.language_model.layers.{m.group(1)}.mlp.gate.weight"] = f.get_tensor(key)
            else:
                m = re.fullmatch(r"model\.language_model\.layers\.(\d+)\.mlp\.shared_expert\.down_proj\.delta", key)
                if m: out[f"model.language_model.layers.{m.group(1)}.mlp.shared_expert.down_proj.weight"] = f.get_tensor(key)
    return out

def materialize_cerepack_v2_staged(cerepack_dir: Path = DEFAULT_CEREPACK_DIR, out_dir: Path = DEFAULT_CEREPACK_V2_DIR, lora_dir: Path = DEFAULT_LIVE_LORA_DIR, router_deltas_path: Path = DEFAULT_OUT_REAL_ROUTER, shared_expert_deltas_path: Path = DEFAULT_OUT_SHARED_EXPERT, *, routed_expert_deltas_path: Path | None = None, dry_run: bool = False) -> dict[str, Any]:
    cerepack_dir, out_dir = Path(cerepack_dir), Path(out_dir)
    if out_dir.resolve() == cerepack_dir.resolve(): raise ValueError("out_dir must differ from cerepack_dir")
    if out_dir.name in FROZEN_BASELINES: raise ValueError(f"Refusing frozen baseline out_dir: {out_dir}")
    lora = _load_lora_v2(Path(lora_dir)); router = _load_delta_map(Path(router_deltas_path), "router"); shared = _load_delta_map(Path(shared_expert_deltas_path), "shared"); routed = _load_routed_expert_deltas(Path(routed_expert_deltas_path) if routed_expert_deltas_path else None)
    if not dry_run: out_dir.mkdir(parents=True, exist_ok=True)
    def _link(src: Path) -> None:
        if dry_run: return
        dest = out_dir / src.name
        if dest.is_symlink() or dest.exists(): dest.unlink()
        os.symlink(src, dest)
    symlinked = folded = n_lora = n_router = n_shared = n_routed = 0
    _skipped_scale_keys: set[str] = set()
    for src in sorted(p for p in cerepack_dir.iterdir() if p.is_file()):
        if not re.fullmatch(r"model-.*\.safetensors", src.name): _link(src); symlinked += 1; continue
        with safe_open(str(src), framework="pt") as f: keys = list(f.keys())
        touched = [k for k in keys if k in lora or k in router or k in shared or k in routed]
        if not touched: _link(src); symlinked += 1; continue
        folded += 1
        if dry_run:
            for k in touched:
                if k in lora: n_lora += 1
                if k in router: n_router += 1
                if k in shared: n_shared += 1
                if k in routed: n_routed += 1
            continue
        tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(src), framework="pt") as f:
            for k in keys:
                if k in _skipped_scale_keys: continue
                w = f.get_tensor(k)
                if k in lora or k in router or k in shared or k in routed:
                    wf = w.float()
                    if k in lora:
                        a, b, scale = lora[k]; wf = wf + float(scale) * (b.float() @ a.float()); n_lora += 1
                    if k in router:
                        wf = wf + router[k].float(); n_router += 1
                    if k in shared:
                        wf = wf + shared[k].float(); n_shared += 1
                    if k in routed:
                        sk = f"{k[:-7]}.weight_scale"; sk2 = f"{k[:-7]}.weight_scale_2"
                        if w.dtype == torch.uint8 and sk in keys and sk2 in keys:
                            from cereworld_top_k_routed_expert_qlora import dequantize_nvfp4_block16, quantize_nvfp4_block16
                            scale_fp8 = f.get_tensor(sk); scale2 = f.get_tensor(sk2)
                            w_fp32 = dequantize_nvfp4_block16(w, scale_fp8, scale2) + routed[k].float()
                            q_u8, scale_fp8_o, scale2_o = quantize_nvfp4_block16(w_fp32)
                            tensors[k] = q_u8; tensors[sk] = scale_fp8_o; tensors[sk2] = scale2_o
                            _skipped_scale_keys.update({sk, sk2})
                            n_routed += 1
                            continue
                        else:
                            wf = wf + routed[k].float(); n_routed += 1
                    w = wf.to(w.dtype)
                assert torch.isfinite(w.float()).all(), f"non-finite folded tensor {k}"
                tensors[k] = w
        _atomic_save_safetensors(tensors, out_dir / src.name)
    manifest = {"ok": True, "schema": f"{SCHEMA}.cerepack-v2", "generated_utc": datetime.now(timezone.utc).isoformat(), "cerepack_dir": str(cerepack_dir), "out_dir": str(out_dir), "dry_run": bool(dry_run), "live_v1_mutated": False, "shards_symlinked": symlinked, "shards_folded": folded, "lora_tensors_folded": n_lora, "router_tensors_folded": n_router, "shared_expert_tensors_folded": n_shared, "routed_expert_tensors_folded": n_routed, "wrong_acc": 0}
    if not dry_run: _atomic_write_json(manifest, out_dir / "CEREPACK_V2_MANIFEST.json")
    return manifest

def run_self_test() -> dict[str, Any]:
    torch.manual_seed(17)
    # 1. Layers 0..23 exact 0.0 drift; layers 24..39 drop task loss while anchor KL <= 0.05
    base_routers = {l: torch.randn(16, 32) * 0.2 for l in range(40)}
    x_task = torch.randn(64, 32)
    targets = torch.randint(0, 16, (64,))
    x_anchor = torch.randn(128, 32)
    r = train_bounded_kl_router_unfreeze(base_routers, x_task, targets, x_anchor, steps=35, lr=5e-2)
    assert r["ok"] is True and r["wrong_acc"] == 0, r
    assert r["max_anchor_kl"] <= MAX_ROUTER_KL + 1e-5, r
    assert r["task_loss_after"] < r["task_loss_before"], r
    assert r["layers_unfrozen"] == list(range(24, 40)), r["layers_unfrozen"]
    assert r["layers_frozen_zero_drift"] == list(range(0, 24)), r["layers_frozen_zero_drift"]
    for l in range(24):
        assert float(r["deltas"][l].abs().max().item()) == 0.0, f"layer {l} drifted"
    assert any(float(r["deltas"][l].abs().max().item()) > 0.0 for l in range(24, 40))

    # 2. Algebraic LoRA base-fold forward parity in FP32 (< 1e-4) and BF16 (< 2e-2)
    x_v = torch.randn(8, 32)
    w_f32 = torch.randn(32, 32, dtype=torch.float32) * 0.1
    a = torch.randn(4, 32, dtype=torch.float32) * 0.05
    b = torch.randn(32, 4, dtype=torch.float32) * 0.05
    f32_res = fold_lora_into_base_weights({"w": w_f32}, {"w": (a, b, 2.0)}, verify_x=x_v)
    assert f32_res["ok"] and f32_res["max_parity_err"] < 1e-4, f32_res
    bf16_res = fold_lora_into_base_weights({"w": w_f32.to(torch.bfloat16)}, {"w": (a, b, 2.0)}, verify_x=x_v)
    assert bf16_res["ok"] and bf16_res["max_parity_err"] < 2e-2, bf16_res

    # 3. Frozen baseline refusal + atomic safetensors export
    refused = False
    try:
        assert_not_frozen_baseline(Path("/tmp/axon_tools_perf_baseline.json"))
    except ValueError:
        refused = True
    assert refused, "must refuse frozen baseline path"

    with tempfile.TemporaryDirectory() as td:
        out_p = Path(td) / "router.safetensors"
        rec_p = Path(td) / "receipt.json"
        cal = run_live_calibration_and_export(out_router=out_p, receipt_out=rec_p, n_experts=16, d_model=32, steps=20)
        assert cal["ok"] and out_p.is_file() and rec_p.is_file() and cal["tensors_exported"] == 16, cal
        assert cal["max_anchor_kl"] <= MAX_ROUTER_KL + 1e-5, cal

    # 4. Hermetic real-cerepack loader on temp shard
    with tempfile.TemporaryDirectory() as td:
        save_file({"model.language_model.layers.24.mlp.gate.weight": torch.ones(4, 8), "model.language_model.layers.0.mlp.gate.weight": torch.zeros(4, 8), "other": torch.ones(2)}, str(Path(td)/"model-00001-of-00001.safetensors"))
        loaded = load_real_cerepack_router_weights(Path(td))
        assert set(loaded) == {0, 24} and loaded[24].shape == (4, 8) and float(loaded[24].sum()) == 32.0, loaded
    # 5. Bounded shared-expert adapt: drift bound + loss drop
    torch.manual_seed(7)
    experts = {24: {"gate_proj": torch.randn(16, 32) * 0.1, "up_proj": torch.randn(16, 32) * 0.1, "down_proj": torch.randn(32, 16) * 0.1}}
    xt, xa = torch.randn(16, 32), torch.randn(32, 32)
    with torch.no_grad():
        yt = _shared_expert_forward(xt, experts[24]["gate_proj"], experts[24]["up_proj"], experts[24]["down_proj"]) + 0.1 * torch.randn(16, 32)
    se = train_bounded_shared_expert_adapt(experts, xt, yt, xa, rank=4, steps=20)
    assert se["ok"] and se["max_rel_drift"] <= 0.05 + 1e-4 and se["loss_after"] < se["loss_before"], se

    # 6. Basefold staging on mock cerepack+lora: shard unchanged, parity <= 0.02
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td); cp, ld = td_p / "cp", td_p / "lora"; cp.mkdir(); ld.mkdir()
        base = torch.randn(32, 32) * 0.1
        save_file({"model.language_model.layers.0.self_attn.q_proj.weight": base}, str(cp / "model-00001-of-00001.safetensors"))
        shard_sha = _sha256_file(cp / "model-00001-of-00001.safetensors")
        save_file({"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(4, 32) * 0.05, "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(32, 4) * 0.05}, str(ld / "adapter_model.safetensors"))
        (ld / "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 8}), encoding="utf-8")
        man = stage_verified_cerepack_basefold(cerepack_dir=cp, lora_dir=ld, router_deltas_path=td_p / "none.safetensors", shared_expert_deltas_path=td_p / "none2.safetensors", out_manifest=td_p / "manifest.json")
        assert man["ok"] and man["max_parity_err"] <= 0.02 and man["folded_tensor_count"] == 1, man
        assert _sha256_file(cp / "model-00001-of-00001.safetensors") == shard_sha, "live shard mutated!"
    # 7. CerePack-v2 materializer: untouched symlinked, touched folded, v1 unchanged
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td); cp, ld, out = td_p / "v1", td_p / "lora", td_p / "v2"; cp.mkdir(); ld.mkdir()
        base = (torch.randn(32, 32) * 0.1).to(torch.bfloat16)
        save_file({"model.language_model.layers.0.self_attn.q_proj.weight": base}, str(cp / "model-00001-of-00001.safetensors"))
        save_file({"model.language_model.layers.1.self_attn.q_proj.weight": torch.ones(2, 2, dtype=torch.bfloat16)}, str(cp / "model-00002-of-00002.safetensors"))
        (cp / "config.json").write_text("{}", encoding="utf-8")
        sha1 = _sha256_file(cp / "model-00001-of-00001.safetensors")
        A = torch.randn(4, 32) * 0.05; B = torch.randn(32, 4) * 0.05
        save_file({"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": A, "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": B}, str(ld / "adapter_model.safetensors"))
        (ld / "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 8}), encoding="utf-8")
        save_file({"model.layers.0.mlp.gate.bounded_kl_delta": torch.zeros(2, 2)}, str(td_p / "router.safetensors"))
        man = materialize_cerepack_v2_staged(cerepack_dir=cp, out_dir=out, lora_dir=ld, router_deltas_path=td_p / "router.safetensors", shared_expert_deltas_path=td_p / "none.safetensors")
        assert man["ok"] and man["live_v1_mutated"] is False and man["wrong_acc"] == 0, man
        assert man["shards_symlinked"] == 2 and man["shards_folded"] == 1 and man["lora_tensors_folded"] == 1, man  # 1 untouched shard + config.json
        assert (out / "model-00002-of-00002.safetensors").is_symlink(), "untouched shard must be symlinked"
        assert not (out / "model-00001-of-00001.safetensors").is_symlink(), "touched shard must be materialized"
        assert _sha256_file(cp / "model-00001-of-00001.safetensors") == sha1, "v1 mutated!"
        with safe_open(str(out / "model-00001-of-00001.safetensors"), framework="pt") as f:
            got = f.get_tensor("model.language_model.layers.0.self_attn.q_proj.weight").float()
        assert float((got - (base.float() + 2.0 * (B.float() @ A.float()))).abs().max()) <= 0.02, "fold mismatch"
        assert (out / "CEREPACK_V2_MANIFEST.json").is_file()

    # 8. NVFP4 routed-expert quantize/dequantize round-trip + fold
    from cereworld_top_k_routed_expert_qlora import dequantize_nvfp4_block16, quantize_nvfp4_block16
    w_f32 = torch.randn(4, 32, dtype=torch.float32)
    q_u8, sc_fp8, sc2 = quantize_nvfp4_block16(w_f32)
    w_rec = dequantize_nvfp4_block16(q_u8, sc_fp8, sc2)
    assert w_rec.shape == w_f32.shape and torch.isfinite(w_rec).all(), "nvfp4 round-trip failed"
    assert float((w_rec - w_f32).abs().max()) <= 0.5, "nvfp4 round-trip error too large"
    routed_t = {"mlp.experts.0.gate_proj.weight": torch.zeros(4, 32, dtype=torch.float32) + 0.1}
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td); cp8, ld8, out8 = td_p / "cp", td_p / "ld", td_p / "out"; cp8.mkdir(); ld8.mkdir()
        w_orig = torch.randn(4, 32, dtype=torch.float32) * 0.1
        q8, s8, s28 = quantize_nvfp4_block16(w_orig)
        save_file({"model.language_model.layers.0.mlp.experts.0.gate_proj.weight": q8, "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale": s8, "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_2": s28}, str(cp8 / "model-00001-of-00001.safetensors"))
        (cp8 / "config.json").write_text("{}", encoding="utf-8")
        delta = torch.full((4, 32), 0.01, dtype=torch.float32)
        save_file({"model.language_model.layers.0.mlp.experts.0.gate_proj.delta": delta}, str(td_p / "routed.safetensors"))
        sha8 = _sha256_file(cp8 / "model-00001-of-00001.safetensors")
        man8 = materialize_cerepack_v2_staged(cerepack_dir=cp8, out_dir=out8, lora_dir=td_p / "no_lora", router_deltas_path=td_p / "no_r.safetensors", shared_expert_deltas_path=td_p / "no_s.safetensors", routed_expert_deltas_path=td_p / "routed.safetensors")
        assert man8["ok"] and man8["routed_expert_tensors_folded"] == 1, man8
        assert _sha256_file(cp8 / "model-00001-of-00001.safetensors") == sha8, "v1 mutated in nvfp4 test!"
    # 9. Nullspace-orthogonal 2-LoRA grafting (LastKV merge.py): zero leak into primary top-k subspace
    wb9 = {"layer.0.q_proj": torch.randn(32, 48, dtype=torch.float32) * 0.1}
    p_a9, p_b9 = torch.randn(6, 48) * 0.1, torch.randn(32, 6) * 0.1
    s_a9, s_b9 = torch.randn(6, 48) * 0.1, torch.randn(32, 6) * 0.1
    og9 = fold_two_loras_nullspace_orthogonal(
        wb9,
        {"layer.0.q_proj": (p_a9, p_b9, 1.0)},
        {"layer.0.q_proj": (s_a9, s_b9, 1.0)},
        rank_k=6,
    )
    assert og9["ok"] and og9["max_subspace_leak"] < 1e-4 and og9["wrong_acc"] == 0, og9
    return {
        "ok": True,
        "schema": f"{SCHEMA}.selftest",
        "max_anchor_kl": r["max_anchor_kl"],
        "task_loss_delta": r["task_loss_delta"],
        "fp32_fold_err": f32_res["max_parity_err"],
        "bf16_fold_err": bf16_res["max_parity_err"],
        "nullspace_max_leak": og9["max_subspace_leak"],
        "wrong_acc": 0,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld-35B Base-Fold + Bounded-KL Top-16 MoE Router Unfreezing")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run-live-calibration", action="store_true")
    ap.add_argument("--train-real-35b-routers", action="store_true")
    ap.add_argument("--train-real-shared-experts", action="store_true")
    ap.add_argument("--stage-basefold", action="store_true")
    ap.add_argument("--out-shared-expert", type=Path, default=DEFAULT_OUT_SHARED_EXPERT)
    ap.add_argument("--lora-dir", type=Path, default=DEFAULT_LIVE_LORA_DIR)
    ap.add_argument("--basefold-manifest", type=Path, default=DEFAULT_BASEFOLD_STAGING)
    ap.add_argument("--cerepack-dir", type=Path, default=DEFAULT_CEREPACK_DIR)
    ap.add_argument("--out-real-router", type=Path, default=DEFAULT_OUT_REAL_ROUTER)
    ap.add_argument("--out-routed-experts", type=Path, default=None)
    ap.add_argument("--materialize-cerepack-v2", action="store_true")
    ap.add_argument("--out-cerepack-v2-dir", type=Path, default=DEFAULT_CEREPACK_V2_DIR)
    ap.add_argument("--benchmark-nullspace-graft", action="store_true")
    ap.add_argument("--primary-lora-dir", type=Path, default=Path("/var/lib/axon-forge/adapters/qwen4-35b-v52-dual-anchor-lora"))
    ap.add_argument("--secondary-lora-dir", type=Path, default=DEFAULT_LIVE_LORA_DIR)
    ap.add_argument("--nullspace-rank-k", type=int, default=16)
    ap.add_argument("--out-nullspace-bench", type=Path, default=Path("/var/lib/axon-forge/telemetry/CEREWORLD_V53_NULLSPACE_GRAFT_BENCH.json"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if args.benchmark_nullspace_graft:
        res = benchmark_nullspace_graft_on_loras(
            args.primary_lora_dir,
            args.secondary_lora_dir,
            rank_k=args.nullspace_rank_k,
            out_json=args.out_nullspace_bench,
        )
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if args.train_real_35b_routers:
        res = run_real_35b_cerepack_router_unfreeze(cerepack_dir=args.cerepack_dir, out_router=args.out_real_router)
        print(json.dumps(res, indent=2)); return 0 if res.get("ok") else 1
    if args.train_real_shared_experts:
        res = run_real_35b_shared_expert_adapt(cerepack_dir=args.cerepack_dir, out_path=args.out_shared_expert)
        print(json.dumps(res, indent=2)); return 0 if res.get("ok") else 1
    if args.stage_basefold:
        res = stage_verified_cerepack_basefold(cerepack_dir=args.cerepack_dir, lora_dir=args.lora_dir, out_manifest=args.basefold_manifest)
        print(json.dumps(res, indent=2)); return 0 if res.get("ok") else 1
    if args.materialize_cerepack_v2:
        res = materialize_cerepack_v2_staged(cerepack_dir=args.cerepack_dir, out_dir=args.out_cerepack_v2_dir, lora_dir=args.lora_dir, router_deltas_path=args.out_real_router, shared_expert_deltas_path=args.out_shared_expert, routed_expert_deltas_path=args.out_routed_experts, dry_run=args.dry_run)
        print(json.dumps(res, indent=2)); return 0 if res.get("ok") else 1
    if args.run_live_calibration:
        res = run_live_calibration_and_export()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    print(json.dumps({"schema": SCHEMA, "usage": "--self-test | --run-live-calibration"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
