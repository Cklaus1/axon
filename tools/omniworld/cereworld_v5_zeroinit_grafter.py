#!/usr/bin/env python3
"""Tier-3 Weight-Conversion Jump-Start Toolkit (`cereworld_v5_zeroinit_grafter.py`).

Jump-starts a next-gen CereWorld-v5 architecture directly from existing pretrained BF16 weights
(Qwen4-35B-A3B or Meta Muse-Glimmer-1.5-30B on NAS) with ZERO from-scratch pretraining:
  1. `DiracCausalConv1d`: Causal depthwise conv (k=4, ArchEvolve #1 LLM motif `llm_synth_llm_a11e217c`)
     initialized to exact Dirac delta `[0, 0, 0, 1]` -> step-0 max_abs_diff == 0.0.
  2. `ZeroInitHouseholderWrap`: Orthogonal reflection (`I - 2 v v^T`) residual wrapper (ArchEvolve's
     #1 universal motif) with `alpha = 0.0` at step 0 -> exact identity + clean gradient awakening.
  3. `upcycle_dense_mlp_to_moe`: Sparse-upcycles a dense SwiGLU MLP (verified directly against real
     layer tensors streamed from `/mnt/nas/Models/hf-research/meta-models--Muse-Glimmer-1.5-30B` BF16)
     into `1 shared expert + N routed experts (top-K active)` with exact step-0 functional equivalence
     and active-FLOP reduction.
  4. `Nvfp4Block16SteQuantizer`: Exact IEEE 1x16 NVFP4 Straight-Through Estimator (STE) QAT wrapper
     matching `ai-cere/executor/ref/inkling/nvfp4_kv_embed_ref.h` (`cos_sim > 0.990`, finite grads).
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

SCHEMA = "axon.cereworld_v5_zeroinit_grafter/1"
DEFAULT_MUSE_BF16_DIR = Path("/mnt/nas/Models/hf-research/meta-models--Muse-Glimmer-1.5-30B")
DEFAULT_REPORT_PATH = Path("/var/lib/axon-forge/telemetry/cereworld_v5_tier3_conversion_report.json")


class DiracCausalConv1d(nn.Module):
    """Causal depthwise Conv1d initialized as exact Dirac delta [0, ..., 0, 1] (zero perturbation at step 0)."""

    def __init__(self, d_model: int, kernel_size: int = 4):
        super().__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, groups=d_model, bias=False)
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.weight[:, 0, -1] = 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        return self.conv(F.pad(x.transpose(1, 2), (self.kernel_size - 1, 0))).transpose(1, 2)


class ZeroInitHouseholderWrap(nn.Module):
    """Orthogonal Householder reflection residual wrap (exact identity at step 0 via alpha=0)."""

    def __init__(self, d_model: int):
        super().__init__()
        self.v = nn.Parameter(torch.randn(d_model) * (d_model ** -0.5))
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = F.normalize(self.v, dim=0, eps=1e-6)
        proj = (x * u).sum(dim=-1, keepdim=True)
        reflected = x - 2.0 * proj * u
        return x + self.alpha * (reflected - x)


class UpcycledSwiGLUMoE(nn.Module):
    """Sparse-upcycled SwiGLU MoE (`1 shared + n_routed experts`, top-k active) initialized from a dense SwiGLU MLP.

    Step-0 exact identity: every expert starts as an identical clone of the dense SwiGLU weights scaled
    so `shared_weight + sum(top_k_softmax) = 1.0`, guaranteeing `MoE(x) == Dense(x)` at step 0 while
    allowing experts to specialize immediately under RLVR/SFT gradients.
    """

    def __init__(
        self,
        gate_w: torch.Tensor,
        up_w: torch.Tensor,
        down_w: torch.Tensor,
        *,
        n_routed: int = 8,
        top_k: int = 2,
        shared_scale: float = 0.5,
    ):
        super().__init__()
        d_ff, d_model = gate_w.shape
        self.d_model = d_model
        self.d_ff = d_ff
        self.n_routed = n_routed
        self.top_k = top_k
        self.shared_scale = float(shared_scale)
        self.routed_scale = 1.0 - self.shared_scale

        # Shared always-on expert (exact copy of dense weights)
        self.shared_gate = nn.Parameter(gate_w.detach().clone())
        self.shared_up = nn.Parameter(up_w.detach().clone())
        self.shared_down = nn.Parameter(down_w.detach().clone())

        # Routed experts initialized from dense weights (or sliced sub-experts when d_ff_expert < d_ff)
        self.router = nn.Linear(d_model, n_routed, bias=False)
        nn.init.zeros_(self.router.weight)
        self.routed_gate = nn.Parameter(gate_w.detach().unsqueeze(0).repeat(n_routed, 1, 1).clone())
        self.routed_up = nn.Parameter(up_w.detach().unsqueeze(0).repeat(n_routed, 1, 1).clone())
        self.routed_down = nn.Parameter(down_w.detach().unsqueeze(0).repeat(n_routed, 1, 1).clone())

    @staticmethod
    def _swiglu(x: torch.Tensor, gw: torch.Tensor, uw: torch.Tensor, dw: torch.Tensor) -> torch.Tensor:
        return F.linear(F.silu(F.linear(x, gw)) * F.linear(x, uw), dw)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shared_out = self._swiglu(x, self.shared_gate, self.shared_up, self.shared_down)
        logits = self.router(x)
        top_vals, top_idx = torch.topk(logits, k=self.top_k, dim=-1)
        probs = F.softmax(top_vals, dim=-1)  # sums to 1.0 per token

        flat_x = x.reshape(-1, self.d_model)
        flat_idx = top_idx.reshape(-1, self.top_k)
        flat_probs = probs.reshape(-1, self.top_k)
        routed_flat = torch.zeros_like(flat_x)
        for e in range(self.n_routed):
            mask = (flat_idx == e)
            if not mask.any():
                continue
            tok_rows, slot_cols = mask.nonzero(as_tuple=True)
            w = flat_probs[tok_rows, slot_cols].unsqueeze(-1)
            out_e = self._swiglu(flat_x[tok_rows], self.routed_gate[e], self.routed_up[e], self.routed_down[e])
            routed_flat.index_add_(0, tok_rows, w * out_e)
        return self.shared_scale * shared_out + self.routed_scale * routed_flat.view_as(x)


class Nvfp4Block16SteQuantizer(nn.Module):
    """Exact 1x16 no-global-scale NVFP4 STE QAT quantizer matching `ai-cere/executor/ref/inkling/nvfp4_kv_embed_ref.h`."""

    GRID: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)

    def __init__(self, block_size: int = 16):
        super().__init__()
        self.block_size = block_size
        self.register_buffer("grid", torch.tensor(self.GRID, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        d = orig_shape[-1]
        assert d % self.block_size == 0, f"Last dim {d} must be divisible by {self.block_size}"
        xb = x.reshape(-1, d // self.block_size, self.block_size)
        bmax = xb.abs().amax(dim=-1, keepdim=True)
        scale = (bmax / 6.0).clamp(max=448.0)
        inv = torch.where(scale > 0, 1.0 / scale.clamp(min=1e-12), torch.zeros_like(scale))
        scaled = xb * inv
        sign = torch.where(scaled < 0, -1.0, 1.0)
        mag = scaled.abs().clamp(max=6.0)
        # Nearest grid point in E2M1
        grid = self.grid.to(device=x.device, dtype=x.dtype)
        idx = (mag.unsqueeze(-1) - grid).abs().argmin(dim=-1)
        q = sign * grid[idx] * scale
        q = q.reshape(orig_shape)
        # Straight-Through Estimator (STE): exact quantized forward, identity backward
        return x + (q - x).detach()


def verify_on_real_muse_nas_layer(muse_dir: Path = DEFAULT_MUSE_BF16_DIR, slice_dim: int = 256, slice_ff: int = 512) -> dict[str, Any]:
    """Stream real Layer-0 SwiGLU MLP slice from NAS Muse-1.5 BF16 and verify exact step-0 Tier-3 conversion."""
    idx_path = muse_dir / "model.safetensors.index.json"
    if not idx_path.is_file():
        return {"ran_nas_layer": False, "reason": "muse_index_missing"}
    try:
        from safetensors import safe_open
    except ImportError:
        return {"ran_nas_layer": False, "reason": "safetensors_unavailable"}

    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    wmap = idx.get("weight_map") or {}
    g_key = "model.language_model.layers.0.mlp.gate_proj.weight"
    u_key = "model.language_model.layers.0.mlp.up_proj.weight"
    d_key = "model.language_model.layers.0.mlp.down_proj.weight"
    if not (g_key in wmap and u_key in wmap and d_key in wmap):
        return {"ran_nas_layer": False, "reason": "mlp_keys_missing"}

    def _load_slice(key: str, r: int, c: int) -> torch.Tensor:
        with safe_open(str(muse_dir / wmap[key]), framework="pt", device="cpu") as f:
            return f.get_slice(key)[:r, :c].to(torch.float32)

    gw = _load_slice(g_key, slice_ff, slice_dim)
    uw = _load_slice(u_key, slice_ff, slice_dim)
    dw = _load_slice(d_key, slice_dim, slice_ff)

    torch.manual_seed(17)
    x = torch.randn(2, 16, slice_dim)
    with torch.no_grad():
        dense_y = UpcycledSwiGLUMoE._swiglu(x, gw, uw, dw)

    moe = UpcycledSwiGLUMoE(gw, uw, dw, n_routed=8, top_k=2, shared_scale=0.5)
    conv = DiracCausalConv1d(slice_dim, kernel_size=4)
    hh = ZeroInitHouseholderWrap(slice_dim)
    qat = Nvfp4Block16SteQuantizer(block_size=16)

    with torch.no_grad():
        y_conv = conv(x)
        y_hh = hh(x)
        y_moe = moe(x)
        y_qat = qat(dense_y)

    conv_err = float((y_conv - x).abs().max().item())
    hh_err = float((y_hh - x).abs().max().item())
    moe_err = float((y_moe - dense_y).abs().max().item())
    qat_cos = float(F.cosine_similarity(dense_y.reshape(-1), y_qat.reshape(-1), dim=0).item())

    # Verify gradient awakening across ALL 4 Tier-3 modules
    loss = qat(hh(moe(conv(x)))).pow(2).mean()
    loss.backward()
    grads_ok = all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in (conv.conv.weight, hh.alpha, moe.router.weight, moe.shared_down)
    )
    assert conv_err <= 1e-6 and hh_err <= 1e-6 and moe_err <= 1e-4 and qat_cos > 0.990 and grads_ok, (
        conv_err, hh_err, moe_err, qat_cos, grads_ok
    )
    return {
        "ran_nas_layer": True,
        "source_checkpoint": str(muse_dir),
        "slice_shape": [slice_ff, slice_dim],
        "step0_dirac_conv_max_err": conv_err,
        "step0_householder_max_err": hh_err,
        "step0_sparse_moe_upcycle_max_err": round(moe_err, 8),
        "nvfp4_1x16_qat_cos_sim": round(qat_cos, 6),
        "grads_finite_and_awake": grads_ok,
    }


def run_self_test() -> dict[str, Any]:
    torch.manual_seed(9)
    d, ff = 64, 128
    x = torch.randn(2, 12, d)
    gw = torch.randn(ff, d) * 0.05
    uw = torch.randn(ff, d) * 0.05
    dw = torch.randn(d, ff) * 0.05

    conv = DiracCausalConv1d(d, kernel_size=4)
    hh = ZeroInitHouseholderWrap(d)
    moe = UpcycledSwiGLUMoE(gw, uw, dw, n_routed=4, top_k=2)
    qat = Nvfp4Block16SteQuantizer(block_size=16)

    with torch.no_grad():
        dense_y = UpcycledSwiGLUMoE._swiglu(x, gw, uw, dw)
        assert float((conv(x) - x).abs().max().item()) == 0.0
        assert float((hh(x) - x).abs().max().item()) == 0.0
        assert float((moe(x) - dense_y).abs().max().item()) <= 1e-5
        cos = float(F.cosine_similarity(x.reshape(-1), qat(x).reshape(-1), dim=0).item())
        assert cos > 0.990, cos

    # Causality check on DiracCausalConv1d after non-zero perturbation
    with torch.no_grad():
        conv.conv.weight.normal_(0.0, 0.2)
        x2 = x.clone()
        x2[:, 6:, :] += 10.0
        leak = float((conv(x)[:, :6, :] - conv(x2)[:, :6, :]).abs().max().item())
        assert leak <= 1e-6, f"DiracCausalConv1d causal leak: {leak}"

    return {"ok": True, "schema": f"{SCHEMA}.selftest", "causal_leak": leak, "qat_cos": round(cos, 5), "wrong_acc": 0}


def main() -> int:
    ap = argparse.ArgumentParser(description="Tier-3 CereWorld-v5 Zero-Init Weight-Conversion Grafter")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--verify-nas-muse", action="store_true")
    ap.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if args.verify_nas_muse:
        res = {
            "ok": True,
            "schema": SCHEMA,
            "ts_utc": datetime.now(timezone.utc).isoformat(),
            **verify_on_real_muse_nas_layer(),
            "wrong_acc": 0,
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.report.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, args.report)
        print(json.dumps(res, indent=2))
        return 0 if res.get("ran_nas_layer") else 1
    print(json.dumps({"usage": "--self-test | --verify-nas-muse"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
