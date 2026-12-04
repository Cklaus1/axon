#!/usr/bin/env python3
"""Axon Looped-Qwen3.8-Coder-v4 Trainer (Pillars 1–4).

Warm-starts cleanly from `ckpt_coder_v3.safetensors` / `ckpt_coder_v2.safetensors` /
`ckpt_final.safetensors` (or synthetic init for CPU tests) and trains all 4 neural v4
components while keeping the 125B+51B base model weights 100% frozen:

  - Pillar 1 — Token-Level 4-Gear `HaltingGate4Gear` (`halting_gate.{w1, b1, w2, b2}`):
      Supervised by exact per-token oracle `Δ_loop(t) = NLL_T1(t) - NLL_T2(t)` with
      calibrated 4-tier halting cutpoints (`T_t in {1, 2, 3, 4}`) targeting ~70–75%
      boilerplate exit at `T=1` while routing hard branching/invariant tokens to `T=3/4`.

  - Pillar 2 — Cross-Pass Diverse MoE Router (`router_bias.pass_{1,2,3}` `[core_len, 512]`
      FP32 + optional `core_steps.*.layer.mlp.gate` LoRA refinement):
      Optimizes task objective + explicit Cross-Pass Expert-Diversity Loss
      (`L_div = λ_div * mean_cosine_sim(p0, pk) + λ_jaccard * soft_top6_jaccard(p0, pk)`)
      with a bounded KL anchor so pass 1/2/3 activate complementary experts
      (6 -> 12–18 effective unique experts) without destabilizing logits.

  - Pillar 3 — Dual-Scale Hierarchical Loop Metadata & `AttnRes`
      (`attnres_depth.inner_{1..3}`, `attnres_depth.outer_1`, `attnres_depth.final`):
      Supports both `single` (`[16..32)`) and `hierarchical` (`inner=[20..28)`,
      `outer=[12..36)`) metadata serialization in `ckpt_coder_v4.json` + exact `AttnRes`
      tensor naming matching CERE `LoopAdapter` v4.

  - Pillar 4 — RLCD-Calibrated In-Loop Latent Value/Critic Head
      (`value_head.{w1, b1, w2, b2}`, `2560 -> 256 -> SiLU -> 1`):
      Trained on verified pass/fail coding trajectories + CompileBench + `axon-superopt`
      counterexamples, then RLCD temperature+bias calibrated (`temperature`, `bias` folded
      cleanly into `w2, b2` for zero runtime overhead) to achieve low Brier & `ECE < 0.05`,
      plus an exact `select_best_loopcd_candidate(h_final, h_prev, value_head, omegas=...)`
      simulator matching CERE's `critic_search_select`.

Exports drop-in `/root/models/edits/looped-qwen38-coder-v4/ckpt_coder_v4.safetensors` + `.json`.
Supports pure CPU execution (`--device cpu` / `CUDA_VISIBLE_DEVICES=""`).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from train_looped_coder_v3 import (  # noqa: E402
    AttnResDepthStage,
    BASE_MODEL_DIR,
    FrozenFinalHead,
    HC,
    HC_DIM,
    HIDDEN,
    PASS_SLOTS,
    RMS_EPS,
    V1_CKPT_PATH,
    V1_META_PATH,
    V2_CKPT_PATH,
    V2_META_PATH,
    WorkspaceAndMixerGateDelta,
)

V3_CKPT_PATH = Path("/root/models/edits/looped-qwen38-coder-v3/ckpt_coder_v3.safetensors")
V3_META_PATH = Path("/root/models/edits/looped-qwen38-coder-v3/ckpt_coder_v3.json")
DEFAULT_OUT_DIR = Path("/root/models/edits/looped-qwen38-coder-v4")

DEFAULT_CORE_LEN = 16
DEFAULT_NUM_EXPERTS = 512
DEFAULT_TOP_K = 6
DEFAULT_CRITIC_HIDDEN = 256
DEFAULT_HALT_HIDDEN = 128

HIERARCHICAL_INNER_START = 20
HIERARCHICAL_INNER_END = 28
HIERARCHICAL_OUTER_START = 12
HIERARCHICAL_OUTER_END = 36
SINGLE_CORE_START = 16
SINGLE_CORE_END = 32


# ===========================================================================
# Pillar 1 — Token-Level 4-Gear HaltingGate
# ===========================================================================


class HaltingGate4Gear(nn.Module):
    """Token-level 4-gear ordinal HaltingGate matching CERE `halting_probe_kernel`.

    Retains exact CERE tensor naming and shapes:
      - `halting_gate.w1`: `[128, hidden]` (`[128, 2560]`) FP32
      - `halting_gate.b1`: `[128]` FP32
      - `halting_gate.w2`: `[128]` FP32
      - `halting_gate.b2`: `[1]` FP32

    Predicts a calibrated scalar per-token loop-value score `s_t` and monotonic cutpoints
    `tau_12 < tau_23 < tau_34` mapping each token `t` to `T_t in {1, 2, 3, 4}`:
      - `s_t < tau_12`            -> `T_t = 1` (boilerplate fast exit)
      - `tau_12 <= s_t < tau_23`  -> `T_t = 2` (standard refinement)
      - `tau_23 <= s_t < tau_34`  -> `T_t = 3` (hard branching / invariants)
      - `s_t >= tau_34`           -> `T_t = 4` (frontier verification + LoopCD)
    """

    def __init__(
        self,
        hc: int = HC,
        hidden: int = HIDDEN,
        mlp_hidden: int = DEFAULT_HALT_HIDDEN,
    ) -> None:
        super().__init__()
        self.hc = int(hc)
        self.hidden = int(hidden)
        self.mlp_hidden = int(mlp_hidden)
        self.w1 = nn.Parameter(
            torch.randn(self.mlp_hidden, self.hidden, dtype=torch.float32) * (1.0 / math.sqrt(self.hidden))
        )
        self.b1 = nn.Parameter(torch.zeros(self.mlp_hidden, dtype=torch.float32))
        self.w2 = nn.Parameter(torch.zeros(self.mlp_hidden, dtype=torch.float32))
        self.b2 = nn.Parameter(torch.zeros(1, dtype=torch.float32))

        # Monotonic 4-tier ordinal cutpoints: tau_12 < tau_23 < tau_34
        self.tau_12 = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        self.log_gap_23 = nn.Parameter(torch.tensor(0.40, dtype=torch.float32))
        self.log_gap_34 = nn.Parameter(torch.tensor(0.40, dtype=torch.float32))

    def _to_hidden(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        if xf.ndim == 1:
            xf = xf.unsqueeze(0)
        if xf.ndim == 3 and xf.shape[1] == self.hc and xf.shape[2] == self.hidden:
            return xf.mean(dim=1)
        if xf.shape[-1] == self.hc * self.hidden:
            return xf.view(-1, self.hc, self.hidden).mean(dim=1)
        if xf.shape[-1] == self.hidden:
            return xf.view(-1, self.hidden)
        raise ValueError(
            f"Expected input trailing dim {self.hc * self.hidden} or {self.hidden}, got {tuple(x.shape)}"
        )

    def score(self, x: torch.Tensor) -> torch.Tensor:
        """Per-token scalar loop-value score `s_t` of shape `[N_tokens]`."""
        x_mean = self._to_hidden(x)
        h = F.silu(F.linear(x_mean, self.w1, self.b1))
        return F.linear(h, self.w2.unsqueeze(0), self.b2).squeeze(-1)

    def thresholds(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        t12 = self.tau_12
        t23 = t12 + F.softplus(self.log_gap_23) + 0.05
        t34 = t23 + F.softplus(self.log_gap_34) + 0.05
        return t12, t23, t34

    @torch.no_grad()
    def set_thresholds(self, tau_12: float, tau_23: float, tau_34: float) -> None:
        """Set calibrated monotonic cutpoints `(tau_12 < tau_23 < tau_34)` exactly."""
        g23 = max(1e-4, float(tau_23) - float(tau_12) - 0.05)
        g34 = max(1e-4, float(tau_34) - float(tau_23) - 0.05)

        def _inv_softplus(v: float) -> float:
            if v > 20.0:
                return v
            return math.log(math.expm1(max(v, 1e-6)))

        self.tau_12.fill_(float(tau_12))
        self.log_gap_23.fill_(_inv_softplus(g23))
        self.log_gap_34.fill_(_inv_softplus(g34))

    def ordinal_logits(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(logit_ge_T2, logit_ge_T3, logit_ge_T4)` for cumulative-link ordinal BCE."""
        s = self.score(x)
        t12, t23, t34 = self.thresholds()
        return s - t12, s - t23, s - t34

    def predict_passes(self, x: torch.Tensor) -> torch.Tensor:
        """Predict per-token loop count `T_t in {1, 2, 3, 4}`."""
        s = self.score(x)
        t12, t23, t34 = self.thresholds()
        return 1 + (s >= t12).long() + (s >= t23).long() + (s >= t34).long()

    def warm_start_from_dict(self, tensors: dict[str, torch.Tensor]) -> bool:
        keys = ("halting_gate.w1", "halting_gate.b1", "halting_gate.w2", "halting_gate.b2")
        if all(k in tensors for k in keys) and tensors["halting_gate.w1"].shape == self.w1.shape:
            with torch.no_grad():
                self.w1.copy_(tensors["halting_gate.w1"].float())
                self.b1.copy_(tensors["halting_gate.b1"].float())
                # CERE `halting_probe` uses halt-probability convention (`p_halt = sigmoid(w2·h + b2) >= 0.5 => HALT`),
                # whereas `HaltingGate4Gear.score` models loop-difficulty `s_t` (higher => MORE passes). Negate on load.
                self.w2.copy_(-tensors["halting_gate.w2"].float().view(-1))
                self.b2.copy_(-tensors["halting_gate.b2"].float().view(1))
            return True
        return False

    def export_flat_dict(self) -> dict[str, torch.Tensor]:
        # Export in exact CERE `halting_probe` halt-logit convention:
        #   halt_logit = tau_12 - s_t = (-w2) · SiLU(w1 · x + b1) + (tau_12 - b2)
        # so `sigmoid(halt_logit) >= 0.5  <=>  s_t <= tau_12` (easy/boilerplate tokens halt at T=1;
        # hard tokens `s_t > tau_12` continue to T>=2).
        t12 = self.tau_12.detach()
        return {
            "halting_gate.w1": self.w1.detach().cpu().contiguous().to(torch.float32),
            "halting_gate.b1": self.b1.detach().cpu().contiguous().to(torch.float32),
            "halting_gate.w2": (-self.w2.detach()).cpu().contiguous().to(torch.float32),
            "halting_gate.b2": (t12 - self.b2.detach()).view(1).cpu().contiguous().to(torch.float32),
        }


def compute_token_oracle_tiers(
    delta_loop: torch.Tensor,
    *,
    target_t1_rate: float = 0.72,
    t2_share: float = 0.14,
    t3_share: float = 0.09,
    explicit_tiers: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Derive per-token 4-tier oracle targets `T_t in {1, 2, 3, 4}` from `Δ_loop(t) = NLL_T1(t) - NLL_T2(t)`.

    Targets `~70-75%` boilerplate exit at `T=1`, `~14%` standard refinement at `T=2`,
    and the top `~14%` hardest branching/invariant tokens at `T=3/4`.
    """
    if explicit_tiers is not None:
        tiers = explicit_tiers.long().clamp(1, 4)
        return tiers, {
            "source": 1.0,
            "t1_rate": float((tiers == 1).float().mean().item()),
            "t34_rate": float((tiers >= 3).float().mean().item()),
        }

    d = delta_loop.detach().float().view(-1)
    q1 = float(torch.quantile(d, max(0.50, min(0.85, target_t1_rate))).item())
    q2 = float(torch.quantile(d, max(0.65, min(0.94, target_t1_rate + t2_share))).item())
    q3 = float(torch.quantile(d, max(0.80, min(0.99, target_t1_rate + t2_share + t3_share))).item())
    # Ensure strictly monotonic cutpoints even on discrete/tied deltas
    if q2 <= q1:
        q2 = q1 + 1e-4
    if q3 <= q2:
        q3 = q2 + 1e-4
    tiers = 1 + (d >= q1).long() + (d >= q2).long() + (d >= q3).long()
    return tiers, {"q1": q1, "q2": q2, "q3": q3}


@torch.no_grad()
def calibrate_4gear_cutpoints(
    hgate: HaltingGate4Gear,
    x_val: torch.Tensor,
    tiers_val: torch.Tensor,
    *,
    target_t1_rate: float = 0.72,
    t2_share: float = 0.14,
    t3_share: float = 0.09,
) -> dict[str, Any]:
    """Calibrate `(tau_12, tau_23, tau_34)` on validation scores to hit target T=1 boilerplate exit rate
    while maximizing hard-token `T=3/4` recall.
    """
    hgate.eval()
    scores = hgate.score(x_val).detach().cpu().float()
    tiers = tiers_val.detach().cpu().long().view(-1)
    if scores.numel() < 4:
        t12, t23, t34 = hgate.thresholds()
        return {
            "tau_1_to_2": float(t12.item()),
            "tau_2_to_3": float(t23.item()),
            "tau_3_to_4": float(t34.item()),
            "t1_exit_rate": 0.0,
            "hard_token_t34_recall": 0.0,
            "val_acc_4gear": 0.0,
            "expected_avg_passes": 1.0,
            "tier_dist_val": {"T1": 0, "T2": 0, "T3": 0, "T4": 0},
        }

    # Blend empirical class boundary with target quantile so boilerplate exits at T=1 (~70-75%)
    # and hard tokens (tier >= 3) are cleanly separated into T=3/4.
    q1 = float(torch.quantile(scores, max(0.55, min(0.80, target_t1_rate))).item())
    q2 = float(torch.quantile(scores, max(0.75, min(0.93, target_t1_rate + t2_share))).item())
    q3 = float(torch.quantile(scores, max(0.86, min(0.98, target_t1_rate + t2_share + t3_share))).item())

    # If labeled tiers exist, refine q2 to sit neatly between tier<=2 and tier>=3 scores
    low_mask = tiers <= 2
    hard_mask = tiers >= 3
    if low_mask.any() and hard_mask.any():
        low_hi = float(torch.quantile(scores[low_mask], 0.90).item())
        hard_lo = float(torch.quantile(scores[hard_mask], 0.15).item())
        mid_23 = 0.5 * (low_hi + hard_lo)
        if mid_23 > q1 + 0.06:
            q2 = 0.5 * q2 + 0.5 * mid_23

    t12_cal = q1
    t23_cal = max(t12_cal + 0.06, q2)
    t34_cal = max(t23_cal + 0.06, q3)
    hgate.set_thresholds(t12_cal, t23_cal, t34_cal)

    preds = hgate.predict_passes(x_val).cpu()
    t1_rate = float((preds == 1).float().mean().item())
    acc_4 = float((preds == tiers).float().mean().item())
    hard_recall = float((preds[hard_mask] >= 3).float().mean().item()) if hard_mask.any() else 1.0
    boilerplate_mask = tiers == 1
    boilerplate_t1 = float((preds[boilerplate_mask] == 1).float().mean().item()) if boilerplate_mask.any() else t1_rate
    avg_passes = float(preds.float().mean().item())
    t12, t23, t34 = hgate.thresholds()

    return {
        "tau_1_to_2": round(float(t12.item()), 5),
        "tau_2_to_3": round(float(t23.item()), 5),
        "tau_3_to_4": round(float(t34.item()), 5),
        "t1_exit_rate": round(t1_rate, 4),
        "boilerplate_t1_rate": round(boilerplate_t1, 4),
        "hard_token_t34_recall": round(hard_recall, 4),
        "val_acc_4gear": round(acc_4, 4),
        "expected_avg_passes": round(avg_passes, 4),
        "tier_dist_val": {
            "T1": int((preds == 1).sum().item()),
            "T2": int((preds == 2).sum().item()),
            "T3": int((preds == 3).sum().item()),
            "T4": int((preds == 4).sum().item()),
        },
    }


def train_token_halting_gate_4gear(
    *,
    hgate: HaltingGate4Gear,
    token_acts: torch.Tensor,
    token_deltas: torch.Tensor,
    device: torch.device,
    explicit_tiers: torch.Tensor | None = None,
    epochs: int = 45,
    lr: float = 2e-3,
    batch_size: int = 128,
    target_t1_rate: float = 0.72,
    seed: int = 42,
) -> dict[str, Any]:
    """Train token-level 4-gear HaltingGate supervised by exact `Δ_loop(t) = NLL_T1(t) - NLL_T2(t)`."""
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)

    X = token_acts.detach().float()
    deltas = token_deltas.detach().float().view(-1)
    tiers, tier_info = compute_token_oracle_tiers(
        deltas,
        target_t1_rate=target_t1_rate,
        explicit_tiers=explicit_tiers,
    )

    n = X.shape[0]
    if n < 8:
        cal = calibrate_4gear_cutpoints(hgate, X.to(device), tiers.to(device), target_t1_rate=target_t1_rate)
        return {"n_tokens": n, "oracle_quantiles": tier_info, **cal}

    perm = rng.permutation(n)
    n_val = max(4, min(n // 2, int(n * 0.2)))
    val_idx = torch.as_tensor(perm[:n_val], dtype=torch.long)
    trn_idx = torch.as_tensor(perm[n_val:], dtype=torch.long)

    X_trn, y_trn, d_trn = X[trn_idx].to(device), tiers[trn_idx].to(device), deltas[trn_idx].to(device)
    X_val, y_val = X[val_idx].to(device), tiers[val_idx].to(device)

    # Normalize delta auxiliary target for stable Huber regression
    d_mean = d_trn.mean()
    d_std = d_trn.std().clamp_min(1e-4)
    d_trn_norm = ((d_trn - d_mean) / d_std).clamp(-4.0, 4.0)

    opt = torch.optim.AdamW(hgate.parameters(), lr=lr, weight_decay=1e-2)
    best_loss = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in hgate.state_dict().items()}

    for _ in range(1, epochs + 1):
        hgate.train()
        order = torch.randperm(X_trn.shape[0], device=device)
        for s in range(0, X_trn.shape[0], batch_size):
            b = order[s : s + batch_size]
            xb, yb, db = X_trn[b], y_trn[b], d_trn_norm[b]
            l2, l3, l4 = hgate.ordinal_logits(xb)
            t2 = (yb >= 2).float()
            t3 = (yb >= 3).float()
            t4 = (yb >= 4).float()
            # Upweight rarer hard tiers (T>=3, T>=4) so hard tokens are never drowned out by boilerplate
            loss_ord = (
                F.binary_cross_entropy_with_logits(l2, t2)
                + 1.5 * F.binary_cross_entropy_with_logits(l3, t3)
                + 2.0 * F.binary_cross_entropy_with_logits(l4, t4)
            )
            loss_reg = 0.25 * F.smooth_l1_loss(hgate.score(xb), db)
            loss = loss_ord + loss_reg
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(hgate.parameters(), 2.0)
            opt.step()

        hgate.eval()
        with torch.no_grad():
            vl2, vl3, vl4 = hgate.ordinal_logits(X_val)
            vloss = float(
                (
                    F.binary_cross_entropy_with_logits(vl2, (y_val >= 2).float())
                    + 1.5 * F.binary_cross_entropy_with_logits(vl3, (y_val >= 3).float())
                    + 2.0 * F.binary_cross_entropy_with_logits(vl4, (y_val >= 4).float())
                ).item()
            )
            if vloss < best_loss:
                best_loss = vloss
                best_state = {k: v.detach().cpu().clone() for k, v in hgate.state_dict().items()}

    hgate.load_state_dict(best_state)
    cal = calibrate_4gear_cutpoints(hgate, X_val, y_val, target_t1_rate=target_t1_rate)
    return {
        "n_tokens": n,
        "n_val_tokens": int(n_val),
        "best_val_ordinal_loss": round(best_loss, 5),
        "oracle_quantiles": tier_info,
        **cal,
    }


# ===========================================================================
# Pillar 2 — Cross-Pass Diverse MoE Router
# ===========================================================================


class DiverseMoERouter(nn.Module):
    """Cross-Pass Diverse MoE Router (`router_bias.pass_{1,2,3}` `[core_len, num_experts]` FP32
    + optional `mlp.gate` LoRA refinement).

    Zero-initialized biases ensure pass 0 is untouched and init is bit-for-bit lossless.
    Trained with Cross-Pass Expert-Diversity Loss (cosine similarity + differentiable top-k
    Jaccard overlap penalty) under a bounded KL anchor so pass 1/2/3 activate complementary
    experts (6 -> 12-18 effective unique experts) without destabilizing logits.
    """

    def __init__(
        self,
        core_len: int = DEFAULT_CORE_LEN,
        num_experts: int = DEFAULT_NUM_EXPERTS,
        hidden: int = HIDDEN,
        enable_gate_lora: bool = False,
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
    ) -> None:
        super().__init__()
        self.core_len = int(core_len)
        self.num_experts = int(num_experts)
        self.hidden = int(hidden)
        self.enable_gate_lora = bool(enable_gate_lora)
        self.lora_rank = int(lora_rank)
        self.lora_scale = float(lora_alpha) / max(1, self.lora_rank)

        # Exact CERE LoopAdapter v4 FP32 tensor layout
        self.pass_1 = nn.Parameter(torch.zeros(self.core_len, self.num_experts, dtype=torch.float32))
        self.pass_2 = nn.Parameter(torch.zeros(self.core_len, self.num_experts, dtype=torch.float32))
        self.pass_3 = nn.Parameter(torch.zeros(self.core_len, self.num_experts, dtype=torch.float32))

        if self.enable_gate_lora:
            self.gate_lora_a = nn.Parameter(
                torch.randn(self.core_len, self.lora_rank, self.hidden, dtype=torch.float32)
                * (1.0 / math.sqrt(self.hidden))
            )
            self.gate_lora_b = nn.Parameter(
                torch.zeros(self.core_len, self.num_experts, self.lora_rank, dtype=torch.float32)
            )
            self.gate_pass_delta = nn.Parameter(
                torch.zeros(self.core_len, 3, self.lora_rank, dtype=torch.float32)
            )
        else:
            self.register_parameter("gate_lora_a", None)
            self.register_parameter("gate_lora_b", None)
            self.register_parameter("gate_pass_delta", None)

    def bias_for_pass(self, pass_idx: int) -> torch.Tensor:
        if pass_idx == 1:
            return self.pass_1
        if pass_idx == 2:
            return self.pass_2
        if pass_idx == 3:
            return self.pass_3
        raise ValueError(f"router_bias only defined for pass_idx in {{1, 2, 3}}, got {pass_idx}")

    def route_logits(
        self,
        base_logits: torch.Tensor,
        pass_idx: int,
        hidden_states: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply pass-specific router bias (and optional `mlp.gate` LoRA refinement) to `[N, core_len, E]` logits."""
        if pass_idx == 0:
            return base_logits.float()
        bias = self.bias_for_pass(pass_idx).unsqueeze(0)  # [1, core_len, E]
        out = base_logits.float() + bias
        if self.enable_gate_lora and hidden_states is not None:
            # hidden_states: [N, core_len, hidden]
            h = hidden_states.float()
            # a_proj: [N, core_len, rank]
            a_proj = torch.einsum("nlh,lrh->nlr", h, self.gate_lora_a)
            p_mod = 1.0 + self.gate_pass_delta[:, pass_idx - 1, :].unsqueeze(0)
            lora_out = torch.einsum("nlr,ler->nle", a_proj * p_mod, self.gate_lora_b)
            out = out + self.lora_scale * lora_out
        return out

    @torch.no_grad()
    def clamp_biases(self, max_bias: float = 2.5) -> None:
        self.pass_1.clamp_(-max_bias, max_bias)
        self.pass_2.clamp_(-max_bias, max_bias)
        self.pass_3.clamp_(-max_bias, max_bias)

    def warm_start_from_dict(self, tensors: dict[str, torch.Tensor]) -> dict[str, bool]:
        loaded = {}
        for idx, param in ((1, self.pass_1), (2, self.pass_2), (3, self.pass_3)):
            key = f"router_bias.pass_{idx}"
            if key in tensors and tensors[key].shape == param.shape:
                with torch.no_grad():
                    param.copy_(tensors[key].float())
                loaded[f"pass_{idx}"] = True
            else:
                loaded[f"pass_{idx}"] = False
        if self.enable_gate_lora:
            n_lora = 0
            for l in range(self.core_len):
                ka = f"core_steps.{l}.layer.mlp.gate.lora_a"
                kb = f"core_steps.{l}.layer.mlp.gate.lora_b"
                if ka in tensors and kb in tensors:
                    if tensors[ka].shape == self.gate_lora_a[l].shape and tensors[kb].shape == self.gate_lora_b[l].shape:
                        with torch.no_grad():
                            self.gate_lora_a[l].copy_(tensors[ka].float())
                            self.gate_lora_b[l].copy_(tensors[kb].float())
                        n_lora += 1
            loaded["gate_lora_layers"] = n_lora > 0
        return loaded

    def export_flat_dict(self) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {
            "router_bias.pass_1": self.pass_1.detach().cpu().contiguous().to(torch.float32),
            "router_bias.pass_2": self.pass_2.detach().cpu().contiguous().to(torch.float32),
            "router_bias.pass_3": self.pass_3.detach().cpu().contiguous().to(torch.float32),
        }
        if self.enable_gate_lora:
            for l in range(self.core_len):
                out[f"core_steps.{l}.layer.mlp.gate.lora_a"] = (
                    self.gate_lora_a[l].detach().cpu().contiguous().to(torch.float32)
                )
                out[f"core_steps.{l}.layer.mlp.gate.lora_b"] = (
                    self.gate_lora_b[l].detach().cpu().contiguous().to(torch.float32)
                )
                out[f"core_steps.{l}.layer.mlp.gate.pass_delta_v4"] = (
                    self.gate_pass_delta[l].detach().cpu().contiguous().to(torch.float32)
                )
        return out


def compute_topk_jaccard_overlap(
    logits_a: torch.Tensor,
    logits_b: torch.Tensor,
    top_k: int = DEFAULT_TOP_K,
) -> float:
    """Exact discrete mean top-k Jaccard overlap `|topK(a) ∩ topK(b)| / |topK(a) ∪ topK(b)|`."""
    k = min(int(top_k), logits_a.shape[-1])
    ta = torch.topk(logits_a.detach(), k=k, dim=-1).indices.reshape(-1, k)
    tb = torch.topk(logits_b.detach(), k=k, dim=-1).indices.reshape(-1, k)
    # Vectorized exact intersection count via pairwise equality [M, k, k]
    inter = (ta.unsqueeze(-1) == tb.unsqueeze(-2)).any(dim=-1).float().sum(dim=-1)
    union = (2.0 * k - inter).clamp_min(1.0)
    return float((inter / union).mean().item())


def compute_effective_unique_experts(
    logits_per_pass: Sequence[torch.Tensor],
    top_k: int = DEFAULT_TOP_K,
) -> float:
    """Mean cardinality of the union of top-k experts activated across passes `[p0, p1, ...]`."""
    if not logits_per_pass:
        return 0.0
    k = min(int(top_k), logits_per_pass[0].shape[-1])
    num_experts = logits_per_pass[0].shape[-1]
    flat_n = logits_per_pass[0].reshape(-1, num_experts).shape[0]
    union_mask = torch.zeros(flat_n, num_experts, dtype=torch.bool, device=logits_per_pass[0].device)
    for lg in logits_per_pass:
        idx = torch.topk(lg.detach().reshape(flat_n, num_experts), k=k, dim=-1).indices
        union_mask.scatter_(1, idx, True)
    return float(union_mask.float().sum(dim=-1).mean().item())


def compute_cross_pass_diversity_loss(
    logits_p0: torch.Tensor,
    logits_pk_list: Sequence[torch.Tensor],
    *,
    top_k: int = DEFAULT_TOP_K,
    lock_top_k: int = 2,
    lambda_div: float = 1.0,
    lambda_jaccard: float = 1.5,
    lambda_kl: float = 0.25,
    kl_budget: float = 1.2,
    entropy_floor_weight: float = 0.05,
) -> dict[str, torch.Tensor]:
    """Compute Cross-Pass Expert-Diversity Loss + bounded KL anchor with optional Top-`lock_top_k` Freeze.

    When `lock_top_k > 0` (ROI #5 default `lock_top_k=2`), Pass-0's top-`lock_top_k` core experts
    are masked so `router_bias` is zeroed on them during Pass `k >= 1` evaluation and excluded from
    the Jaccard diversity penalty, preserving Pass-0's core experts while diversifying the residual slots.

    Combines:
      1. `L_cos`: pairwise cosine similarity between routing probability vectors across passes
      2. `L_jaccard`: differentiable top-k Jaccard overlap penalty discouraging reuse of
         previous passes' unlocked top-k experts
      3. `L_kl`: KL anchor (`relu(KL - kl_budget)^2 + 0.05 * KL`) keeping routing shift
         within a safe logit-stability envelope
      4. `L_load`: light load-balance entropy guard preventing collapse onto a single expert
    """
    lg0_ref = logits_p0.detach().float()
    log_p0 = F.log_softmax(lg0_ref, dim=-1)
    p0 = log_p0.exp()
    probs_all = [p0]
    k = min(int(top_k), p0.shape[-1])
    lock_k = max(0, min(int(lock_top_k), k - 1, p0.shape[-1]))

    lock_mask: torch.Tensor | None = None
    lock_mask_f: torch.Tensor | None = None
    if lock_k > 0:
        lock_idx = torch.topk(lg0_ref, k=lock_k, dim=-1).indices
        lock_mask = torch.zeros_like(lg0_ref, dtype=torch.bool)
        lock_mask.scatter_(-1, lock_idx, True)
        lock_mask_f = lock_mask.float()

    kl_terms = []
    load_terms = []
    for lg_k in logits_pk_list:
        eff_lg_k = torch.where(lock_mask, lg0_ref, lg_k.float()) if lock_mask is not None else lg_k.float()
        log_pk = F.log_softmax(eff_lg_k, dim=-1)
        pk = log_pk.exp()
        probs_all.append(pk)
        # KL(p0 || pk) averaged across tokens & layers
        kl_k = (p0 * (log_p0 - log_pk)).sum(dim=-1).mean()
        kl_anchor = F.relu(kl_k - kl_budget).pow(2) + 0.05 * kl_k
        kl_terms.append(kl_anchor)
        # Prevent collapsing all tokens onto the same few experts (encourage batch-mean diversity)
        mean_expert_prob = pk.reshape(-1, pk.shape[-1]).mean(dim=0)
        load_terms.append((mean_expert_prob.pow(2).sum() * pk.shape[-1]))

    cos_terms = []
    jacc_terms = []
    n_p = len(probs_all)
    for i in range(n_p):
        pi = probs_all[i]
        # Hard top-k indicator of earlier pass i (frozen reference for pass j > i)
        top_idx_i = torch.topk(pi.detach(), k=k, dim=-1).indices
        mask_i = torch.zeros_like(pi)
        mask_i.scatter_(-1, top_idx_i, 1.0)
        if lock_mask_f is not None:
            # Exclude Pass-0's locked top-`lock_k` experts from overlap penalty so only residual slots diversify
            mask_i = mask_i * (1.0 - lock_mask_f)
        pi_top = pi.detach() * mask_i
        pi_top_norm = pi_top / pi_top.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        for j in range(i + 1, n_p):
            pj = probs_all[j]
            if lock_mask_f is not None:
                unlock = 1.0 - lock_mask_f
                cos_ij = F.cosine_similarity(pi.detach() * unlock, pj * unlock, dim=-1).mean()
            else:
                cos_ij = F.cosine_similarity(pi.detach(), pj, dim=-1).mean()
            cos_terms.append(cos_ij)

            # Differentiable top-k Jaccard overlap on unlocked slots
            mass_on_i_top = (pj * mask_i).sum(dim=-1)
            pj_eff = (pj * (1.0 - lock_mask_f)) if lock_mask_f is not None else pj
            inter_soft = torch.minimum(pi_top_norm, pj_eff).sum(dim=-1)
            union_soft = torch.maximum(pi_top_norm, pj_eff).sum(dim=-1).clamp_min(1e-8)
            jacc_ij = (0.5 * mass_on_i_top + 0.5 * (inter_soft / union_soft)).mean()
            jacc_terms.append(jacc_ij)

    l_cos = torch.stack(cos_terms).mean() if cos_terms else torch.tensor(0.0, device=logits_p0.device)
    l_jacc = torch.stack(jacc_terms).mean() if jacc_terms else torch.tensor(0.0, device=logits_p0.device)
    l_kl = torch.stack(kl_terms).mean() if kl_terms else torch.tensor(0.0, device=logits_p0.device)
    l_load = torch.stack(load_terms).mean() if load_terms else torch.tensor(0.0, device=logits_p0.device)

    total = lambda_div * l_cos + lambda_jaccard * l_jacc + lambda_kl * l_kl + entropy_floor_weight * l_load
    return {
        "total": total,
        "l_cos": l_cos,
        "l_jaccard": l_jacc,
        "l_kl": l_kl,
        "l_load": l_load,
    }


def train_diverse_moe_router(
    *,
    router: DiverseMoERouter,
    logits_p0: torch.Tensor,
    device: torch.device,
    logits_p_base: dict[int, torch.Tensor] | None = None,
    hidden_states: torch.Tensor | None = None,
    expert_task_utility: torch.Tensor | None = None,
    top_k: int = DEFAULT_TOP_K,
    lock_top_k: int = 2,
    epochs: int = 40,
    lr: float = 5e-2,
    lambda_div: float = 1.0,
    lambda_jaccard: float = 1.5,
    lambda_kl: float = 0.50,
    kl_budget: float = 1.0,
    task_weight: float = 0.25,
    max_bias: float = 2.5,
    seed: int = 42,
) -> dict[str, Any]:
    """Train `DiverseMoERouter` (`router_bias.pass_{1,2,3}` + optional `mlp.gate` LoRA).

    Supports ROI #5 Top-`lock_top_k`-Frozen Residual Diversity (`lock_top_k=2` default): zeroes
    `router_bias` on Pass-0's top-`lock_top_k` experts when evaluating Pass `k >= 1` logits so
    Pass-0's core coding experts stay preserved while the residual slots diversify cleanly.
    """
    torch.manual_seed(seed)
    lg0 = logits_p0.detach().float().to(device)
    h_in = hidden_states.detach().float().to(device) if hidden_states is not None else None
    util = expert_task_utility.detach().float().to(device) if expert_task_utility is not None else None

    k_eff = min(int(top_k), lg0.shape[-1])
    lock_k = max(0, min(int(lock_top_k), k_eff - 1, lg0.shape[-1]))
    lock_mask: torch.Tensor | None = None
    lock_idx_p0: torch.Tensor | None = None
    if lock_k > 0:
        lock_idx_p0 = torch.topk(lg0, k=lock_k, dim=-1).indices
        lock_mask = torch.zeros_like(lg0, dtype=torch.bool)
        lock_mask.scatter_(-1, lock_idx_p0, True)

    def _base_for(p: int) -> torch.Tensor:
        if logits_p_base is not None and p in logits_p_base:
            return logits_p_base[p].detach().float().to(device)
        return lg0

    def _route_locked(p: int) -> torch.Tensor:
        base_p = _base_for(p)
        lg_p = router.route_logits(base_p, p, h_in)
        if lock_mask is not None:
            lg_p = torch.where(lock_mask, base_p, lg_p)
        return lg_p

    @torch.no_grad()
    def _eval_router() -> dict[str, float]:
        lg1 = _route_locked(1)
        lg2 = _route_locked(2)
        lg3 = _route_locked(3)
        p0 = F.softmax(lg0, dim=-1)
        log_p0 = F.log_softmax(lg0, dim=-1)
        p1 = F.softmax(lg1, dim=-1)
        p2 = F.softmax(lg2, dim=-1)
        kl_01 = float((p0 * (log_p0 - F.log_softmax(lg1, dim=-1))).sum(dim=-1).mean().item())
        kl_02 = float((p0 * (log_p0 - F.log_softmax(lg2, dim=-1))).sum(dim=-1).mean().item())
        kl_03 = float((p0 * (log_p0 - F.log_softmax(lg3, dim=-1))).sum(dim=-1).mean().item())
        locked_preserved = 1.0
        if lock_idx_p0 is not None:
            top1_idx = torch.topk(lg1, k=k_eff, dim=-1).indices  # [..., k_eff]
            # Fraction of Pass-0's top-lock_k experts present in Pass-1's top-k
            preserved = (lock_idx_p0.unsqueeze(-1) == top1_idx.unsqueeze(-2)).any(dim=-1).float()
            locked_preserved = float(preserved.mean().item())
        return {
            "top6_overlap_p0_p1": round(compute_topk_jaccard_overlap(lg0, lg1, top_k=top_k), 5),
            "top6_overlap_p0_p2": round(compute_topk_jaccard_overlap(lg0, lg2, top_k=top_k), 5),
            "top6_overlap_p1_p2": round(compute_topk_jaccard_overlap(lg1, lg2, top_k=top_k), 5),
            "locked_topk_preserved_p0_p1": round(locked_preserved, 5),
            "cos_sim_p0_p1": round(float(F.cosine_similarity(p0, p1, dim=-1).mean().item()), 5),
            "cos_sim_p0_p2": round(float(F.cosine_similarity(p0, p2, dim=-1).mean().item()), 5),
            "eff_unique_experts_p0_p1": round(compute_effective_unique_experts([lg0, lg1], top_k=top_k), 3),
            "eff_unique_experts_p0_p1_p2": round(compute_effective_unique_experts([lg0, lg1, lg2], top_k=top_k), 3),
            "eff_unique_experts_all4": round(compute_effective_unique_experts([lg0, lg1, lg2, lg3], top_k=top_k), 3),
            "kl_p0_p1": round(kl_01, 5),
            "kl_p0_p2": round(kl_02, 5),
            "kl_p0_p3": round(kl_03, 5),
            "bias_rms": round(
                float(
                    ((router.pass_1.pow(2).mean() + router.pass_2.pow(2).mean() + router.pass_3.pow(2).mean()) / 3.0)
                    .sqrt()
                    .item()
                ),
                5,
            ),
        }

    before = _eval_router()
    opt = torch.optim.AdamW(router.parameters(), lr=lr, weight_decay=1e-4)

    for _ in range(1, epochs + 1):
        router.train()
        lg1 = _route_locked(1)
        lg2 = _route_locked(2)
        lg3 = _route_locked(3)

        losses = compute_cross_pass_diversity_loss(
            lg0,
            [lg1, lg2, lg3],
            top_k=top_k,
            lock_top_k=lock_k,
            lambda_div=lambda_div,
            lambda_jaccard=lambda_jaccard,
            lambda_kl=lambda_kl,
            kl_budget=kl_budget,
        )
        loss = losses["total"]
        if util is not None and task_weight > 0.0:
            # Expected task utility under pass 1..3 routing distributions
            task_u = sum((F.softmax(lg, dim=-1) * util).sum(dim=-1).mean() for lg in (lg1, lg2, lg3)) / 3.0
            loss = loss - task_weight * task_u

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(router.parameters(), 2.0)
        opt.step()
        router.clamp_biases(max_bias=max_bias)

    router.eval()
    after = _eval_router()
    return {
        "core_len": router.core_len,
        "num_experts": router.num_experts,
        "top_k": int(top_k),
        "lock_top_k": int(lock_k),
        "enable_gate_lora": router.enable_gate_lora,
        "kl_budget": float(kl_budget),
        "before": before,
        "after": after,
    }


# ===========================================================================
# Pillar 3 — Dual-Scale Hierarchical Loop Metadata & AttnRes Adapter
# ===========================================================================


class HierarchicalLoopAdapter(nn.Module):
    """Dual-Scale Hierarchical & Single-Scale `AttnRes` LoopAdapter v4.

    Supports both CERE LoopAdapter v4 topologies:
      - `topology="hierarchical"`: `inner=[20..28)`, `outer=[12..36)` with stages:
          `attnres_depth.inner_1.{norm.weight, query, gate}`
          `attnres_depth.inner_2.{norm.weight, query, gate}`
          `attnres_depth.inner_3.{norm.weight, query, gate}`
          `attnres_depth.outer_1.{norm.weight, query, gate}`
          `attnres_depth.final.{norm.weight, query, gate}`
      - `topology="single"`: `core=[16..32)` with v3-compatible stages:
          `attnres_depth.pass_1.{norm.weight, query, gate}`
          `attnres_depth.pass_2.{norm.weight, query, gate}`
          `attnres_depth.final.{norm.weight, query, gate}`

    At zero gate initialization across all stages, `forward(states)` equals `states[:, -1, :]`
    bit-for-bit (exact lossless Direct-Identity start).
    """

    def __init__(
        self,
        hc: int = HC,
        hidden: int = HIDDEN,
        topology: str = "hierarchical",
        enable_gate_deltas: bool = False,
        n_pass_slots: int = PASS_SLOTS,
    ) -> None:
        super().__init__()
        if topology not in ("single", "hierarchical"):
            raise ValueError(f"Unsupported loop topology: {topology!r} (expected 'single' or 'hierarchical')")
        self.hc = int(hc)
        self.hidden = int(hidden)
        self.hc_dim = self.hc * self.hidden
        self.topology = topology
        self.enable_gate_deltas = bool(enable_gate_deltas)

        if self.topology == "hierarchical":
            self.inner_1 = AttnResDepthStage(hc=self.hc, hidden=self.hidden)
            self.inner_2 = AttnResDepthStage(hc=self.hc, hidden=self.hidden)
            self.inner_3 = AttnResDepthStage(hc=self.hc, hidden=self.hidden)
            self.outer_1 = AttnResDepthStage(hc=self.hc, hidden=self.hidden)
            self.final = AttnResDepthStage(hc=self.hc, hidden=self.hidden)
        else:
            self.pass_1 = AttnResDepthStage(hc=self.hc, hidden=self.hidden)
            self.pass_2 = AttnResDepthStage(hc=self.hc, hidden=self.hidden)
            self.final = AttnResDepthStage(hc=self.hc, hidden=self.hidden)

        self.gate_deltas = (
            WorkspaceAndMixerGateDelta(hc_dim=self.hc_dim, n_pass_slots=n_pass_slots)
            if self.enable_gate_deltas
            else None
        )

    def _named_stages(self) -> list[tuple[str, AttnResDepthStage]]:
        if self.topology == "hierarchical":
            return [
                ("attnres_depth.inner_1", self.inner_1),
                ("attnres_depth.inner_2", self.inner_2),
                ("attnres_depth.inner_3", self.inner_3),
                ("attnres_depth.outer_1", self.outer_1),
                ("attnres_depth.final", self.final),
            ]
        return [
            ("attnres_depth.pass_1", self.pass_1),
            ("attnres_depth.pass_2", self.pass_2),
            ("attnres_depth.final", self.final),
        ]

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        """Forward through single or dual-scale hierarchical cross-depth AttnRes stages.

        Accepts `[N, n_hist, hc_dim]` with `n_hist >= 2`:
          - Single topology: mirrors v3 `pass_1 -> pass_2 -> final`
          - Hierarchical topology: runs `inner_1 -> inner_2 -> inner_3 -> outer_1 -> final`
            gracefully adapting to 4-, 5-, 6-, or 7-state captures!
        """
        n_states = states.shape[1]
        if n_states < 4:
            return self.final(states)

        anchor = states[:, 0, :].float()
        p0 = states[:, 1, :].float()
        coda_raw = states[:, -1, :].float()

        if self.topology == "single":
            p1_raw = states[:, 2, :].float()
            p1_in = self.gate_deltas.modulate_pass(anchor, p0, p1_raw, pass_idx=0) if self.gate_deltas else p1_raw
            p1_ref = self.pass_1(torch.stack([anchor, p0, p1_in], dim=1))
            if n_states >= 5:
                p2_raw = states[:, 3, :].float()
                p2_in = self.gate_deltas.modulate_pass(anchor, p1_ref, p2_raw, pass_idx=1) if self.gate_deltas else p2_raw
                p2_ref = self.pass_2(torch.stack([anchor, p0, p1_ref, p2_in], dim=1))
                coda_in = self.gate_deltas.modulate_coda(coda_raw, p2_ref) if self.gate_deltas else coda_raw
                return self.final(torch.stack([anchor, p0, p1_ref, p2_ref, coda_in], dim=1))
            p2_ref = self.pass_2(torch.stack([anchor, p0, p1_ref, coda_raw], dim=1))
            coda_in = self.gate_deltas.modulate_coda(p2_ref, p1_ref) if self.gate_deltas else p2_ref
            return self.final(torch.stack([anchor, p0, p1_ref, coda_in], dim=1))

        # Hierarchical dual-scale path: inner_1, inner_2, inner_3, outer_1, final
        hist: list[torch.Tensor] = [anchor, p0]
        # Inner pass 1
        in1_raw = states[:, 2, :].float()
        in1_in = self.gate_deltas.modulate_pass(anchor, p0, in1_raw, pass_idx=0) if self.gate_deltas else in1_raw
        in1_ref = self.inner_1(torch.stack([*hist, in1_in], dim=1))
        hist.append(in1_ref)

        # Inner pass 2
        in2_raw = states[:, 3, :].float() if n_states >= 5 else in1_ref
        in2_in = self.gate_deltas.modulate_pass(anchor, in1_ref, in2_raw, pass_idx=1) if self.gate_deltas else in2_raw
        in2_ref = self.inner_2(torch.stack([*hist, in2_in], dim=1))
        hist.append(in2_ref)

        # Inner pass 3
        in3_raw = states[:, 4, :].float() if n_states >= 6 else in2_ref
        in3_in = self.gate_deltas.modulate_pass(anchor, in2_ref, in3_raw, pass_idx=2) if self.gate_deltas else in3_raw
        in3_ref = self.inner_3(torch.stack([*hist, in3_in], dim=1))
        hist.append(in3_ref)

        # Outer loop refinement ([12..36))
        out1_raw = states[:, 5, :].float() if n_states >= 7 else coda_raw
        out1_in = self.gate_deltas.modulate_pass(anchor, in3_ref, out1_raw, pass_idx=3) if self.gate_deltas else out1_raw
        out1_ref = self.outer_1(torch.stack([*hist, out1_in], dim=1))

        coda_in = (
            self.gate_deltas.modulate_coda(coda_raw if n_states >= 7 else out1_ref, out1_ref)
            if self.gate_deltas
            else (coda_raw if n_states >= 7 else out1_ref)
        )
        final_stack = torch.stack([*hist, out1_ref, coda_in] if n_states >= 7 else [*hist, coda_in], dim=1)
        return self.final(final_stack)

    def gate_l2_penalty(self) -> torch.Tensor:
        reg = sum(stage.gate.pow(2).mean() for _, stage in self._named_stages())
        if self.gate_deltas is not None:
            reg = reg + 2.0 * (
                self.gate_deltas.g_state_pass_delta.pow(2).mean()
                + self.gate_deltas.g_mix_pass_delta.pow(2).mean()
                + self.gate_deltas.coda_gate_delta.pow(2).mean()
            )
        return reg

    @torch.no_grad()
    def clamp_gates(self, gate_clip: float = 0.30, gate_delta_clip: float = 0.15) -> None:
        for _, stage in self._named_stages():
            stage.gate.clamp_(-gate_clip, gate_clip)
        if self.gate_deltas is not None:
            self.gate_deltas.g_state_pass_delta.clamp_(-gate_delta_clip, gate_delta_clip)
            self.gate_deltas.g_mix_pass_delta.clamp_(-gate_delta_clip, gate_delta_clip)
            self.gate_deltas.coda_gate_delta.clamp_(-gate_delta_clip, gate_delta_clip)

    def gate_stats(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for prefix, stage in self._named_stages():
            short = prefix.split(".")[-1]
            out[f"{short}_gate_rms"] = float(stage.gate.pow(2).mean().sqrt().item())
        out["final_gate_max"] = float(self.final.gate.abs().max().item())
        return out

    def warm_start_from_dict(self, tensors: dict[str, torch.Tensor]) -> dict[str, bool]:
        """Warm-start from v4 (`inner_1..3`, `outer_1`, `final`) or v3/v2/v1 (`pass_1`, `pass_2`, `final`)."""
        flags: dict[str, bool] = {}
        if self.topology == "hierarchical":
            flags["inner_1"] = self.inner_1.load_from_flat_dict(tensors, "attnres_depth.inner_1") or (
                self.inner_1.load_from_flat_dict(tensors, "attnres_depth.pass_1")
            )
            flags["inner_2"] = self.inner_2.load_from_flat_dict(tensors, "attnres_depth.inner_2") or (
                self.inner_2.load_from_flat_dict(tensors, "attnres_depth.pass_2")
            )
            flags["inner_3"] = self.inner_3.load_from_flat_dict(tensors, "attnres_depth.inner_3")
            flags["outer_1"] = self.outer_1.load_from_flat_dict(tensors, "attnres_depth.outer_1")
            flags["final"] = self.final.load_from_flat_dict(tensors, "attnres_depth.final")
        else:
            flags["pass_1"] = self.pass_1.load_from_flat_dict(tensors, "attnres_depth.pass_1")
            flags["pass_2"] = self.pass_2.load_from_flat_dict(tensors, "attnres_depth.pass_2")
            flags["final"] = self.final.load_from_flat_dict(tensors, "attnres_depth.final")
        return flags

    def export_flat_dict(self) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for prefix, stage in self._named_stages():
            out.update(stage.export_flat_dict(prefix))
        return out

    def build_loop_config_metadata(
        self,
        base_loop_cfg: dict[str, Any] | None = None,
        *,
        inner_start: int = HIERARCHICAL_INNER_START,
        inner_end: int = HIERARCHICAL_INNER_END,
        outer_start: int = HIERARCHICAL_OUTER_START,
        outer_end: int = HIERARCHICAL_OUTER_END,
        core_start: int = SINGLE_CORE_START,
        core_end: int = SINGLE_CORE_END,
    ) -> dict[str, Any]:
        """Build CERE `LoopAdapter` v4 compatible `loop_config` dictionary."""
        cfg = dict(base_loop_cfg or {})
        cfg["loop_topology"] = self.topology
        if self.topology == "hierarchical":
            cfg["core_start"] = int(outer_start)
            cfg["core_end"] = int(outer_end)
            cfg["inner_start"] = int(inner_start)
            cfg["inner_end"] = int(inner_end)
            cfg["outer_start"] = int(outer_start)
            cfg["outer_end"] = int(outer_end)
            cfg["hierarchical"] = {
                "inner": [int(inner_start), int(inner_end)],
                "outer": [int(outer_start), int(outer_end)],
                "inner_passes": 3,
                "outer_passes": 1,
                "attnres_stages": ["inner_1", "inner_2", "inner_3", "outer_1", "final"],
            }
        else:
            cfg["core_start"] = int(core_start)
            cfg["core_end"] = int(core_end)
            cfg.pop("hierarchical", None)
            cfg["attnres_stages"] = ["pass_1", "pass_2", "final"]
        return cfg


# ===========================================================================
# Pillar 4 — RLCD-Calibrated In-Loop Latent Value/Critic Head + LoopCD Search
# ===========================================================================


class LatentValueCriticHead(nn.Module):
    """In-Loop Latent Value/Critic Head (`2560 -> 256 -> SiLU -> 1`).

    Exact CERE LoopAdapter v4 tensor names & shapes:
      - `value_head.w1`: `[256, hidden]` (`[256, 2560]`) FP32
      - `value_head.b1`: `[256]` FP32
      - `value_head.w2`: `[256]` FP32
      - `value_head.b2`: `[1]` FP32

    Predicts calibrated pass probability `V(h) = sigmoid(logit(h))` in `(0, 1)`.
    RLCD `(temperature, bias)` calibration folds cleanly into `(w2, b2)` with zero
    runtime overhead!
    """

    def __init__(
        self,
        hc: int = HC,
        hidden: int = HIDDEN,
        critic_hidden: int = DEFAULT_CRITIC_HIDDEN,
    ) -> None:
        super().__init__()
        self.hc = int(hc)
        self.hidden = int(hidden)
        self.critic_hidden = int(critic_hidden)
        self.w1 = nn.Parameter(
            torch.randn(self.critic_hidden, self.hidden, dtype=torch.float32) * (1.0 / math.sqrt(self.hidden))
        )
        self.b1 = nn.Parameter(torch.zeros(self.critic_hidden, dtype=torch.float32))
        self.w2 = nn.Parameter(
            torch.randn(self.critic_hidden, dtype=torch.float32) * (1.0 / math.sqrt(self.critic_hidden))
        )
        self.b2 = nn.Parameter(torch.zeros(1, dtype=torch.float32))

    def _to_hidden(self, h: torch.Tensor) -> torch.Tensor:
        hf = h.float()
        if hf.ndim == 1:
            hf = hf.unsqueeze(0)
        if hf.ndim == 3 and hf.shape[1] == self.hc and hf.shape[2] == self.hidden:
            return hf.mean(dim=1)
        if hf.shape[-1] == self.hc * self.hidden:
            return hf.view(-1, self.hc, self.hidden).mean(dim=1)
        if hf.shape[-1] == self.hidden:
            return hf.view(-1, self.hidden)
        raise ValueError(
            f"Expected critic input trailing dim {self.hc * self.hidden} or {self.hidden}, got {tuple(h.shape)}"
        )

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        x = self._to_hidden(h)
        mid = F.silu(F.linear(x, self.w1, self.b1))
        return F.linear(mid, self.w2.unsqueeze(0), self.b2).squeeze(-1)

    def predict_prob(self, h: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.logits(h))

    @torch.no_grad()
    def fold_rlcd_calibration(self, temperature: float, bias: float) -> None:
        """Fold RLCD `(temperature, bias)` cleanly into `(w2, b2)` so runtime logits are already calibrated.

        Exact algebra:
          `(h @ w2 + b2) / T + bias == h @ (w2 / T) + (b2 / T + bias)`
        """
        t = max(1e-4, float(temperature))
        b = float(bias)
        self.w2.div_(t)
        self.b2.div_(t).add_(b)

    def warm_start_from_dict(self, tensors: dict[str, torch.Tensor]) -> bool:
        keys = ("value_head.w1", "value_head.b1", "value_head.w2", "value_head.b2")
        if all(k in tensors for k in keys) and tensors["value_head.w1"].shape == self.w1.shape:
            with torch.no_grad():
                self.w1.copy_(tensors["value_head.w1"].float())
                self.b1.copy_(tensors["value_head.b1"].float())
                self.w2.copy_(tensors["value_head.w2"].float().view(self.critic_hidden))
                self.b2.copy_(tensors["value_head.b2"].float().view(1))
            return True
        return False

    def export_flat_dict(self) -> dict[str, torch.Tensor]:
        return {
            "value_head.w1": self.w1.detach().cpu().contiguous().to(torch.float32),
            "value_head.b1": self.b1.detach().cpu().contiguous().to(torch.float32),
            "value_head.w2": self.w2.detach().cpu().contiguous().to(torch.float32),
            "value_head.b2": self.b2.detach().cpu().contiguous().to(torch.float32),
        }


def compute_brier_score(probs: torch.Tensor, labels: torch.Tensor) -> float:
    p = probs.detach().float().view(-1)
    y = labels.detach().float().view(-1)
    if p.numel() == 0:
        return 0.0
    return float((p - y).pow(2).mean().item())


def compute_ece(probs: torch.Tensor, labels: torch.Tensor, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) across `n_bins` uniform probability bins."""
    p = probs.detach().float().view(-1).clamp(0.0, 1.0)
    y = labels.detach().float().view(-1)
    n = p.numel()
    if n == 0:
        return 0.0
    edges = torch.linspace(0.0, 1.0, int(n_bins) + 1, device=p.device)
    ece = 0.0
    for i in range(int(n_bins)):
        lo, hi = edges[i], edges[i + 1]
        if i == int(n_bins) - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(mask.sum().item())
        if cnt == 0:
            continue
        conf = float(p[mask].mean().item())
        acc = float(y[mask].mean().item())
        ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def calibrate_value_head_rlcd(
    value_head: LatentValueCriticHead,
    h_cal: torch.Tensor,
    y_cal: torch.Tensor,
    *,
    n_bins: int = 10,
    steps: int = 250,
    lr: float = 0.05,
    fold_into_weights: bool = True,
) -> dict[str, float]:
    """RLCD temperature + bias calibration for `LatentValueCriticHead`.

    Fits `(temperature > 0, bias)` on calibration logits minimizing NLL + Brier score,
    then folds `(temperature, bias)` cleanly into `value_head.w2` and `value_head.b2`.
    """
    value_head.eval()
    with torch.no_grad():
        raw_logits = value_head.logits(h_cal).detach().float()
        y = y_cal.detach().float().view(-1).to(raw_logits.device)
        p_before = torch.sigmoid(raw_logits)
        brier_before = compute_brier_score(p_before, y)
        ece_before = compute_ece(p_before, y, n_bins=n_bins)

    if raw_logits.numel() < 2:
        return {
            "temperature": 1.0,
            "bias": 0.0,
            "brier_before": round(brier_before, 5),
            "brier_after": round(brier_before, 5),
            "ece_before": round(ece_before, 5),
            "ece_after": round(ece_before, 5),
            "folded": False,
        }

    log_temp = nn.Parameter(torch.zeros(1, dtype=torch.float32, device=raw_logits.device))
    cal_bias = nn.Parameter(torch.zeros(1, dtype=torch.float32, device=raw_logits.device))
    opt = torch.optim.Adam([log_temp, cal_bias], lr=lr)

    best_obj = float("inf")
    best_t = 1.0
    best_b = 0.0

    for _ in range(steps):
        temp = torch.exp(log_temp).clamp(0.05, 25.0)
        cal_logits = raw_logits / temp + cal_bias
        p = torch.sigmoid(cal_logits)
        loss_bce = F.binary_cross_entropy_with_logits(cal_logits, y)
        loss_brier = (p - y).pow(2).mean()
        obj = loss_bce + 0.5 * loss_brier
        opt.zero_grad()
        obj.backward()
        opt.step()

        with torch.no_grad():
            cur_ece = compute_ece(p, y, n_bins=n_bins)
            cur_brier = float(loss_brier.item())
            score = cur_ece + 0.5 * cur_brier + 0.1 * float(loss_bce.item())
            if score < best_obj:
                best_obj = score
                best_t = float(temp.item())
                best_b = float(cal_bias.item())

    if fold_into_weights:
        value_head.fold_rlcd_calibration(best_t, best_b)
        with torch.no_grad():
            p_after = value_head.predict_prob(h_cal)
    else:
        with torch.no_grad():
            p_after = torch.sigmoid(raw_logits / best_t + best_b)

    brier_after = compute_brier_score(p_after, y)
    ece_after = compute_ece(p_after, y, n_bins=n_bins)
    return {
        "temperature": round(best_t, 5),
        "bias": round(best_b, 5),
        "brier_before": round(brier_before, 5),
        "brier_after": round(brier_after, 5),
        "ece_before": round(ece_before, 5),
        "ece_after": round(ece_after, 5),
        "folded": bool(fold_into_weights),
    }


def train_latent_value_critic(
    *,
    value_head: LatentValueCriticHead,
    h_states: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
    sample_weights: torch.Tensor | None = None,
    epochs: int = 50,
    lr: float = 2e-3,
    batch_size: int = 64,
    n_bins: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """Train `LatentValueCriticHead` on pass/fail + CompileBench + `axon-superopt` counterexamples
    and apply RLCD temperature+bias calibration folded into `w2, b2`.
    """
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)

    H = h_states.detach().float()
    Y = labels.detach().float().view(-1)
    W = (
        sample_weights.detach().float().view(-1)
        if sample_weights is not None
        else torch.ones_like(Y)
    )
    n = H.shape[0]
    if n < 6:
        cal = calibrate_value_head_rlcd(value_head, H.to(device), Y.to(device), n_bins=n_bins)
        return {"n_samples": n, "val_acc": 0.0, **cal}

    perm = rng.permutation(n)
    n_cal = max(4, min(n // 2, int(n * 0.25)))
    cal_idx = torch.as_tensor(perm[:n_cal], dtype=torch.long)
    trn_idx = torch.as_tensor(perm[n_cal:], dtype=torch.long)

    H_trn, Y_trn, W_trn = H[trn_idx].to(device), Y[trn_idx].to(device), W[trn_idx].to(device)
    H_cal, Y_cal = H[cal_idx].to(device), Y[cal_idx].to(device)

    opt = torch.optim.AdamW(value_head.parameters(), lr=lr, weight_decay=1e-2)
    best_loss = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in value_head.state_dict().items()}

    for _ in range(1, epochs + 1):
        value_head.train()
        order = torch.randperm(H_trn.shape[0], device=device)
        for s in range(0, H_trn.shape[0], batch_size):
            b = order[s : s + batch_size]
            logits = value_head.logits(H_trn[b])
            per_ex = F.binary_cross_entropy_with_logits(logits, Y_trn[b], reduction="none")
            loss = (per_ex * W_trn[b]).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(value_head.parameters(), 2.0)
            opt.step()

        value_head.eval()
        with torch.no_grad():
            vlogits = value_head.logits(H_cal)
            vloss = float(F.binary_cross_entropy_with_logits(vlogits, Y_cal).item())
            if vloss < best_loss:
                best_loss = vloss
                best_state = {k: v.detach().cpu().clone() for k, v in value_head.state_dict().items()}

    value_head.load_state_dict(best_state)
    cal_metrics = calibrate_value_head_rlcd(
        value_head,
        H_cal,
        Y_cal,
        n_bins=n_bins,
        fold_into_weights=True,
    )
    with torch.no_grad():
        probs_cal = value_head.predict_prob(H_cal)
        val_acc = float(((probs_cal >= 0.5).float() == Y_cal).float().mean().item())

    return {
        "n_samples": n,
        "n_cal_samples": int(n_cal),
        "val_bce": round(best_loss, 5),
        "val_acc": round(val_acc, 4),
        **cal_metrics,
    }


@torch.no_grad()
def select_best_loopcd_candidate(
    h_final: torch.Tensor,
    h_prev: torch.Tensor,
    value_head: LatentValueCriticHead,
    omegas: Sequence[float] = (0.0, 0.10, 0.20),
    rms_match: bool = True,
) -> dict[str, Any]:
    """Exact hidden-space `LoopCD` candidate search simulator matching CERE `critic_search_select`.

    For each contrastive strength `ω in omegas`:
      1. `h_cand(ω) = h_final + ω * (h_final - h_prev)`
      2. If `rms_match=True`, rescale `h_cand(ω)` to match `rms(h_final)` (matching `loop_cd_rms_match`).
      3. Score with calibrated `value_head.predict_prob(h_cand(ω))`.
    Selects `ω* = argmax_ω V(h_cand(ω))` per sample.
    """
    if not omegas:
        raise ValueError("omegas must be non-empty")

    single_vec = h_final.ndim == 1
    hf = h_final.float().unsqueeze(0) if single_vec else h_final.float()
    hp = h_prev.float().unsqueeze(0) if h_prev.ndim == 1 else h_prev.float()
    if hf.shape != hp.shape:
        raise ValueError(f"h_final shape {tuple(hf.shape)} != h_prev shape {tuple(hp.shape)}")

    diff = hf - hp
    ref_rms = hf.pow(2).mean(dim=-1, keepdim=True).add(RMS_EPS).sqrt()

    candidates: list[torch.Tensor] = []
    scores_list: list[torch.Tensor] = []
    for w in omegas:
        cand = hf + float(w) * diff
        if rms_match and float(w) != 0.0:
            cand_rms = cand.pow(2).mean(dim=-1, keepdim=True).add(RMS_EPS).sqrt()
            cand = cand * (ref_rms / cand_rms)
        sc = value_head.predict_prob(cand).view(-1)  # [B]
        candidates.append(cand)
        scores_list.append(sc)

    # [B, K]
    score_mat = torch.stack(scores_list, dim=-1)
    cand_stack = torch.stack(candidates, dim=1)  # [B, K, ...]
    best_idx = score_mat.argmax(dim=-1)  # [B]

    batch_idx = torch.arange(hf.shape[0], device=hf.device)
    best_h = cand_stack[batch_idx, best_idx]
    best_scores = score_mat[batch_idx, best_idx]
    omega_vals = [float(w) for w in omegas]
    best_omegas = [omega_vals[int(i)] for i in best_idx.cpu().tolist()]

    if single_vec:
        return {
            "best_h": best_h.squeeze(0),
            "best_omega": best_omegas[0],
            "best_score": float(best_scores[0].item()),
            "best_index": int(best_idx[0].item()),
            "candidate_scores": {w: float(score_mat[0, k].item()) for k, w in enumerate(omega_vals)},
        }

    return {
        "best_h": best_h,
        "best_omegas": best_omegas,
        "best_scores": best_scores,
        "best_indices": best_idx,
        "candidate_scores": {w: score_mat[:, k] for k, w in enumerate(omega_vals)},
    }


# ===========================================================================
# Checkpoint Warm-Start & Atomic Export
# ===========================================================================


def resolve_v4_base_checkpoint(
    base_ckpt: Path | None = None,
    base_meta: Path | None = None,
) -> tuple[Path | None, Path | None]:
    """Warm-start resolver: explicit -> v3 -> v2 -> v1 (`ckpt_final`) -> None (synthetic)."""
    if base_ckpt is not None:
        return base_ckpt, (base_meta or base_ckpt.with_suffix(".json"))
    for ckpt, meta in (
        (V3_CKPT_PATH, V3_META_PATH),
        (V2_CKPT_PATH, V2_META_PATH),
        (V1_CKPT_PATH, V1_META_PATH),
    ):
        if ckpt.is_file():
            return ckpt, meta
    return None, None


def merge_and_export_v4_checkpoint(
    *,
    base_tensors: dict[str, torch.Tensor],
    base_meta: dict[str, Any],
    adapter: HierarchicalLoopAdapter,
    hgate: HaltingGate4Gear,
    router: DiverseMoERouter,
    value_head: LatentValueCriticHead,
    out_dir: Path,
    metrics: dict[str, Any],
    ckpt_name: str = "ckpt_coder_v4.safetensors",
) -> tuple[Path, Path]:
    """Merge all 4 Pillar v4 tensors onto base loop adapter and export atomically."""
    merged = {k: v.detach().cpu().contiguous() for k, v in base_tensors.items()}
    merged.update(adapter.export_flat_dict())
    merged.update(hgate.export_flat_dict())
    merged.update(router.export_flat_dict())
    merged.update(value_head.export_flat_dict())

    gate_delta_folded = False
    if adapter.gate_deltas is not None:
        gd_s = adapter.gate_deltas.g_state_pass_delta.detach().cpu().to(torch.float32)
        gd_m = adapter.gate_deltas.g_mix_pass_delta.detach().cpu().to(torch.float32)
        if "workspace_entry.g_state_pass" in merged and merged["workspace_entry.g_state_pass"].shape == gd_s.shape:
            merged["workspace_entry.g_state_pass"] = (
                merged["workspace_entry.g_state_pass"].float() + gd_s
            ).contiguous().to(torch.float32)
            gate_delta_folded = True
        else:
            merged["workspace_entry.g_state_pass_delta"] = gd_s.contiguous()
        if "workspace_entry.g_mix_pass" in merged and merged["workspace_entry.g_mix_pass"].shape == gd_m.shape:
            merged["workspace_entry.g_mix_pass"] = (
                merged["workspace_entry.g_mix_pass"].float() + gd_m
            ).contiguous().to(torch.float32)
            gate_delta_folded = True
        else:
            merged["workspace_entry.g_mix_pass_delta"] = gd_m.contiguous()

    out_dir.mkdir(parents=True, exist_ok=True)
    out_st = out_dir / ckpt_name
    tmp_st = out_dir / f".{ckpt_name}.tmp"
    save_file(merged, str(tmp_st))
    tmp_st.replace(out_st)

    t12, t23, t34 = hgate.thresholds()
    meta = dict(base_meta)
    meta["version"] = 4
    meta["arch"] = meta.get("arch", "qwen4_exp")
    meta["loop_config"] = adapter.build_loop_config_metadata(meta.get("loop_config"))
    meta["loop_config"]["loop_cd_critic_search"] = True
    meta["loop_config"]["loop_cd_omegas"] = [0.0, 0.10, 0.20]
    meta["loop_config"]["diverse_moe_router"] = True
    meta["loop_config"]["token_halting_4gear"] = True

    meta["coder_v4"] = {
        **metrics,
        "loop_topology": adapter.topology,
        "gate_delta_folded": gate_delta_folded,
        "halting_gate_4gear": {
            "tau_1_to_2": round(float(t12.item()), 5),
            "tau_2_to_3": round(float(t23.item()), 5),
            "tau_3_to_4": round(float(t34.item()), 5),
            **(metrics.get("halting_4gear") or {}),
        },
        "diverse_moe_router": metrics.get("diverse_moe_router") or {},
        "value_head_rlcd": metrics.get("value_head_rlcd") or {},
        "adapter_bytes": int(out_st.stat().st_size),
    }

    out_json = out_st.with_suffix(".json")
    tmp_json = out_dir / f".{out_json.name}.tmp"
    tmp_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    tmp_json.replace(out_json)
    return out_st, out_json


# ===========================================================================
# Unified 4-Pillar Trainer (`train_v4_from_activations`)
# ===========================================================================


def train_v4_from_activations(
    *,
    head: FrozenFinalHead,
    t2_recs: list[dict[str, Any]],
    t1_recs: list[dict[str, Any]],
    base_tensors: dict[str, torch.Tensor],
    base_meta: dict[str, Any],
    out_dir: Path,
    device: torch.device,
    topology: str = "hierarchical",
    router_logits_p0: torch.Tensor | None = None,
    router_logits_p_base: dict[int, torch.Tensor] | None = None,
    router_hidden_states: torch.Tensor | None = None,
    router_task_utility: torch.Tensor | None = None,
    critic_states: torch.Tensor | None = None,
    critic_labels: torch.Tensor | None = None,
    critic_weights: torch.Tensor | None = None,
    core_len: int = DEFAULT_CORE_LEN,
    num_experts: int = DEFAULT_NUM_EXPERTS,
    top_k: int = DEFAULT_TOP_K,
    critic_hidden: int = DEFAULT_CRITIC_HIDDEN,
    enable_gate_deltas: bool = False,
    enable_router_lora: bool = False,
    epochs: int = 8,
    halt_epochs: int = 40,
    router_epochs: int = 35,
    critic_epochs: int = 45,
    lr: float = 3e-3,
    dpo_beta: float = 0.25,
    sft_weight: float = 0.25,
    direct_kl_weight: float = 0.50,
    gate_l2: float = 0.05,
    gate_clip: float = 0.30,
    gate_delta_clip: float = 0.15,
    target_t1_rate: float = 0.72,
    seed: int = 42,
    ckpt_name: str = "ckpt_coder_v4.safetensors",
) -> dict[str, Any]:
    """Train all 4 neural v4 components end-to-end (pure PyTorch; CPU-safe)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.perf_counter()

    dapo_pairs = [r for r in t2_recs if r.get("kind") == "dapo_pair"]
    direct_recs = [r for r in t2_recs if r.get("kind") == "direct_sft"]
    t1_by_id = {r["pair_id"]: r["chosen"] for r in t1_recs if "pair_id" in r and "chosen" in r}

    if not dapo_pairs:
        raise ValueError("No dapo_pair records supplied to train_v4_from_activations")

    # ---- Step 1: Reference log-probs & exact per-token oracle Δ_loop(t) = NLL_T1(t) - NLL_T2(t) ----
    tok_acts_list: list[torch.Tensor] = []
    tok_deltas_list: list[torch.Tensor] = []
    derived_critic_h: list[torch.Tensor] = []
    derived_critic_y: list[float] = []

    with torch.no_grad():
        for p in dapo_pairs:
            for side, lbl in (("chosen", 1.0), ("rejected", 0.0)):
                item = p[side]
                coda = item["resp_acts"][:, -1, :].to(device)
                tgt = item["targets"].to(device)
                lp = head.token_logprobs(coda, tgt)
                item["ref_logp_sum"] = float(lp.sum().item())
                item["ref_nll_mean"] = float(-lp.mean().item())
                # Also collect pooled sequence representations for critic fallback
                derived_critic_h.append(coda.mean(dim=0).detach().cpu())
                derived_critic_y.append(lbl)

        all_for_halt = [(p["pair_id"], p["chosen"]) for p in dapo_pairs] + [
            (d["pair_id"], d["chosen"]) for d in direct_recs
        ]
        for pid, item_t2 in all_for_halt:
            if pid not in t1_by_id:
                continue
            item_t1 = t1_by_id[pid]
            n_min = min(item_t2["targets"].shape[0], item_t1["targets"].shape[0])
            if n_min < 2:
                continue
            coda2 = item_t2["resp_acts"][:n_min, -1, :].to(device)
            coda1 = item_t1["resp_acts"][:n_min, -1, :].to(device)
            tgt = item_t2["targets"][:n_min].to(device)
            nll2_tok = -head.token_logprobs(coda2, tgt)
            nll1_tok = -head.token_logprobs(coda1, tgt)
            delta_tok = (nll1_tok - nll2_tok).detach().cpu()  # [n_min]
            # Per-token pass-0 state (or anchor) drives token-level halting probe
            probe_acts = item_t2["resp_acts"][:n_min, 1, :].detach().cpu()
            tok_acts_list.append(probe_acts)
            tok_deltas_list.append(delta_tok)

    # ---- Step 2 (Pillar 3): Train Dual-Scale Hierarchical / Single AttnRes Adapter ----
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(dapo_pairs))
    n_val = max(1, min(len(dapo_pairs) // 2, max(2, int(len(dapo_pairs) * 0.15))))
    val_pairs = [dapo_pairs[i] for i in perm[:n_val]]
    trn_pairs = [dapo_pairs[i] for i in perm[n_val:]] or val_pairs

    adapter = HierarchicalLoopAdapter(
        hc=head.hc,
        hidden=head.hidden,
        topology=topology,
        enable_gate_deltas=enable_gate_deltas,
    ).to(device)
    warm_attnres = adapter.warm_start_from_dict(base_tensors)

    @torch.no_grad()
    def eval_pairs(pairs: list[dict[str, Any]]) -> dict[str, float]:
        wins = 0
        margins = []
        nlls = []
        for p in pairs:
            c, r = p["chosen"], p["rejected"]
            hc_out = adapter(c["resp_acts"].to(device))
            hr_out = adapter(r["resp_acts"].to(device))
            mc = float(head.token_logprobs(hc_out, c["targets"].to(device)).mean().item())
            mr = float(head.token_logprobs(hr_out, r["targets"].to(device)).mean().item())
            if mc > mr:
                wins += 1
            margins.append(mc - mr)
            nlls.append(-mc)
        direct_kl_val = 0.0
        if direct_recs:
            kls = []
            for d in direct_recs[:16]:
                acts = d["chosen"]["resp_acts"].to(device)
                kls.append(float(head.kl_divergence(acts[:, -1, :], adapter(acts)).item()))
            direct_kl_val = float(np.mean(kls))
        return {
            "pref_acc": wins / max(1, len(pairs)),
            "mean_margin": float(np.mean(margins)),
            "chosen_nll": float(np.mean(nlls)),
            "direct_kl": direct_kl_val,
            **adapter.gate_stats(),
        }

    base_val = eval_pairs(val_pairs)
    gate_params = [st.gate for _, st in adapter._named_stages()]
    other_params = []
    for _, st in adapter._named_stages():
        other_params.extend([st.query, st.norm])
    param_groups: list[dict[str, Any]] = [
        {"params": gate_params, "lr": lr, "weight_decay": 0.0},
        {"params": other_params, "lr": lr * 1.5, "weight_decay": 1e-4},
    ]
    if adapter.gate_deltas is not None:
        param_groups.append(
            {"params": list(adapter.gate_deltas.parameters()), "lr": lr * 0.5, "weight_decay": 0.0}
        )
    opt = torch.optim.AdamW(param_groups)
    accum = min(4, max(1, len(trn_pairs)))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, epochs * max(1, (len(trn_pairs) + accum - 1) // accum))
    )

    best_score = base_val["mean_margin"] - 0.15 * base_val["chosen_nll"] - 0.5 * base_val["direct_kl"]
    best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
    best_val = dict(base_val)

    for _ in range(1, epochs + 1):
        adapter.train()
        order = rng.permutation(len(trn_pairs))
        opt.zero_grad()
        for step_idx, idx in enumerate(order):
            p = trn_pairs[idx]
            c, r = p["chosen"], p["rejected"]
            rw = max(0.25, min(2.0, float(p.get("reward_weight", 1.0))))

            hc_out = adapter(c["resp_acts"].to(device))
            hr_out = adapter(r["resp_acts"].to(device))
            lpc = head.token_logprobs(hc_out, c["targets"].to(device))
            lpr = head.token_logprobs(hr_out, r["targets"].to(device))

            delta_c = lpc.mean() - (-c["ref_nll_mean"])
            delta_r = lpr.mean() - (-r["ref_nll_mean"])
            loss_dpo = rw * (-F.logsigmoid(dpo_beta * 25.0 * (delta_c - delta_r)))
            loss_sft = -lpc.mean()
            loss_reg = gate_l2 * adapter.gate_l2_penalty()

            loss_direct_kl = torch.tensor(0.0, device=device)
            if direct_recs and direct_kl_weight > 0.0:
                d_rec = direct_recs[int(rng.randint(0, len(direct_recs)))]
                d_acts = d_rec["chosen"]["resp_acts"].to(device)
                loss_direct_kl = head.kl_divergence(d_acts[:, -1, :], adapter(d_acts))

            loss = (loss_dpo + sft_weight * loss_sft + direct_kl_weight * loss_direct_kl + loss_reg) / accum
            loss.backward()

            if (step_idx + 1) % accum == 0 or (step_idx + 1) == len(order):
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                opt.step()
                sched.step()
                adapter.clamp_gates(gate_clip=gate_clip, gate_delta_clip=gate_delta_clip)
                opt.zero_grad()

        adapter.eval()
        vm = eval_pairs(val_pairs)
        score = vm["mean_margin"] - 0.15 * vm["chosen_nll"] - 0.5 * vm["direct_kl"]
        if score > best_score and vm["chosen_nll"] <= base_val["chosen_nll"] + 0.08:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
            best_val = dict(vm)

    adapter.load_state_dict(best_state)
    final_trn = eval_pairs(trn_pairs)

    # ---- Step 3 (Pillar 1): Train Token-Level 4-Gear HaltingGate ----
    hgate = HaltingGate4Gear(hc=head.hc, hidden=head.hidden, mlp_hidden=DEFAULT_HALT_HIDDEN).to(device)
    warm_halt = hgate.warm_start_from_dict(base_tensors)
    if tok_acts_list:
        X_tok = torch.cat(tok_acts_list, dim=0)
        D_tok = torch.cat(tok_deltas_list, dim=0)
        halt_metrics = train_token_halting_gate_4gear(
            hgate=hgate,
            token_acts=X_tok,
            token_deltas=D_tok,
            device=device,
            epochs=halt_epochs,
            target_t1_rate=target_t1_rate,
            seed=seed,
        )
    else:
        halt_metrics = {"n_tokens": 0, "t1_exit_rate": 0.0, "val_acc_4gear": 0.0}

    # ---- Step 4 (Pillar 2): Train Cross-Pass Diverse MoE Router ----
    router = DiverseMoERouter(
        core_len=core_len,
        num_experts=num_experts,
        hidden=head.hidden,
        enable_gate_lora=enable_router_lora,
    ).to(device)
    warm_router = router.warm_start_from_dict(base_tensors)
    if router_logits_p0 is not None:
        router_metrics = train_diverse_moe_router(
            router=router,
            logits_p0=router_logits_p0,
            logits_p_base=router_logits_p_base,
            hidden_states=router_hidden_states,
            expert_task_utility=router_task_utility,
            device=device,
            top_k=top_k,
            epochs=router_epochs,
            seed=seed,
        )
    else:
        router_metrics = {"skipped": True, "core_len": core_len, "num_experts": num_experts}

    # ---- Step 5 (Pillar 4): Train & RLCD-Calibrate In-Loop Latent Value/Critic Head ----
    value_head = LatentValueCriticHead(
        hc=head.hc,
        hidden=head.hidden,
        critic_hidden=critic_hidden,
    ).to(device)
    warm_critic = value_head.warm_start_from_dict(base_tensors)
    if critic_states is not None and critic_labels is not None:
        c_H, c_Y, c_W = critic_states, critic_labels, critic_weights
    elif derived_critic_h:
        c_H = torch.stack(derived_critic_h, dim=0)
        c_Y = torch.tensor(derived_critic_y, dtype=torch.float32)
        c_W = None
    else:
        c_H, c_Y, c_W = None, None, None

    if c_H is not None and c_Y is not None:
        critic_metrics = train_latent_value_critic(
            value_head=value_head,
            h_states=c_H,
            labels=c_Y,
            sample_weights=c_W,
            device=device,
            epochs=critic_epochs,
            seed=seed,
        )
    else:
        critic_metrics = {"skipped": True}

    metrics = {
        "n_dapo_pairs": len(dapo_pairs),
        "n_direct_sft": len(direct_recs),
        "warm_start_attnres": warm_attnres,
        "warm_start_halting": warm_halt,
        "warm_start_router": warm_router,
        "warm_start_critic": warm_critic,
        "loop_topology": topology,
        "enable_gate_deltas": enable_gate_deltas,
        "enable_router_lora": enable_router_lora,
        "direct_kl_weight": direct_kl_weight,
        "base_val": base_val,
        "best_val": best_val,
        "final_trn": final_trn,
        "halting_4gear": halt_metrics,
        "diverse_moe_router": router_metrics,
        "value_head_rlcd": critic_metrics,
        "train_wall_s": round(time.perf_counter() - t0, 2),
    }

    out_st, out_json = merge_and_export_v4_checkpoint(
        base_tensors=base_tensors,
        base_meta=base_meta,
        adapter=adapter,
        hgate=hgate,
        router=router,
        value_head=value_head,
        out_dir=out_dir,
        metrics=metrics,
        ckpt_name=ckpt_name,
    )
    return {
        "out_safetensors": str(out_st),
        "out_json": str(out_json),
        "metrics": metrics,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train Axon Looped-Qwen3.8-Coder-v4 (Pillars 1-4)")
    ap.add_argument("--t2-acts", type=Path, required=True)
    ap.add_argument("--t1-acts", type=Path, required=True)
    ap.add_argument("--router-acts", type=Path, default=None, help="Optional saved router logits dict (.pt)")
    ap.add_argument("--critic-data", type=Path, default=None, help="Optional saved critic trajectories dict (.pt)")
    ap.add_argument("--base-ckpt", type=Path, default=None, help="Warm-start ckpt (v3 -> v2 -> v1)")
    ap.add_argument("--base-meta", type=Path, default=None)
    ap.add_argument("--base-model-dir", type=Path, default=BASE_MODEL_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--topology", choices=["single", "hierarchical"], default="hierarchical")
    ap.add_argument("--device", default="auto", help="cpu | cuda:0 | auto")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--halt-epochs", type=int, default=40)
    ap.add_argument("--router-epochs", type=int, default=35)
    ap.add_argument("--critic-epochs", type=int, default=45)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--dpo-beta", type=float, default=0.25)
    ap.add_argument("--sft-weight", type=float, default=0.25)
    ap.add_argument("--direct-kl-weight", type=float, default=0.50)
    ap.add_argument("--target-t1-rate", type=float, default=0.72)
    ap.add_argument("--enable-gate-deltas", action="store_true")
    ap.add_argument("--enable-router-lora", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.device == "auto":
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(args.device)

    base_ckpt, base_meta_path = resolve_v4_base_checkpoint(args.base_ckpt, args.base_meta)
    base_tensors = load_file(str(base_ckpt)) if (base_ckpt is not None and base_ckpt.is_file()) else {}
    base_meta = (
        json.loads(base_meta_path.read_text(encoding="utf-8"))
        if (base_meta_path is not None and base_meta_path.is_file())
        else {}
    )

    head = FrozenFinalHead.from_model_dir(args.base_model_dir, dev).eval()
    for p in head.parameters():
        p.requires_grad_(False)

    t2_recs: list[dict[str, Any]] = torch.load(args.t2_acts, map_location="cpu", weights_only=False)
    t1_recs: list[dict[str, Any]] = torch.load(args.t1_acts, map_location="cpu", weights_only=False)

    router_p0 = None
    router_p_base = None
    router_h = None
    if args.router_acts is not None and args.router_acts.is_file():
        rd = torch.load(args.router_acts, map_location="cpu", weights_only=False)
        router_p0 = rd.get("logits_p0")
        router_p_base = rd.get("logits_p_base")
        router_h = rd.get("hidden_states")

    c_states = None
    c_labels = None
    c_weights = None
    if args.critic_data is not None and args.critic_data.is_file():
        cd = torch.load(args.critic_data, map_location="cpu", weights_only=False)
        c_states = cd.get("states")
        c_labels = cd.get("labels")
        c_weights = cd.get("weights")

    res = train_v4_from_activations(
        head=head,
        t2_recs=t2_recs,
        t1_recs=t1_recs,
        base_tensors=base_tensors,
        base_meta=base_meta,
        out_dir=args.out_dir,
        device=dev,
        topology=args.topology,
        router_logits_p0=router_p0,
        router_logits_p_base=router_p_base,
        router_hidden_states=router_h,
        critic_states=c_states,
        critic_labels=c_labels,
        critic_weights=c_weights,
        enable_gate_deltas=args.enable_gate_deltas,
        enable_router_lora=args.enable_router_lora,
        epochs=args.epochs,
        halt_epochs=args.halt_epochs,
        router_epochs=args.router_epochs,
        critic_epochs=args.critic_epochs,
        lr=args.lr,
        dpo_beta=args.dpo_beta,
        sft_weight=args.sft_weight,
        direct_kl_weight=args.direct_kl_weight,
        target_t1_rate=args.target_t1_rate,
        seed=args.seed,
    )
    print(json.dumps(res, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
