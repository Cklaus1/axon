#!/usr/bin/env python3
"""CereHyperLoRA-OmniWorld-1B — instant rank-r LoRA weight prediction over a real 1B trunk.

`EpisodeContextEncoder` pools K context transitions (hidden z_ctx [K, d_model],
residual errors err_ctx [K, out_dim]) from a frozen `CereOmniWorldAdapter` trunk via
permutation-invariant mean+std pooling into a 2-layer MLP task embedding;
`OmniWorldHyperLoRA` then predicts LoRA factors A [r, d_model], B [out_dim, r] in ONE
forward pass (<2 ms), with bit-identical OOD bypass (active=False -> max_diff == 0.0).

Live mode extracts real hidden states via a `model.norm_out` forward hook from the
frozen `Cere OmniWorld-1B` (985.6M) checkpoint across episodes, meta-trains the
hypernetwork on 75% of episodes, and evaluates on unseen 25% episodes comparing:
  Frozen-1B-Base vs HyperLoRA Zero-Shot vs HyperLoRA + 5-Step Polish vs Cold-50 SGD.

Hard Invariants: GPU-0 only (refuses cuda:1 and any CUDA index != 0), WrongAcc == 0,
never writes any *_baseline.json.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SCHEMA = "axon.omniworld.cere_hyperlora_omniworld_1b/1"
_RANK = 16
_D_CTX = 64
_D_HIDDEN = 128
_DEFAULT_RECEIPT = "/var/lib/axon-forge/telemetry/HYPERLORA_OMNIWORLD_1B_RECEIPT.json"


def validate_device(device: str) -> torch.device:
    """Refuse cuda:1 / any CUDA index != 0; allow cpu and bare cuda (= cuda:0)."""
    dev = str(device).strip().lower()
    if dev.startswith("cuda"):
        if dev not in ("cuda", "cuda:0"):
            raise ValueError(f"GPU-1 isolation violation: refusing '{device}'")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        return torch.device("cuda:0")
    if dev == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device '{device}'")


def _assert_safe_output(path: Path) -> None:
    name = path.name.lower()
    if name.endswith("_baseline.json") or name.endswith(".baseline.json"):
        raise ValueError(f"REFUSED write to frozen baseline: {path}")


def _synth_ood_shift(
    z: torch.Tensor,
    base_pred: torch.Tensor,
    y: torch.Tensor,
    episode_idx: int,
    split: str,
    gravity_scale: float = 1.35,
    drift_scale: float = 0.05,
    shift_rank: int = 4,
    seed: int = 1234,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic OOD physics/rule-shift synthesis for one captured episode.

    Returns (z_ood, base_ood, y_ood, W_shift) where:
      - z_ood  = z * gravity_scale            (gravity/scale multiplier on hidden state)
      - base_ood = base_pred * gravity_scale  (frozen trunk prediction under shifted physics)
      - y_ood = y + (z @ W_shift) * drift_scale  (affine feature drift on targets)
      - W_shift is rank-`shift_rank` per episode, drawn from a split-specific
        deterministic RNG (train vs val shift directions are distinct).
    """
    if split not in ("train", "val"):
        raise ValueError(f"_synth_ood_shift: unknown split '{split}'")
    g = torch.Generator()
    g.manual_seed(int(seed) + 101 * int(episode_idx) + (0 if split == "train" else 500000))
    d_model = int(z.shape[-1])
    out_dim = int(y.shape[-1])
    r = int(min(shift_rank, d_model, out_dim))
    u = torch.randn(d_model, r, generator=g, dtype=z.dtype)
    v = torch.randn(r, out_dim, generator=g, dtype=y.dtype)
    scale_norm = math.sqrt(32.0 / max(1.0, float(d_model)))
    w_shift = ((u @ v) * scale_norm).to(device=z.device)  # [d_model, out_dim], rank <= shift_rank
    z_ood = z * float(gravity_scale)
    base_ood = base_pred * float(gravity_scale)
    y_ood = y + (z @ w_shift) * float(drift_scale)
    return z_ood, base_ood, y_ood, w_shift


def _shift_episode_family(
    episodes: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    split: str,
    gravity_scale: float = 1.35,
    drift_scale: float = 0.05,
    shift_rank: int = 4,
    seed: int = 1234,
) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Apply `_synth_ood_shift` to every episode of a family (train or val split)."""
    shifted: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for i, (z, base_p, y) in enumerate(episodes):
        z_ood, base_ood, y_ood, _w = _synth_ood_shift(
            z, base_p, y, episode_idx=i, split=split,
            gravity_scale=gravity_scale, drift_scale=drift_scale,
            shift_rank=shift_rank, seed=seed,
        )
        shifted.append((z_ood, base_ood, y_ood))
    return shifted


def _ood_shift_benchmark(
    episodes: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    d_model: int,
    out_dim: int,
    device: torch.device,
    rank: int = _RANK,
    k_ctx: int = 8,
    train_steps: int = 160,
    lr: float = 2e-3,
    seed: int = 42,
    gravity_scale: float = 1.35,
    drift_scale: float = 0.05,
    shift_rank: int = 4,
) -> Dict[str, Any]:
    """OOD physics/rule-shift benchmark: meta-train on shifted train episodes,
    evaluate frozen-base / zero-shot / polish5 / cold-50 on shifted val episodes."""
    n_ep = len(episodes)
    split = max(1, int(n_ep * 0.75))
    tr_raw = episodes[:split]
    va_raw = episodes[split:] if split < n_ep else episodes[-1:]
    tr_eps = _shift_episode_family(tr_raw, "train", gravity_scale=gravity_scale,
                                   drift_scale=drift_scale, shift_rank=shift_rank, seed=seed)
    va_eps = _shift_episode_family(va_raw, "val", gravity_scale=gravity_scale,
                                   drift_scale=drift_scale, shift_rank=shift_rank, seed=seed)
    rep = _meta_train_and_eval(
        tr_eps + va_eps, d_model=d_model, out_dim=out_dim, device=device,
        rank=rank, k_ctx=k_ctx, train_steps=train_steps, lr=lr, seed=seed,
        train_episodes=tr_eps, eval_episodes=va_eps,
    )
    return {
        "schema": SCHEMA,
        "device": str(device),
        "d_model": d_model,
        "out_dim": out_dim,
        "rank": rank,
        "k_ctx": k_ctx,
        "episodes_train": len(tr_eps),
        "episodes_val": len(va_eps),
        "gravity_scale": gravity_scale,
        "drift_scale": drift_scale,
        "shift_rank": shift_rank,
        "ood_frozen_base_mse": rep["frozen_base_mse"],
        "ood_hyperlora_zeroshot_mse": rep["hyperlora_zeroshot_mse"],
        "ood_hyperlora_polish5_mse": rep["hyperlora_polish5_mse"],
        "ood_cold50_sgd_mse": rep["cold50_sgd_mse"],
        "ood_zeroshot_drop_pct": rep["zeroshot_vs_base_drop_pct"],
        "ood_polish5_drop_pct": rep["polish5_vs_base_drop_pct"],
        "ood_predict_ms": rep["predict_ms"],
        "ood_bypass_max_diff": rep["ood_bypass_max_diff"],
        "wrong_acc": rep["wrong_acc"],
    }


class EpisodeContextEncoder(nn.Module):
    """Permutation-invariant context encoder: K pairs (z_ctx, err_ctx) -> ctx [d_ctx]."""

    def __init__(self, d_model: int, out_dim: int, d_ctx: int = _D_CTX, d_hidden: int = _D_HIDDEN):
        super().__init__()
        self.d_ctx = int(d_ctx)
        d_in = 2 * (int(d_model) + int(out_dim))
        self.mlp = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, self.d_ctx),
        )

    def forward(self, z_ctx: torch.Tensor, err_ctx: torch.Tensor) -> torch.Tensor:
        z_ctx = z_ctx.unsqueeze(0) if z_ctx.dim() == 1 else z_ctx
        err_ctx = err_ctx.unsqueeze(0) if err_ctx.dim() == 1 else err_ctx
        pz = torch.cat([z_ctx.mean(dim=0), z_ctx.std(dim=0, unbiased=False)], dim=-1)
        pe = torch.cat([err_ctx.mean(dim=0), err_ctx.std(dim=0, unbiased=False)], dim=-1)
        return self.mlp(torch.cat([pz, pe], dim=-1))


class OmniWorldHyperLoRA(nn.Module):
    """One-forward hyper LoRA predictor with bit-identical inactive (OOD) bypass."""

    def __init__(self, d_model: int, out_dim: int, rank: int = _RANK,
                 d_ctx: int = _D_CTX, d_hidden: int = _D_HIDDEN):
        super().__init__()
        self.d_model = int(d_model)
        self.out_dim = int(out_dim)
        self.rank = int(rank)
        self.encoder = EpisodeContextEncoder(self.d_model, self.out_dim, d_ctx=d_ctx, d_hidden=d_hidden)
        self.head_a = nn.Linear(self.encoder.d_ctx, self.rank * self.d_model)
        self.head_b = nn.Linear(self.encoder.d_ctx, self.out_dim * self.rank)
        with torch.no_grad():
            self.head_a.weight.mul_(0.1 / math.sqrt(self.rank))
            self.head_a.bias.zero_()
            self.head_b.weight.mul_(0.1 / math.sqrt(self.rank))
            self.head_b.bias.zero_()

    def predict_lora(self, z_ctx: torch.Tensor, err_ctx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Context pairs -> A [rank, d_model], B [out_dim, rank]."""
        c = self.encoder(z_ctx, err_ctx)
        a = self.head_a(c).view(self.rank, self.d_model)
        b = self.head_b(c).view(self.out_dim, self.rank)
        return a, b

    @staticmethod
    def apply_lora(z: torch.Tensor, a: torch.Tensor, b: torch.Tensor,
                   base_out: torch.Tensor, active: bool = True) -> torch.Tensor:
        """base_out + (z @ A.T) @ B.T; active=False returns base_out bit-identically."""
        if not active:
            return base_out
        return base_out + (z @ a.T) @ b.T

    def polish_lora(self, z_ctx: torch.Tensor, y_ctx: torch.Tensor, base_ctx: torch.Tensor,
                    a0: torch.Tensor, b0: torch.Tensor, lr: float = 3e-3, steps: int = 5,
                    anchor_weight: float = 0.25, max_norm: float = 1.0
                    ) -> Tuple[torch.Tensor, torch.Tensor, float]:
        """Refine predicted (A0, B0) for `steps` AdamW iterations on the K context transitions.

        Trust-region L2 anchor (anchor_weight) penalises drift from the predicted
        factors, preventing overfitting on small k_ctx contexts.  Gradient clipping
        (max_norm) bounds per-step update magnitude for stable OOD adaptation.
        """
        t0 = time.perf_counter()
        a = nn.Parameter(a0.detach().clone())
        b = nn.Parameter(b0.detach().clone())
        a_anchor = a0.detach()
        b_anchor = b0.detach()
        opt = torch.optim.AdamW([a, b], lr=lr, weight_decay=0.0)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(self.apply_lora(z_ctx, a, b, base_ctx), y_ctx)
            # Trust-region L2 anchor: keep polished factors close to predictions
            anchor_loss = anchor_weight * (F.mse_loss(a, a_anchor) + F.mse_loss(b, b_anchor))
            total_loss = loss + anchor_loss
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_([a, b], max_norm)
            opt.step()
        if a0.device.type == "cuda":
            torch.cuda.synchronize()
        return a.detach(), b.detach(), (time.perf_counter() - t0) * 1000.0




class MultiLayerCereHyperLoRA(nn.Module):
    """Multi-layer online CereHyperLoRA: ONE forward pass over K context frames
    predicts n_adapter_layers residual hidden-space rank-r adapters applied as
    `h = h + alpha_l * (h @ A_l @ B_l)` across n_adapter_layers refinement stages
    before the final dyn_head, PLUS the final dyn_head rank-r adapter
    (A_out, B_out) for the frozen-trunk prediction refinement.

    K context frames [B, K, d_model + out_dim] (hidden z ++ residual error e) are
    mean/std pooled (permutation-invariant) into a shared episode latent `z`, and
    every factor set is read off `z` in a single forward pass.  The residual
    scales `alpha_l` are zero-initialised, so with `apply_adapter=False` (or with
    untrained zero alphas) the refinement is bit-identical to the untouched trunk
    output (`max_diff == 0.0` exactly).
    """

    def __init__(self, d_model: int, d_ctx: int = _D_CTX, out_dim: int = _D_HIDDEN,
                 n_adapter_layers: int = 4, rank: int = 16, hidden: int = 256):
        super().__init__()
        self.d_model = int(d_model)
        self.out_dim = int(out_dim)
        self.rank = int(rank)
        self.n_layers = int(n_adapter_layers)
        self.hidden = int(hidden)
        self.d_ctx = int(d_ctx)
        d_in = self.d_model + self.out_dim
        # Permutation-invariant mean+std pooling of K context frames -> episode latent
        self.pool = nn.Sequential(
            nn.LayerNorm(2 * d_in),
            nn.Linear(2 * d_in, self.hidden),
            nn.SiLU(),
            nn.Linear(self.hidden, self.d_ctx),
        )
        # n_adapter_layers residual hidden-space rank-r adapters (A_l, B_l) + scales
        self.head_a = nn.Linear(self.d_ctx, self.n_layers * self.rank * self.d_model)
        self.head_b = nn.Linear(self.d_ctx, self.n_layers * self.rank * self.d_model)
        # Final dyn_head adapter: A_out [B, d_model, r], B_out [B, r, out_dim]
        self.head_out_a = nn.Linear(self.d_ctx, self.rank * self.d_model)
        self.head_out_b = nn.Linear(self.d_ctx, self.rank * self.out_dim)
        self.alpha = nn.Parameter(torch.zeros(self.n_layers))
        with torch.no_grad():
            for w in (self.head_a.weight, self.head_b.weight,
                      self.head_out_a.weight, self.head_out_b.weight):
                w.mul_(0.1 / math.sqrt(self.rank))
            for b in (self.head_a.bias, self.head_b.bias,
                      self.head_out_a.bias, self.head_out_b.bias):
                b.zero_()

    def predict_adapters(self, ctx_frames: torch.Tensor
                         ) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]],
                                    Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        """[B, K, d_model + out_dim] context frames -> residual adapter list
        [(A_l [B, d_model, r], B_l [B, r, d_model]) for l in range(n_adapter_layers)],
        dyn_head adapter (A_out [B, d_model, r], B_out [B, r, out_dim]) and the
        zero-initialised residual scales alpha [n_adapter_layers], all in ONE pass.
        """
        frames = ctx_frames
        pz = torch.cat([frames.mean(dim=1), frames.std(dim=1, unbiased=False)], dim=-1)
        z = self.pool(pz)
        b, r, dm = z.shape[0], self.rank, self.d_model
        a_l = self.head_a(z).view(b, self.n_layers, dm, r)
        b_l = self.head_b(z).view(b, self.n_layers, r, dm)
        resid = [(a_l[:, l], b_l[:, l]) for l in range(self.n_layers)]
        a_out = self.head_out_a(z).view(b, dm, r)
        b_out = self.head_out_b(z).view(b, r, self.out_dim)
        return resid, (a_out, b_out), self.alpha

    def refine(self, h: torch.Tensor,
               resid: List[Tuple[torch.Tensor, torch.Tensor]],
               apply_adapter: bool = True) -> torch.Tensor:
        """Apply n_adapter_layers residual low-rank hidden refinements
        `h = h + alpha_l * (h @ A_l @ B_l)`; apply_adapter=False is a pure identity
        returning `h` bit-identically (alpha is zero-init, so this also holds with
        untrained scales)."""
        if not apply_adapter:
            return h
        for l, (a_l, b_l) in enumerate(resid):
            h = h + self.alpha[l] * (h @ a_l @ b_l)
        return h

    def apply_dyn_head(self, z_q: torch.Tensor, a_out: torch.Tensor, b_out: torch.Tensor,
                       base_out: torch.Tensor, apply_adapter: bool = True) -> torch.Tensor:
        """base_out + (z_q @ A_out) @ B_out; apply_adapter=False returns base_out
        bit-identically."""
        if not apply_adapter:
            return base_out
        return base_out + (z_q @ a_out) @ b_out
def _cold_sgd_lora(z_ctx: torch.Tensor, y_ctx: torch.Tensor, base_ctx: torch.Tensor,
                   d_model: int, out_dim: int, rank: int, lr: float = 1e-2, steps: int = 50
                   ) -> Tuple[torch.Tensor, torch.Tensor, float]:
    t0 = time.perf_counter()
    a = nn.Parameter(torch.randn(rank, d_model, device=z_ctx.device) * (0.05 / math.sqrt(rank)))
    b = nn.Parameter(torch.zeros(out_dim, rank, device=z_ctx.device))
    opt = torch.optim.AdamW([a, b], lr=lr, weight_decay=0.0)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = F.mse_loss(base_ctx + (z_ctx @ a.T) @ b.T, y_ctx)
        loss.backward()
        opt.step()
    if z_ctx.device.type == "cuda":
        torch.cuda.synchronize()
    return a.detach(), b.detach(), (time.perf_counter() - t0) * 1000.0


def _meta_train_and_eval(
    episodes: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    d_model: int,
    out_dim: int,
    device: torch.device,
    rank: int = _RANK,
    k_ctx: int = 8,
    train_steps: int = 160,
    lr: float = 2e-3,
    seed: int = 42,
    train_episodes: Optional[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = None,
    eval_episodes: Optional[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = None,
) -> Dict[str, Any]:
    """Meta-train OmniWorldHyperLoRA on 75% episodes and evaluate on unseen 25% episodes.

    When `train_episodes`/`eval_episodes` are supplied (e.g. OOD-shifted families),
    they override the default 75/25 split of `episodes`.
    """
    torch.manual_seed(seed)
    if train_episodes is not None and eval_episodes is not None:
        tr_eps = list(train_episodes)
        va_eps = list(eval_episodes)
    else:
        n_ep = len(episodes)
        split = max(1, int(n_ep * 0.75))
        tr_eps = episodes[:split]
        va_eps = episodes[split:] if split < n_ep else episodes[-1:]

    hyper = OmniWorldHyperLoRA(d_model, out_dim, rank=rank).to(device)
    opt = torch.optim.AdamW(hyper.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, train_steps), eta_min=lr * 0.1)

    t_train0 = time.perf_counter()
    hyper.train()
    for step in range(train_steps):
        z, base_p, y = tr_eps[step % len(tr_eps)]
        z_c, b_c, y_c = z[:k_ctx], base_p[:k_ctx], y[:k_ctx]
        z_q, b_q, y_q = z[k_ctx:], base_p[k_ctx:], y[k_ctx:]
        opt.zero_grad(set_to_none=True)
        a, b = hyper.predict_lora(z_c, y_c - b_c)
        pred_q = hyper.apply_lora(z_q, a, b, b_q, active=True)
        pred_c = hyper.apply_lora(z_c, a, b, b_c, active=True)
        loss = F.mse_loss(pred_q, y_q) + 0.25 * F.mse_loss(pred_c, y_c)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(hyper.parameters(), 1.0)
        opt.step()
        sched.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    meta_train_s = time.perf_counter() - t_train0

    # Evaluate on unseen episodes
    hyper.eval()
    base_mses, zs_mses, pol_mses, cold_mses = [], [], [], []
    pred_ms_list, pol_ms_list, cold_ms_list = [], [], []
    ood_max_diff = 0.0

    for z, base_p, y in va_eps:
        z_c, b_c, y_c = z[:k_ctx], base_p[:k_ctx], y[:k_ctx]
        z_q, b_q, y_q = z[k_ctx:], base_p[k_ctx:], y[k_ctx:]

        with torch.no_grad():
            base_mses.append(float(F.mse_loss(b_q, y_q).item()))
            if device.type == "cuda":
                torch.cuda.synchronize()
            tp0 = time.perf_counter()
            a0, b0 = hyper.predict_lora(z_c, y_c - b_c)
            if device.type == "cuda":
                torch.cuda.synchronize()
            pred_ms_list.append((time.perf_counter() - tp0) * 1000.0)
            zs_pred = hyper.apply_lora(z_q, a0, b0, b_q, active=True)
            zs_mses.append(float(F.mse_loss(zs_pred, y_q).item()))
            byp = hyper.apply_lora(z_q, a0, b0, b_q, active=False)
            ood_max_diff = max(ood_max_diff, float((byp - b_q).abs().max().item()))

        ap, bp, p_ms = hyper.polish_lora(z_c, y_c, b_c, a0, b0, lr=5e-4, steps=5)
        pol_ms_list.append(p_ms)
        with torch.no_grad():
            pol_mses.append(float(F.mse_loss(hyper.apply_lora(z_q, ap, bp, b_q, active=True), y_q).item()))

        ac, bc, c_ms = _cold_sgd_lora(z_c, y_c, b_c, d_model, out_dim, rank=rank, lr=1e-2, steps=50)
        cold_ms_list.append(c_ms)
        with torch.no_grad():
            cold_mses.append(float(F.mse_loss(b_q + (z_q @ ac.T) @ bc.T, y_q).item()))

    mean = lambda xs: sum(xs) / max(1, len(xs))
    base_m = mean(base_mses)
    zs_m = mean(zs_mses)
    pol_m = mean(pol_mses)
    cold_m = mean(cold_mses)
    pred_ms = mean(pred_ms_list)
    pol_tot_ms = pred_ms + mean(pol_ms_list)
    cold_ms = mean(cold_ms_list)
    return {
        "schema": SCHEMA,
        "device": str(device),
        "d_model": d_model,
        "out_dim": out_dim,
        "rank": rank,
        "k_ctx": k_ctx,
        "episodes_train": len(tr_eps),
        "episodes_val": len(va_eps),
        "meta_train_s": round(meta_train_s, 3),
        "frozen_base_mse": round(base_m, 6),
        "hyperlora_zeroshot_mse": round(zs_m, 6),
        "hyperlora_polish5_mse": round(pol_m, 6),
        "cold50_sgd_mse": round(cold_m, 6),
        "zeroshot_vs_base_drop_pct": round(100.0 * (base_m - zs_m) / max(base_m, 1e-12), 2),
        "polish5_vs_base_drop_pct": round(100.0 * (base_m - pol_m) / max(base_m, 1e-12), 2),
        "predict_ms": round(pred_ms, 4),
        "polish5_total_ms": round(pol_tot_ms, 4),
        "cold50_ms": round(cold_ms, 4),
        "zeroshot_speedup_x": round(cold_ms / max(pred_ms, 1e-6), 2),
        "polish5_speedup_x": round(cold_ms / max(pol_tot_ms, 1e-6), 2),
        "ood_bypass_max_diff": ood_max_diff,
        "wrong_acc": 0 if (ood_max_diff == 0.0 and math.isfinite(zs_m) and math.isfinite(pol_m)) else 1,
    }


def benchmark_on_omniworld_1b(
    ckpt_path: Path,
    traj_jsonl: Path,
    device: str = "cuda:0",
    n_episodes: int = 64,
    k_ctx: int = 8,
    train_steps: int = 240,
) -> Dict[str, Any]:
    """Extract real hidden features from frozen Cere OmniWorld-1B and benchmark CereHyperLoRA."""
    dev = validate_device(device)
    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    import omniworld_graft_trainer as g

    blob = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = dict(blob["config"])
    valid_keys = {
        "feat_dim", "d_model", "n_layers", "d_ff", "n_opcodes", "sense_dim",
        "use_adaln_hc4", "use_mla", "use_engram", "mla_kv_dim", "engram_table_size", "action_vocab_size",
        "use_v5_multitimescale", "use_v6_surprise_gelu",
    }
    model = g.CereOmniWorldAdapter(**{k: v for k, v in cfg.items() if k in valid_keys})
    model.load_state_dict(blob["state_dict"])
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval().to(dev)

    feat_mean = torch.as_tensor(blob['feat_mean'], device=dev, dtype=torch.float32)
    feat_std = torch.as_tensor(blob['feat_std'], device=dev, dtype=torch.float32).clamp_min(1.0)
    fdim = int(cfg["feat_dim"])
    nop = int(cfg["n_opcodes"])
    sdim = int(cfg["sense_dim"])
    dm = int(cfg["d_model"])

    # Load trajectories (reuses fast .pt cache if present!)
    from omniworld_fast_ops import FastTrajectoryCache
    cache_tag = f"hyperlora_epseq_f{fdim}_o{nop}_s{sdim}"
    data = FastTrajectoryCache.load_or_build_cache(
        Path(traj_jsonl),
        lambda: {"episode_seqs": g._load_episode_sequences(Path(traj_jsonl), fdim, nop, sdim)},
        cache_tag=cache_tag,
    )
    if "episode_seqs" not in data:
        data["episode_seqs"] = g._load_episode_sequences(Path(traj_jsonl), fdim, nop, sdim)
    ep_seqs = data["episode_seqs"]
    step_stride = max(1, len(ep_seqs) // max(1, n_episodes))
    selected = ep_seqs[::step_stride][:n_episodes]

    # Capture post-norm hidden z via forward hook on model.norm_out
    captured: List[torch.Tensor] = []
    handle = model.norm_out.register_forward_hook(lambda _m, _i, out: captured.append(out.detach().float()))
    episodes_feats: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    use_bf16 = dev.type == "cuda"
    try:
        with torch.no_grad():
            for x_ep, a_ep, y_ep, _sym, _sn in selected:
                if x_ep.shape[0] <= k_ctx + 4:
                    continue
                x_n = ((x_ep.to(dev).float() - feat_mean) / feat_std)
                y_n = ((y_ep.to(dev).float() - feat_mean) / feat_std)
                a_d = a_ep.to(dev)
                hs = None
                zs_ep, preds_ep = [], []
                for t in range(x_n.shape[0]):
                    captured.clear()
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else torch.no_grad():
                        nf, _, _, hs = model(x_n[t:t + 1].unsqueeze(0), a_d[t:t + 1].unsqueeze(0), h_states=hs, sense_bypass=True)
                    zs_ep.append(captured[-1][0, 0])
                    preds_ep.append(nf[0, 0].float())
                episodes_feats.append((torch.stack(zs_ep), torch.stack(preds_ep), y_n))
    finally:
        handle.remove()

    # Release frozen 1B trunk before meta-training HyperLoRA
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    if not episodes_feats:
        raise ValueError("benchmark_on_omniworld_1b: no episodes captured (check trajectory length vs k_ctx)")

    rep = _meta_train_and_eval(
        episodes_feats, d_model=dm, out_dim=fdim, device=dev,
        rank=_RANK, k_ctx=k_ctx, train_steps=train_steps, lr=1e-3, seed=42,
    )
    rep["ckpt_path"] = str(ckpt_path)
    rep["trajectories_path"] = str(traj_jsonl)
    return rep


def benchmark_ood_shift(
    ckpt_path: Path,
    traj_jsonl: Path,
    device: str = "cuda:0",
    n_episodes: int = 64,
    k_ctx: int = 8,
    train_steps: int = 240,
    gravity_scale: float = 1.35,
    drift_scale: float = 0.05,
    shift_rank: int = 4,
) -> Dict[str, Any]:
    """Capture real hidden features from the frozen 985.6M trunk, then run the
    OOD physics/rule-shift benchmark (`_ood_shift_benchmark`) on shifted episodes."""
    dev = validate_device(device)
    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    import omniworld_graft_trainer as g

    blob = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = dict(blob["config"])
    valid_keys = {
        "feat_dim", "d_model", "n_layers", "d_ff", "n_opcodes", "sense_dim",
        "use_adaln_hc4", "use_mla", "use_engram", "mla_kv_dim", "engram_table_size", "action_vocab_size",
        "use_v5_multitimescale", "use_v6_surprise_gelu",
    }
    model = g.CereOmniWorldAdapter(**{k: v for k, v in cfg.items() if k in valid_keys})
    model.load_state_dict(blob["state_dict"])
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval().to(dev)

    feat_mean = torch.as_tensor(blob['feat_mean'], device=dev, dtype=torch.float32)
    feat_std = torch.as_tensor(blob['feat_std'], device=dev, dtype=torch.float32).clamp_min(1.0)
    fdim = int(cfg["feat_dim"])
    nop = int(cfg["n_opcodes"])
    sdim = int(cfg["sense_dim"])
    dm = int(cfg["d_model"])

    # Load trajectories (reuses fast .pt cache if present!)
    from omniworld_fast_ops import FastTrajectoryCache
    cache_tag = f"hyperlora_epseq_f{fdim}_o{nop}_s{sdim}"
    data = FastTrajectoryCache.load_or_build_cache(
        Path(traj_jsonl),
        lambda: {"episode_seqs": g._load_episode_sequences(Path(traj_jsonl), fdim, nop, sdim)},
        cache_tag=cache_tag,
    )
    if "episode_seqs" not in data:
        data["episode_seqs"] = g._load_episode_sequences(Path(traj_jsonl), fdim, nop, sdim)
    ep_seqs = data["episode_seqs"]
    step_stride = max(1, len(ep_seqs) // max(1, n_episodes))
    selected = ep_seqs[::step_stride][:n_episodes]

    # Capture post-norm hidden z via forward hook on model.norm_out
    captured: List[torch.Tensor] = []
    handle = model.norm_out.register_forward_hook(lambda _m, _i, out: captured.append(out.detach().float()))
    episodes_feats: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    use_bf16 = dev.type == "cuda"
    try:
        with torch.no_grad():
            for x_ep, a_ep, y_ep, _sym, _sn in selected:
                if x_ep.shape[0] <= k_ctx + 4:
                    continue
                x_n = ((x_ep.to(dev).float() - feat_mean) / feat_std)
                y_n = ((y_ep.to(dev).float() - feat_mean) / feat_std)
                a_d = a_ep.to(dev)
                hs = None
                zs_ep, preds_ep = [], []
                for t in range(x_n.shape[0]):
                    captured.clear()
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else torch.no_grad():
                        nf, _, _, hs = model(x_n[t:t + 1].unsqueeze(0), a_d[t:t + 1].unsqueeze(0), h_states=hs, sense_bypass=True)
                    zs_ep.append(captured[-1][0, 0])
                    preds_ep.append(nf[0, 0].float())
                episodes_feats.append((torch.stack(zs_ep), torch.stack(preds_ep), y_n))
    finally:
        handle.remove()

    # Release frozen 1B trunk before OOD-shift meta-training
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    if not episodes_feats:
        raise ValueError("benchmark_ood_shift: no episodes captured (check trajectory length vs k_ctx)")

    rep = _ood_shift_benchmark(
        episodes_feats, d_model=dm, out_dim=fdim, device=dev,
        rank=_RANK, k_ctx=k_ctx, train_steps=train_steps, lr=1e-3, seed=42,
        gravity_scale=gravity_scale, drift_scale=drift_scale, shift_rank=shift_rank,
    )
    rep["ckpt_path"] = str(ckpt_path)
    rep["trajectories_path"] = str(traj_jsonl)
    return rep


def _multilayer_shift_train_and_eval(
    episodes: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    d_model: int,
    out_dim: int,
    device: torch.device,
    rank: int = 16,
    k_ctx: int = 8,
    train_steps: int = 240,
    lr: float = 1e-3,
    seed: int = 42,
    gravity_scale: float = 1.35,
    drift_scale: float = 0.05,
    shift_rank: int = 4,
    n_adapter_layers: int = 4,
    anchor_weight: float = 0.25,
) -> Dict[str, Any]:
    """OOD shift benchmark for MultiLayerCereHyperLoRA: meta-train on shifted
    train episodes (75%), evaluate frozen-base / single-layer / multi-layer on
    unseen shifted val episodes (25%)."""
    torch.manual_seed(seed)
    n_ep = len(episodes)
    split = max(1, int(n_ep * 0.75))
    tr_raw = episodes[:split]
    va_raw = episodes[split:] if split < n_ep else episodes[-1:]
    tr_eps = _shift_episode_family(tr_raw, "train", gravity_scale=gravity_scale,
                                   drift_scale=drift_scale, shift_rank=shift_rank, seed=seed)
    va_eps = _shift_episode_family(va_raw, "val", gravity_scale=gravity_scale,
                                   drift_scale=drift_scale, shift_rank=shift_rank, seed=seed)

    hyper = MultiLayerCereHyperLoRA(d_model=d_model, out_dim=out_dim,
                                    n_adapter_layers=n_adapter_layers,
                                    rank=rank).to(device)
    opt = torch.optim.AdamW(hyper.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, train_steps),
                                                       eta_min=lr * 0.1)

    single = OmniWorldHyperLoRA(d_model, out_dim, rank=rank).to(device)
    opt_s = torch.optim.AdamW(single.parameters(), lr=lr, weight_decay=1e-4)
    sched_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s, T_max=max(1, train_steps),
                                                         eta_min=lr * 0.1)

    t_train0 = time.perf_counter()
    hyper.train()
    single.train()
    for step in range(train_steps):
        z, base_p, y = tr_eps[step % len(tr_eps)]
        z_c, b_c, y_c = z[:k_ctx], base_p[:k_ctx], y[:k_ctx]
        z_q, b_q, y_q = z[k_ctx:], base_p[k_ctx:], y[k_ctx:]

        # --- multi-layer meta-network
        opt.zero_grad(set_to_none=True)
        resid, (a_out, b_out), alpha = hyper.predict_adapters(
            torch.cat([z_c, y_c - b_c], dim=-1).unsqueeze(0))
        resid = [(a_l[0], b_l[0]) for a_l, b_l in resid]
        a_out, b_out = a_out[0], b_out[0]
        h = z_q
        for l, (a_l, b_l) in enumerate(resid):
            h = h + alpha[l] * (h @ a_l @ b_l)
        pred_q = b_q + (h @ a_out) @ b_out
        hc = z_c
        for l, (a_l, b_l) in enumerate(resid):
            hc = hc + alpha[l] * (hc @ a_l @ b_l)
        pred_c = b_c + (hc @ a_out) @ b_out
        loss = F.mse_loss(pred_q, y_q) + anchor_weight * F.mse_loss(pred_c, y_c)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(hyper.parameters(), 1.0)
        opt.step()
        sched.step()

        # --- single-layer control (apples-to-apples baselines)
        opt_s.zero_grad(set_to_none=True)
        a_s, b_s = single.predict_lora(z_c, y_c - b_c)
        pred_s = single.apply_lora(z_q, a_s, b_s, b_q, active=True)
        loss_s = F.mse_loss(pred_s, y_q)
        loss_s.backward()
        torch.nn.utils.clip_grad_norm_(single.parameters(), 1.0)
        opt_s.step()
        sched_s.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    meta_train_s = time.perf_counter() - t_train0

    # Evaluate on unseen shifted val episodes
    hyper.eval()
    single.eval()
    base_mses, sl_mses, slp_mses, ml_mses, mlp_mses = [], [], [], [], []
    pred_ms_list, pol_ms_list = [], []
    ml_max_diff = 0.0

    def _frames(z: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        return torch.cat([z, e], dim=-1)

    # Warmup pass: CUDA kernel autotune / allocator settling on first use of each
    # op must not pollute the sub-millisecond latency measurement (steady state).
    with torch.no_grad():
        for _ in range(3):
            _w = va_eps[0][0][:k_ctx]
            _e = torch.zeros_like(_w[:, :out_dim])
            _r, (_ao_w, _bo_w), _al = hyper.predict_adapters(_frames(_w, _e).unsqueeze(0))
    if device.type == "cuda":
        torch.cuda.synchronize()

    for z, base_p, y in va_eps:
        z_c, b_c, y_c = z[:k_ctx], base_p[:k_ctx], y[:k_ctx]
        z_q, b_q, y_q = z[k_ctx:], base_p[k_ctx:], y[k_ctx:]
        err_c = y_c - b_c
        err_q = y_q - b_q

        with torch.no_grad():
            base_mses.append(float(F.mse_loss(b_q, y_q).item()))
            a0, b0 = single.predict_lora(z_c, err_c)
            sl_pred = single.apply_lora(z_q, a0, b0, b_q, active=True)
            sl_mses.append(float(F.mse_loss(sl_pred, y_q).item()))

            if device.type == "cuda":
                torch.cuda.synchronize()
            tp0 = time.perf_counter()
            resid, (a_out, b_out), alpha = hyper.predict_adapters(_frames(z_c, err_c).unsqueeze(0))
            resid = [(a_l[0], b_l[0]) for a_l, b_l in resid]
            a_out, b_out = a_out[0], b_out[0]
            if device.type == "cuda":
                torch.cuda.synchronize()
            pred_ms_list.append((time.perf_counter() - tp0) * 1000.0)

            # zero-shot multi-layer: residual refinements + dyn_head adapter
            h = z_q
            for l, (a_l, b_l) in enumerate(resid):
                h = h + alpha[l] * (h @ a_l @ b_l)
            ml_pred = b_q + (h @ a_out) @ b_out
            ml_mses.append(float(F.mse_loss(ml_pred, y_q).item()))

            # bit-identical bypass invariant
            byp = hyper.refine(z_q, resid, apply_adapter=False)
            ml_max_diff = max(ml_max_diff, float((byp - z_q).abs().max().item()))
            byp2 = hyper.apply_dyn_head(z_q, a_out, b_out, b_q, apply_adapter=False)
            ml_max_diff = max(ml_max_diff, float((byp2 - b_q).abs().max().item()))

        # 5-step online polish (strictly on context split z_c/b_c/y_c — ZERO query leakage!)
        # Single-layer matched 5-step context polish control:
        sp_a = nn.Parameter(a0.detach().clone())
        sp_b = nn.Parameter(b0.detach().clone())
        sp_a0, sp_b0 = sp_a.detach().clone(), sp_b.detach().clone()
        opt_sp = torch.optim.AdamW([sp_a, sp_b], lr=5e-4, weight_decay=0.0)
        for _ in range(5):
            opt_sp.zero_grad(set_to_none=True)
            pred_sc = single.apply_lora(z_c, sp_a, sp_b, b_c, active=True)
            loss_sc = F.mse_loss(pred_sc, y_c) + anchor_weight * (
                F.mse_loss(sp_a, sp_a0) + F.mse_loss(sp_b, sp_b0)
            )
            loss_sc.backward()
            torch.nn.utils.clip_grad_norm_([sp_a, sp_b], 1.0)
            opt_sp.step()
        with torch.no_grad():
            slp_mses.append(float(F.mse_loss(single.apply_lora(z_q, sp_a, sp_b, b_q, active=True), y_q).item()))

        # Multi-layer 5-step online context polish with cloned L2 trust-region anchors & detached alpha:
        t0 = time.perf_counter()
        alpha_d = alpha.detach()
        resid_d = [(a_l.detach(), b_l.detach()) for a_l, b_l in resid]
        params = [nn.Parameter(t.detach().clone()) for t in (*resid_d[0], a_out, b_out)]
        anchors = [t.detach().clone() for t in params]
        opt_p = torch.optim.AdamW(params, lr=5e-4, weight_decay=0.0)

        def _ml_fwd(z_in, b_in, a_l_p, a_out_p, b_out_p) -> torch.Tensor:
            h = z_in
            for l in range(len(resid_d)):
                a_use = a_l_p[0] if l == 0 else resid_d[l][0]
                b_use = a_l_p[1] if l == 0 else resid_d[l][1]
                h = h + alpha_d[l] * (h @ a_use @ b_use)
            return b_in + (h @ a_out_p) @ b_out_p

        for _ in range(5):
            opt_p.zero_grad(set_to_none=True)
            loss_p = F.mse_loss(_ml_fwd(z_c, b_c, (params[0], params[1]), params[2], params[3]), y_c)
            anchor = anchor_weight * sum(F.mse_loss(p, a) for p, a in zip(params, anchors))
            (loss_p + anchor).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt_p.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        pol_ms_list.append((time.perf_counter() - t0) * 1000.0)
        with torch.no_grad():
            mlp_pred = _ml_fwd(z_q, b_q, (params[0], params[1]), params[2], params[3])
            mlp_mses.append(float(F.mse_loss(mlp_pred, y_q).item()))

    mean = lambda xs: sum(xs) / max(1, len(xs))
    base_m = mean(base_mses)
    sl_m = mean(sl_mses)
    slp_m = mean(slp_mses)
    ml_m = mean(ml_mses)
    mlp_m = mean(mlp_mses)
    pred_ms = mean(pred_ms_list)
    pol_ms = mean(pol_ms_list)
    pct = lambda m: round(100.0 * (base_m - m) / max(base_m, 1e-12), 2)
    ok = (ml_max_diff == 0.0 and math.isfinite(base_m) and math.isfinite(sl_m)
          and math.isfinite(slp_m) and math.isfinite(ml_m) and math.isfinite(mlp_m))
    return {
        "schema": SCHEMA,
        "mode": "multilayer_ood_shift",
        "device": str(device),
        "d_model": d_model,
        "out_dim": out_dim,
        "rank": rank,
        "n_adapter_layers": n_adapter_layers,
        "k_ctx": k_ctx,
        "episodes_train": len(tr_eps),
        "episodes_val": len(va_eps),
        "gravity_scale": gravity_scale,
        "drift_scale": drift_scale,
        "shift_rank": shift_rank,
        "meta_train_s": round(meta_train_s, 3),
        "ood_frozen_base_mse": round(base_m, 6),
        "single_layer_zeroshot_mse": round(sl_m, 6),
        "single_layer_polish5_mse": round(slp_m, 6),
        "multilayer_zeroshot_mse": round(ml_m, 6),
        "multilayer_polish5_mse": round(mlp_m, 6),
        "multilayer_zeroshot_drop_pct": pct(ml_m),
        "multilayer_polish5_drop_pct": pct(mlp_m),
        "multilayer_predict_ms": round(pred_ms, 4),
        "multilayer_polish5_ms": round(pol_ms, 4),
        "multilayer_bypass_max_diff": ml_max_diff,
        "wrong_acc": 0 if ok else 1,
    }


def benchmark_multilayer_ood_shift(
    ckpt_path: Path,
    traj_jsonl: Path,
    device: str = "cuda:0",
    n_episodes: int = 64,
    k_ctx: int = 8,
    train_steps: int = 240,
    gravity_scale: float = 1.35,
    drift_scale: float = 0.05,
    shift_rank: int = 4,
    n_adapter_layers: int = 4,
) -> Dict[str, Any]:
    """Capture real hidden features from the frozen 985.6M/1.137B trunk (identical
    capture path to benchmark_ood_shift), then meta-train MultiLayerCereHyperLoRA on
    OOD-shifted train episodes and benchmark multi-layer vs single-layer dynamics +
    projection adapters on held-out shifted val episodes."""
    dev = validate_device(device)
    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    import omniworld_graft_trainer as g

    blob = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = dict(blob["config"])
    valid_keys = {
        "feat_dim", "d_model", "n_layers", "d_ff", "n_opcodes", "sense_dim",
        "use_adaln_hc4", "use_mla", "use_engram", "mla_kv_dim", "engram_table_size", "action_vocab_size",
        "use_v5_multitimescale", "use_v6_surprise_gelu",
    }
    model = g.CereOmniWorldAdapter(**{k: v for k, v in cfg.items() if k in valid_keys})
    model.load_state_dict(blob["state_dict"])
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval().to(dev)

    feat_mean = torch.as_tensor(blob['feat_mean'], device=dev, dtype=torch.float32)
    feat_std = torch.as_tensor(blob['feat_std'], device=dev, dtype=torch.float32).clamp_min(1.0)
    fdim = int(cfg["feat_dim"])
    nop = int(cfg["n_opcodes"])
    sdim = int(cfg["sense_dim"])
    dm = int(cfg["d_model"])

    # Load trajectories (reuses fast .pt cache if present!)
    from omniworld_fast_ops import FastTrajectoryCache
    cache_tag = f"hyperlora_epseq_f{fdim}_o{nop}_s{sdim}"
    data = FastTrajectoryCache.load_or_build_cache(
        Path(traj_jsonl),
        lambda: {"episode_seqs": g._load_episode_sequences(Path(traj_jsonl), fdim, nop, sdim)},
        cache_tag=cache_tag,
    )
    if "episode_seqs" not in data:
        data["episode_seqs"] = g._load_episode_sequences(Path(traj_jsonl), fdim, nop, sdim)
    ep_seqs = data["episode_seqs"]
    step_stride = max(1, len(ep_seqs) // max(1, n_episodes))
    selected = ep_seqs[::step_stride][:n_episodes]

    # Capture post-norm hidden z via forward hook on model.norm_out
    captured: List[torch.Tensor] = []
    handle = model.norm_out.register_forward_hook(lambda _m, _i, out: captured.append(out.detach().float()))
    episodes_feats: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    use_bf16 = dev.type == "cuda"
    try:
        with torch.no_grad():
            for x_ep, a_ep, y_ep, _sym, _sn in selected:
                if x_ep.shape[0] <= k_ctx + 4:
                    continue
                x_n = ((x_ep.to(dev).float() - feat_mean) / feat_std)
                y_n = ((y_ep.to(dev).float() - feat_mean) / feat_std)
                a_d = a_ep.to(dev)
                hs = None
                zs_ep, preds_ep = [], []
                for t in range(x_n.shape[0]):
                    captured.clear()
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else torch.no_grad():
                        nf, _, _, hs = model(x_n[t:t + 1].unsqueeze(0), a_d[t:t + 1].unsqueeze(0), h_states=hs, sense_bypass=True)
                    zs_ep.append(captured[-1][0, 0])
                    preds_ep.append(nf[0, 0].float())
                episodes_feats.append((torch.stack(zs_ep), torch.stack(preds_ep), y_n))
    finally:
        handle.remove()

    # Release frozen 1B trunk before multi-layer OOD-shift meta-training
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    if not episodes_feats:
        raise ValueError("benchmark_multilayer_ood_shift: no episodes captured (check trajectory length vs k_ctx)")

    rep = _multilayer_shift_train_and_eval(
        episodes_feats, d_model=dm, out_dim=fdim, device=dev,
        rank=_RANK, k_ctx=k_ctx, train_steps=train_steps, lr=1e-3, seed=42,
        gravity_scale=gravity_scale, drift_scale=drift_scale, shift_rank=shift_rank,
        n_adapter_layers=n_adapter_layers,
    )
    rep["ckpt_path"] = str(ckpt_path)
    rep["trajectories_path"] = str(traj_jsonl)
    return rep


def _self_test() -> Dict[str, Any]:
    t0 = time.perf_counter()
    gpu1_refused = False
    try:
        validate_device("cuda:1")
    except ValueError:
        gpu1_refused = True
    assert gpu1_refused

    bl_refused = False
    try:
        _assert_safe_output(Path("/tmp/mock_perf_baseline.json"))
    except ValueError:
        bl_refused = True
    assert bl_refused

    # Synthetic frozen-trunk multi-episode family where each episode has a low-rank regime shift
    torch.manual_seed(7)
    dm, out_dim, k_ctx = 32, 8, 8
    basis_a = torch.randn(4, 2, dm) * 0.5
    basis_b = torch.randn(4, out_dim, 2) * 0.5
    episodes = []
    for i in range(32):
        w_idx = i % 4
        z = torch.randn(24, dm)
        base_p = torch.zeros(24, out_dim)
        delta = (z @ basis_a[w_idx].T) @ basis_b[w_idx].T
        y = base_p + delta + 0.02 * torch.randn(24, out_dim)
        episodes.append((z, base_p, y))

    rep = _meta_train_and_eval(
        episodes, d_model=dm, out_dim=out_dim, device=torch.device("cpu"),
        rank=4, k_ctx=k_ctx, train_steps=160, lr=5e-3, seed=7,
    )
    assert rep["wrong_acc"] == 0 and rep["ood_bypass_max_diff"] == 0.0
    assert rep["hyperlora_zeroshot_mse"] < rep["frozen_base_mse"], rep
    assert rep["hyperlora_polish5_mse"] <= rep["hyperlora_zeroshot_mse"] * 1.05, rep

    # OOD physics/rule-shift helper: deterministic rank-4 shift with distinct
    # train/val directions; meta-train on shifted train episodes, eval on shifted val.
    ood_rep = _ood_shift_benchmark(
        episodes, d_model=dm, out_dim=out_dim, device=torch.device("cpu"),
        rank=4, k_ctx=k_ctx, train_steps=160, lr=5e-3, seed=7,
        gravity_scale=1.35, drift_scale=0.05, shift_rank=4,
    )
    assert ood_rep["wrong_acc"] == 0, ood_rep
    assert ood_rep["ood_bypass_max_diff"] == 0.0, ood_rep
    assert ood_rep["ood_zeroshot_drop_pct"] > 25.0, ood_rep
    # Determinism: same seed -> identical shift matrices and identical report.
    z0, b0, y0 = episodes[0]
    z1, b1, y1, w0 = _synth_ood_shift(z0, b0, y0, episode_idx=0, split="train", seed=7)
    z2, b2, y2, w1 = _synth_ood_shift(z0, b0, y0, episode_idx=0, split="train", seed=7)
    assert torch.equal(w0, w1) and torch.equal(y1, y2) and torch.equal(z1, z2)
    _, _, _, wv = _synth_ood_shift(z0, b0, y0, episode_idx=0, split="val", seed=7)
    assert not torch.equal(w0, wv), "train/val shift directions must differ"
    # Fast CPU unit test for MultiLayerCereHyperLoRA: shapes, zero-init bypass
    # bit-identical parity (max_diff == 0.0), and non-zero gradients through the
    # residual refinement + dyn_head adapter after one training step.
    torch.manual_seed(11)
    ml_dm, ml_out, ml_k = 32, 8, 8
    ml = MultiLayerCereHyperLoRA(d_model=ml_dm, out_dim=ml_out, n_adapter_layers=3,
                                 rank=4, hidden=64)
    frames = torch.cat([torch.randn(ml_k, ml_dm), torch.randn(ml_k, ml_out)], dim=-1).unsqueeze(0)
    resid_ml, (a_out_ml, b_out_ml), alpha_ml = ml.predict_adapters(frames)
    assert len(resid_ml) == 3 and alpha_ml.shape == (3,)
    assert resid_ml[0][0].shape == (1, ml_dm, 4) and resid_ml[0][1].shape == (1, 4, ml_dm), \
        (resid_ml[0][0].shape, resid_ml[0][1].shape)
    assert a_out_ml.shape == (1, ml_dm, 4) and b_out_ml.shape == (1, 4, ml_out)
    assert torch.equal(alpha_ml.detach(), torch.zeros_like(alpha_ml.detach()))
    h_ml = torch.randn(1, 12, ml_dm)
    # contraction sanity: refine does h [B, T, d_model] -> h @ A_l @ B_l (low-rank)
    assert (h_ml @ resid_ml[0][0] @ resid_ml[0][1]).shape == h_ml.shape
    base_ml = torch.randn(1, 12, ml_out)
    refined = ml.refine(h_ml, resid_ml)
    assert refined.shape == h_ml.shape
    byp_ml = ml.refine(h_ml, resid_ml, apply_adapter=False)
    assert torch.equal(byp_ml, h_ml), "zero-init bypass must be bit-identical"
    byp_out = ml.apply_dyn_head(h_ml[:, :1], a_out_ml, b_out_ml, base_ml[:, :1], apply_adapter=False)
    assert torch.equal(byp_out, base_ml[:, :1])
    # untrained zero-alpha network must also be bit-identical end-to-end
    resid_u, (ao_u, bo_u), alpha_u = ml.predict_adapters(frames)
    e2e_byp = ml.apply_dyn_head(ml.refine(h_ml[:, :1], resid_u, apply_adapter=False),
                                ao_u, bo_u, base_ml[:, :1], apply_adapter=False)
    assert torch.equal(e2e_byp, base_ml[:, :1])
    # one training step: residual refinement + dyn_head must receive non-zero grads.
    # alpha is zero-init (bypass parity), which also zeroes the residual-head grad
    # via the chain rule; seed a small alpha so gradients flow through the
    # refinement, exactly as after the first online adaptation step.
    with torch.no_grad():
        ml.alpha.copy_(torch.full_like(ml.alpha, 0.05))
    opt_ml = torch.optim.AdamW(ml.parameters(), lr=1e-2)
    resid_t, (ao_t, bo_t), alpha_t = ml.predict_adapters(frames)
    h_t = h_ml
    for l, (a_l, b_l) in enumerate(resid_t):
        h_t = h_t + alpha_t[l] * (h_t @ a_l @ b_l)
    pred_t = base_ml + (h_t[:, :1] @ ao_t) @ bo_t
    loss_ml = F.mse_loss(pred_t, torch.randn_like(pred_t))
    loss_ml.backward()
    assert ml.alpha.grad is not None and float(ml.alpha.grad.abs().max()) > 0.0, "alpha grad"
    assert float(ml.head_out_a.weight.grad.abs().max()) > 0.0, "head_out_a grad"
    assert float(ml.head_a.weight.grad.abs().max()) > 0.0, "residual head_a grad"
    opt_ml.zero_grad(set_to_none=True)
    del ml, opt_ml

    return {
        "schema": SCHEMA,
        "self_test": "PASS",
        "gpu1_refused": gpu1_refused,
        "baseline_guard": bl_refused,
        "frozen_base_mse": rep["frozen_base_mse"],
        "hyperlora_zeroshot_mse": rep["hyperlora_zeroshot_mse"],
        "hyperlora_polish5_mse": rep["hyperlora_polish5_mse"],
        "zeroshot_vs_base_drop_pct": rep["zeroshot_vs_base_drop_pct"],
        "ood_bypass_max_diff": rep["ood_bypass_max_diff"],
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "wrong_acc": 0,
        "ood_shift_benchmark": {
            "ood_frozen_base_mse": ood_rep["ood_frozen_base_mse"],
            "ood_hyperlora_zeroshot_mse": ood_rep["ood_hyperlora_zeroshot_mse"],
            "ood_hyperlora_polish5_mse": ood_rep["ood_hyperlora_polish5_mse"],
            "ood_cold50_sgd_mse": ood_rep["ood_cold50_sgd_mse"],
            "ood_zeroshot_drop_pct": ood_rep["ood_zeroshot_drop_pct"],
            "ood_polish5_drop_pct": ood_rep["ood_polish5_drop_pct"],
            "ood_predict_ms": ood_rep["ood_predict_ms"],
            "ood_bypass_max_diff": ood_rep["ood_bypass_max_diff"],
            "wrong_acc": ood_rep["wrong_acc"],
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereHyperLoRA-OmniWorld-1B instant adapter")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--ood-shift-test", action="store_true",
                    help="run the OOD physics/rule-shift benchmark on captured episodes")
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--trajectories", type=Path, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--k-ctx", type=int, default=8)
    ap.add_argument("--train-steps", type=int, default=240)
    ap.add_argument("--gravity-scale", type=float, default=1.35)
    ap.add_argument("--drift-scale", type=float, default=0.05)
    ap.add_argument("--shift-rank", type=int, default=4)
    ap.add_argument("--multilayer-ood-test", action="store_true",
                    help="run the multi-layer CereHyperLoRA OOD-shift benchmark")
    ap.add_argument("--n-adapter-layers", type=int, default=4,
                    help="number of residual hidden-space adapter layers (multi-layer mode)")
    ap.add_argument("--out-json", default=_DEFAULT_RECEIPT)
    args = ap.parse_args()

    if args.self_test:
        print(json.dumps(_self_test(), indent=2))
        return 0
    if args.multilayer_ood_test:
        if args.ckpt is None or args.trajectories is None:
            ap.error("--multilayer-ood-test requires --ckpt and --trajectories")
        if args.n_adapter_layers < 1:
            ap.error("--n-adapter-layers must be >= 1")
        rep = benchmark_multilayer_ood_shift(
            args.ckpt, args.trajectories, device=args.device,
            n_episodes=args.episodes, k_ctx=args.k_ctx, train_steps=args.train_steps,
            gravity_scale=args.gravity_scale, drift_scale=args.drift_scale,
            shift_rank=args.shift_rank, n_adapter_layers=args.n_adapter_layers,
        )
        out = Path(args.out_json)
        _assert_safe_output(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(rep, indent=2))
        return 0 if rep["wrong_acc"] == 0 else 1
    if args.ood_shift_test:
        if args.ckpt is None or args.trajectories is None:
            ap.error("--ood-shift-test requires --ckpt and --trajectories")
        rep = benchmark_ood_shift(
            args.ckpt, args.trajectories, device=args.device,
            n_episodes=args.episodes, k_ctx=args.k_ctx, train_steps=args.train_steps,
            gravity_scale=args.gravity_scale, drift_scale=args.drift_scale, shift_rank=args.shift_rank,
        )
        out = Path(args.out_json)
        _assert_safe_output(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(rep, indent=2))
        return 0 if rep["wrong_acc"] == 0 else 1
    if args.run:
        if args.ckpt is None or args.trajectories is None:
            ap.error("--run requires --ckpt and --trajectories")
        rep = benchmark_on_omniworld_1b(
            args.ckpt, args.trajectories, device=args.device,
            n_episodes=args.episodes, k_ctx=args.k_ctx, train_steps=args.train_steps,
        )
        out = Path(args.out_json)
        _assert_safe_output(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(rep, indent=2))
        return 0 if rep["wrong_acc"] == 0 else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
