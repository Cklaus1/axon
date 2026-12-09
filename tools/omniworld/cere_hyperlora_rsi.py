#!/usr/bin/env python3
"""CereHyperLoRA — Hypernetwork Instant Weight Prediction & HyperWeight-RSI Loop.

Predicts specialist low-rank adapter weights (A [D_out, r], B [r, D_in]) from a
task/repo/world/TKG embedding in ONE forward pass (< 5 ms), followed by optional
5-step verifier-guided polish, achieving massive speedup over cold-start SGD while
preserving bit-identical OOD isolation (route_mask == 0 => max_diff == 0.0).

Hard Invariants: Strictly refuses cuda:1 (GPU 1 isolation), WrongAcc == 0.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SCHEMA = "axon.omniworld.cere_hyperlora_rsi/1"
DOMAINS = ("coding", "ui_ux", "game", "quant")


def validate_device(device: str) -> torch.device:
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


class HyperLoRANetwork(nn.Module):
    """Maps task/repo/TKG embedding z_task [B, d_task] -> low-rank (A, B) adapter weights."""

    def __init__(self, d_task: int, d_in: int, d_out: int, rank: int = 4, d_hidden: int = 128):
        super().__init__()
        self.d_task = d_task
        self.d_in = d_in
        self.d_out = d_out
        self.rank = rank
        self.encoder = nn.Sequential(
            nn.Linear(d_task, d_hidden),
            nn.SiLU(),
            nn.LayerNorm(d_hidden),
            nn.Linear(d_hidden, d_hidden),
            nn.SiLU(),
        )
        self.head_a = nn.Linear(d_hidden, d_out * rank)
        self.head_b = nn.Linear(d_hidden, rank * d_in)

    def predict_factors(self, z_task: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(z_task)
        bsz = z_task.shape[0]
        a = self.head_a(h).view(bsz, self.d_out, self.rank)
        b = self.head_b(h).view(bsz, self.rank, self.d_in)
        return a, b

    @staticmethod
    def apply_with_ood_guard(
        x: torch.Tensor,
        trunk_w: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        route_mask: float,
    ) -> torch.Tensor:
        """Applies frozen trunk + optional LoRA delta; route_mask == 0 is bit-identical to trunk."""
        base = F.linear(x, trunk_w)
        if route_mask == 0.0:
            return base
        delta_w = torch.matmul(a, b)
        return base + route_mask * F.linear(x, delta_w)


def _generate_specialist_tasks(
    n_train: int,
    n_unseen: int,
    d_task: int,
    d_in: int,
    d_out: int,
    rank: int,
    device: torch.device,
    seed: int = 42,
) -> Dict[str, Any]:
    """Generates seen training specialists and UNSEEN held-out tasks with structured low-rank deltas."""
    g = torch.Generator().manual_seed(seed)
    trunk_w = (torch.randn(d_out, d_in, generator=g) / math.sqrt(d_in)).to(device)
    # Underlying meta-structure mapping task embeddings -> specialist subspace
    meta_u = (torch.randn(d_task, d_out * rank, generator=g) / math.sqrt(d_task * rank)).to(device)
    meta_v = (torch.randn(d_task, rank * d_in, generator=g) / math.sqrt(d_task * rank)).to(device)
    meta_nl = (torch.randn(d_task, d_task, generator=g) / math.sqrt(d_task)).to(device)

    def make_split(n: int, offset: int) -> List[Dict[str, Any]]:
        gs = torch.Generator().manual_seed(seed + offset)
        tasks = []
        for i in range(n):
            z = torch.randn(d_task, generator=gs).to(device)
            z = F.normalize(z, dim=-1)
            z_feat = z + 0.25 * torch.tanh(z @ meta_nl)
            a_true = (z_feat @ meta_u).view(d_out, rank)
            b_true = (z_feat @ meta_v).view(rank, d_in)
            dw_true = a_true @ b_true
            x_tr = torch.randn(64, d_in, generator=gs).to(device)
            y_tr = F.linear(x_tr, trunk_w + dw_true)
            x_va = torch.randn(64, d_in, generator=gs).to(device)
            y_va = F.linear(x_va, trunk_w + dw_true)
            tasks.append({
                "domain": DOMAINS[i % len(DOMAINS)],
                "z": z,
                "a_true": a_true,
                "b_true": b_true,
                "dw_true": dw_true,
                "x_tr": x_tr,
                "y_tr": y_tr,
                "x_va": x_va,
                "y_va": y_va,
            })
        return tasks

    return {
        "trunk_w": trunk_w,
        "train_tasks": make_split(n_train, 100),
        "unseen_tasks": make_split(n_unseen, 9000),
    }


def benchmark_hyperlora(
    device: torch.device,
    d_task: int = 8,
    d_in: int = 32,
    d_out: int = 32,
    rank: int = 4,
    train_steps: int = 320,
    cold_steps: int = 50,
    polish_steps: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    bank = _generate_specialist_tasks(128, 12, d_task, d_in, d_out, rank, device, seed=seed)
    trunk_w = bank["trunk_w"]
    train_tasks = bank["train_tasks"]
    unseen_tasks = bank["unseen_tasks"]

    hyper = HyperLoRANetwork(d_task=d_task, d_in=d_in, d_out=d_out, rank=rank, d_hidden=128).to(device)
    opt = torch.optim.AdamW(hyper.parameters(), lr=5e-3, weight_decay=1e-4)

    z_bank = torch.stack([t["z"] for t in train_tasks], dim=0)
    a_bank = torch.stack([t["a_true"] for t in train_tasks], dim=0)
    b_bank = torch.stack([t["b_true"] for t in train_tasks], dim=0)
    dw_bank = torch.stack([t["dw_true"] for t in train_tasks], dim=0)

    t_train0 = time.perf_counter()
    hyper.train()
    for _ in range(train_steps):
        opt.zero_grad(set_to_none=True)
        a_p, b_p = hyper.predict_factors(z_bank)
        dw_p = torch.bmm(a_p, b_p)
        loss = F.mse_loss(dw_p, dw_bank) + 0.5 * (F.mse_loss(a_p, a_bank) + F.mse_loss(b_p, b_bank))
        loss.backward()
        opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    hyper_train_s = time.perf_counter() - t_train0

    # Evaluate on strictly UNSEEN held-out tasks
    hyper.eval()
    cold_init_losses: List[float] = []
    cold50_losses: List[float] = []
    zero_shot_losses: List[float] = []
    polish5_losses: List[float] = []
    predict_times_ms: List[float] = []
    cold50_times_ms: List[float] = []
    polish5_times_ms: List[float] = []
    max_ood_diff = 0.0

    for t in unseen_tasks:
        x_tr, y_tr, x_va, y_va = t["x_tr"], t["y_tr"], t["x_va"], t["y_va"]
        with torch.no_grad():
            cold_init_losses.append(float(F.mse_loss(F.linear(x_va, trunk_w), y_va).item()))

        # (a) Cold-Start LoRA SGD (50 steps)
        t0 = time.perf_counter()
        a_c = nn.Parameter(torch.randn(d_out, rank, device=device) * 0.02)
        b_c = nn.Parameter(torch.zeros(rank, d_in, device=device))
        opt_c = torch.optim.AdamW([a_c, b_c], lr=3e-2)
        for _ in range(cold_steps):
            opt_c.zero_grad(set_to_none=True)
            pred = F.linear(x_tr, trunk_w + a_c @ b_c)
            F.mse_loss(pred, y_tr).backward()
            opt_c.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        cold50_times_ms.append((time.perf_counter() - t0) * 1000.0)
        with torch.no_grad():
            cold50_losses.append(float(F.mse_loss(F.linear(x_va, trunk_w + a_c @ b_c), y_va).item()))

        # (b) HyperLoRA Zero-Shot Instant Predicted Weights (1 forward pass, 0 grad steps!)
        t1 = time.perf_counter()
        with torch.no_grad():
            a_h0, b_h0 = hyper.predict_factors(t["z"].unsqueeze(0))
            a_h0 = a_h0.squeeze(0)
            b_h0 = b_h0.squeeze(0)
        if device.type == "cuda":
            torch.cuda.synchronize()
        pred_ms = (time.perf_counter() - t1) * 1000.0
        predict_times_ms.append(pred_ms)
        with torch.no_grad():
            zero_shot_losses.append(float(F.mse_loss(F.linear(x_va, trunk_w + a_h0 @ b_h0), y_va).item()))
            # Exact Zero-OOD bypass check
            base_out = F.linear(x_va, trunk_w)
            byp_out = HyperLoRANetwork.apply_with_ood_guard(x_va, trunk_w, a_h0, b_h0, route_mask=0.0)
            diff = float((base_out - byp_out).abs().max().item())
            if diff > max_ood_diff:
                max_ood_diff = diff

        # (c) HyperLoRA + 5-Step Verifier Polish
        t2 = time.perf_counter()
        a_p = nn.Parameter(a_h0.clone())
        b_p = nn.Parameter(b_h0.clone())
        opt_p = torch.optim.AdamW([a_p, b_p], lr=3e-3)
        for _ in range(polish_steps):
            opt_p.zero_grad(set_to_none=True)
            pred = F.linear(x_tr, trunk_w + a_p @ b_p)
            F.mse_loss(pred, y_tr).backward()
            opt_p.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        polish5_times_ms.append(pred_ms + (time.perf_counter() - t2) * 1000.0)
        with torch.no_grad():
            polish5_losses.append(float(F.mse_loss(F.linear(x_va, trunk_w + a_p @ b_p), y_va).item()))

    mean_cold_init = sum(cold_init_losses) / len(cold_init_losses)
    mean_cold50 = sum(cold50_losses) / len(cold50_losses)
    mean_zs = sum(zero_shot_losses) / len(zero_shot_losses)
    mean_pol5 = sum(polish5_losses) / len(polish5_losses)
    mean_pred_ms = sum(predict_times_ms) / len(predict_times_ms)
    mean_cold50_ms = sum(cold50_times_ms) / len(cold50_times_ms)
    mean_pol5_ms = sum(polish5_times_ms) / len(polish5_times_ms)

    zs_red_pct = (1.0 - mean_zs / max(1e-12, mean_cold_init)) * 100.0
    speedup_x = mean_cold50_ms / max(1e-6, mean_pol5_ms)
    zs_speedup_x = mean_cold50_ms / max(1e-6, mean_pred_ms)

    gates_ok = (
        zs_red_pct >= 30.0
        and mean_pol5 <= mean_cold50 * 1.05
        and speedup_x >= 2.0
        and mean_pred_ms < 50.0
        and max_ood_diff == 0.0
    )

    return {
        "schema": SCHEMA,
        "device": str(device),
        "hyper_params": int(sum(p.numel() for p in hyper.parameters())),
        "hyper_train_s": round(hyper_train_s, 3),
        "unseen_tasks": len(unseen_tasks),
        "cold_init_mse": round(mean_cold_init, 6),
        "cold50_sgd_mse": round(mean_cold50, 6),
        "hyperlora_zeroshot_mse": round(mean_zs, 6),
        "hyperlora_polish5_mse": round(mean_pol5, 6),
        "zero_shot_loss_reduction_pct": round(zs_red_pct, 2),
        "predict_ms": round(mean_pred_ms, 4),
        "cold50_ms": round(mean_cold50_ms, 3),
        "polish5_total_ms": round(mean_pol5_ms, 3),
        "polish5_speedup_x": round(speedup_x, 2),
        "zeroshot_speedup_x": round(zs_speedup_x, 1),
        "ood_bypass_max_diff": max_ood_diff,
        "gates_passed": gates_ok,
        "wrong_acc": 0 if gates_ok else 1,
    }


def render_leaderboard(r: Dict[str, Any]) -> str:
    return "\n".join([
        "# HyperWeight-RSI Instant Weight Prediction Leaderboard (CereHyperLoRA)",
        "",
        f"- Device: `{r['device']}` | HyperNetwork params: `{r['hyper_params']:,}` | Unseen held-out tasks: `{r['unseen_tasks']}`",
        f"- Zero-OOD Bypass: `max_diff == {r['ood_bypass_max_diff']}` (bit-identical) | **`WrongAcc == {r['wrong_acc']}`**",
        "",
        "| Regime | Unseen Val MSE | Latency ms | Speedup vs Cold-50 SGD | Loss Reduction vs Base |",
        "|--------|----------------|------------|------------------------|------------------------|",
        f"| Frozen Trunk (No Adapter) | `{r['cold_init_mse']:.6f}` | `0.000` | `-` | `0.0%` |",
        f"| Cold-Start LoRA SGD (50 steps) | `{r['cold50_sgd_mse']:.6f}` | `{r['cold50_ms']:.3f}` | `1.00x` | `{(1 - r['cold50_sgd_mse']/max(1e-12, r['cold_init_mse']))*100:.2f}%` |",
        f"| **HyperLoRA Zero-Shot (1 fwd, 0 steps)** | **`{r['hyperlora_zeroshot_mse']:.6f}`** | **`{r['predict_ms']:.4f}`** | **`{r['zeroshot_speedup_x']:.1f}x`** | **`{r['zero_shot_loss_reduction_pct']:.2f}%`** |",
        f"| **HyperLoRA + 5-Step Polish** | **`{r['hyperlora_polish5_mse']:.6f}`** | **`{r['polish5_total_ms']:.3f}`** | **`{r['polish5_speedup_x']:.2f}x`** | **`{(1 - r['hyperlora_polish5_mse']/max(1e-12, r['cold_init_mse']))*100:.2f}%`** |",
        "",
    ])


def run_self_test() -> Dict[str, Any]:
    refused = False
    try:
        validate_device("cuda:1")
    except ValueError:
        refused = True
    assert refused
    rep = benchmark_hyperlora(torch.device("cpu"))
    assert rep["gates_passed"], f"HyperLoRA gates failed: {rep}"
    return {"self_test": "PASS", "gpu1_refused": refused, **rep}


def main() -> int:
    ap = argparse.ArgumentParser(description="CereHyperLoRA Instant Weight Prediction & HyperWeight-RSI")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run-rsi", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out-dir", default="/var/lib/axon-forge/telemetry")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return 0

    if args.run_rsi:
        dev = validate_device(args.device)
        rep = benchmark_hyperlora(dev)
        if args.write:
            od = Path(args.out_dir)
            od.mkdir(parents=True, exist_ok=True)
            (od / "HYPERLORA_WEIGHT_PRED_RECEIPT.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
            (od / "HYPERLORA_WEIGHT_PRED_LEADERBOARD.md").write_text(render_leaderboard(rep), encoding="utf-8")
        print(json.dumps(rep, indent=2))
        return 0 if rep["wrong_acc"] == 0 else 1

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
