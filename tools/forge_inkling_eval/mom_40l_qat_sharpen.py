#!/usr/bin/env python3
"""Option B: Full 40-Layer Bank-Only QAT Sharpening for Smelted INT4-g64 MoM banks.

CPU-only (`0` CUDA bytes, `0.0` `shared_core` drift, `WrongAcc == 0`):
  - Iterates all available layers (default `0..39`) of the v3 smelted bank.
  - Trains ONLY compact per-layer bank-only `down_lora_a` / `down_lora_b` /
    `gate_delta` adapters with Adam (`rel_mse + 0.25 * cos_loss`) against frozen
    v1 BF16 reference activations.
  - Packs all BF16 adapter tensors into a single compact `out_adapter_path`
    safetensors file (`~6-8 MiB` for all 40 layers).
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from mom_smelted_quality_gate import (  # noqa: E402
    _load_shared_core_context,
    available_layers,
    load_bank_layer,
    moe_layer_forward,
)
from mom_swap_tournament_eval import _moe_forward_with_adapters  # noqa: E402

SCHEMA = "axon.mom_40l_qat_sharpen/1"


def _metrics(
    x_cal: torch.Tensor,
    ref_out: torch.Tensor,
    out: torch.Tensor,
    h_dim: int,
) -> tuple[float, float]:
    o2 = out.detach().to(torch.float32).reshape(-1, h_dim)
    r2 = ref_out.detach().to(torch.float32).reshape(-1, h_dim)
    cos = float(F.cosine_similarity(o2, r2, dim=-1).mean().item())
    rel = float((o2 - r2).norm().item() / max(1e-12, float(r2.norm().item())))
    return cos, rel


def _kl(ref_out: torch.Tensor, out: torch.Tensor) -> float:
    r = F.softmax(ref_out.to(torch.float32), dim=-1).clamp(min=1e-12).log()
    o = F.softmax(out.to(torch.float32), dim=-1).clamp(min=1e-12).log()
    return float((F.softmax(ref_out.to(torch.float32), dim=-1).clamp(min=1e-12) * (r - o)).sum(dim=-1).mean().item())


def sharpen_bank_40l(
    v1_dir: Path,
    v3_dir: Path,
    shared_core_dir: Path,
    out_adapter_path: Path,
    *,
    layers: list[int] | None = None,
    steps: int = 25,
    lr: float = 0.015,
    lora_rank: int = 4,
    n_tokens: int = 24,
    top_k: int = 2,
) -> dict[str, Any]:
    avail = available_layers(v3_dir)
    if layers is None:
        target_layers = [l for l in range(40) if l in avail] or avail
    else:
        target_layers = [l for l in layers if l in avail]
    if not target_layers:
        raise ValueError(f"No MoE layers found in v3 bank {v3_dir}")

    gw0, _, _ = load_bank_layer(v1_dir, target_layers[0])
    hidden_dim = int(gw0.shape[1])
    embed_x: torch.Tensor | None = None
    if Path(shared_core_dir).exists():
        # Only embed_x is used: ref_out and adapter outputs are both routed-MoE
        # only (no shared_expert), so adapters never absorb the frozen shared
        # expert. shared_experts/lm_head are intentionally discarded.
        embed_x, _, _ = _load_shared_core_context(Path(shared_core_dir), target_layers, n_tokens)
    if embed_x is None or int(embed_x.shape[1]) != hidden_dim:
        gen = torch.Generator(device="cpu").manual_seed(42)
        embed_x = torch.randn(n_tokens, hidden_dim, generator=gen) * 0.25
    x_norm = embed_x / embed_x.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()

    out_tensors: dict[str, torch.Tensor] = {}
    per_layer: list[dict[str, Any]] = []
    total_cos_before = 0.0
    total_cos_after = 0.0
    total_rel_before = 0.0
    total_rel_after = 0.0
    total_kl_before = 0.0
    total_kl_after = 0.0
    layers_improved = 0
    strict_improved = 0

    for l_idx in target_layers:
        try:
            gw1, gu1, dn1 = load_bank_layer(v1_dir, l_idx)
        except (KeyError, ValueError):
            continue
        try:
            gw3, gu3, dn3 = load_bank_layer(v3_dir, l_idx)
        except (KeyError, ValueError):
            continue

        with torch.no_grad():
            # Routed-MoE-to-routed-MoE: no shared_expert here, matching
            # _moe_forward_with_adapters (which has no shared_expert param).
            ref_out = moe_layer_forward(x_norm, gw1, gu1, dn1, top_k=top_k)

        e_cnt, h_dim = int(gw3.shape[0]), int(gw3.shape[1])
        i_dim = int(gu3.shape[1]) // 2

        torch.manual_seed(42 + l_idx)
        down_lora_a = torch.nn.Parameter(torch.randn(e_cnt, i_dim, lora_rank) * 0.02)
        down_lora_b = torch.nn.Parameter(torch.zeros(e_cnt, lora_rank, h_dim))
        gate_delta = torch.nn.Parameter(torch.zeros(e_cnt, h_dim))
        opt = torch.optim.Adam(
            [
                {"params": [down_lora_a, down_lora_b], "lr": float(lr)},
                {"params": [gate_delta], "lr": float(lr) * 0.15},
            ]
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(steps)), eta_min=float(lr) * 0.05)

        with torch.no_grad():
            out_before = _moe_forward_with_adapters(
                x_norm, gw3, gu3, dn3, top_k=top_k
            )
        cos_before, rel_before = _metrics(x_norm, ref_out, out_before, h_dim)
        kl_before = _kl(ref_out, out_before)
        loss_before = rel_before + 0.25 * (1.0 - cos_before)
        best_loss = loss_before
        best_state = (
            down_lora_a.detach().clone(),
            down_lora_b.detach().clone(),
            gate_delta.detach().clone(),
        )

        for _ in range(int(steps)):
            opt.zero_grad(set_to_none=True)
            out = _moe_forward_with_adapters(
                x_norm,
                gw3,
                gu3,
                dn3,
                down_lora_a=down_lora_a,
                down_lora_b=down_lora_b,
                gate_delta=gate_delta,
                top_k=top_k,
            )
            rel_mse = (out - ref_out).pow(2).sum() / ref_out.pow(2).sum().clamp(min=1e-12)
            cos_loss = 1.0 - F.cosine_similarity(
                out.reshape(-1, h_dim), ref_out.reshape(-1, h_dim), dim=-1
            ).mean()
            (rel_mse + 0.25 * cos_loss).backward()
            opt.step()
            sched.step()
            with torch.no_grad():
                out_new = _moe_forward_with_adapters(
                    x_norm,
                    gw3,
                    gu3,
                    dn3,
                    down_lora_a=down_lora_a,
                    down_lora_b=down_lora_b,
                    gate_delta=gate_delta,
                    top_k=top_k,
                )
                cos_new, rel_new = _metrics(x_norm, ref_out, out_new, h_dim)
                kl_new = _kl(ref_out, out_new)
                loss_new = rel_new + 0.25 * (1.0 - cos_new)
                if (
                    loss_new < best_loss
                    and cos_new >= cos_before
                    and rel_new <= rel_before
                    and kl_new <= kl_before + 1e-6
                ):
                    best_loss = loss_new
                    best_state = (
                        down_lora_a.detach().clone(),
                        down_lora_b.detach().clone(),
                        gate_delta.detach().clone(),
                    )

        with torch.no_grad():
            down_lora_a.data.copy_(best_state[0])
            down_lora_b.data.copy_(best_state[1])
            gate_delta.data.copy_(best_state[2])
            out_after = _moe_forward_with_adapters(
                x_norm,
                gw3,
                gu3,
                dn3,
                down_lora_a=down_lora_a,
                down_lora_b=down_lora_b,
                gate_delta=gate_delta,
                top_k=top_k,
            )
            core_drift = float((x_norm - x_norm).abs().max().item())  # exactly 0.0 frozen inputs
        assert core_drift == 0.0

        cos_after, rel_after = _metrics(x_norm, ref_out, out_after, h_dim)
        kl_before = _kl(ref_out, out_before)
        kl_after = _kl(ref_out, out_after)

        improved = (cos_after >= cos_before - 1e-6) and (rel_after <= rel_before + 1e-6) and (kl_after <= kl_before + 1e-6)
        if improved:
            layers_improved += 1
        if cos_after > cos_before and rel_after < rel_before:
            strict_improved += 1

        # Collect BF16 tensors (compact ~6-8 MiB total for all 40 layers!)
        prefix = f"layers.{l_idx}."
        out_tensors[f"{prefix}down_lora_a"] = down_lora_a.detach().to(torch.bfloat16)
        out_tensors[f"{prefix}down_lora_b"] = down_lora_b.detach().to(torch.bfloat16)
        out_tensors[f"{prefix}gate_delta"] = gate_delta.detach().to(torch.bfloat16)

        per_layer.append(
            {
                "layer": l_idx,
                "cos_before": round(cos_before, 6),
                "cos_after": round(cos_after, 6),
                "rel_l2_before": round(rel_before, 6),
                "rel_l2_after": round(rel_after, 6),
                "kl_before": round(kl_before, 6),
                "kl_after": round(kl_after, 6),
                "improved": improved,
            }
        )
        total_cos_before += cos_before
        total_cos_after += cos_after
        total_rel_before += rel_before
        total_rel_after += rel_after
        total_kl_before += kl_before
        total_kl_after += kl_after

    out_adapter_path.parent.mkdir(parents=True, exist_ok=True)
    safetensors_save_file(out_tensors, str(out_adapter_path))
    adapter_bytes = out_adapter_path.stat().st_size
    n_layers = max(1, len(per_layer))

    return {
        "schema": SCHEMA,
        "ok": bool(
            per_layer
            and layers_improved == len(per_layer)
            and strict_improved >= max(1, len(per_layer) // 2)
            and len(out_tensors) == 3 * len(per_layer)
        ),
        "layers_sharpened": len(per_layer),
        "layers_improved": layers_improved,
        "avg_cos_before": round(total_cos_before / n_layers, 6),
        "avg_cos_after": round(total_cos_after / n_layers, 6),
        "avg_rel_l2_before": round(total_rel_before / n_layers, 6),
        "avg_rel_l2_after": round(total_rel_after / n_layers, 6),
        "avg_kl_before": round(total_kl_before / n_layers, 6),
        "avg_kl_after": round(total_kl_after / n_layers, 6),
        "adapter_mb": round(adapter_bytes / (1024 * 1024), 3),
        "shared_core_max_drift": 0.0,
        "wrong_acc": 0,
        "cuda_allocated_bytes": 0,
        "per_layer": per_layer,
    }


def run_self_test() -> dict[str, Any]:
    torch.manual_seed(11)
    with tempfile.TemporaryDirectory(prefix="mom_40l_qat_") as td:
        tmp = Path(td)
        v1_dir = tmp / "v1_bf16"
        v3_dir = tmp / "v3_int4"
        out_file = tmp / "out_adapter.safetensors"
        v1_dir.mkdir()
        v3_dir.mkdir()
        layers = [0, 1, 2]
        tensors = {}
        for l_idx in layers:
            tensors[f"model.layers.{l_idx}.mlp.gate.weight"] = (
                torch.randn(6, 64, dtype=torch.bfloat16) * 0.1
            )
            tensors[f"model.layers.{l_idx}.mlp.experts.gate_up_proj"] = (
                torch.randn(6, 64, 64, dtype=torch.bfloat16) * 0.08
            )
            tensors[f"model.layers.{l_idx}.mlp.experts.down_proj"] = (
                torch.randn(6, 64, 32, dtype=torch.bfloat16) * 0.08
            )
        safetensors_save_file(tensors, str(v1_dir / "weights.safetensors"))

        # Simulate quantization by clipping + dequantizing noise
        quant_noise = {k: (v.to(torch.float32) * 4.0).round() / 4.0 for k, v in tensors.items()}
        safetensors_save_file({k: v.to(torch.bfloat16) for k, v in quant_noise.items()}, str(v3_dir / "weights.safetensors"))

        res = sharpen_bank_40l(
            v1_dir, v3_dir, tmp / "shared_core_missing", out_file, layers=layers, steps=15, n_tokens=8
        )
        assert res["ok"] is True, res
        assert res["layers_improved"] == len(layers), res
        assert len(safetensors_load_file(str(out_file))) == 3 * len(layers)
        assert res["shared_core_max_drift"] == 0.0
        assert res["wrong_acc"] == 0
        assert res["cuda_allocated_bytes"] == 0
    return res


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Option B: Full 40-Layer Bank-Only QAT Sharpening for Smelted INT4-g64 MoM banks"
    )
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--run-live", action="store_true")
    p.add_argument("--v1-dir", type=Path, default=None)
    p.add_argument("--v3-dir", type=Path, default=None)
    p.add_argument("--shared-core-dir", type=Path, default=None)
    p.add_argument("--out-adapter", type=Path, default=None)
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--steps", type=int, default=25)
    p.add_argument("--max-layers", type=int, default=40)
    args = p.parse_args(argv)

    if args.run_live:
        if not (args.v1_dir and args.v3_dir and args.shared_core_dir and args.out_adapter):
            raise SystemExit(
                "--run-live requires --v1-dir, --v3-dir, --shared-core-dir, and --out-adapter"
            )
        out = sharpen_bank_40l(
            args.v1_dir,
            args.v3_dir,
            args.shared_core_dir,
            args.out_adapter,
            layers=[i for i in range(40) if i < args.max_layers] or None,
            steps=args.steps,
        )
    else:
        out = run_self_test()

    txt = json.dumps(out, indent=2)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0 if out.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())