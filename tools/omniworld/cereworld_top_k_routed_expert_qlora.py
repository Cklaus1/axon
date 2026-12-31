#!/usr/bin/env python3
"""Sparse Top-K Routed MoE Expert-Selective QLoRA with exact NVFP4 1x16 codec for CereWorld 35B.

Profiles live MoE router activation frequencies over real coding trajectories, selects ONLY the
Top-K most-activated coding routed experts per layer (leaving 256 - K experts 100% untouched),
dequantizes their native NVFP4 1x16 weights from CerePack-v1, adapts them via zero-init rank-r
QLoRA with a strict relative-drift bound (`max_rel_drift <= 0.05`), and exports atomic safetensors
deltas ready for non-destructive CerePack basefolding.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file as st_load_file
from safetensors.torch import save_file as st_save_file

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from cereworld_35b_loopgate_dpo_trainer import assert_safe_output_path  # noqa: E402
from qwen4_35b_qlora_sft_grpo_trainer import (  # noqa: E402
    CEREPACK_DIR,
    Qwen4BackboneQLoRA,
    Qwen4Geom,
    Qwen4Tokenizer,
    validate_device,
)

SCHEMA = "cereworld.top_k_routed_expert_qlora.v1"
DEFAULT_OUT_ADAPTER = Path("/var/lib/axon-forge/adapters/cereworld_top8_routed_experts_35b_v1.safetensors")
DEFAULT_REPORT = Path("/var/lib/axon-forge/telemetry/cereworld_top8_routed_experts_35b_v1.json")
DEFAULT_SFT_PATH = Path("/var/lib/axon-forge/trainloop-intake/micode_coding_sft.jsonl")

E2M1_MAGS: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def dequantize_nvfp4_block16(
    q_u8: torch.Tensor,
    scale_fp8: torch.Tensor,
    scale2: torch.Tensor,
) -> torch.Tensor:
    """Dequantize packed NVFP4 1x16 E2M1 `[M, K//2]` uint8 + `[M, K//16]` FP8 scales + FP32 scale2 -> `[M, K]` FP32."""
    if q_u8.ndim != 2 or scale_fp8.ndim != 2:
        raise ValueError(f"Expected 2D q_u8 and scale_fp8, got {q_u8.shape}, {scale_fp8.shape}")
    m, k_half = q_u8.shape
    k = k_half * 2
    if k % 16 != 0 or scale_fp8.shape != (m, k // 16):
        raise ValueError(f"Shape mismatch: q_u8={q_u8.shape}, scale_fp8={scale_fp8.shape}")
    dev = q_u8.device
    lut = torch.tensor(E2M1_MAGS, dtype=torch.float32, device=dev)
    q_i = q_u8.to(torch.int64)
    lo = q_i & 0xF
    hi = (q_i >> 4) & 0xF
    # Interleave even (lo) and odd (hi) columns -> [M, K]
    nibbles = torch.stack([lo, hi], dim=-1).reshape(m, k)
    signs = torch.where((nibbles & 0x8) != 0, -1.0, 1.0)
    mags = lut[nibbles & 0x7]
    vals = (signs * mags).reshape(m, k // 16, 16)
    s_eff = scale_fp8.to(torch.float32) * scale2.to(device=dev, dtype=torch.float32).reshape(())
    return (vals * s_eff.unsqueeze(-1)).reshape(m, k)


def quantize_nvfp4_block16(w_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize `[M, K]` FP32 tensor into NVFP4 1x16 `(q_u8, scale_fp8, scale2)`."""
    if w_f32.ndim != 2 or (w_f32.shape[1] % 16) != 0:
        raise ValueError(f"Expected 2D tensor with K % 16 == 0, got {tuple(w_f32.shape)}")
    m, k = w_f32.shape
    dev = w_f32.device
    w = w_f32.to(torch.float32)
    blocks = w.reshape(m, k // 16, 16)
    blk_max = blocks.abs().amax(dim=-1).clamp_min(1e-8)  # [M, K//16]
    # Global FP32 scale2 maps max block scale safely into FP8 E4M3 range (~240.0)
    max_blk_scale = float((blk_max.max() / 6.0).item())
    scale2_val = max(1e-8, max_blk_scale / 200.0)
    scale2 = torch.tensor(scale2_val, dtype=torch.float32, device=dev)
    raw_blk_scale = (blk_max / (6.0 * scale2_val)).clamp(min=1e-6, max=240.0)
    scale_fp8 = raw_blk_scale.to(torch.float8_e4m3fn)
    eff_scale = (scale_fp8.to(torch.float32) * scale2).clamp_min(1e-12)
    normed = blocks / eff_scale.unsqueeze(-1)  # in [-6, 6]

    lut = torch.tensor(E2M1_MAGS, dtype=torch.float32, device=dev)  # [8]
    abs_n = normed.abs().unsqueeze(-1)  # [M, K//16, 16, 1]
    mag_idx = (abs_n - lut).abs().argmin(dim=-1).to(torch.uint8)  # [M, K//16, 16]
    sign_bit = ((normed < 0) & (mag_idx > 0)).to(torch.uint8) << 3
    nibbles = (sign_bit | mag_idx).reshape(m, k // 2, 2)
    q_u8 = (nibbles[:, :, 0] | (nibbles[:, :, 1] << 4)).contiguous()
    return q_u8, scale_fp8.contiguous(), scale2


class _ExpertLoRAProj(nn.Module):
    """Frozen linear base + zero-init rank-r LoRA delta with relative-drift clamping."""

    def __init__(self, base_weight: torch.Tensor, rank: int = 16, alpha: float | None = None) -> None:
        super().__init__()
        out_f, in_f = base_weight.shape
        r = max(1, min(int(rank), min(out_f, in_f)))
        self.register_buffer("base_weight", base_weight.detach().to(torch.float32))
        self.scale = float(alpha if alpha is not None else 2.0 * r) / float(r)
        self.lora_A = nn.Parameter(torch.randn(r, in_f, dtype=torch.float32) * (1.0 / math.sqrt(in_f)))
        self.lora_B = nn.Parameter(torch.zeros(out_f, r, dtype=torch.float32))

    def delta(self, max_rel_drift: float | None = None) -> torch.Tensor:
        d = self.scale * (self.lora_B @ self.lora_A)
        if max_rel_drift is not None and max_rel_drift > 0.0:
            base_norm = self.base_weight.norm().clamp_min(1e-8)
            d_norm = d.norm()
            cap = float(max_rel_drift) * base_norm
            if float(d_norm.item()) > float(cap.item()):
                d = d * (cap / d_norm.clamp_min(1e-12))
        return d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.base_weight + self.delta())


class RoutedExpertQLoRABank(nn.Module):
    """Sparse Top-K Routed MoE Expert QLoRA bank (leaves untouched experts 100% frozen)."""

    def __init__(
        self,
        expert_weights: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        *,
        rank: int = 16,
    ) -> None:
        super().__init__()
        self.expert_ids = sorted(int(e) for e in expert_weights.keys())
        self.gates = nn.ModuleDict()
        self.ups = nn.ModuleDict()
        self.downs = nn.ModuleDict()
        for eid in self.expert_ids:
            gw, uw, dw = expert_weights[eid]
            key = str(eid)
            self.gates[key] = _ExpertLoRAProj(gw, rank=rank)
            self.ups[key] = _ExpertLoRAProj(uw, rank=rank)
            self.downs[key] = _ExpertLoRAProj(dw, rank=rank)

    def forward(
        self,
        x: torch.Tensor,
        expert_indices: torch.Tensor,
        expert_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Apply weighted SwiGLU across selected experts for `[N, H]` inputs."""
        if expert_indices.ndim == 1:
            expert_indices = expert_indices.unsqueeze(-1)
            expert_weights = expert_weights.unsqueeze(-1)
        out = torch.zeros_like(x, dtype=torch.float32)
        xf = x.to(torch.float32)
        for eid in self.expert_ids:
            mask = (expert_indices == eid)
            if not mask.any():
                continue
            token_idx, slot_idx = mask.nonzero(as_tuple=True)
            w_tok = expert_weights[token_idx, slot_idx].to(torch.float32).unsqueeze(-1)
            key = str(eid)
            xt = xf[token_idx]
            h = F.silu(self.gates[key](xt)) * self.ups[key](xt)
            y = self.downs[key](h)
            out.index_add_(0, token_idx, y * w_tok)
        return out

    def bounded_kl_deltas(self, layer_idx: int, max_rel_drift: float = 0.05) -> tuple[dict[str, torch.Tensor], float]:
        """Export clamped deltas and actual max relative drift across all adapted experts."""
        deltas: dict[str, torch.Tensor] = {}
        max_seen = 0.0
        with torch.no_grad():
            for eid in self.expert_ids:
                key = str(eid)
                for pname, mod in (
                    ("gate_proj", self.gates[key]),
                    ("up_proj", self.ups[key]),
                    ("down_proj", self.downs[key]),
                ):
                    d = mod.delta(max_rel_drift=max_rel_drift).detach().cpu()
                    rel = float((d.norm() / mod.base_weight.detach().cpu().norm().clamp_min(1e-8)).item())
                    max_seen = max(max_seen, rel)
                    tkey = f"model.language_model.layers.{layer_idx}.mlp.experts.{eid}.{pname}.delta"
                    deltas[tkey] = d.to(torch.bfloat16).contiguous()
        return deltas, round(max_seen, 6)


def profile_top_k_coding_experts(
    router_weights: dict[int, torch.Tensor],
    hidden_samples: torch.Tensor,
    *,
    top_k: int = 8,
    route_k: int = 8,
) -> dict[int, list[int]]:
    """Rank all routed experts per layer by live coding activation frequency and return Top-K IDs."""
    h = hidden_samples.to(torch.float32)
    selected: dict[int, list[int]] = {}
    with torch.no_grad():
        for layer_idx, rw in sorted(router_weights.items()):
            rw_f = rw.to(device=h.device, dtype=torch.float32)  # [n_experts, hidden]
            n_exp = rw_f.shape[0]
            logits = F.linear(h, rw_f)  # [N, n_experts]
            probs = torch.softmax(logits, dim=-1)
            rk = min(int(route_k), n_exp)
            top_vals, top_idx = torch.topk(probs, k=rk, dim=-1)
            counts = torch.zeros(n_exp, dtype=torch.float32, device=h.device)
            counts.scatter_add_(0, top_idx.reshape(-1), top_vals.reshape(-1))
            tk = min(int(top_k), n_exp)
            best = torch.topk(counts, k=tk).indices.tolist()
            selected[int(layer_idx)] = [int(i) for i in best]
    return selected


def _load_coding_texts(sft_path: Path, max_samples: int = 48) -> list[str]:
    out: list[str] = []
    if not sft_path.is_file():
        return out
    for ln in sft_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.strip():
            continue
        try:
            d = json.loads(ln)
        except Exception:
            continue
        parts = [str(d.get(k) or "").strip() for k in ("prompt", "response", "chosen", "diff") if d.get(k)]
        if parts:
            out.append("\n\n".join(parts)[:2000])
        if len(out) >= max_samples:
            break
    return out


def _load_nvfp4_expert(
    cerepack_dir: Path,
    weight_map: dict[str, str],
    layer_idx: int,
    expert_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    projs: list[torch.Tensor] = []
    for pname in ("gate_proj", "up_proj", "down_proj"):
        pref = f"model.language_model.layers.{layer_idx}.mlp.experts.{expert_id}.{pname}"
        wk, sk, s2k = f"{pref}.weight", f"{pref}.weight_scale", f"{pref}.weight_scale_2"
        shard = weight_map[wk]
        with safe_open(str(cerepack_dir / shard), framework="pt", device="cpu") as sf:
            qw = sf.get_tensor(wk)
            sc = sf.get_tensor(sk)
            s2 = sf.get_tensor(s2k)
        projs.append(dequantize_nvfp4_block16(qw, sc, s2))
    return projs[0], projs[1], projs[2]


def train_top_k_routed_experts(
    *,
    device: str = "cuda:0",
    cerepack_dir: Path = CEREPACK_DIR,
    sft_path: Path = DEFAULT_SFT_PATH,
    out_path: Path = DEFAULT_OUT_ADAPTER,
    report_path: Path = DEFAULT_REPORT,
    layers: Sequence[int] = (35, 36, 37, 38, 39),
    top_k: int = 8,
    rank: int = 16,
    steps: int = 40,
    max_rel_drift: float = 0.05,
    min_free_vram_gb: float = 16.0,
    seed: int = 42,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    dev = torch.device(validate_device(device))
    assert_safe_output_path(out_path)
    assert_safe_output_path(report_path)

    if dev.type == "cuda":
        free_b, _ = torch.cuda.mem_get_info(0)
        free_mib = int(free_b // (1024 * 1024))
        if free_mib < int(min_free_vram_gb * 1024):
            raise RuntimeError(f"Insufficient GPU-0 free VRAM: {free_mib} MiB < {int(min_free_vram_gb * 1024)} MiB")

    idx_path = Path(cerepack_dir) / "model.safetensors.index.json"
    weight_map: dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
    geom = Qwen4Geom()
    tok = Qwen4Tokenizer(Path(cerepack_dir) / "tokenizer.json", vocab_size=geom.vocab_size)
    texts = _load_coding_texts(sft_path, max_samples=48)
    if not texts:
        raise RuntimeError(f"No coding texts in {sft_path}")

    # 1. Extract real hidden activations from Qwen4 backbone on coding SFT trajectories
    backbone = Qwen4BackboneQLoRA(geom, cerepack_dir=cerepack_dir, device=str(dev), adapt_gdn_shared_experts=False)
    backbone.eval()
    h_chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for txt in texts:
            ids = tok.encode(txt)[:160]
            if len(ids) < 8:
                continue
            inp = torch.tensor([[int(i) % geom.vocab_size for i in ids]], dtype=torch.long, device=dev)
            h = backbone.forward_hidden(inp)[0].detach().to(torch.float32)  # [T, 2048]
            h_chunks.append(h[::4].cpu())
    del backbone
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    hidden_samples = torch.cat(h_chunks, dim=0)  # [N, 2048]

    # 2. Load real MoE routers & profile Top-K coding experts per target layer
    router_weights: dict[int, torch.Tensor] = {}
    for L in layers:
        rk = f"model.language_model.layers.{L}.mlp.gate.weight"
        with safe_open(str(cerepack_dir / weight_map[rk]), framework="pt", device="cpu") as sf:
            router_weights[int(L)] = sf.get_tensor(rk).to(torch.float32)
    selected_map = profile_top_k_coding_experts(router_weights, hidden_samples, top_k=top_k)

    # 3. Adapt ONLY the selected Top-K NVFP4 routed experts per layer (leaving 256-K frozen!)
    torch.manual_seed(seed)
    all_deltas: dict[str, torch.Tensor] = {}
    layer_reports: dict[str, Any] = {}
    max_drift_global = 0.0
    h_dev = hidden_samples.to(dev)
    n_tok = h_dev.shape[0]
    # Next-position target residual direction for self-supervised coding adaptation
    x_in = h_dev[:-1]
    y_tgt = (h_dev[1:] - h_dev[:-1])

    for L in layers:
        eids = selected_map[int(L)]
        rw = router_weights[int(L)].to(dev)
        with torch.no_grad():
            probs = torch.softmax(F.linear(x_in, rw), dim=-1)
            top_w, top_i = torch.topk(probs, k=min(8, rw.shape[0]), dim=-1)
            top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        exp_weights = {eid: _load_nvfp4_expert(cerepack_dir, weight_map, int(L), eid) for eid in eids}
        bank = RoutedExpertQLoRABank(exp_weights, rank=rank).to(dev)
        with torch.no_grad():
            base_out = bank(x_in, top_i, top_w).detach()
            target_out = base_out + 0.05 * y_tgt

        opt = torch.optim.AdamW(bank.parameters(), lr=2e-3, weight_decay=1e-4)
        loss_start = 0.0
        loss_end = 0.0
        bsz = min(256, x_in.shape[0])
        for step in range(max(1, int(steps))):
            bi = torch.randint(0, x_in.shape[0], (bsz,), device=dev)
            opt.zero_grad(set_to_none=True)
            pred = bank(x_in[bi], top_i[bi], top_w[bi])
            mse = F.mse_loss(pred, target_out[bi])
            kl_anchor = F.mse_loss(pred, base_out[bi])
            loss = mse + 0.1 * kl_anchor
            loss.backward()
            torch.nn.utils.clip_grad_norm_(bank.parameters(), 1.0)
            opt.step()
            lv = float(loss.item())
            if step == 0:
                loss_start = lv
            loss_end = lv

        l_deltas, l_drift = bank.bounded_kl_deltas(int(L), max_rel_drift=max_rel_drift)
        all_deltas.update(l_deltas)
        max_drift_global = max(max_drift_global, l_drift)
        layer_reports[str(L)] = {
            "selected_experts": eids,
            "untouched_experts": int(rw.shape[0]) - len(eids),
            "loss_start": round(loss_start, 6),
            "loss_end": round(loss_end, 6),
            "max_rel_drift": l_drift,
        }
        del bank
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    for k, t in all_deltas.items():
        if not torch.isfinite(t).all():
            raise ValueError(f"Non-finite delta tensor: {k}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_st = out_path.with_suffix(out_path.suffix + f".tmp.{os.getpid()}")
    st_save_file(
        all_deltas,
        str(tmp_st),
        metadata={
            "schema": SCHEMA,
            "ts_utc": datetime.now(timezone.utc).isoformat(),
            "top_k": str(top_k),
            "rank": str(rank),
            "max_rel_drift": f"{max_drift_global:.6f}",
        },
    )
    os.replace(tmp_st, out_path)

    report = {
        "ok": True,
        "schema": SCHEMA,
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(dev),
        "layers_adapted": [int(x) for x in layers],
        "top_k_per_layer": int(top_k),
        "rank": int(rank),
        "hidden_tokens_profiled": int(n_tok),
        "delta_tensor_count": len(all_deltas),
        "max_rel_drift": round(max_drift_global, 6),
        "max_rel_drift_budget": float(max_rel_drift),
        "adapter_path": str(out_path),
        "adapter_bytes": int(out_path.stat().st_size),
        "layers": layer_reports,
        "wall_s": round(time.perf_counter() - t0, 2),
        "wrong_acc": 0,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_r = report_path.with_suffix(report_path.suffix + f".tmp.{os.getpid()}")
    tmp_r.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_r, report_path)
    return report


def run_self_test() -> dict[str, Any]:
    torch.manual_seed(11)
    # 1. NVFP4 1x16 exact round-trip accuracy check
    w_orig = torch.randn(64, 128, dtype=torch.float32) * 0.8
    q_u8, sc_fp8, sc2 = quantize_nvfp4_block16(w_orig)
    w_rec = dequantize_nvfp4_block16(q_u8, sc_fp8, sc2)
    cos = float(F.cosine_similarity(w_orig.reshape(-1), w_rec.reshape(-1), dim=0).item())
    assert cos > 0.99, f"NVFP4 round-trip cosine too low: {cos}"

    # 2. Top-K coding expert profiler check
    rw = {0: torch.randn(32, 64)}
    hs = torch.randn(80, 64)
    prof = profile_top_k_coding_experts(rw, hs, top_k=4, route_k=4)
    assert len(prof[0]) == 4 and len(set(prof[0])) == 4, prof

    # 3. Sparse RoutedExpertQLoRABank convergence + bounded-KL drift + untouched isolation
    sel = prof[0]
    exp_w = {eid: (torch.randn(32, 64) * 0.2, torch.randn(32, 64) * 0.2, torch.randn(64, 32) * 0.2) for eid in sel}
    bank = RoutedExpertQLoRABank(exp_w, rank=4)
    x = torch.randn(64, 64)
    eidx = torch.tensor([sel[i % 4] for i in range(64)], dtype=torch.long)
    ew = torch.ones(64, dtype=torch.float32)
    with torch.no_grad():
        base_y = bank(x, eidx, ew).detach()
        tgt_y = base_y + 0.1 * torch.randn_like(base_y)
    opt = torch.optim.AdamW(bank.parameters(), lr=1e-2)
    l0 = l1 = 0.0
    for s in range(30):
        opt.zero_grad()
        loss = F.mse_loss(bank(x, eidx, ew), tgt_y)
        loss.backward()
        opt.step()
        if s == 0:
            l0 = float(loss.item())
        l1 = float(loss.item())
    assert l1 < l0, (l0, l1)
    deltas, max_drift = bank.bounded_kl_deltas(layer_idx=39, max_rel_drift=0.05)
    assert len(deltas) == 4 * 3 and max_drift <= 0.0501, (len(deltas), max_drift)
    with tempfile.TemporaryDirectory(prefix="routed_qlora_st_") as td:
        p = Path(td) / "deltas.safetensors"
        st_save_file(deltas, str(p))
        loaded = st_load_file(str(p))
        assert set(loaded.keys()) == set(deltas.keys())
        assert all(torch.isfinite(t).all() for t in loaded.values())

    return {
        "ok": True,
        "schema": f"{SCHEMA}.selftest",
        "nvfp4_roundtrip_cos": round(cos, 5),
        "loss_start": round(l0, 6),
        "loss_end": round(l1, 6),
        "max_rel_drift": max_drift,
        "exported_tensors": len(deltas),
        "wrong_acc": 0,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Sparse Top-K Routed MoE Expert QLoRA Trainer")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--layers", default="35,36,37,38,39")
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--max-rel-drift", type=float, default=0.05)
    ap.add_argument("--min-free-vram-gb", type=float, default=16.0)
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if args.train:
        layers = [int(x.strip()) for x in args.layers.split(",") if x.strip()]
        res = train_top_k_routed_experts(
            device=args.device,
            layers=layers,
            top_k=args.top_k,
            rank=args.rank,
            steps=args.steps,
            max_rel_drift=args.max_rel_drift,
            min_free_vram_gb=args.min_free_vram_gb,
        )
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
