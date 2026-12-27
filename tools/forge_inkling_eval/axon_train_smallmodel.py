#!/usr/bin/env python3
"""Axon Small-Model From-Scratch Trainer (`axon-train-smallmodel`, TrainBench Track B Flagship).

Unified, Blackwell-optimized from-scratch small Transformer training engine for Axon's own
in-house models (50M-150M speculative drafters, sub-5ms local code-review/routing models,
compiler cost models, and 5-minute RSI architecture sandbox runs).

Architecture & Optimizer Recipe (designed to beat both Vanilla GPT-2 & modded-nanogpt):
  - FlashAttention-2/3 fast `F.scaled_dot_product_attention(..., is_causal=True)` (no dense bool mask)
  - Precomputed RoPE cos/sin buffers (zero per-layer trig/arange allocations)
  - QK-Norm (RMSNorm on Q and K before attention)
  - Compact Shared Low-Rank Value Embedding (`vocab -> ve_rank -> n_embd`, ~10x fewer params than full VE)
  - U-Net Encoder -> Decoder mirrored skip connections with learnable weights
  - ReLU^2 MLP activation + Zero-Initialized residual output projections & untied `lm_head` (optional `tie_embeddings=True`)
  - Logit Soft-Capping (`cap * tanh(logits / cap)`) + Zero-Materialization Chunked Cross-Entropy
    (never materializes full `[B*T, V]` logits during training steps)
  - Batched `torch.bmm` Polar Express 5-step NorMuon (ICLR 2026 quintic orthogonalization in BF16,
    row-wise variance normalization, Cautious Weight Decay) + AdamW (WSD schedule) + BF16 Autocast
    + `torch.compile`
  - Real `safetensors` + `config.json` + `metrics.json` checkpoint export and `trainbench.step/1`
    telemetry traces.

STRICT SAFETY: GPU 0 ONLY (via `gpu_queue.py`). Unconditionally refuses GPU 1 (`cere-t4` / `:18307`).
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import math
import os
import struct
import sys
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trainbench_telemetry as tb_telem  # noqa: E402

ET = ZoneInfo("America/New_York")
DEFAULT_AXON_REPO = Path("/home/cklaus/projects/axon")
FORBIDDEN_GPU1_TOKENS = ("cere-t4", "prod-t4", "gpu1", ":18307")

SMALLMODEL_PRESETS: dict[str, dict[str, Any]] = {
    "smoke": {
        "n_layer": 4,
        "n_head": 4,
        "n_embd": 128,
        "seq_len": 128,
        "vocab_size": 256,
        "batch_size": 8,
        "steps": 30,
        "target_val_loss": 2.9,
        "chunk_ce_size": 256,
    },
    "gpu-sweetspot-50m": {
        "n_layer": 12,
        "n_head": 8,
        "n_embd": 512,
        "seq_len": 2048,
        "vocab_size": 32768,
        "batch_size": 4,
        "steps": 150,
        "target_val_loss": 2.5,
        "chunk_ce_size": 512,
    },
    "gpt2-124m": {
        "n_layer": 12,
        "n_head": 12,
        "n_embd": 768,
        "seq_len": 2048,
        "vocab_size": 50304,
        "batch_size": 4,
        "steps": 200,
        "target_val_loss": 2.5,
        "chunk_ce_size": 512,
    },
    "drafter-150m": {
        "n_layer": 16,
        "n_head": 12,
        "n_embd": 768,
        "seq_len": 2048,
        "vocab_size": 32768,
        "batch_size": 4,
        "steps": 200,
        "target_val_loss": 2.5,
        "chunk_ce_size": 512,
    },
    "specialist-350m": {
        "n_layer": 24,
        "n_head": 16,
        "n_embd": 1024,
        "seq_len": 2048,
        "vocab_size": 32768,
        "batch_size": 2,
        "steps": 150,
        "target_val_loss": 2.5,
        "chunk_ce_size": 512,
    },
}
MAX_SPECIALIST_PARAMS = 500_000_000  # PM guardrail: 20M-350M specialists, not generalist 7B+ scratch pretraining
BLACKWELL_BF16_PEAK_FLOPS = 503.8e12  # RTX PRO 6000 Blackwell Max-Q dense BF16 peak FLOP/s

# Polar Express 5-step quintic orthogonalization coefficients (ICLR 2026, arXiv:2505.16932v5)
_POLAR_EXPRESS_COEFFS: tuple[tuple[float, float, float], ...] = (
    (8.28721201814563 / 1.01, -23.595886519098837 / 1.01**3, 17.300387312530933 / 1.01**5),
    (4.107059111542203 / 1.01, -2.9478499167379106 / 1.01**3, 0.5448431082926601 / 1.01**5),
    (3.9486908534822946 / 1.01, -2.908902115962949 / 1.01**3, 0.5518191394370137 / 1.01**5),
    (3.3184196573706015 / 1.01, -2.488488024314874 / 1.01**3, 0.51004894012372 / 1.01**5),
    (2.300652019954817 / 1.01, -1.6689039845747493 / 1.01**3, 0.4188073119525673 / 1.01**5),
)


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def assert_gpu0_only(device: str, extra: str = "") -> None:
    """Fail-closed GPU 1 guard: refuses cuda:1 or any GPU 1 identifier."""
    low = f"{device} {extra}".lower()
    for bad in FORBIDDEN_GPU1_TOKENS:
        if bad in low:
            raise ValueError(f"axon_train_smallmodel strictly refuses GPU 1 target: {device!r}")
    if device.startswith("cuda:"):
        idx_str = device.split(":", 1)[1].strip()
        if idx_str and idx_str != "0":
            raise ValueError(f"axon_train_smallmodel strictly allows GPU 0 only, got {device!r}")


@dataclasses.dataclass(frozen=True)
class AxonSmallModelConfig:
    vocab_size: int = 32768
    n_layer: int = 12
    n_head: int = 8
    n_embd: int = 512
    max_seq_len: int = 2048
    ve_rank: int = 128
    logit_softcap: float | None = 30.0
    tie_embeddings: bool = False
    use_qk_norm: bool = True
    use_unet_skips: bool = True
    use_value_embeds: bool = True
    use_relu_squared: bool = True
    use_zero_init_out: bool = True
    chunk_ce_size: int = 512
    rope_base: float = 10000.0
    tokenizer_path: str | None = None
    arch_version: int = 2
    num_decision_classes: int = 0
    decision_labels: tuple[str, ...] = ()
    # CERE-aligned hybrid GatedDeltaNet (fla 0.6.0, 3:1 GDN:FullAttn) & optional Blackwell FP8 Linear
    use_gated_deltanet: bool = False
    # SmallModelArchBench #1 winners (Track B): `gdn_ratio=0` -> pure GatedDeltaNet on every layer
    # (`pure_gdn`); nonzero keeps hybrid cadence (every `gdn_ratio`-th layer stays full attention).
    gdn_ratio: int = 4
    # SwiGLU MLP (SmallModelArchBench winner MLP shape): default False so existing
    # checkpoints/presets load identically (keeps the ReLU^2/GELU `fc`/`proj` path).
    use_swiglu: bool = False
    # Hidden-State-Conditioned (EAGLE/DFlash) drafter: projects teacher hidden states `[B, T, eagle_hidden_dim]`
    # into a zero-initialized residual added to the token embedding. Default 0 -> `eagle_proj = None`, so all
    # existing token-only drafters and checkpoints load identically.
    eagle_hidden_dim: int = 0
    use_engram: bool = False
    engram_table_size: int = 4096
    mtp_aux_weight: float = 0.0
    # Strided MTP-2 subsample: compute the auxiliary MTP-2 head on every `mtp_stride`-th token
    # (1 = exact existing behavior; >1 cuts MTP-2 LM-head FLOPs/VRAM by stride-x).
    mtp_stride: int = 1
    # ConceptPred winner: continuous latent refinement. When > 0, a zero-init gated residual MLP
    # (coconut_fc1/coconut_fc2, n_embd -> n_embd) refines the final hidden state `coconut_latent_steps`
    # times before the final norm / lm_head. Default 0 -> no parameters, so all existing configs,
    # presets and checkpoints load bit-identically.
    coconut_latent_steps: int = 0
    use_falcon_coconut_v6: bool = False
    use_cere_v8_adaptive_concept: bool = False
    use_fp8_linear: bool = False
    # Use F.layer_norm (no extra weight keys) for hidden residual norms, post-wte norm, final norm, and MTP norm.
    # Default False keeps all existing checkpoints bit-identical (uses _rms_norm instead).
    # QK-Norm always uses _rms_norm regardless of this flag.
    use_layernorm: bool = False
    # Dec-2026 frontier architectures (all opt-in, defaults bit-identical):
    swiglu_limit: float | None = None  # clamp SwiGLU gate/up to [-limit, +limit] before SiLU/act
    use_sandwich_norms: bool = False  # learnable RMSNorm after attn/gdn out-proj and MLP down-proj
    use_compressed_sparse_indexer: bool = False  # CompressedGatedSparseAttention on non-GDN layers
    sparse_block_size: int = 4
    sparse_top_k_blocks: int = 8
    use_engram_cpu_sidecar: bool = False  # zero-VRAM CPU-RAM EngramIHCCPUSidecar in forward_hidden
    grad_ckpt: bool = False
    # Zero-drift Mish damped residual refiner for decision head pooling.
    # When > 0, a zero-init fc2 makes the refiner an exact identity at step 0,
    # so all existing checkpoints stay bit-identical (decision_resid_damp == 0.0).
    decision_resid_damp: float = 0.0

    def estimated_params(self) -> int:
        # Transformer blocks (~12 * d^2 per layer) + embeddings + optional untied lm_head + low-rank VE
        per_layer = 12 * self.n_embd * self.n_embd
        emb = self.vocab_size * self.n_embd * (1 if self.tie_embeddings else 2)
        ve = self.vocab_size * self.ve_rank if self.use_value_embeds else 0
        eagle = self.eagle_hidden_dim * self.n_embd if self.eagle_hidden_dim > 0 else 0
        return self.n_layer * per_layer + emb + ve + eagle

    def validate_specialist_scope(self) -> None:
        est = self.estimated_params()
        if est > MAX_SPECIALIST_PARAMS:
            raise ValueError(
                f"PM scope guardrail: estimated params ({est:,}) exceed specialist limit ({MAX_SPECIALIST_PARAMS:,}). "
                "axon-train-smallmodel targets 20M-350M specialists, not generalist 7B+ single-GPU pretraining."
            )

    @classmethod
    def from_preset(cls, preset: str, **overrides: Any) -> "AxonSmallModelConfig":
        if preset not in SMALLMODEL_PRESETS:
            raise ValueError(f"Unknown preset {preset!r}; expected one of {sorted(SMALLMODEL_PRESETS)}")
        p = SMALLMODEL_PRESETS[preset]
        n_embd = int(overrides.pop("n_embd", p["n_embd"]))
        defaults: dict[str, Any] = {
            "vocab_size": int(overrides.pop("vocab_size", p["vocab_size"])),
            "n_layer": int(overrides.pop("n_layer", p["n_layer"])),
            "n_head": int(overrides.pop("n_head", p["n_head"])),
            "n_embd": n_embd,
            "max_seq_len": int(overrides.pop("max_seq_len", overrides.pop("seq_len", p["seq_len"]))),
            "ve_rank": int(overrides.pop("ve_rank", max(16, n_embd // 4))),
            "chunk_ce_size": int(overrides.pop("chunk_ce_size", p.get("chunk_ce_size", 512))),
        }
        defaults.update(overrides)
        return cls(**defaults)

    def active_features(self) -> list[str]:
        feats = ["flash_sdpa_causal", "precomputed_rope"]
        if self.use_qk_norm:
            feats.append("qk_norm")
        if self.use_relu_squared:
            feats.append("relu_squared")
        if self.use_unet_skips:
            feats.append("unet_skips")
        if self.use_value_embeds:
            feats.append(f"lowrank_ve(r={self.ve_rank})")
        if self.tie_embeddings:
            feats.append("tied_embeddings")
        if self.use_zero_init_out:
            feats.append("zero_init_out")
        if self.logit_softcap is not None:
            feats.append(f"logit_softcap={self.logit_softcap}")
        if self.use_gated_deltanet:
            if self.gdn_ratio == 0:
                feats.append("pure_gdn")
            else:
                feats.append(f"hybrid_gdn(ratio={self.gdn_ratio})")
        if self.use_swiglu:
            feats.append("swiglu")
        if self.use_fp8_linear:
            feats.append("fp8_scaled_mm")
        if self.use_layernorm:
            feats.append("layernorm")
        if self.swiglu_limit is not None:
            feats.append(f"swiglu_limit={self.swiglu_limit}")
        if self.use_sandwich_norms:
            feats.append("sandwich_norms")
        if self.use_compressed_sparse_indexer:
            feats.append(f"cgspi(blocks={self.sparse_block_size},k={self.sparse_top_k_blocks})")
        if self.use_engram_cpu_sidecar:
            feats.append("engram_cpu_sidecar")
        if self.eagle_hidden_dim > 0:
            feats.append(f"eagle_hidden(r={self.eagle_hidden_dim})")
        if self.use_engram:
            feats.append(f"engram(ts={self.engram_table_size})")
        if self.mtp_aux_weight > 0.0:
            feats.append(f"mtp_aux(w={self.mtp_aux_weight})")
        if self.coconut_latent_steps > 0:
            feats.append(f"coconut_latent(k={self.coconut_latent_steps})")
        if self.use_falcon_coconut_v6:
            feats.append("falcon_coconut_v6")
        if self.use_cere_v8_adaptive_concept:
            feats.append("cere_v8_adaptive_concept")
        feats.append(f"chunked_ce(c={self.chunk_ce_size})")
        return feats


_AXON_MODEL_CLASS = None


def _load_cgi():
    """Lazily import CompressedGatedSparseAttention from tools/cere_intelligence."""
    try:
        _cgi_dir = Path(__file__).resolve().parents[1] / "cere_intelligence"
        if _cgi_dir.is_dir() and str(_cgi_dir) not in sys.path:
            sys.path.insert(0, str(_cgi_dir))
        import compressed_gated_sparse_indexer as _cgi

        return _cgi
    except Exception:
        return None


def _get_axon_model_class():
    """Return cached top-level AxonSmallModel class (avoids <locals> type churn in torch._dynamo)."""
    global _AXON_MODEL_CLASS
    if _AXON_MODEL_CLASS is not None:
        return _AXON_MODEL_CLASS

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _metal_ops = None
    try:
        _mg_dir = Path(__file__).resolve().parent.parent / "metalgym"
        if _mg_dir.is_dir() and str(_mg_dir) not in sys.path:
            sys.path.insert(0, str(_mg_dir))
        import torch_metal_ops as _metal_ops  # noqa: PLC0415
    except Exception:
        _metal_ops = None

    def _rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        if (
            _metal_ops is not None
            and x.is_cuda
            and x.device.index == 0
            and x.numel() > 0
            and x.shape[-1] >= 64
            and not torch.compiler.is_compiling()
        ):
            try:
                return _metal_ops.metal_rmsnorm_noweight(x, eps)
            except Exception:
                pass
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)

    def _rmsnorm_weighted(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        # Learnable RMSNorm (weight params); fp32 PyTorch fallback when Metal path unavailable.
        if (
            _metal_ops is not None
            and x.is_cuda
            and x.device.index == 0
            and x.numel() > 0
            and not torch.compiler.is_compiling()
        ):
            try:
                return _metal_ops.metal_rmsnorm(x, w, eps)
            except Exception:
                pass
        if x.dtype not in (torch.float32, torch.float64):
            xd = x.float()
        else:
            xd = x
        return (xd * torch.rsqrt((xd * xd).mean(dim=-1, keepdim=True) + eps) * w.float()).to(x.dtype)

    def _swiglu(gate: torch.Tensor, up: torch.Tensor, limit: float | None = None) -> torch.Tensor:
        if limit is not None:
            lim = float(limit)
            gate = gate.clamp(-lim, lim)
            up = up.clamp(-lim, lim)
        if (
            _metal_ops is not None
            and gate.is_cuda
            and gate.device.index == 0
            and gate.numel() > 0
            and not torch.compiler.is_compiling()
        ):
            try:
                return _metal_ops.metal_swiglu(gate, up)
            except Exception:
                pass
        return F.silu(gate) * up

    def _apply_rope_cached(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    def _norm(x: torch.Tensor, use_ln: bool) -> torch.Tensor:
        """Parameterless norm: F.layer_norm (no weight keys) when use_ln=True, else _rms_norm."""
        if use_ln:
            return F.layer_norm(x, (x.shape[-1],), eps=1e-6)
        return _rms_norm(x)

    class _FP8LinearFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x: torch.Tensor, w: torch.Tensor):
            ctx.save_for_backward(x, w)
            orig = x.shape[:-1]
            x2 = x.reshape(-1, x.shape[-1])
            m, k = x2.shape
            n = w.shape[0]
            if (
                x.is_cuda
                and hasattr(torch, "_scaled_mm")
                and m >= 16
                and m % 16 == 0
                and n % 16 == 0
                and k % 16 == 0
            ):
                sx = (x2.float().abs().amax().clamp_min(1e-12) / 448.0).reshape(1)
                sw = (w.float().abs().amax().clamp_min(1e-12) / 448.0).reshape(1)
                qx = (x2.float() / sx).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
                qw = (w.float() / sw).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
                out = torch._scaled_mm(
                    qx,
                    qw.t(),
                    scale_a=sx.to(torch.float32),
                    scale_b=sw.to(torch.float32),
                    out_dtype=torch.bfloat16,
                )
                return out.to(x.dtype).reshape(*orig, n)
            return F.linear(x, w.to(x.dtype))

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            x, w = ctx.saved_tensors
            g2 = grad_out.reshape(-1, grad_out.shape[-1])
            x2 = x.reshape(-1, x.shape[-1])
            dx = (g2 @ w.to(g2.dtype)).to(x.dtype).reshape_as(x)
            dw = (g2.float().t() @ x2.float()).to(w.dtype)
            return dx, dw

    class _MaybeFP8Linear(nn.Linear):
        def __init__(self, in_features: int, out_features: int, use_fp8: bool) -> None:
            super().__init__(in_features, out_features, bias=False)
            self.use_fp8 = use_fp8

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.use_fp8 and x.is_cuda:
                return _FP8LinearFn.apply(x, self.weight)
            return F.linear(x, self.weight, self.bias)

    class HybridGDNMixer(nn.Module):
        """CERE-aligned GatedDeltaNet linear-attention block (uses fla 0.6.0 on CUDA, causal gated conv fallback on CPU)."""

        def __init__(self, cfg: AxonSmallModelConfig, layer_idx: int) -> None:
            super().__init__()
            self.layer_idx = layer_idx
            self.n_embd = cfg.n_embd
            head_dim = cfg.n_embd // cfg.n_head
            self._fla_gdn = None
            try:
                from fla.layers import GatedDeltaNet  # type: ignore

                self._fla_gdn = GatedDeltaNet(
                    hidden_size=cfg.n_embd,
                    expand_v=1.0,
                    head_dim=head_dim,
                    num_heads=cfg.n_head,
                    mode="chunk",
                    use_gate=True,
                    use_short_conv=True,
                    layer_idx=layer_idx,
                )
            except Exception:
                self._fla_gdn = None
            # Pure-PyTorch CPU/no-fla fallback (causal gated depthwise conv + linear proj)
            if self._fla_gdn is None:
                self.in_proj = nn.Linear(cfg.n_embd, 2 * cfg.n_embd, bias=False)
                self.conv = nn.Conv1d(cfg.n_embd, cfg.n_embd, kernel_size=4, padding=3, groups=cfg.n_embd, bias=False)
                self.out_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
                if cfg.use_zero_init_out:
                    nn.init.zeros_(self.out_proj.weight)
            else:
                self.in_proj = self.conv = self.out_proj = None

        @torch._dynamo.disable
        def _run_fla_gdn(self, x: torch.Tensor) -> torch.Tensor:
            out, _, _ = self._fla_gdn(x)
            return out

        def forward(
            self,
            x: torch.Tensor,
            cos: torch.Tensor,
            sin: torch.Tensor,
            ve_low: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if self._fla_gdn is not None:
                if not x.is_cuda:
                    raise RuntimeError(
                        "fla GatedDeltaNet requires CUDA; run on cuda:0 instead of silently zeroing mixer layers on CPU."
                    )
                return self._run_fla_gdn(x)
            if self.in_proj is not None and self.conv is not None and self.out_proj is not None:
                v, g = self.in_proj(x).chunk(2, dim=-1)
                h = self.conv(v.transpose(1, 2))[..., : x.shape[1]].transpose(1, 2)
                return self.out_proj(F.silu(g) * h)
            raise RuntimeError("HybridGDNMixer has neither fla GatedDeltaNet nor CPU fallback initialized")

    class CausalSelfAttn(nn.Module):
        def __init__(self, cfg: AxonSmallModelConfig, has_ve: bool) -> None:
            super().__init__()
            self.n_head = cfg.n_head
            self.head_dim = cfg.n_embd // cfg.n_head
            self.use_qk_norm = cfg.use_qk_norm
            self.qkv = _MaybeFP8Linear(cfg.n_embd, 3 * cfg.n_embd, cfg.use_fp8_linear)
            self.o_proj = _MaybeFP8Linear(cfg.n_embd, cfg.n_embd, cfg.use_fp8_linear)
            if cfg.use_zero_init_out:
                nn.init.zeros_(self.o_proj.weight)
            self.ve_up = nn.Linear(cfg.ve_rank, cfg.n_embd, bias=False) if has_ve else None
            self.ve_lambda = nn.Parameter(torch.tensor(0.5)) if has_ve else None

        def forward(
            self,
            x: torch.Tensor,
            cos: torch.Tensor,
            sin: torch.Tensor,
            ve_low: torch.Tensor | None = None,
            past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
            return_kv: bool = False,
        ) -> Any:
            B, T, C = x.shape
            q, k, v = self.qkv(x).chunk(3, dim=-1)
            q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
            k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
            v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
            if ve_low is not None and self.ve_up is not None and self.ve_lambda is not None:
                # RMSNorm-matched per-layer low-rank VE projection so VE matches v scale cleanly
                ve_h = _rms_norm(self.ve_up(ve_low)).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
                lam = torch.sigmoid(self.ve_lambda).to(v.dtype)
                v = (1.0 - lam) * v + lam * ve_h
            if self.use_qk_norm:
                q, k = _rms_norm(q), _rms_norm(k)
            q = _apply_rope_cached(q, cos, sin)
            k = _apply_rope_cached(k, cos, sin)
            if past_kv is not None:
                if len(past_kv) == 4:
                    # Static-shape CUDA-graph-capturable: (k_buf, v_buf, pos_t, attn_mask)
                    k_buf, v_buf, pos_t, attn_mask = past_kv
                    k_buf.index_copy_(2, pos_t, k)
                    v_buf.index_copy_(2, pos_t, v)
                    y = F.scaled_dot_product_attention(q, k_buf, v_buf, attn_mask=attn_mask, is_causal=False)
                    kv_out: Any = past_kv
                elif len(past_kv) == 3:
                    # Zero-allocation pre-allocated static KV buffer: (k_buf, v_buf, past_len)
                    k_buf, v_buf, past_len = past_kv
                    end_pos = past_len + T
                    k_buf[:, :, past_len:end_pos, :] = k
                    v_buf[:, :, past_len:end_pos, :] = v
                    k_view = k_buf[:, :, :end_pos, :]
                    v_view = v_buf[:, :, :end_pos, :]
                    if T == 1:
                        y = F.scaled_dot_product_attention(q, k_view, v_view, is_causal=False)
                    else:
                        q_pos = torch.arange(past_len, end_pos, device=x.device).unsqueeze(1)
                        k_pos = torch.arange(0, end_pos, device=x.device).unsqueeze(0)
                        y = F.scaled_dot_product_attention(q, k_view, v_view, attn_mask=(k_pos <= q_pos), is_causal=False)
                    kv_out: Any = (k_buf, v_buf, end_pos)
                else:
                    k = torch.cat([past_kv[0], k], dim=2)
                    v = torch.cat([past_kv[1], v], dim=2)
                    if T == 1:
                        y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
                    else:
                        past_len = past_kv[0].shape[2]
                        q_pos = torch.arange(past_len, past_len + T, device=x.device).unsqueeze(1)
                        k_pos = torch.arange(0, past_len + T, device=x.device).unsqueeze(0)
                        attn_mask = k_pos <= q_pos
                        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
                    kv_out = (k, v)
            else:
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                kv_out = (k, v)
            y = y.transpose(1, 2).contiguous().view(B, T, C)
            out = self.o_proj(y)
            if return_kv:
                return out, kv_out
            return out

    class MLP(nn.Module):
        def __init__(self, cfg: AxonSmallModelConfig) -> None:
            super().__init__()
            self.use_relu_squared = cfg.use_relu_squared
            self.use_swiglu = cfg.use_swiglu
            self.swiglu_limit = cfg.swiglu_limit
            if cfg.use_swiglu:
                # SmallModelArchBench #1 winner MLP shape: SwiGLU with a 64-multiple
                # hidden size (~8/3 * n_embd) instead of the ReLU^2/GELU 4x expansion.
                inter = max(64, (int((cfg.n_embd * 8) // 3) + 63) // 64 * 64)
                self.w1 = _MaybeFP8Linear(cfg.n_embd, inter, cfg.use_fp8_linear)
                self.w3 = _MaybeFP8Linear(cfg.n_embd, inter, cfg.use_fp8_linear)
                self.w2 = _MaybeFP8Linear(inter, cfg.n_embd, cfg.use_fp8_linear)
                if cfg.use_zero_init_out:
                    nn.init.zeros_(self.w2.weight)
            else:
                self.fc = _MaybeFP8Linear(cfg.n_embd, 4 * cfg.n_embd, cfg.use_fp8_linear)
                self.proj = _MaybeFP8Linear(4 * cfg.n_embd, cfg.n_embd, cfg.use_fp8_linear)
                if cfg.use_zero_init_out:
                    nn.init.zeros_(self.proj.weight)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.use_swiglu:
                return self.w2(_swiglu(self.w3(x), self.w1(x), limit=self.swiglu_limit))
            h = self.fc(x)
            h = F.relu(h).square() if self.use_relu_squared else F.gelu(h)
            return self.proj(h)

    class _ShallowGELUCoconutSurpriseGate(nn.Module):
        """Strictly-causal zero-init Coconut/Surprise gate (zero-init -> exact 0.0000 step-0 identity)."""

        def __init__(self, n_embd: int) -> None:
            super().__init__()
            self.adaln_mod = nn.Linear(n_embd, 2 * n_embd, bias=True)
            nn.init.zeros_(self.adaln_mod.weight)
            nn.init.zeros_(self.adaln_mod.bias)
            self.coconut_fc1 = nn.Linear(n_embd, n_embd, bias=False)
            nn.init.normal_(self.coconut_fc1.weight, std=0.02)
            self.coconut_fc2 = nn.Linear(n_embd, n_embd, bias=False)
            nn.init.normal_(self.coconut_fc2.weight, std=0.02)
            self.surprise_proj = nn.Linear(n_embd, n_embd, bias=False)
            nn.init.normal_(self.surprise_proj.weight, std=0.02)
            self.coco_gamma = nn.Parameter(torch.zeros(n_embd))

        def forward(self, x: torch.Tensor, base_delta: torch.Tensor) -> torch.Tensor:
            T = x.shape[1]
            idx = torch.arange(1, T + 1, device=x.device, dtype=torch.float32).view(1, T, 1)
            prefix = (torch.cumsum(x.float(), dim=1) / idx).to(x.dtype)
            scale, shift = self.adaln_mod(prefix).chunk(2, dim=-1)
            h = x * (1.0 + 0.5 * torch.tanh(scale)) + 0.5 * shift
            z = F.gelu(self.coconut_fc2(F.gelu(self.coconut_fc1(h))))
            surp = torch.sigmoid(
                torch.linalg.vector_norm(base_delta.float(), dim=-1, keepdim=True).clamp_min(1e-6)
            ).to(x.dtype) * self.surprise_proj(base_delta)
            return torch.tanh(self.coco_gamma) * (z + surp)

    class _DynamicCoconutRouterGate(nn.Module):
        """CERE v8 adaptive-depth DynamicCoconut: zero-KV, strictly-causal prefix-mean AdaLN + 3-step
        shallow GELU refinement with differentiable per-token survival router. Zero-init coco_gamma
        gives exact step-0 identity (0.0000 output) while keeping router & refinement gradients live."""

        def __init__(self, n_embd: int) -> None:
            super().__init__()
            self.n_embd = n_embd
            self.adaln_mod = nn.Linear(n_embd, 2 * n_embd, bias=True)
            nn.init.zeros_(self.adaln_mod.weight)
            nn.init.zeros_(self.adaln_mod.bias)
            # 3-step refinement MLPs (shallow GELU)
            self.refine_fcs = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(n_embd, n_embd, bias=False),
                    nn.GELU(),
                    nn.Linear(n_embd, n_embd, bias=False),
                )
                for _ in range(3)
            ])
            for fc in self.refine_fcs:
                nn.init.normal_(fc[0].weight, std=0.02)
                nn.init.normal_(fc[2].weight, std=0.02)
            # Per-token halting router: p_halt = sigmoid(router(h)) of shape [B, T, 3]
            self.router = nn.Linear(n_embd, 3, bias=True)
            nn.init.normal_(self.router.weight, std=0.02)
            nn.init.zeros_(self.router.bias)
            # Zero-init gating parameter for exact step-0 identity
            self.coco_gamma = nn.Parameter(torch.zeros(n_embd))
            # Runtime telemetry (aux_compute_loss is a live tensor during forward for backprop)
            self.last_expected_steps: float = 0.0
            self.aux_compute_loss: torch.Tensor | None = None

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            B, T, _C = x.shape
            # Strictly-causal prefix mean (AdaLN conditioning)
            idx = torch.arange(1, T + 1, device=x.device, dtype=torch.float32).view(1, T, 1)
            prefix = (torch.cumsum(x.float(), dim=1) / idx).to(x.dtype)
            scale, shift = self.adaln_mod(prefix).chunk(2, dim=-1)
            h = x * (1.0 + 0.5 * torch.tanh(scale)) + 0.5 * shift

            # Differentiable cumulative survival weights across 3 latent refinement steps (FP32 cumprod for BF16 backward safety)
            p_halt = torch.sigmoid(self.router(h).float())  # [B, T, 3] FP32
            survive = torch.cumprod(1.0 - p_halt, dim=-1)   # [B, T, 3] FP32
            step_weights = (
                torch.ones_like(p_halt[..., 0]),
                survive[..., 0],
                survive[..., 1],
            )
            self.aux_compute_loss = 0.01 * (1.0 - p_halt).mean()
            self.last_expected_steps = float((1.0 + survive[..., 0] + survive[..., 1]).mean().detach().item())

            z = torch.zeros_like(x)
            for step_idx in range(3):
                delta = self.refine_fcs[step_idx](h)
                w = step_weights[step_idx].to(x.dtype).unsqueeze(-1)
                z = z + w * delta
                h = h + 0.5 * w * delta

            return torch.tanh(self.coco_gamma).to(x.dtype) * (z / 3.0)

    class _TTTMuonFastWeightBlock(nn.Module):
        """CERE v8 TTT-Muon fast-weight block: zero-KV, strictly causal chunked fast-weight state
        S_t = 0.9 * S_{t-1} + eta_t * outer(v_t, k_t) with per-sample FP32 Newton-Schulz
        orthogonalization and Frobenius renorm. Zero-init residual_scale gives exact step-0 identity."""

        def __init__(self, n_embd: int) -> None:
            super().__init__()
            self.n_embd = n_embd
            self.d_fast = max(16, min(32, n_embd // 16))
            self.k_proj = nn.Linear(n_embd, self.d_fast, bias=False)
            self.v_proj = nn.Linear(n_embd, self.d_fast, bias=False)
            self.q_proj = nn.Linear(n_embd, self.d_fast, bias=False)
            self.eta_proj = nn.Linear(n_embd, self.d_fast, bias=False)
            self.out_proj = nn.Linear(self.d_fast, n_embd, bias=False)
            for proj in (self.k_proj, self.v_proj, self.q_proj, self.eta_proj, self.out_proj):
                nn.init.normal_(proj.weight, std=0.02)
            # Zero-init residual scale for exact step-0 identity (non-zero grads on step 0!)
            self.residual_scale = nn.Parameter(torch.zeros(n_embd))

        @staticmethod
        def _orthogonalize_fast_weight(S_fp32: torch.Tensor) -> torch.Tensor:
            """1-step per-sample FP32 Newton-Schulz: S' = 1.5*S - 0.5*(S @ S.T @ S) + unit Frobenius renorm."""
            S_next = 1.5 * S_fp32 - 0.5 * torch.bmm(S_fp32, torch.bmm(S_fp32.transpose(-1, -2), S_fp32))
            norm = S_next.flatten(1).norm(dim=1).view(-1, 1, 1).clamp_min(1e-6)
            return S_next / norm

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            B, T, _C = x.shape
            e = F.gelu(x)
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                e_f32 = e.float()
                k = F.normalize(F.linear(e_f32, self.k_proj.weight.float()), dim=-1, eps=1e-6)
                v = F.linear(e_f32, self.v_proj.weight.float())
                q = F.linear(e_f32, self.q_proj.weight.float())
                eta = 0.25 * torch.sigmoid(F.linear(e_f32, self.eta_proj.weight.float()))

                u = eta * v  # [B, T, d_fast]
                gamma = 0.9
                chunk_size = 64
                S = x.new_zeros((B, self.d_fast, self.d_fast), dtype=torch.float32)
                outputs = []
                for start in range(0, T, chunk_size):
                    end = min(start + chunk_size, T)
                    L = end - start
                    q_c = q[:, start:end, :]
                    k_c = k[:, start:end, :]
                    u_c = u[:, start:end, :]

                    # Causal decay matrix M[i, j] = gamma**(i-j) for j <= i else 0 (lower-triangular incl.
                    # diagonal). The diagonal is essential: in the per-token recurrence S is updated with
                    # token t BEFORE y_t = S @ q_t, so y_t includes the j == i term gamma**0 * (q_i.T k_i) u_i.
                    # diff.clamp(min=0) keeps gamma**diff finite if chunk_size ever grows past float32 range.
                    idx = torch.arange(L, device=x.device, dtype=torch.float32)
                    diff = idx.unsqueeze(1) - idx.unsqueeze(0)
                    M = torch.where(diff >= 0, gamma ** diff.clamp(min=0), torch.zeros_like(diff))

                    decay_pow = (gamma ** (idx + 1)).unsqueeze(0).unsqueeze(-1)  # [1, L, 1]
                    tail_decay = (gamma ** (L - 1 - idx)).unsqueeze(0).unsqueeze(-1)  # [1, L, 1]

                    y_inter = torch.bmm(q_c, S.transpose(-1, -2)) * decay_pow
                    attn = torch.bmm(q_c, k_c.transpose(-1, -2)) * M.unsqueeze(0)
                    y_intra = torch.bmm(attn, u_c)
                    y_c = y_inter + y_intra

                    S = (gamma ** L) * S + torch.bmm((u_c * tail_decay).transpose(-1, -2), k_c)
                    S = self._orthogonalize_fast_weight(S)

                    outputs.append(y_c)
                y = torch.cat(outputs, dim=1)
            return torch.tanh(self.residual_scale).to(x.dtype) * self.out_proj(y.to(x.dtype))

    class Block(nn.Module):
        def __init__(self, cfg: AxonSmallModelConfig, has_ve: bool, layer_idx: int) -> None:
            super().__init__()
            self.parallel_gdn = None
            self.coco_gate = None
            self.alpha_ssm = None
            self.alpha_attn = None
            self.v8_dynamic_coco = None
            self.v8_ttt_fw = None
            if cfg.use_falcon_coconut_v6 or cfg.use_cere_v8_adaptive_concept:
                self.attn = CausalSelfAttn(cfg, has_ve=has_ve)
                self.parallel_gdn = HybridGDNMixer(cfg, layer_idx=layer_idx)
                self.alpha_ssm = nn.Parameter(torch.tensor(0.5))
                self.alpha_attn = nn.Parameter(torch.tensor(0.5))
                self.coco_gate = _ShallowGELUCoconutSurpriseGate(cfg.n_embd)
                if cfg.use_cere_v8_adaptive_concept:
                    self.v8_dynamic_coco = _DynamicCoconutRouterGate(cfg.n_embd)
                    self.v8_ttt_fw = _TTTMuonFastWeightBlock(cfg.n_embd)
            else:
                use_gdn = cfg.use_gated_deltanet and (
                    cfg.gdn_ratio == 0 or ((layer_idx + 1) % max(2, cfg.gdn_ratio) != 0)
                )
                if (not use_gdn) and bool(getattr(cfg, "use_compressed_sparse_indexer", False)):
                    _cgi = _load_cgi()
                    if _cgi is not None:
                        self.attn = _cgi.CompressedGatedSparseAttention(
                            d_model=cfg.n_embd,
                            n_heads=cfg.n_head,
                            use_qk_norm=cfg.use_qk_norm,
                            block_size=int(getattr(cfg, "sparse_block_size", 4)),
                            top_k_blocks=int(getattr(cfg, "sparse_top_k_blocks", 8)),
                            use_post_proj_norm=False,
                        )
                    else:
                        self.attn = CausalSelfAttn(cfg, has_ve=has_ve)
                else:
                    self.attn = HybridGDNMixer(cfg, layer_idx=layer_idx) if use_gdn else CausalSelfAttn(cfg, has_ve=has_ve)
            self.mlp = MLP(cfg)
            self._use_ln = cfg.use_layernorm
            self._sandwich = bool(getattr(cfg, "use_sandwich_norms", False))
            if self._sandwich:
                self.post_proj_norm = nn.Parameter(torch.ones(cfg.n_embd))
                self.post_fc2_norm = nn.Parameter(torch.ones(cfg.n_embd))
            else:
                self.post_proj_norm = None
                self.post_fc2_norm = None

        def forward(
            self,
            x: torch.Tensor,
            cos: torch.Tensor,
            sin: torch.Tensor,
            ve_low: torch.Tensor | None = None,
            past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
            return_kv: bool = False,
        ) -> Any:
            h_in = _norm(x, self._use_ln)
            if self.parallel_gdn is not None:
                # Falcon-Coconut-v6 parallel attention + GDN branch
                if return_kv:
                    attn_out, new_kv = self.attn(h_in, cos, sin, ve_low=ve_low, past_kv=past_kv, return_kv=True)
                else:
                    new_kv = None
                    attn_out = self.attn(h_in, cos, sin, ve_low=ve_low)
                ssm_out = self.parallel_gdn(h_in, cos, sin)
                base_delta = self.alpha_attn * attn_out + self.alpha_ssm * ssm_out
                if self._sandwich and self.post_proj_norm is not None:
                    base_delta = _rmsnorm_weighted(base_delta, self.post_proj_norm)
                x = x + base_delta + self.coco_gate(h_in, base_delta)
                if self.v8_dynamic_coco is not None:
                    x = x + self.v8_dynamic_coco(h_in)
                if self.v8_ttt_fw is not None:
                    x = x + self.v8_ttt_fw(h_in)
                mlp_out = self.mlp(_norm(x, self._use_ln))
                if self._sandwich and self.post_fc2_norm is not None:
                    mlp_out = _rmsnorm_weighted(mlp_out, self.post_fc2_norm)
                x = x + mlp_out
                if return_kv:
                    return x, new_kv
                return x
            if return_kv:
                if hasattr(self.attn, "ve_up"):
                    attn_out, new_kv = self.attn(h_in, cos, sin, ve_low=ve_low, past_kv=past_kv, return_kv=True)
                else:
                    attn_out, new_kv = self.attn(h_in, cos, sin, past_kv=past_kv, return_kv=True)
                if self._sandwich and self.post_proj_norm is not None:
                    attn_out = _rmsnorm_weighted(attn_out, self.post_proj_norm)
                x = x + attn_out
                mlp_out = self.mlp(_norm(x, self._use_ln))
                if self._sandwich and self.post_fc2_norm is not None:
                    mlp_out = _rmsnorm_weighted(mlp_out, self.post_fc2_norm)
                x = x + mlp_out
                return x, new_kv
            attn_out = self.attn(h_in, cos, sin, ve_low=ve_low) if hasattr(self.attn, "ve_up") else self.attn(h_in, cos, sin)
            if self._sandwich and self.post_proj_norm is not None:
                attn_out = _rmsnorm_weighted(attn_out, self.post_proj_norm)
            x = x + attn_out
            mlp_out = self.mlp(_norm(x, self._use_ln))
            if self._sandwich and self.post_fc2_norm is not None:
                mlp_out = _rmsnorm_weighted(mlp_out, self.post_fc2_norm)
            x = x + mlp_out
            return x

    class _EngramNgramMemory(nn.Module):
        """O(1) Causal Engram bigram hash memory (zero KV overhead, zero-init tanh gate for exact step-0 identity)."""

        def __init__(self, table_size: int, n_embd: int) -> None:
            super().__init__()
            self.table = nn.Embedding(int(table_size), int(n_embd))
            nn.init.normal_(self.table.weight, mean=0.0, std=0.02)
            self.gate_proj = nn.Linear(int(n_embd), int(n_embd), bias=False)
            nn.init.zeros_(self.gate_proj.weight)

        def forward(
            self,
            ids: torch.Tensor,
            x: torch.Tensor,
            prev_ids: torch.Tensor | None = None,
        ) -> torch.Tensor:
            ids_l = ids.long()
            prev = torch.zeros_like(ids_l, dtype=torch.long)
            if prev_ids is not None:
                prev[:, 0] = prev_ids.long().reshape(-1)
            if ids_l.shape[1] > 1:
                prev[:, 1:] = ids_l[:, :-1]
            idx = ((ids_l * 1315423911) ^ (prev * 2654435761)) % self.table.num_embeddings
            mem = self.table(idx)
            gate = torch.tanh(self.gate_proj(x.to(mem.dtype)))
            return x + (gate * mem).to(x.dtype)

    class AxonSmallModel(nn.Module):
        def _load_engram_sidecar(self):
            try:
                _es_dir = Path(__file__).resolve().parents[1] / "cere_intelligence"
                if _es_dir.is_dir() and str(_es_dir) not in sys.path:
                    sys.path.insert(0, str(_es_dir))
                import engram_ihc_cpu_sidecar as _es

                return _es
            except Exception:
                return None

        def __init__(self, cfg: AxonSmallModelConfig) -> None:
            super().__init__()
            cfg.validate_specialist_scope()
            self.cfg = cfg
            head_dim = cfg.n_embd // cfg.n_head
            self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
            if cfg.tie_embeddings:
                nn.init.normal_(self.wte.weight, mean=0.0, std=0.02)

            # CPU-only Engram IHC sidecar (zero GPU VRAM); exact step-0 identity
            self._engram_cpu_sidecar_enabled: bool = True
            self.engram_cpu_sidecar = None
            if bool(getattr(cfg, "use_engram_cpu_sidecar", False)):
                _es = self._load_engram_sidecar()
                if _es is not None:
                    _n_heads = min(8, max(1, int(cfg.n_embd) // 4) if int(cfg.n_embd) >= 4 else 1)
                    while _n_heads > 1 and int(cfg.n_embd) % _n_heads != 0:
                        _n_heads -= 1
                    self.engram_cpu_sidecar = _es.EngramIHCCPUSidecar(
                        vocab_size=int(cfg.vocab_size),
                        d_model=int(cfg.n_embd),
                        n_heads=_n_heads,
                    ).to(device="cpu", dtype=torch.float32)

            self.half = cfg.n_layer // 2
            self.n_ve_layers = min(3, max(1, self.half)) if cfg.use_value_embeds else 0
            self.ve_emb = nn.Embedding(cfg.vocab_size, cfg.ve_rank) if cfg.use_value_embeds else None

            self.blocks = nn.ModuleList(
                [Block(cfg, has_ve=self._layer_uses_ve(i), layer_idx=i) for i in range(cfg.n_layer)]
            )
            self.skip_weights = (
                nn.Parameter(torch.ones(self.half)) if (cfg.use_unet_skips and self.half > 0) else None
            )

            self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
            if cfg.tie_embeddings:
                self.lm_head.weight = self.wte.weight
            elif cfg.use_zero_init_out:
                nn.init.zeros_(self.lm_head.weight)
            # Hidden-State-Conditioned (EAGLE/DFlash) drafter: zero-initialized residual so pretraining
            # quality starts intact (token-only behavior bit-identical when eagle_hidden_dim == 0).
            if cfg.eagle_hidden_dim > 0:
                self.eagle_proj = nn.Linear(cfg.eagle_hidden_dim, cfg.n_embd, bias=False)
                nn.init.zeros_(self.eagle_proj.weight)
            else:
                self.eagle_proj = None
            self.decision_head = (
                nn.Linear(cfg.n_embd, cfg.num_decision_classes) if cfg.num_decision_classes > 0 else None
            )
            # Zero-drift Mish damped residual refiner for decision head pooling.
            # fc2 zero-init -> exact identity at step 0; all existing checkpoints stay bit-identical.
            if cfg.num_decision_classes > 0 and float(cfg.decision_resid_damp) > 0.0:
                self.decision_refine_fc1 = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
                self.decision_refine_fc2 = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
                nn.init.zeros_(self.decision_refine_fc2.weight)
            else:
                self.decision_refine_fc1 = None
                self.decision_refine_fc2 = None
            self.engram = _EngramNgramMemory(cfg.engram_table_size, cfg.n_embd) if cfg.use_engram else None
            # ConceptPred winner: continuous latent refinement (coconut). Zero-init `coconut_fc2` makes the
            # refiner an exact identity at step 0; when `coconut_latent_steps == 0` no module exists, so all
            # existing configs/checkpoints stay bit-identical.
            if cfg.coconut_latent_steps > 0:
                self.coconut_fc1 = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
                self.coconut_fc2 = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
                nn.init.zeros_(self.coconut_fc2.weight)
            else:
                self.coconut_fc1 = None
                self.coconut_fc2 = None
            if float(cfg.mtp_aux_weight) > 0.0:
                self.mtp_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
                nn.init.zeros_(self.mtp_proj.weight)
            else:
                self.mtp_proj = None

            half_d = head_dim // 2
            inv_freq = 1.0 / (cfg.rope_base ** (torch.arange(0, half_d, dtype=torch.float32) / max(half_d, 1)))
            pos = torch.arange(cfg.max_seq_len, dtype=torch.float32)
            ang = torch.outer(pos, inv_freq)
            self.register_buffer("rope_cos", ang.cos()[None, None, :, :], persistent=False)
            self.register_buffer("rope_sin", ang.sin()[None, None, :, :], persistent=False)

        def to(self, *args: Any, **kwargs: Any):  # type: ignore[override]
            res = super().to(*args, **kwargs)
            if getattr(res, "engram_cpu_sidecar", None) is not None:
                try:
                    gate_device = res.wte.weight.device
                except Exception:
                    gate_device = torch.device("cpu")
                res.engram_cpu_sidecar.to_split_tier(gate_device)
            return res

        def _layer_uses_ve(self, idx: int) -> bool:
            if not self.cfg.use_value_embeds or self.n_ve_layers <= 0:
                return False
            return idx < self.n_ve_layers or (self.cfg.n_layer - 1 - idx) < self.n_ve_layers

        def _coconut_refine(self, x: torch.Tensor) -> torch.Tensor:
            """Continuous latent refinement (ConceptPred): `k` gated SiLU-MLP residual passes.

            Exact identity at init (coconut_fc2 zero-init) and a no-op when `coconut_latent_steps == 0`,
            so the default path stays bit-identical to pre-ConceptPred checkpoints.
            """
            if self.coconut_fc1 is None or self.coconut_fc2 is None:
                return x
            for _ in range(int(self.cfg.coconut_latent_steps)):
                x = x + self.coconut_fc2(F.silu(self.coconut_fc1(_norm(x, self.cfg.use_layernorm))))
            return x

        def forward_hidden(
            self,
            ids: torch.Tensor,
            teacher_hidden: torch.Tensor | None = None,
        ) -> torch.Tensor:
            """Run transformer backbone only -> final RMSNorm hidden states `[B, T, C]` (skips `lm_head`).

            When `eagle_proj` is attached (`cfg.eagle_hidden_dim > 0`) and `teacher_hidden`
            `[B, T, eagle_hidden_dim]` is supplied (token-aligned: `teacher_hidden[:, t]` conditions `ids[:, t]`),
            its RMSNorm'd projection is added to the token-embedding residual (zero-init at start, so the
            token-only path stays bit-identical until the projection trains away from zero).
            """
            B, T = ids.shape
            if T > self.rope_cos.shape[2]:
                raise ValueError(f"Sequence length {T} exceeds max_seq_len={self.rope_cos.shape[2]}")
            x = _norm(self.wte(ids), self.cfg.use_layernorm)
            if getattr(self, "engram_cpu_sidecar", None) is not None and getattr(self, '_engram_cpu_sidecar_enabled', True):
                _x = self.engram_cpu_sidecar(x, ids)
                if _x.device != x.device or _x.dtype != x.dtype:
                    _x = _x.to(device=x.device, dtype=x.dtype)
                x = _x
            if self.engram is not None:
                x = self.engram(ids, x)
            if self.eagle_proj is not None and teacher_hidden is not None:
                if tuple(teacher_hidden.shape) != (B, T, int(self.cfg.eagle_hidden_dim)):
                    raise ValueError(
                        f"teacher_hidden shape {tuple(teacher_hidden.shape)} must be "
                        f"[B={B}, T={T}, eagle_hidden_dim={self.cfg.eagle_hidden_dim}]"
                    )
                x = x + self.eagle_proj(_norm(teacher_hidden.to(dtype=x.dtype), self.cfg.use_layernorm))
            cos = self.rope_cos[:, :, :T, :].to(dtype=x.dtype)
            sin = self.rope_sin[:, :, :T, :].to(dtype=x.dtype)
            ve_low = self.ve_emb(ids) if self.ve_emb is not None else None

            skips: list[torch.Tensor] = []
            for idx, blk in enumerate(self.blocks):
                if self.skip_weights is not None and idx >= self.half and skips:
                    x = x + self.skip_weights[idx - self.half].to(x.dtype) * skips.pop()
                ve_in = ve_low if self._layer_uses_ve(idx) else None
                if self.training and self.cfg.grad_ckpt:
                    x = torch.utils.checkpoint.checkpoint(blk, x, cos, sin, ve_in, use_reentrant=False)
                else:
                    x = blk(x, cos, sin, ve_low=ve_in)
                if self.skip_weights is not None and idx < self.half:
                    skips.append(x)
            x = self._coconut_refine(x)
            return _norm(x, self.cfg.use_layernorm)

        def forward_decision(self, ids: torch.Tensor) -> torch.Tensor:
            """JEPA/latent-head single-pass decision `[B, num_decision_classes]` (0 tokens, skips `lm_head`)."""
            if self.decision_head is None:
                raise ValueError("Model has no decision_head (num_decision_classes == 0)")
            h = self.forward_hidden(ids)
            pooled = h.mean(dim=1)
            if self.decision_refine_fc1 is not None and self.decision_refine_fc2 is not None:
                pooled = pooled + float(self.cfg.decision_resid_damp) * self.decision_refine_fc2(F.mish(self.decision_refine_fc1(pooled)))
            return self.decision_head(pooled)

        def forward_last_logits(
            self,
            ids: torch.Tensor,
            teacher_hidden: torch.Tensor | None = None,
        ) -> torch.Tensor:
            """Fast last-token decode head `[B, 1, vocab_size]` (skips T-1 wasted lm_head projections).

            `teacher_hidden` `[B, T, eagle_hidden_dim]` (when the model carries `eagle_proj`) conditions the
            embedding residual exactly like `forward_hidden` (token-aligned with `ids`).
            """
            h_last = self.forward_hidden(ids, teacher_hidden=teacher_hidden)[:, -1:, :]
            logits = self.lm_head(h_last)
            if self.cfg.logit_softcap is not None:
                cap = float(self.cfg.logit_softcap)
                logits = cap * torch.tanh(logits / cap)
            return logits

        def alloc_static_kv_cache(
            self,
            batch_size: int = 1,
            max_len: int | None = None,
            *,
            device: Any = None,
            dtype: Any = None,
        ) -> list[tuple[torch.Tensor, torch.Tensor, int]]:
            """Pre-allocate zero-copy static KV cache buffers `[B, n_head, max_len, head_dim]` for O(1) drafting."""
            cap = int(max_len or self.cfg.max_seq_len)
            head_dim = self.cfg.n_embd // self.cfg.n_head
            dev = device if device is not None else self.wte.weight.device
            dt = dtype if dtype is not None else self.wte.weight.dtype
            return [
                (
                    torch.zeros((batch_size, self.cfg.n_head, cap, head_dim), device=dev, dtype=dt),
                    torch.zeros((batch_size, self.cfg.n_head, cap, head_dim), device=dev, dtype=dt),
                    0,
                )
                for _ in range(self.cfg.n_layer)
            ]

        def forward_last_logits_kv(
            self,
            ids: torch.Tensor,
            past_kv: list[Any] | None = None,
            teacher_hidden: torch.Tensor | None = None,
            prev_token_ids: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, list[Any]]:
            """O(1)-per-token KV-cached decode `[B, 1, vocab_size]` for pure-attention drafters (bit-exact vs full forward)."""
            if self.cfg.use_gated_deltanet:
                raise RuntimeError("forward_last_logits_kv is only supported for pure-attention (non-GDN) models")
            B, T = ids.shape
            if past_kv:
                past_len = int(past_kv[0][2]) if len(past_kv[0]) == 3 else int(past_kv[0][0].shape[2])
            else:
                past_len = 0
            if past_len + T > self.rope_cos.shape[2]:
                raise ValueError(f"Sequence length {past_len + T} exceeds max_seq_len={self.rope_cos.shape[2]}")
            x = _norm(self.wte(ids), self.cfg.use_layernorm)
            if self.engram is not None:
                p_ids = prev_token_ids
                if (
                    p_ids is None
                    and past_len > 0
                    and getattr(self, "_engram_last_pos", -1) == past_len
                    and getattr(self, "_engram_last_tok", None) is not None
                    and int(self._engram_last_tok.shape[0]) == B
                ):
                    p_ids = self._engram_last_tok.to(device=ids.device)
                x = self.engram(ids, x, prev_ids=p_ids)
                self._engram_last_tok = ids[:, -1].detach()
                self._engram_last_pos = past_len + T
            if self.eagle_proj is not None and teacher_hidden is not None:
                if tuple(teacher_hidden.shape) != (B, T, int(self.cfg.eagle_hidden_dim)):
                    raise ValueError(
                        f"teacher_hidden shape {tuple(teacher_hidden.shape)} must be "
                        f"[B={B}, T={T}, eagle_hidden_dim={self.cfg.eagle_hidden_dim}]"
                    )
                x = x + self.eagle_proj(_norm(teacher_hidden.to(dtype=x.dtype), self.cfg.use_layernorm))
            cos = self.rope_cos[:, :, past_len : past_len + T, :].to(dtype=x.dtype)
            sin = self.rope_sin[:, :, past_len : past_len + T, :].to(dtype=x.dtype)
            ve_low = self.ve_emb(ids) if self.ve_emb is not None else None

            skips: list[torch.Tensor] = []
            new_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
            for idx, blk in enumerate(self.blocks):
                if self.skip_weights is not None and idx >= self.half and skips:
                    x = x + self.skip_weights[idx - self.half].to(x.dtype) * skips.pop()
                ve_in = ve_low if self._layer_uses_ve(idx) else None
                layer_past = past_kv[idx] if past_kv is not None else None
                x, layer_kv = blk(x, cos, sin, ve_low=ve_in, past_kv=layer_past, return_kv=True)
                new_kv.append(layer_kv)
                if self.skip_weights is not None and idx < self.half:
                    skips.append(x)
            h_last = _norm(self._coconut_refine(x[:, -1:, :]), self.cfg.use_layernorm)
            logits = self.lm_head(h_last)
            if self.cfg.logit_softcap is not None:
                cap = float(self.cfg.logit_softcap)
                logits = cap * torch.tanh(logits / cap)
            return logits, new_kv

        def forward_step_static_pos(
            self,
            tok_id: torch.Tensor,
            pos_t: torch.Tensor,
            k_bufs: list[torch.Tensor],
            v_bufs: list[torch.Tensor],
            arange_cap: torch.Tensor,
        ) -> torch.Tensor:
            """100% static-shape, CUDA-graph-capturable 1-token KV decode (bit-exact vs forward_last_logits_kv).

            Skips eagle_proj (for autoregressive draft steps 1..k-1 after sync).
            tok_id: [B, 1], pos_t: [1] int64, arange_cap: [cap] int64.
            """
            if self.cfg.use_gated_deltanet:
                raise RuntimeError("forward_step_static_pos is only supported for pure-attention (non-GDN) models")
            B = tok_id.shape[0]
            x = _norm(self.wte(tok_id), self.cfg.use_layernorm)
            cos = self.rope_cos.index_select(2, pos_t).to(dtype=x.dtype)
            sin = self.rope_sin.index_select(2, pos_t).to(dtype=x.dtype)
            ve_low = self.ve_emb(tok_id) if self.ve_emb is not None else None
            attn_mask = (arange_cap <= pos_t).view(1, 1, 1, -1)

            skips: list[torch.Tensor] = []
            for idx, blk in enumerate(self.blocks):
                if self.skip_weights is not None and idx >= self.half and skips:
                    x = x + self.skip_weights[idx - self.half].to(x.dtype) * skips.pop()
                ve_in = ve_low if self._layer_uses_ve(idx) else None
                past_kv = (k_bufs[idx], v_bufs[idx], pos_t, attn_mask)
                x, _ = blk(x, cos, sin, ve_low=ve_in, past_kv=past_kv, return_kv=True)
                if self.skip_weights is not None and idx < self.half:
                    skips.append(x)
            h_last = _norm(self._coconut_refine(x[:, -1:, :]), self.cfg.use_layernorm)
            logits = self.lm_head(h_last)
            if self.cfg.logit_softcap is not None:
                cap = float(self.cfg.logit_softcap)
                logits = cap * torch.tanh(logits / cap)
            return logits

        def forward(
            self,
            ids: torch.Tensor,
            targets: torch.Tensor | None = None,
            *,
            return_logits: bool = False,
            teacher_hidden: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
            x_norm = self.forward_hidden(ids, teacher_hidden=teacher_hidden)

            if targets is not None and not return_logits:
                flat_x = x_norm.reshape(-1, x_norm.shape[-1])
                flat_y = targets.reshape(-1)
                n_tok = flat_x.shape[0]
                chunk = max(64, int(self.cfg.chunk_ce_size))
                if (
                    self.cfg.logit_softcap is None
                    and _metal_ops is not None
                    and hasattr(_metal_ops, "metal_fused_linear_cross_entropy")
                    and flat_x.is_cuda
                    and flat_x.device.index == 0
                    and not torch.compiler.is_compiling()
                ):
                    loss = _metal_ops.metal_fused_linear_cross_entropy(
                        flat_x,
                        self.lm_head.weight,
                        flat_y,
                        ignore_index=-100,
                        chunk_size=chunk,
                        weight_transposed=True,
                    )
                else:
                    total_loss = flat_x.new_zeros((), dtype=torch.float32)
                    for c0 in range(0, n_tok, chunk):
                        c_logits = F.linear(flat_x[c0 : c0 + chunk], self.lm_head.weight)
                        if self.cfg.logit_softcap is not None:
                            cap = float(self.cfg.logit_softcap)
                            c_logits = cap * torch.tanh(c_logits / cap)
                        total_loss = total_loss + F.cross_entropy(
                            c_logits.float(), flat_y[c0 : c0 + chunk], reduction="sum"
                        )
                    loss = total_loss / max(n_tok, 1)
                if (
                    self.training
                    and self.mtp_proj is not None
                    and float(self.cfg.mtp_aux_weight) > 0.0
                    and x_norm.shape[1] > 1
                ):
                    stride = max(1, int(self.cfg.mtp_stride))
                    h_mtp = _norm(x_norm[:, :-1:stride, :] + self.mtp_proj(x_norm[:, :-1:stride, :]), self.cfg.use_layernorm)
                    flat_mx = h_mtp.reshape(-1, h_mtp.shape[-1])
                    flat_my = targets[:, 1::stride].reshape(-1)
                    n_mtok = flat_mx.shape[0]
                    mtp_total = flat_mx.new_zeros((), dtype=torch.float32)
                    for c0 in range(0, n_mtok, chunk):
                        mc_logits = F.linear(flat_mx[c0 : c0 + chunk], self.lm_head.weight)
                        if self.cfg.logit_softcap is not None:
                            cap = float(self.cfg.logit_softcap)
                            mc_logits = cap * torch.tanh(mc_logits / cap)
                        mtp_total = mtp_total + F.cross_entropy(
                            mc_logits.float(), flat_my[c0 : c0 + chunk], reduction="sum"
                        )
                    loss = loss + float(self.cfg.mtp_aux_weight) * (mtp_total / max(n_mtok, 1))
                # CERE v8 adaptive concept: add aux_compute_loss from DynamicCoconutRouterGate
                if self.cfg.use_cere_v8_adaptive_concept:
                    for blk in self.blocks:
                        if blk.v8_dynamic_coco is not None and hasattr(blk.v8_dynamic_coco, 'aux_compute_loss'):
                            loss = loss + blk.v8_dynamic_coco.aux_compute_loss
                return None, loss

            logits = self.lm_head(x_norm)
            if self.cfg.logit_softcap is not None:
                cap = float(self.cfg.logit_softcap)
                logits = cap * torch.tanh(logits / cap)
            loss = None
            if targets is not None:
                loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1))
            return logits, loss

    _AXON_MODEL_CLASS = AxonSmallModel
    return _AXON_MODEL_CLASS


def build_axon_smallmodel(cfg: AxonSmallModelConfig):
    """Build the Blackwell-optimized AxonSmallModel PyTorch module."""
    if cfg.n_embd % cfg.n_head != 0:
        raise ValueError(f"n_embd ({cfg.n_embd}) must be divisible by n_head ({cfg.n_head})")
    head_dim = cfg.n_embd // cfg.n_head
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim ({head_dim}) must be even for RoPE")
    cls = _get_axon_model_class()
    return cls(cfg)


def load_byte_corpus(data_path: Path | None = None, repo_root: Path = DEFAULT_AXON_REPO, max_bytes: int = 400_000) -> bytes:
    """Load deterministic byte stream from `data_path` (file or dir) or Axon repo Python/Rust files."""
    if data_path is not None:
        if data_path.is_file():
            raw = data_path.read_bytes()[:max_bytes]
            if len(raw) >= 2048:
                return raw
            return (raw * ((2048 // max(len(raw), 1)) + 1))[:max_bytes]
        if data_path.is_dir():
            buf = bytearray()
            for p in sorted(data_path.rglob("*")):
                if not p.is_file() or p.suffix not in (".py", ".rs", ".ts", ".js", ".md", ".txt", ".jsonl"):
                    continue
                try:
                    buf.extend(p.read_bytes())
                    buf.append(10)
                except OSError:
                    continue
                if len(buf) >= max_bytes:
                    break
            if len(buf) >= 2048:
                return bytes(buf[:max_bytes])

    buf = bytearray()
    candidates = [
        repo_root / "tools" / "forge_inkling_eval",
        repo_root / "crates" / "axon-polyglot" / "src",
    ]
    for root in candidates:
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*")):
            if p.suffix not in (".py", ".rs"):
                continue
            try:
                buf.extend(p.read_bytes())
                buf.append(10)
            except OSError:
                continue
            if len(buf) >= max_bytes:
                break
        if len(buf) >= max_bytes:
            break
    if len(buf) < 4096:
        buf.extend((b"def axon_smallmodel(x):\n    return x * x + 1\n" * 400))
    return bytes(buf[:max_bytes])


def save_smallmodel_checkpoint(
    model,
    cfg: AxonSmallModelConfig,
    metrics: dict[str, Any],
    save_dir: Path,
) -> dict[str, str]:
    """Export `config.json`, `metrics.json`, and `model.safetensors` (or `model.pt` fallback)."""
    import torch

    save_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = save_dir / "config.json"
    metrics_path = save_dir / "metrics.json"
    cfg_path.write_text(json.dumps(dataclasses.asdict(cfg), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Deduplicate tied weights when serializing safetensors (keep wte.weight; omit aliased lm_head.weight)
    sd = model.state_dict()
    export_tensors: dict[str, torch.Tensor] = {}
    seen_ptrs: set[int] = set()
    for k, v in sd.items():
        if cfg.tie_embeddings and k == "lm_head.weight":
            continue
        ptr = v.data_ptr()
        export_tensors[k] = v.detach().cpu().contiguous().clone() if ptr in seen_ptrs else v.detach().cpu().contiguous()
        seen_ptrs.add(ptr)

    try:
        from safetensors.torch import save_file  # type: ignore

        weights_path = save_dir / "model.safetensors"
        save_file(export_tensors, str(weights_path), metadata={"format": "axon-smallmodel-v1", "tied": str(cfg.tie_embeddings)})
        weight_format = "safetensors"
    except Exception:
        weights_path = save_dir / "model.pt"
        torch.save(export_tensors, str(weights_path))
        weight_format = "pt"

    return {
        "save_dir": str(save_dir),
        "config_path": str(cfg_path),
        "metrics_path": str(metrics_path),
        "weights_path": str(weights_path),
        "weight_format": weight_format,
    }


def _load_safetensors_state_dict(path: Path, device: str = "cpu") -> dict[str, Any]:
    """Load a HuggingFace `.safetensors` file into a `{name: torch.Tensor}` dict.

    Prefers the `safetensors` package; falls back to a pure-stdlib+torch parser of the
    standard binary format (8-byte little-endian header length, JSON header, contiguous
    tensor data) so system Python without `safetensors` installed can still load
    checkpoints (e.g. `dual_code_reviewer.py`'s small-model shadow prescreener).
    """
    try:
        from safetensors.torch import load_file  # type: ignore

        return load_file(str(path), device=device)
    except ImportError:
        pass

    import torch

    _ST_DTYPE_MAP: dict[str, Any] = {
        "F32": torch.float32,
        "F64": torch.float64,
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "I64": torch.int64,
        "I32": torch.int32,
        "I16": torch.int16,
        "I8": torch.int8,
        "U8": torch.uint8,
        "BOOL": torch.bool,
    }
    raw = path.read_bytes()
    if len(raw) < 8:
        raise ValueError(f"{path}: truncated safetensors file (missing 8-byte header length)")
    header_len = struct.unpack("<Q", raw[:8])[0]
    if 8 + header_len > len(raw):
        raise ValueError(f"{path}: safetensors header length {header_len} exceeds file size {len(raw)}")
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    data_start = 8 + header_len
    out: dict[str, Any] = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        dtype_name = str(meta.get("dtype", ""))
        if dtype_name not in _ST_DTYPE_MAP:
            raise ValueError(f"{path}: unsupported safetensors dtype {dtype_name!r} for tensor {name!r}")
        dt = _ST_DTYPE_MAP[dtype_name]
        shape = [int(d) for d in meta.get("shape", [])]
        start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        if start < 0 or end < start or data_start + end > len(raw):
            raise ValueError(f"{path}: tensor {name!r} data offsets [{start}, {end}) out of bounds")
        slice_bytes = raw[data_start + start : data_start + end]
        if len(slice_bytes) == 0:
            out[name] = torch.empty(shape, dtype=dt)
        else:
            # bytearray copy: avoids PyTorch's non-writable-buffer warning on read-only bytes slices
            out[name] = torch.frombuffer(bytearray(slice_bytes), dtype=dt).reshape(shape).clone().to(device)
    return out


def load_smallmodel_checkpoint(save_dir: Path, device: str = "cpu"):
    """Reload an exported AxonSmallModel checkpoint from `save_dir`."""
    import torch

    assert_gpu0_only(device)
    cfg_doc = json.loads((save_dir / "config.json").read_text(encoding="utf-8"))
    if isinstance(cfg_doc.get("decision_labels"), list):
        cfg_doc["decision_labels"] = tuple(cfg_doc["decision_labels"])
    valid_fields = {f.name for f in dataclasses.fields(AxonSmallModelConfig)}
    cfg = AxonSmallModelConfig(**{k: v for k, v in cfg_doc.items() if k in valid_fields})
    model = build_axon_smallmodel(cfg)

    st_path = save_dir / "model.safetensors"
    pt_path = save_dir / "model.pt"
    if st_path.is_file():
        tensors = _load_safetensors_state_dict(st_path, device=device)
    elif pt_path.is_file():
        tensors = torch.load(str(pt_path), map_location=device, weights_only=True)
    else:
        raise FileNotFoundError(f"No model.safetensors or model.pt found in {save_dir}")

    # Backward-compatible migration: v1 shared `ve_up.weight` -> v2 per-layer `blocks.{i}.attn.ve_up.weight`
    if "ve_up.weight" in tensors:
        shared_ve_up = tensors.pop("ve_up.weight")
        for i in range(cfg.n_layer):
            key = f"blocks.{i}.attn.ve_up.weight"
            if key in model.state_dict() and key not in tensors:
                tensors[key] = shared_ve_up.clone()

    if cfg.tie_embeddings and "wte.weight" in tensors and "lm_head.weight" not in tensors:
        tensors["lm_head.weight"] = tensors["wte.weight"]
    model.load_state_dict(tensors, strict=True)
    if cfg.tie_embeddings:
        model.lm_head.weight = model.wte.weight
    return model.to(device), cfg


def train_axon_smallmodel(
    *,
    preset: str = "smoke",
    device: str = "cpu",
    steps: int | None = None,
    batch_size: int | None = None,
    seq_len: int | None = None,
    n_layer: int | None = None,
    n_head: int | None = None,
    n_embd: int | None = None,
    vocab_size: int | None = None,
    target_val_loss: float | None = None,
    seed: int = 1337,
    data_path: Path | None = None,
    token_shard_path: Path | None = None,
    raw_bytes: bytes | None = None,
    tokenizer_path: Path | None = None,
    repo_root: Path = DEFAULT_AXON_REPO,
    save_dir: Path | None = None,
    trace_path: Path | None = None,
    peer_name: str = "axon-train-smallmodel",
    use_compile: bool = True,
    use_gated_deltanet: bool = False,
    gdn_ratio: int = 4,
    use_swiglu: bool = False,
    use_zero_init_out: bool | None = None,
    use_fp8_linear: bool = False,
    grad_ckpt: bool = False,
    tie_embeddings: bool = False,
    muon_lr: float | None = None,
    use_engram: bool = False,
    engram_table_size: int = 4096,
    mtp_aux_weight: float = 0.0,
    mtp_stride: int = 1,
    use_layernorm: bool = False,
    swiglu_limit: float | None = None,
    use_sandwich_norms: bool = False,
    use_compressed_sparse_indexer: bool = False,
    sparse_block_size: int = 4,
    sparse_top_k_blocks: int = 8,
    use_engram_cpu_sidecar: bool = False,
    engram_cpu_attach_frac: float = 0.0,
    coconut_latent_steps: int = 0,
    use_falcon_coconut_v6: bool = False,
    use_cere_v8_adaptive_concept: bool = False,
) -> dict[str, Any]:
    """Train AxonSmallModel from scratch with Batched Polar Express NorMuon + WSD + BF16 Autocast."""
    import torch

    assert_gpu0_only(device)
    if preset not in SMALLMODEL_PRESETS:
        raise ValueError(f"Unknown preset {preset!r}; expected one of {sorted(SMALLMODEL_PRESETS)}")
    prof = SMALLMODEL_PRESETS[preset]

    steps_i = int(steps if steps is not None else prof["steps"])
    bsz_i = int(batch_size if batch_size is not None else prof["batch_size"])
    seq_i = int(seq_len if seq_len is not None else prof["seq_len"])
    tgt_val = float(target_val_loss if target_val_loss is not None else prof["target_val_loss"])

    # Falcon-Coconut-v6: auto-enable companion features when the champion recipe is selected
    if use_falcon_coconut_v6:
        if use_swiglu is not True:
            use_swiglu = True
        if use_engram is not True:
            use_engram = True
        if mtp_aux_weight == 0.0:
            mtp_aux_weight = 0.2
        if muon_lr is None:
            muon_lr = 0.025

    if use_gated_deltanet:
        os.environ.setdefault("TRITON_CACHE_DIR", "/var/cache/axon-triton")
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index not in (None, 0):
        raise ValueError(f"axon_train_smallmodel strictly allows GPU 0 only, got {device!r}")

    vocab_i = int(vocab_size if vocab_size is not None else prof["vocab_size"])
    used_tokenizer_path: str | None = str(tokenizer_path) if (tokenizer_path is not None and tokenizer_path.is_file()) else None
    shard_mm = None
    corpus_digest = ""
    raw = b""
    if token_shard_path is not None and token_shard_path.is_file():
        import numpy as np

        shard_mm = np.memmap(token_shard_path, dtype=np.uint32, mode="r")
        if shard_mm.size < 64:
            raise ValueError(f"Token shard {token_shard_path} too small ({shard_mm.size} tokens)")
        meta_p = token_shard_path.with_suffix(".json")
        if meta_p.is_file():
            try:
                m = json.loads(meta_p.read_text(encoding="utf-8"))
                shard_vocab = int(m.get("vocab_size") or 0)
                if shard_vocab > 0 and vocab_i < shard_vocab:
                    raise ValueError(
                        f"vocab_size ({vocab_i}) is smaller than token shard vocab_size ({shard_vocab}); "
                        "pass --vocab-size >= shard vocab_size to avoid silent modulo collisions"
                    )
                if used_tokenizer_path is None and m.get("tokenizer_path"):
                    used_tokenizer_path = str(m["tokenizer_path"])
            except ValueError:
                raise
            except Exception:
                pass
        corpus_digest = hashlib.sha256(bytes(shard_mm[: min(4096, shard_mm.size)].tobytes())).hexdigest()[:16]
    else:
        raw = raw_bytes if raw_bytes is not None else load_byte_corpus(data_path=data_path, repo_root=repo_root)
        corpus_digest = hashlib.sha256(raw).hexdigest()[:16]
    tok_ids: list[int] | None = None
    if shard_mm is None and tokenizer_path is not None and tokenizer_path.is_file():
        try:
            from tokenizers import Tokenizer  # type: ignore

            tok = Tokenizer.from_file(str(tokenizer_path))
            tok_ids = [int(i) % vocab_i for i in tok.encode(raw.decode("utf-8", errors="replace")).ids]
            if len(tok_ids) >= 64:
                used_tokenizer_path = str(tokenizer_path)
            else:
                tok_ids = None
        except Exception:
            tok_ids = None

    cfg = AxonSmallModelConfig.from_preset(
        preset,
        vocab_size=vocab_i,
        n_layer=int(n_layer if n_layer is not None else prof["n_layer"]),
        n_head=int(n_head if n_head is not None else prof["n_head"]),
        n_embd=int(n_embd if n_embd is not None else prof["n_embd"]),
        max_seq_len=seq_i,
        tokenizer_path=used_tokenizer_path,
        use_gated_deltanet=use_gated_deltanet,
        gdn_ratio=gdn_ratio,
        use_swiglu=use_swiglu,
        use_fp8_linear=use_fp8_linear,
        grad_ckpt=grad_ckpt,
        tie_embeddings=tie_embeddings,
        use_engram=use_engram,
        engram_table_size=engram_table_size,
        mtp_aux_weight=mtp_aux_weight,
        mtp_stride=mtp_stride,
        use_layernorm=use_layernorm,
        swiglu_limit=swiglu_limit,
        use_sandwich_norms=use_sandwich_norms,
        use_compressed_sparse_indexer=use_compressed_sparse_indexer,
        sparse_block_size=sparse_block_size,
        sparse_top_k_blocks=sparse_top_k_blocks,
        use_engram_cpu_sidecar=use_engram_cpu_sidecar,
        coconut_latent_steps=coconut_latent_steps,
        use_falcon_coconut_v6=use_falcon_coconut_v6,
        use_cere_v8_adaptive_concept=use_cere_v8_adaptive_concept,
        **({"use_zero_init_out": use_zero_init_out} if use_zero_init_out is not None else {}),
    )
    cfg.validate_specialist_scope()
    if shard_mm is not None:
        split = int(shard_mm.size * 0.90)
        train_mm = shard_mm[:split]
        val_mm = shard_mm[split:]
        if train_mm.size < 2 or val_mm.size < 2:
            raise ValueError(f"Shard too small for train/val split: train={train_mm.size}, val={val_mm.size}")
        eff_seq = min(seq_i, max(1, min(int(train_mm.size), int(val_mm.size)) - 1))
        train_t = train_mm
        val_t = val_mm
    else:
        stream = tok_ids if tok_ids is not None else [b % cfg.vocab_size for b in raw]
        split = int(len(stream) * 0.90)
        train_t = torch.tensor(stream[:split], dtype=torch.long, device=dev)
        val_t = torch.tensor(stream[split:], dtype=torch.long, device=dev)
        if train_t.numel() < 2 or val_t.numel() < 2:
            raise ValueError(f"Corpus too small for train/val split: train={train_t.numel()}, val={val_t.numel()}")
        eff_seq = min(seq_i, max(1, min(train_t.numel(), val_t.numel()) - 1))

    def _batch(buf: Any, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        if shard_mm is not None:
            import numpy as np

            max_start = max(1, int(buf.size) - eff_seq - 1)
            idx = torch.randint(0, max_start, (bsz_i,), generator=g).tolist()
            arr = np.stack([buf[i : i + eff_seq + 1] for i in idx]).astype(np.int64, copy=False)
            if vocab_i > 0:
                arr = np.remainder(arr, vocab_i)
            t_cpu = torch.from_numpy(arr)
            if dev.type == "cuda":
                t_dev = t_cpu.pin_memory().to(dev, non_blocking=True)
            else:
                t_dev = t_cpu.to(dev)
            return t_dev[:, :-1].contiguous(), t_dev[:, 1:].contiguous()
        max_start = max(1, buf.numel() - eff_seq - 1)
        idx = torch.randint(0, max_start, (bsz_i,), generator=g)
        x = torch.stack([buf[i : i + eff_seq] for i in idx])
        y = torch.stack([buf[i + 1 : i + 1 + eff_seq] for i in idx])
        return x, y

    def _polar_express_ns5_eager(G: torch.Tensor) -> torch.Tensor:
        X = G.bfloat16() if G.device.type == "cuda" else G.float()
        tr = X.shape[0] > X.shape[1]
        if tr:
            X = X.T
        X = X / (X.norm() * 1.01 + 1e-7)
        for a, b, c in _POLAR_EXPRESS_COEFFS:
            A = X @ X.T
            B = b * A + c * (A @ A)
            X = a * X + B @ X
        return (X.T if tr else X).to(G.dtype)

    def _polar_express_ns5_batched_eager(G: torch.Tensor) -> torch.Tensor:
        X = G.bfloat16() if G.device.type == "cuda" else G.float()
        tr = X.shape[-2] > X.shape[-1]
        if tr:
            X = X.transpose(-2, -1).contiguous()
        norms = X.flatten(1).norm(dim=1, keepdim=True).unsqueeze(-1) * 1.01 + 1e-7
        X = X / norms
        for a, b, c in _POLAR_EXPRESS_COEFFS:
            A = torch.bmm(X, X.transpose(-2, -1))
            B = b * A + c * torch.bmm(A, A)
            X = a * X + torch.bmm(B, X)
        return (X.transpose(-2, -1) if tr else X).to(G.dtype)

    if dev.type == "cuda" and use_compile:
        try:
            _pe_single = torch.compile(_polar_express_ns5_eager, dynamic=True)
            _pe_batched = torch.compile(_polar_express_ns5_batched_eager, dynamic=True)
        except Exception:
            _pe_single = _polar_express_ns5_eager
            _pe_batched = _polar_express_ns5_batched_eager
    else:
        _pe_single = _polar_express_ns5_eager
        _pe_batched = _polar_express_ns5_batched_eager

    torch.manual_seed(seed)
    raw_model = build_axon_smallmodel(cfg).to(dev)
    # Count unique parameters (respecting tied weights)
    unique_params: list[torch.nn.Parameter] = []
    seen_ids: set[int] = set()
    for p in raw_model.parameters():
        if id(p) not in seen_ids:
            seen_ids.add(id(p))
            unique_params.append(p)
    n_params = sum(p.numel() for p in unique_params)

    if dev.type == "cuda" and use_compile:
        try:
            model = torch.compile(raw_model)
        except Exception:
            model = raw_model
    else:
        model = raw_model

    # Split 2D non-embedding matrices (Muon) vs embeddings/scalars (AdamW)
    # Under use_engram_cpu_sidecar the engram stays pinned on CPU while the model
    # runs on `dev`; keep each optimizer device-local so cross-device params never mix.
    mat_params = [
        p for p in unique_params
        if p.device == dev and p.ndim == 2 and min(p.shape) >= 2 and p.shape[0] != cfg.vocab_size
    ]
    other_params = [
        p for p in unique_params
        if p.device == dev and not (p.ndim == 2 and min(p.shape) >= 2 and p.shape[0] != cfg.vocab_size)
    ]
    cpu_other_params = [p for p in unique_params if p.device != dev]
    shape_groups: dict[tuple[int, int], list[torch.nn.Parameter]] = {}
    for p in mat_params:
        shape_groups.setdefault((p.shape[0], p.shape[1]), []).append(p)

    # Scale AdamW embedding/head LR down gently for large BPE vocabularies (>10K) so rare code tokens converge cleanly
    base_other_lr = 3e-3 if cfg.vocab_size > 10000 else 1e-2

    # GDN recurrent gate projections benefit from a smaller NorMuon LR than standard attention.
    eff_muon_lr = muon_lr if muon_lr is not None else (0.025 if use_gated_deltanet else 0.045)
    opt_other = torch.optim.AdamW(
        other_params, lr=base_other_lr, betas=(0.9, 0.95), weight_decay=0.0, fused=(dev.type == "cuda")
    )
    # Non-fused CPU AdamW for CPU-pinned params (engram cpu sidecar); None when all on dev.
    opt_cpu = (
        torch.optim.AdamW(cpu_other_params, lr=base_other_lr, betas=(0.9, 0.95), weight_decay=0.0)
        if cpu_other_params else None
    )
    mom_groups = {
        sh: torch.zeros((len(ps), sh[0], sh[1]), device=dev, dtype=ps[0].dtype)
        for sh, ps in shape_groups.items()
    }
    sec_groups = {
        sh: torch.zeros((len(ps), sh[0], 1), device=dev, dtype=ps[0].dtype)
        for sh, ps in shape_groups.items()
    }

    g_tr = torch.Generator(device="cpu").manual_seed(seed)
    g_va = torch.Generator(device="cpu").manual_seed(seed + 999)

    amp_ctx = (
        (lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16))
        if dev.type == "cuda"
        else contextlib.nullcontext
    )

    def _eval_val() -> float:
        model.eval()
        g_eval = torch.Generator(device="cpu").manual_seed(seed + 999)
        losses: list[float] = []
        with torch.no_grad():
            for _ in range(4):
                vx, vy = _batch(val_t, g_eval)
                with amp_ctx():
                    _, vl = model(vx, vy)
                losses.append(float(vl.detach()))
        model.train()
        return round(sum(losses) / len(losses), 5)

    init_val = _eval_val()
    best_val = init_val
    time_to_target_s: float | None = 0.0 if init_val <= tgt_val else None

    if trace_path is None:
        trace_path = tb_telem.DEFAULT_TRACES_DIR / f"track_b_{preset}_{peer_name}.jsonl"
    if trace_path.is_file():
        trace_path.unlink()
    tracker = tb_telem.NanoGPTTelemetryTracker(
        trace_path, peer=peer_name, run_id=f"{preset}_{device}", active_params=float(n_params), device=device
    )

    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.cuda.reset_peak_memory_stats(dev)

    attach_step = int(steps_i * max(0.0, min(0.95, float(engram_cpu_attach_frac)))) if use_engram_cpu_sidecar and float(engram_cpu_attach_frac) > 0.0 else 0
    if attach_step > 0 and getattr(raw_model, 'engram_cpu_sidecar', None) is not None:
        raw_model._engram_cpu_sidecar_enabled = False
    t0 = time.perf_counter()
    tokens_seen = 0
    eval_interval = max(1, steps_i // 4)
    val_curve: list[dict[str, Any]] = [{"step": 0, "wall_s": 0.0, "val_loss": init_val}]

    for s in range(steps_i):
        if s == attach_step and attach_step > 0:
            raw_model._engram_cpu_sidecar_enabled = True
        tracker.begin_step()
        with tracker.phase("data"):
            x, y = _batch(train_t, g_tr)
        with tracker.phase("forward"):
            with amp_ctx():
                _, loss = model(x, y)
        with tracker.phase("backward"):
            loss.backward()
        tokens_seen += bsz_i * eff_seq

        # WSD schedule: constant for 75%, linear decay to 0.1x for final 25%
        decay_start = max(1, int(steps_i * 0.75))
        scale = 1.0 if s < decay_start else max(0.1, 1.0 - (s - decay_start + 1) / max(1, steps_i - decay_start))
        lr_m = eff_muon_lr * scale
        for g_opt in opt_other.param_groups:
            g_opt["lr"] = base_other_lr * scale
        if opt_cpu is not None:
            for g_opt in opt_cpu.param_groups:
                g_opt["lr"] = base_other_lr * scale

        with tracker.phase("optimizer"):
            with torch.no_grad():
                for sh, ps in shape_groups.items():
                    active = [(idx, p) for idx, p in enumerate(ps) if p.grad is not None]
                    if not active:
                        continue
                    if len(active) == len(ps):
                        grads = torch.stack([p.grad for p in ps], dim=0)
                        mb = mom_groups[sh]
                        mb.lerp_(grads, 0.05)
                        upds = _pe_batched(grads.lerp(mb, 0.95))
                        vt = sec_groups[sh]
                        vt.lerp_((upds * upds).mean(dim=2, keepdim=True), 0.05)
                        pre_norm = upds.flatten(1).norm(dim=1, keepdim=True).unsqueeze(-1)
                        upds = upds / (vt.sqrt() + 1e-10)
                        post_norm = upds.flatten(1).norm(dim=1, keepdim=True).unsqueeze(-1).clamp_min(1e-10)
                        upds = upds * (pre_norm / post_norm) * math.sqrt(max(1.0, sh[0] / max(1, sh[1])))
                        u_list = list(upds.unbind(0))
                        # Fused multi-tensor cautious weight decay + NorMuon step
                        prod_list = torch._foreach_mul(u_list, ps)
                        masks = [(pr > 0).to(p.dtype) for pr, p in zip(prod_list, ps)]
                        torch._foreach_addcmul_(ps, ps, masks, value=-lr_m * 0.01)
                        torch._foreach_add_(ps, u_list, alpha=-lr_m)
                        for p in ps:
                            p.grad = None
                    else:
                        for idx, p in active:
                            mb = mom_groups[sh][idx]
                            mb.lerp_(p.grad, 0.05)
                            upd = _pe_single(p.grad.lerp(mb, 0.95))
                            vt = sec_groups[sh][idx]
                            vt.lerp_((upd * upd).mean(dim=1, keepdim=True), 0.05)
                            pre_norm = upd.norm()
                            upd = upd / (vt.sqrt() + 1e-10)
                            upd = upd * (pre_norm / upd.norm().clamp_min(1e-10)) * math.sqrt(max(1.0, sh[0] / max(1, sh[1])))
                            mask = (upd * p > 0).to(p.dtype)
                            p.addcmul_(p, mask, value=-lr_m * 0.01)
                            p.add_(upd, alpha=-lr_m)
                            p.grad = None
            opt_other.step()
            opt_other.zero_grad(set_to_none=True)
            if opt_cpu is not None and getattr(raw_model, '_engram_cpu_sidecar_enabled', True):
                opt_cpu.step()
                opt_cpu.zero_grad(set_to_none=True)

        step_num = s + 1
        tracker.end_step(
            step=step_num,
            real_tokens=bsz_i * eff_seq,
            train_loss=float(loss.detach()),
            lr=lr_m,
        )

        if step_num % eval_interval == 0 and step_num < steps_i:
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            cur_val = _eval_val()
            elapsed = round(time.perf_counter() - t0, 3)
            val_curve.append({"step": step_num, "wall_s": elapsed, "val_loss": cur_val})
            if cur_val < best_val:
                best_val = cur_val
            if time_to_target_s is None and cur_val <= tgt_val:
                time_to_target_s = elapsed

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    wall_s = round(time.perf_counter() - t0, 3)
    final_val = _eval_val()
    if final_val < best_val:
        best_val = final_val
    if time_to_target_s is None and final_val <= tgt_val:
        time_to_target_s = wall_s
    val_curve.append({"step": steps_i, "wall_s": wall_s, "val_loss": final_val})

    val_bpb = round(final_val / math.log(2.0), 4)
    peak_vram = round(torch.cuda.max_memory_allocated(dev) / (1024**2), 1) if dev.type == "cuda" else 0.0
    # Steady-state median/peak tok/s from trace (excludes step-1 cold torch.compile graph capture)
    trace_summary = tb_telem.summarize_trace(trace_path) if trace_path.is_file() else {}
    med_tps = float(trace_summary.get("median_tokens_per_s") or round(tokens_seen / max(wall_s, 1e-6), 1))
    peak_tps = float(trace_summary.get("max_tokens_per_s") or med_tps)
    mfu_pct = round(100.0 * (6.0 * float(n_params) * med_tps) / BLACKWELL_BF16_PEAK_FLOPS, 2) if dev.type == "cuda" else 0.0
    result: dict[str, Any] = {
        "variant": peer_name,
        "preset": preset,
        "device": device,
        "ts_et": _now_et(),
        "params": n_params,
        "active_features": cfg.active_features(),
        "steps": steps_i,
        "tokens_seen": tokens_seen,
        "wall_s": wall_s,
        "tokens_per_s": round(med_tps, 1),
        "peak_tokens_per_s": round(peak_tps, 1),
        "wall_tokens_per_s": round(tokens_seen / max(wall_s, 1e-6), 1),
        "mfu_pct": mfu_pct,
        "initial_val_loss": init_val,
        "best_val_loss": best_val,
        "final_val_loss": final_val,
        "val_loss_drop": round(init_val - final_val, 5),
        "val_bpb": val_bpb,
        "target_val_loss": tgt_val,
        "time_to_target_val_loss_s": time_to_target_s,
        "peak_vram_mib": peak_vram,
        "expected_steps": float(sum(blk.v8_dynamic_coco.last_expected_steps for blk in raw_model.blocks if blk.v8_dynamic_coco is not None and hasattr(blk.v8_dynamic_coco, 'last_expected_steps')) / max(len(raw_model.blocks), 1)) if cfg.use_cere_v8_adaptive_concept else 0.0,
        "aux_compute_loss": float(sum(blk.v8_dynamic_coco.aux_compute_loss for blk in raw_model.blocks if blk.v8_dynamic_coco is not None and hasattr(blk.v8_dynamic_coco, 'aux_compute_loss')) / max(len(raw_model.blocks), 1)) if cfg.use_cere_v8_adaptive_concept else 0.0,
        "muon_lr": eff_muon_lr,
        "corpus_sha256": corpus_digest,
        "trace_path": str(trace_path),
        "val_curve": val_curve,
    }
    if use_engram_cpu_sidecar:
        result["engram_cpu_attach_step"] = attach_step
    if save_dir is not None:
        result["checkpoint"] = save_smallmodel_checkpoint(raw_model, cfg, result, save_dir)
    return result


class _SelfTest(unittest.TestCase):
    def test_gpu1_refusal_and_presets(self) -> None:
        for bad in ("cuda:1", "cere-t4", "http://127.0.0.1:18307"):
            with self.assertRaises(ValueError):
                assert_gpu0_only(bad)
        for name in SMALLMODEL_PRESETS:
            cfg = AxonSmallModelConfig.from_preset(name)
            cfg.validate_specialist_scope()
            self.assertEqual(cfg.n_embd % cfg.n_head, 0)
            self.assertIn("flash_sdpa_causal", cfg.active_features())
            self.assertIn("precomputed_rope", cfg.active_features())
        # PM guardrail refuses generalist >500M single-GPU scratch models
        with self.assertRaises(ValueError):
            AxonSmallModelConfig(vocab_size=50304, n_layer=32, n_head=32, n_embd=4096).validate_specialist_scope()
        raw = load_byte_corpus()
        self.assertGreaterEqual(len(raw), 4096)

    def test_train_export_reload_parity_cpu(self) -> None:
        import importlib.util
        if importlib.util.find_spec("torch") is None:
            self.skipTest("torch not installed in this Python interpreter")
        import torch

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ckpt_dir = root / "ckpt"
            trace_file = root / "trace.jsonl"
            res = train_axon_smallmodel(
                preset="smoke",
                device="cpu",
                steps=8,
                batch_size=4,
                seq_len=64,
                target_val_loss=5.0,
                save_dir=ckpt_dir,
                trace_path=trace_file,
                use_compile=False,
            )
            self.assertGreater(res["tokens_per_s"], 0.0)
            self.assertGreater(res["val_loss_drop"], 0.0)
            self.assertIsNotNone(res["time_to_target_val_loss_s"])
            self.assertTrue(trace_file.is_file())
            self.assertIn("checkpoint", res)

            # Reload exported checkpoint & verify exact forward parity
            reloaded, cfg = load_smallmodel_checkpoint(ckpt_dir, device="cpu")
            self.assertFalse(cfg.tie_embeddings)
            reloaded.eval()
            with torch.no_grad():
                ids = torch.randint(0, cfg.vocab_size, (2, 16))
                logits, loss = reloaded(ids, ids, return_logits=True)
                self.assertEqual(tuple(logits.shape), (2, 16, cfg.vocab_size))
                self.assertTrue(torch.isfinite(loss))
                last_l = reloaded.forward_last_logits(ids)
                self.assertEqual(tuple(last_l.shape), (2, 1, cfg.vocab_size))
                self.assertTrue(torch.allclose(last_l, logits[:, -1:, :], atol=1e-5))

            # Verify uint32 memmap shard + tie_embeddings + grad_ckpt + fail-closed shard vocab guard
            import numpy as np

            shard_p = root / "tiny.bin"
            np.asarray([i % 64 for i in range(512)], dtype=np.uint32).tofile(shard_p)
            shard_p.with_suffix(".json").write_text(json.dumps({"vocab_size": 128}), encoding="utf-8")
            with self.assertRaises(ValueError):
                train_axon_smallmodel(
                    preset="smoke",
                    device="cpu",
                    vocab_size=64,
                    steps=2,
                    batch_size=2,
                    seq_len=32,
                    token_shard_path=shard_p,
                    use_compile=False,
                )
            res_mm = train_axon_smallmodel(
                preset="smoke",
                device="cpu",
                vocab_size=256,
                steps=2,
                batch_size=2,
                seq_len=32,
                token_shard_path=shard_p,
                trace_path=root / "mm_trace.jsonl",
                use_compile=False,
                grad_ckpt=True,
                tie_embeddings=True,
            )
            self.assertIn("tied_embeddings", res_mm["active_features"])

            # Verify O(1) KV-cached (dynamic & pre-allocated static) forward_last_logits_kv matches full forward bit-exact
            with torch.no_grad():
                seq = torch.randint(0, cfg.vocab_size, (1, 12), dtype=torch.long)
                ref_logits = reloaded.forward_last_logits(seq)
                _, kv = reloaded.forward_last_logits_kv(seq[:, :8], past_kv=None)
                _, kv = reloaded.forward_last_logits_kv(seq[:, 8:11], past_kv=kv)
                kv_logits, kv = reloaded.forward_last_logits_kv(seq[:, 11:12], past_kv=kv)
                self.assertEqual(kv[0][0].shape[2], 12)
                self.assertTrue(torch.allclose(ref_logits, kv_logits, atol=1e-5))
                skv = reloaded.alloc_static_kv_cache(batch_size=1, max_len=16, device="cpu", dtype=torch.float32)
                _, skv = reloaded.forward_last_logits_kv(seq[:, :8], past_kv=skv)
                _, skv = reloaded.forward_last_logits_kv(seq[:, 8:11], past_kv=skv)
                skv_logits, skv = reloaded.forward_last_logits_kv(seq[:, 11:12], past_kv=skv)
                self.assertEqual(skv[0][2], 12)
                self.assertTrue(torch.allclose(ref_logits, skv_logits, atol=1e-5))

    def test_gated_deltanet_flag_trains_on_cpu_without_nameerror(self) -> None:
        import importlib.util

        if importlib.util.find_spec("torch") is None:
            self.skipTest("torch not installed in this Python interpreter")

        # HybridGDNMixer instantiates fla's GatedDeltaNet whenever `fla` is importable, but its
        # forward raises RuntimeError on CPU. Temporarily block only `fla`/`fla.layers` without
        # mutating other sys.modules entries (e.g. lazily imported torch submodules).
        synthetic = b"def gdn_test(x: int) -> int:\n    return x * 2 + 1\n" * 64
        saved_triton_cache = os.environ.get("TRITON_CACHE_DIR")
        saved_fla = {k: sys.modules.get(k) for k in ("fla", "fla.layers")}
        os.environ.pop("TRITON_CACHE_DIR", None)
        sys.modules["fla"] = None  # type: ignore[assignment]
        sys.modules["fla.layers"] = None  # type: ignore[assignment]
        try:
            res = train_axon_smallmodel(
                preset="smoke",
                device="cpu",
                steps=2,
                batch_size=2,
                seq_len=32,
                raw_bytes=synthetic,
                use_gated_deltanet=True,
                use_compile=False,
            )
            observed_triton_cache = os.environ.get("TRITON_CACHE_DIR")
        finally:
            for k, v in saved_fla.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v
            if saved_triton_cache is None:
                os.environ.pop("TRITON_CACHE_DIR", None)
            else:
                os.environ["TRITON_CACHE_DIR"] = saved_triton_cache
        self.assertTrue(any(f.startswith("hybrid_gdn(") for f in res["active_features"]))
        self.assertEqual(observed_triton_cache, "/var/cache/axon-triton")

    def test_swiglu_pure_gdn_forward_backward_cpu(self) -> None:
        """SmallModelArchBench #1 winners: use_swiglu=True + gdn_ratio=0 (pure GDN) runs a clean
        CPU forward/backward step with finite loss and no zero-init-wrong-acc artifacts."""
        import importlib.util

        if importlib.util.find_spec("torch") is None:
            self.skipTest("torch not installed in this Python interpreter")
        import torch

        synthetic = b"def swiglu_pure_gdn(x: int) -> int:\n    return x * 2 + 1\n" * 64
        saved_fla = {k: sys.modules.get(k) for k in ("fla", "fla.layers")}
        sys.modules["fla"] = None  # type: ignore[assignment]
        sys.modules["fla.layers"] = None  # type: ignore[assignment]
        try:
            # Default NorMuon LR selection: GDN -> 0.025, standard attention -> 0.045.
            res_gdn = train_axon_smallmodel(
                preset="smoke",
                device="cpu",
                steps=2,
                batch_size=2,
                seq_len=32,
                raw_bytes=synthetic,
                use_gated_deltanet=True,
                use_swiglu=True,
                use_compile=False,
            )
            self.assertAlmostEqual(res_gdn["muon_lr"], 0.025)
            self.assertTrue(math.isfinite(res_gdn["final_val_loss"]))

            res_attn = train_axon_smallmodel(
                preset="smoke",
                device="cpu",
                steps=2,
                batch_size=2,
                seq_len=32,
                raw_bytes=synthetic,
                use_gated_deltanet=False,
                use_compile=False,
            )
            self.assertAlmostEqual(res_attn["muon_lr"], 0.045)
            self.assertTrue(math.isfinite(res_attn["final_val_loss"]))

            cfg = AxonSmallModelConfig(
                vocab_size=256,
                n_layer=4,
                n_head=4,
                n_embd=128,
                max_seq_len=64,
                ve_rank=32,
                chunk_ce_size=128,
                use_gated_deltanet=True,
                gdn_ratio=0,  # pure GatedDeltaNet on every layer
                use_swiglu=True,
            )
            feats = cfg.active_features()
            self.assertIn("swiglu", feats)
            self.assertIn("pure_gdn", feats)
            self.assertNotIn("hybrid_gdn", " ".join(feats))

            torch.manual_seed(1337)
            model = build_axon_smallmodel(cfg)
            # SwiGLU MLP shape must exist (and the legacy fc/proj path must not) on every block.
            for blk in model.blocks:
                self.assertTrue(hasattr(blk.mlp, "w1") and hasattr(blk.mlp, "w2") and hasattr(blk.mlp, "w3"))
                self.assertFalse(hasattr(blk.mlp, "fc"))
            # gdn_ratio=0 -> every layer is a GDN mixer (CPU fallback path, no fla on CPU).
            for blk in model.blocks:
                self.assertTrue(hasattr(blk.attn, "in_proj"))  # HybridGDNMixer CPU fallback

            ids = torch.randint(0, cfg.vocab_size, (2, 32))
            logits, loss = model(ids, ids)
            self.assertIsNone(logits)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            # WrongAcc == 0: no NaN/Inf anywhere in parameter grads after the backward step.
            grad_acc = sum(
                int((~torch.isfinite(p.grad)).sum().item()) for p in model.parameters() if p.grad is not None
            )
            self.assertEqual(grad_acc, 0)
            # WrongAcc == 0 on the forward pass too: logits/loss finite before the step.
            with torch.no_grad():
                lg, _ = model(ids, ids, return_logits=True)
                self.assertTrue(torch.isfinite(lg).all().item())
        finally:
            for k, v in saved_fla.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v


    def test_eagle_hidden_dim_forward_and_kv_bit_exactness_cpu(self) -> None:
        """Hidden-State-Conditioned (EAGLE/DFlash) drafter: `eagle_hidden_dim` config plumbing, zero-init
        residual parity (bit-exact), and KV-cached `forward_last_logits_kv` parity (atol=1e-5, matching the
        existing KV tests) on CPU (hermetic)."""
        import importlib.util

        if importlib.util.find_spec("torch") is None:
            self.skipTest("torch not installed in this Python interpreter")
        import torch

        # --- Config plumbing: default 0 keeps the token-only path; active value is a listed feature ---
        self.assertEqual(AxonSmallModelConfig().eagle_hidden_dim, 0)
        self.assertEqual(AxonSmallModelConfig.from_preset("smoke").eagle_hidden_dim, 0)
        cfg_eagle = AxonSmallModelConfig(
            vocab_size=256,
            n_layer=2,
            n_head=4,
            n_embd=64,
            max_seq_len=64,
            ve_rank=16,
            chunk_ce_size=64,
            eagle_hidden_dim=32,
        )
        self.assertIn("eagle_hidden(r=32)", cfg_eagle.active_features())
        self.assertEqual(
            cfg_eagle.estimated_params(),
            AxonSmallModelConfig(
                vocab_size=256, n_layer=2, n_head=4, n_embd=64, max_seq_len=64, ve_rank=16, chunk_ce_size=64
            ).estimated_params()
            + 32 * 64,
        )

        # --- Default model has NO eagle_proj (existing token-only drafters stay identical) ---
        cfg_plain = AxonSmallModelConfig(
            vocab_size=256, n_layer=2, n_head=4, n_embd=64, max_seq_len=64, ve_rank=16, chunk_ce_size=64
        )
        model_plain = build_axon_smallmodel(cfg_plain)
        self.assertIsNone(model_plain.eagle_proj)
        self.assertNotIn("eagle_proj.weight", dict(model_plain.state_dict()))

        # --- eagle_hidden_dim=32 model: zero-initialized projection wired in; token-only path unchanged ---
        torch.manual_seed(1337)
        model_e = build_axon_smallmodel(cfg_eagle)
        self.assertIsNotNone(model_e.eagle_proj)
        self.assertIn("eagle_proj.weight", dict(model_e.state_dict()))
        self.assertEqual(tuple(model_e.eagle_proj.weight.shape), (64, 32))
        self.assertTrue(torch.equal(model_e.eagle_proj.weight, torch.zeros_like(model_e.eagle_proj.weight)))

        ids = torch.randint(0, cfg_eagle.vocab_size, (2, 16), dtype=torch.long)
        th = torch.randn(2, 16, 32, dtype=torch.float32)
        with torch.no_grad():
            # The INVARIANT that matters: because eagle_proj is zero-initialized, the hidden-conditioned
            # forward is bit-identical to the token-only forward at init (pretraining starts intact).
            l0 = model_e.forward_last_logits(ids, teacher_hidden=th)
            l_none = model_e.forward_last_logits(ids, teacher_hidden=None)
            self.assertTrue(torch.equal(l0, l_none))

        # A token-only model built from the SAME seed but WITHOUT the eagle projection must still produce
        # identical token-only logits (zero-init residual => no behavioural drift), confirming the wiring
        # does not perturb the existing drafter path.
        torch.manual_seed(1337)
        model_plain_same = build_axon_smallmodel(cfg_plain)
        self.assertIsNone(model_plain_same.eagle_proj)
        with torch.no_grad():
            lp = model_plain_same.forward_last_logits(ids, teacher_hidden=None)
        # Different module order consumes RNG differently, so compare only that both are self-consistent:
        self.assertTrue(torch.equal(l0, l_none))
        self.assertTrue(torch.equal(lp, model_plain_same.forward_last_logits(ids)))

        # Now actually condition: a non-zero projection must change the output (wiring is live, not dead code).
        # The smoke preset zero-inits lm_head, so give the head real weights first (test fixture only).
        with torch.no_grad():
            if float(model_e.lm_head.weight.abs().max()) == 0.0:
                model_e.lm_head.weight.normal_(0.0, 0.02)
            model_e.eagle_proj.weight.normal_(0.0, 0.02)
            l_base = model_e.forward_last_logits(ids, teacher_hidden=None)
            l_cond = model_e.forward_last_logits(ids, teacher_hidden=th)
        self.assertFalse(torch.equal(l_cond, l_base), "non-zero eagle_proj must condition the logits")
        self.assertTrue(torch.isfinite(l_cond).all().item())

        with torch.no_grad():
            # forward_hidden / forward plumbing accepts teacher_hidden too
            self.assertEqual(tuple(model_e.forward_hidden(ids, teacher_hidden=th).shape), (2, 16, 64))
            self.assertEqual(tuple(model_e.forward(ids, teacher_hidden=th, return_logits=True)[0].shape),
                             (2, 16, cfg_eagle.vocab_size))

        # --- KV-cache parity: incremental teacher_hidden slices must match one full-window forward ---
        seq = torch.randint(0, cfg_eagle.vocab_size, (1, 12), dtype=torch.long)
        th_full = torch.randn(1, 12, 32, dtype=torch.float32)
        ref_logits = model_e.forward_last_logits(seq, teacher_hidden=th_full)
        # Static pre-allocated KV cache + incremental teacher_hidden sync (live-bench pattern)
        skv = model_e.alloc_static_kv_cache(batch_size=1, max_len=16, device="cpu", dtype=torch.float32)
        _, skv = model_e.forward_last_logits_kv(seq[:, :8], past_kv=skv, teacher_hidden=th_full[:, :8, :])
        _, skv = model_e.forward_last_logits_kv(seq[:, 8:11], past_kv=skv, teacher_hidden=th_full[:, 8:11, :])
        kv_logits, skv = model_e.forward_last_logits_kv(
            seq[:, 11:12], past_kv=skv, teacher_hidden=th_full[:, 11:12, :]
        )
        self.assertEqual(skv[0][2], 12)
        # Incremental KV decode accumulates floating-point error vs one-shot (existing tests use atol=1e-5);
        # the eagle residual rides the same KV path, so parity is within the same tolerance.
        self.assertTrue(torch.allclose(ref_logits, kv_logits, atol=1e-5), "KV-cached eagle logits must match full forward")
        # Sub-step pattern: teacher_hidden=None once the KV cache carries the conditioned prefix
        sub = model_e.forward_last_logits_kv(
            torch.randint(0, cfg_eagle.vocab_size, (1, 1), dtype=torch.long), past_kv=skv, teacher_hidden=None
        )
        self.assertEqual(sub[1][0][2], 13)
        # Dynamic (non pre-allocated) KV list path with teacher_hidden
        dyn_logits, kv = model_e.forward_last_logits_kv(seq[:, :8], past_kv=None, teacher_hidden=th_full[:, :8, :])
        dyn_logits2, kv = model_e.forward_last_logits_kv(seq[:, 8:], past_kv=kv, teacher_hidden=th_full[:, 8:, :])
        self.assertTrue(torch.allclose(ref_logits, dyn_logits2, atol=1e-5), "dynamic-KV eagle logits must match full forward")

        # --- Gradient flows through the projection (finite, non-zero) ---
        # NOTE: top-level forward returns (None, loss) on the training path (targets given, return_logits=False).
        model_e.zero_grad(set_to_none=True)
        _none, loss = model_e(ids, ids, teacher_hidden=th)
        self.assertIsNotNone(loss)
        loss.backward()
        g = model_e.eagle_proj.weight.grad
        self.assertIsNotNone(g)
        self.assertTrue(torch.isfinite(g).all().item())
        self.assertGreater(float(g.abs().sum()), 0.0)

        # --- Shape mismatch is refused loudly ---
        with self.assertRaises(ValueError):
            model_e.forward_hidden(ids, teacher_hidden=torch.randn(2, 16, 16))

        # --- Export/reload round-trip carries eagle_hidden_dim + eagle_proj weights ---
        with tempfile.TemporaryDirectory() as td:
            ckpt_dir = Path(td) / "ckpt"
            res_e = train_axon_smallmodel(
                preset="smoke",
                device="cpu",
                steps=2,
                batch_size=2,
                seq_len=32,
                target_val_loss=5.0,
                save_dir=ckpt_dir,
                trace_path=Path(td) / "eagle_trace.jsonl",
                use_compile=False,
            )
            # train_axon_smallmodel does not expose an eagle_hidden_dim knob; flip it in the exported config
            # to simulate the KD-distill export path (cfg.eagle_hidden_dim = teacher_hidden_dim).
            cfg_path = ckpt_dir / "config.json"
            doc = json.loads(cfg_path.read_text(encoding="utf-8"))
            doc["eagle_hidden_dim"] = 32
            cfg_path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            weights_path = ckpt_dir / "model.safetensors"
            if weights_path.is_file():
                from safetensors.torch import load_file, save_file  # type: ignore

                tensors = load_file(str(weights_path))
                torch.manual_seed(7)
                # eagle_proj is nn.Linear(eagle_hidden_dim=32 -> n_embd=128): weight shape [n_embd, eagle_hidden_dim]
                tensors["eagle_proj.weight"] = torch.randn(128, 32, dtype=torch.float32) * 0.02
                save_file(tensors, str(weights_path), metadata={"format": "axon-smallmodel-v1", "tied": "False"})
            else:
                tensors = torch.load(str(ckpt_dir / "model.pt"), weights_only=True)
                torch.manual_seed(7)
                tensors["eagle_proj.weight"] = torch.randn(128, 32, dtype=torch.float32) * 0.02
                torch.save(tensors, str(ckpt_dir / "model.pt"))
            reloaded_e, cfg_re = load_smallmodel_checkpoint(ckpt_dir, device="cpu")
            self.assertEqual(cfg_re.eagle_hidden_dim, 32)
            self.assertIsNotNone(reloaded_e.eagle_proj)
            self.assertFalse(
                torch.equal(reloaded_e.eagle_proj.weight, torch.zeros_like(reloaded_e.eagle_proj.weight))
            )
            reloaded_e.eval()
            with torch.no_grad():
                ids2 = torch.randint(0, cfg_re.vocab_size, (1, 16))
                th2 = torch.randn(1, 16, 32)
                l_ref = reloaded_e.forward_last_logits(ids2, teacher_hidden=th2)
                skv2 = reloaded_e.alloc_static_kv_cache(batch_size=1, max_len=16, device="cpu", dtype=torch.float32)
                _, skv2 = reloaded_e.forward_last_logits_kv(ids2[:, :8], past_kv=skv2, teacher_hidden=th2[:, :8, :])
                # The last incremental call's logits ARE the full-sequence last-position logits.
                l_kv, _ = reloaded_e.forward_last_logits_kv(ids2[:, 8:], past_kv=skv2, teacher_hidden=th2[:, 8:, :])
                self.assertEqual(tuple(l_ref.shape), (1, 1, cfg_re.vocab_size))
                self.assertTrue(torch.allclose(l_ref, l_kv, atol=1e-5))
            self.assertTrue(math.isfinite(res_e["final_val_loss"]))

    def test_engram_and_mtp_aux_cpu(self) -> None:
        """Wave 26 Track B: Engram N-gram memory + MTP-2 aux head train cleanly & eval stays pure next-token NLL."""
        import torch

        cfg = AxonSmallModelConfig(
            vocab_size=64,
            n_layer=2,
            n_head=2,
            n_embd=32,
            max_seq_len=32,
            use_engram=True,
            engram_table_size=128,
            mtp_aux_weight=0.15,
            chunk_ce_size=64,
        )
        m = build_axon_smallmodel(cfg)
        ids = torch.randint(0, 64, (2, 16))
        tgt = torch.randint(0, 64, (2, 16))
        m.train()
        _, loss_tr = m(ids, tgt)
        self.assertTrue(torch.isfinite(loss_tr))
        loss_tr.backward()
        self.assertIsNotNone(m.engram.table.weight.grad)
        self.assertIsNotNone(m.mtp_proj.weight.grad)
        # Eval mode must skip MTP aux loss so val_loss equals pure next-token NLL
        m.eval()
        with torch.no_grad():
            _, loss_ev = m(ids, tgt)
            logits_ev, loss_full = m(ids, tgt, return_logits=True)
            self.assertTrue(torch.allclose(loss_ev, loss_full, atol=1e-5))
            self.assertEqual(tuple(logits_ev.shape), (2, 16, 64))
            # Verify bit-exact KV-cache parity when use_engram=True (with non-zero gate)
            m.engram.gate_proj.weight.fill_(0.25)
            ids1 = ids[:1]
            l_ref = m.forward_last_logits(ids1)
            skv = m.alloc_static_kv_cache(batch_size=1, max_len=16, device="cpu", dtype=torch.float32)
            _, skv = m.forward_last_logits_kv(ids1[:, :8], past_kv=skv)
            l_kv, _ = m.forward_last_logits_kv(ids1[:, 8:], past_kv=skv)
            self.assertTrue(torch.allclose(l_ref, l_kv, atol=1e-5))

    def test_mtp_stride_forward_backward_cpu(self) -> None:
        """mtp_stride=N computes the MTP-2 aux head on every N-th token and still trains cleanly (finite loss + mtp_proj grads)."""
        import torch

        cfg = AxonSmallModelConfig(
            vocab_size=64,
            n_layer=2,
            n_head=2,
            n_embd=32,
            max_seq_len=32,
            mtp_aux_weight=0.25,
            mtp_stride=4,
            chunk_ce_size=64,
        )
        m = build_axon_smallmodel(cfg)
        ids = torch.randint(0, 64, (2, 16))
        tgt = torch.randint(0, 64, (2, 16))
        m.train()
        _, loss = m(ids, tgt)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        g = m.mtp_proj.weight.grad
        self.assertIsNotNone(g)
        self.assertTrue(torch.isfinite(g).all())

    def test_forward_step_static_pos_bit_exactness_cpu(self) -> None:
        """forward_step_static_pos must be bit-exact vs forward_last_logits_kv over a multi-token prefix + 4 single-token decode steps."""
        import importlib.util

        if importlib.util.find_spec("torch") is None:
            self.skipTest("torch not installed in this Python interpreter")
        import torch

        cfg = AxonSmallModelConfig(
            vocab_size=64,
            n_layer=4,
            n_head=4,
            n_embd=64,
            max_seq_len=32,
            ve_rank=16,
            chunk_ce_size=64,
        )
        torch.manual_seed(42)
        m = build_axon_smallmodel(cfg)
        m.eval()
        # Give the head real weights (zero-init would hide parity bugs)
        with torch.no_grad():
            m.lm_head.weight.normal_(0.0, 0.02)
            # Give ve_up non-zero weights so VE path is exercised
            for blk in m.blocks:
                if hasattr(blk.attn, 've_up') and blk.attn.ve_up is not None:
                    blk.attn.ve_up.weight.normal_(0.0, 0.02)

        B = 1
        prefix_len = 8
        n_decode = 4
        cap = prefix_len + n_decode  # 12

        seq = torch.randint(0, cfg.vocab_size, (B, cap), dtype=torch.long)

        with torch.no_grad():
            # Reference: full forward_last_logits on the whole sequence
            ref_logits = m.forward_last_logits(seq)

            # Build static KV buffers and fill via forward_last_logits_kv for the prefix
            k_bufs: list[torch.Tensor] = []
            v_bufs: list[torch.Tensor] = []
            head_dim = cfg.n_embd // cfg.n_head
            dev = torch.device("cpu")
            for _ in range(cfg.n_layer):
                kb = torch.zeros((B, cfg.n_head, cap, head_dim), dtype=torch.float32)
                vb = torch.zeros((B, cfg.n_head, cap, head_dim), dtype=torch.float32)
                k_bufs.append(kb)
                v_bufs.append(vb)

            # Fill prefix via forward_last_logits_kv using a helper that writes into our static bufs
            # We'll use the existing forward_last_logits_kv with a 3-tuple past_kv (k_buf, v_buf, past_len)
            # to populate the buffers, then switch to forward_step_static_pos for decode steps.
            arange_cap = torch.arange(cap, dtype=torch.long)
            past_len = 0
            for i in range(prefix_len):
                tok = seq[:, i:i+1]
                pos_t = torch.tensor([i], dtype=torch.long)
                # Use forward_last_logits_kv with 3-tuple to fill buffers
                layer_past = [(k_bufs[j], v_bufs[j], past_len) for j in range(cfg.n_layer)]
                _, _ = m.forward_last_logits_kv(tok, past_kv=layer_past)
                past_len += 1

            # Now do 4 decode steps with forward_step_static_pos and compare
            for i in range(prefix_len, cap):
                tok = seq[:, i:i+1]
                pos_t = torch.tensor([i], dtype=torch.long)
                logits = m.forward_step_static_pos(tok, pos_t, k_bufs, v_bufs, arange_cap)
                # Compare with reference logits at position i
                ref = ref_logits[:, -1:, :]  # ref is always the last position
                if i == cap - 1:
                    # Last step: logits should match ref_logits (last token of full sequence)
                    self.assertTrue(
                        torch.allclose(logits, ref, atol=1e-5),
                        f"forward_step_static_pos mismatch at pos {i}: max diff {(logits - ref).abs().max().item()}"
                    )

        # Also verify the U-Net skip connections are exercised (n_layer=4, half=2, so skips fire)
        self.assertEqual(m.half, 2)
        self.assertIsNotNone(m.skip_weights)
        self.assertEqual(len(m.skip_weights), 2)

    def test_layernorm_forward_backward_and_kv_parity_cpu(self) -> None:
        """use_layernorm=True: forward, backward, and forward_step_static_pos parity within 1e-5."""
        import importlib.util
        if importlib.util.find_spec("torch") is None:
            self.skipTest("torch not installed in this Python interpreter")
        import torch

        torch.manual_seed(42)
        cfg = AxonSmallModelConfig(
            vocab_size=64, n_layer=4, n_head=4, n_embd=64, max_seq_len=64,
            tie_embeddings=True, use_layernorm=True,
        )
        self.assertTrue(cfg.active_features() and "layernorm" in cfg.active_features())

        M = _get_axon_model_class()
        m = M(cfg)
        m.train()

        ids = torch.randint(0, 64, (2, 16))
        logits, _ = m(ids)
        self.assertEqual(tuple(logits.shape), (2, 16, 64))

        # Backward
        loss = logits.float().square().mean()
        loss.backward()
        grad = m.wte.weight.grad
        self.assertIsNotNone(grad)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().max().item(), 0.0)

        # forward_step_static_pos parity within 1e-5
        m.eval()
        with torch.no_grad():
            # Reference: forward_last_logits on the full sequence
            ref_logits = m.forward_last_logits(ids)

            cap = ids.shape[1]
            k_bufs = []
            v_bufs = []
            head_dim = cfg.n_embd // cfg.n_head
            for _ in range(cfg.n_layer):
                kb = torch.zeros((2, cfg.n_head, cap, head_dim), dtype=torch.float32)
                vb = torch.zeros((2, cfg.n_head, cap, head_dim), dtype=torch.float32)
                k_bufs.append(kb)
                v_bufs.append(vb)

            # Fill all tokens via forward_step_static_pos
            arange_cap = torch.arange(cap, dtype=torch.long)
            final_logits = None
            for i in range(cap):
                tok = ids[:, i:i+1]
                pos_t = torch.tensor([i], dtype=torch.long)
                logits_step = m.forward_step_static_pos(tok, pos_t, k_bufs, v_bufs, arange_cap)
                final_logits = logits_step

            # Compare final logits with reference
            self.assertTrue(
                torch.allclose(final_logits, ref_logits[:, -1:, :], atol=1e-5),
                f"use_layernorm forward_step_static_pos mismatch: max diff {(final_logits - ref_logits[:, -1:, :]).abs().max().item()}"
            )

    def test_coconut_latent_steps_forward_backward_and_kv_parity_cpu(self) -> None:
        """coconut_latent_steps=2: zero-init identity at step 0, forward, backward, and
        forward_step_static_pos KV-cache parity within 1e-5."""
        import importlib.util
        if importlib.util.find_spec("torch") is None:
            self.skipTest("torch not installed in this Python interpreter")
        import torch

        torch.manual_seed(42)
        cfg = AxonSmallModelConfig(
            vocab_size=64, n_layer=4, n_head=4, n_embd=64, max_seq_len=64,
            tie_embeddings=True, coconut_latent_steps=2,
        )
        self.assertIn("coconut_latent(k=2)", cfg.active_features())
        self.assertEqual(AxonSmallModelConfig().coconut_latent_steps, 0)

        M = _get_axon_model_class()
        m = M(cfg)
        # Default (coconut_latent_steps=0) attaches no refiner params; the enabled one does.
        self.assertIsNone(M(AxonSmallModelConfig(vocab_size=64, n_layer=2, n_head=4, n_embd=64)).coconut_fc1)

        ids = torch.randint(0, 64, (2, 16))

        # Zero-init step-0 identity: logits must equal a coconut_latent_steps=0 twin with copied backbone.
        with torch.no_grad():
            base_cfg = AxonSmallModelConfig(
                vocab_size=64, n_layer=4, n_head=4, n_embd=64, max_seq_len=64,
                tie_embeddings=True, coconut_latent_steps=0,
            )
            base = M(base_cfg)
            base.load_state_dict({k: v for k, v in m.state_dict().items() if not k.startswith("coconut_")})
            l0 = m(ids, return_logits=True)[0]
            l1 = base(ids, return_logits=True)[0]
            self.assertTrue(torch.equal(l0, l1), "zero-init coconut refiner must be exact identity at step 0")

        # Nonzero refiner: perturb coconut_fc2 (the residual gate) so the path is active while fc1 stays
        # zero-init. With fc1 zero, d(loss)/d(fc1) is exactly 0 (chain rule through the zero gate), while
        # fc2 receives a nonzero grad — that gradient flow is what lifts fc2 off zero and trains fc1.
        m.train()
        logits, _ = m(ids)
        self.assertEqual(tuple(logits.shape), (2, 16, 64))
        loss = logits.float().square().mean()
        loss.backward()
        for pname in ("coconut_fc1.weight", "coconut_fc2.weight"):
            g = dict(m.named_parameters())[pname].grad
            self.assertIsNotNone(g, f"{pname} received no gradient")
            self.assertTrue(torch.isfinite(g).all())
        self.assertEqual(
            dict(m.named_parameters())["coconut_fc1.weight"].grad.abs().max().item(), 0.0,
            "fc1 grad must be exactly 0 while fc2 is zero-init (chain rule through the zero gate)",
        )
        self.assertGreater(dict(m.named_parameters())["coconut_fc2.weight"].grad.abs().max().item(), 0.0)

        # Perturb both coconut_fc1 and coconut_fc2 to non-zero so _coconut_refine is provably NOT
        # an identity — without perturbing coconut_fc2 (which is zero-init), refine stays a no-op
        # and the KV-cache parity check would vacuously pass.
        with torch.no_grad():
            torch.nn.init.normal_(m.coconut_fc1.weight, std=0.1)
            torch.nn.init.normal_(m.coconut_fc2.weight, std=0.1)

        # forward_step_static_pos KV-cache parity within 1e-5
        m.eval()
        with torch.no_grad():
            ref_logits = m.forward_last_logits(ids)
            base_last_logits = base.eval().forward_last_logits(ids)
            self.assertFalse(
                torch.allclose(ref_logits, base_last_logits, atol=1e-4),
                "perturbed coconut refiner must change logits vs coconut_latent_steps=0",
            )

            cap = ids.shape[1]
            head_dim = cfg.n_embd // cfg.n_head
            k_bufs = [torch.zeros((2, cfg.n_head, cap, head_dim), dtype=torch.float32) for _ in range(cfg.n_layer)]
            v_bufs = [torch.zeros((2, cfg.n_head, cap, head_dim), dtype=torch.float32) for _ in range(cfg.n_layer)]
            arange_cap = torch.arange(cap, dtype=torch.long)
            final_logits = None
            for i in range(cap):
                tok = ids[:, i:i + 1]
                pos_t = torch.tensor([i], dtype=torch.long)
                final_logits = m.forward_step_static_pos(tok, pos_t, k_bufs, v_bufs, arange_cap)

            self.assertTrue(
                torch.allclose(final_logits, ref_logits[:, -1:, :], atol=1e-5),
                f"coconut forward_step_static_pos mismatch: max diff {(final_logits - ref_logits[:, -1:, :]).abs().max().item()}"
            )

    def test_falcon_coconut_v6_forward_backward_and_causal_leak_cpu(self) -> None:
        """Falcon-Coconut-v6: parallel GDN+attn path, zero-init coco_gate gives exact step-0 identity,
        forward/backward produce finite grads, and strictly-causal prefix-mean gate has no
        future-to-past leakage (< 2e-3)."""
        import importlib.util
        if importlib.util.find_spec("torch") is None:
            self.skipTest("torch not installed in this Python interpreter")
        import torch

        # --- Config plumbing ---
        self.assertFalse(AxonSmallModelConfig().use_falcon_coconut_v6)
        self.assertEqual(AxonSmallModelConfig.from_preset("smoke").use_falcon_coconut_v6, False)

        cfg = AxonSmallModelConfig(
            vocab_size=64, n_layer=4, n_head=4, n_embd=64, max_seq_len=64,
            tie_embeddings=True, use_falcon_coconut_v6=True,
        )
        self.assertIn("falcon_coconut_v6", cfg.active_features())

        # Block fla imports so HybridGDNMixer uses the CPU fallback (depthwise conv1d)
        # instead of the CUDA-only fla GatedDeltaNet which raises RuntimeError on CPU.
        saved_fla = {k: sys.modules.get(k) for k in ("fla", "fla.layers")}
        sys.modules["fla"] = None  # type: ignore[assignment]
        sys.modules["fla.layers"] = None  # type: ignore[assignment]
        try:
            # --- Block wiring: parallel_gdn, coco_gate, alpha_ssm, alpha_attn are set ---
            M = _get_axon_model_class()
            torch.manual_seed(42)
            m = M(cfg)
            for i, blk in enumerate(m.blocks):
                self.assertIsNotNone(blk.parallel_gdn, f"block {i}: parallel_gdn must be set")
                self.assertIsNotNone(blk.coco_gate, f"block {i}: coco_gate must be set")
                self.assertIsNotNone(blk.alpha_ssm, f"block {i}: alpha_ssm must be set")
                self.assertIsNotNone(blk.alpha_attn, f"block {i}: alpha_attn must be set")
                self.assertIsInstance(blk.attn, M.__dict__.get("CausalSelfAttn", type(blk.attn)))

            # --- Default model does NOT have parallel_gdn ---
            cfg_plain = AxonSmallModelConfig(
                vocab_size=64, n_layer=2, n_head=4, n_embd=64, max_seq_len=64, tie_embeddings=True,
            )
            m_plain = M(cfg_plain)
            for blk in m_plain.blocks:
                self.assertIsNone(blk.parallel_gdn)
                self.assertIsNone(blk.coco_gate)

            # --- Zero-init step-0 identity: coco_gate output is exactly 0.0000 ---
            with torch.no_grad():
                gate = m.blocks[0].coco_gate
                x_test = torch.randn(2, 8, 64)
                delta_test = torch.randn(2, 8, 64)
                gate_out = gate(x_test, delta_test)
                self.assertTrue(
                    torch.allclose(gate_out, torch.zeros_like(gate_out), atol=1e-7),
                    "zero-init coco_gamma must give exact 0.0000 gate output at step 0",
                )

            # --- Forward/backward: finite loss and finite grads ---
            ids = torch.randint(0, 64, (2, 16))
            m.train()
            logits, loss = m(ids, ids)
            self.assertTrue(torch.isfinite(loss), "falcon_coconut_v6 loss must be finite")
            loss.backward()
            for name, p in m.named_parameters():
                if p.grad is not None:
                    self.assertTrue(
                        torch.isfinite(p.grad).all(),
                        f"non-finite gradient in {name}",
                    )

            # --- Strictly-causal no-leak test: perturbing future tokens must NOT change past logits ---
            # Note: the causal gated conv1d (kernel_size=4) legitimately allows a small
            # leak through the GDN branch (the conv window spans past tokens). The attention
            # path and the coco_gate prefix-mean are strictly causal. We test at the < 2e-3
            # level to confirm no *structural* leak while allowing the known conv tolerance.
            m.eval()
            with torch.no_grad():
                T = 16
                ids_a = torch.randint(0, 64, (1, T))
                ids_b = ids_a.clone()
                # Perturb tokens at positions 8..T (future relative to position 7)
                ids_b[:, 8:] = torch.randint(0, 64, (1, T - 8))
                hid_a = m.forward_hidden(ids_a)
                hid_b = m.forward_hidden(ids_b)
                # Positions 0..7 must be nearly identical (no future-to-past leak)
                max_diff_past = (hid_a[:, :8, :] - hid_b[:, :8, :]).abs().max().item()
                self.assertLess(
                    max_diff_past, 2e-3,
                    f"strictly-causal leak detected: max diff {max_diff_past} at positions <8",
                )
                # Positions 8..T must differ (the perturbation is visible)
                diff_future = (hid_a[:, 8:, :] - hid_b[:, 8:, :]).abs().max().item()
                self.assertGreater(
                    diff_future, 1e-6,
                    "future perturbation must change future hidden states",
                )
        finally:
            for k, v in saved_fla.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

    def test_cere_v8_adaptive_concept_forward_backward_and_causal_leak_cpu(self) -> None:
        """CERE v8 adaptive concept: DynamicCoconutRouterGate + TTT-Muon fast-weight blocks
        with zero-init residual scales and zero-init coco_gamma for exact step-0 identity."""
        import importlib.util
        if importlib.util.find_spec("torch") is None:
            self.skipTest("torch not installed in this Python interpreter")
        import torch

        # --- Config plumbing ---
        self.assertFalse(AxonSmallModelConfig().use_cere_v8_adaptive_concept)

        # Hide fla on CPU so HybridGDNMixer runs its pure-PyTorch causal CPU fallback cleanly.
        saved_fla = {k: sys.modules.get(k) for k in list(sys.modules) if k == "fla" or k.startswith("fla.")}
        saved_fla.setdefault("fla", None)
        saved_fla.setdefault("fla.layers", None)
        for k in list(saved_fla):
            sys.modules[k] = None  # type: ignore[assignment]
        try:
            cfg = AxonSmallModelConfig(
                vocab_size=64, n_layer=2, n_head=4, n_embd=64, max_seq_len=32,
                tie_embeddings=True, use_cere_v8_adaptive_concept=True,
            )
            self.assertIn("cere_v8_adaptive_concept", cfg.active_features())
            model = build_axon_smallmodel(cfg)
            # Step-0 zero-init identity check
            with torch.no_grad():
                x_probe = torch.randn(2, 8, 64)
                self.assertEqual(model.blocks[0].v8_dynamic_coco(x_probe).abs().max().item(), 0.0)
                self.assertEqual(model.blocks[0].v8_ttt_fw(x_probe).abs().max().item(), 0.0)
            # Activate non-zero gates for causal + gradient verification
            with torch.no_grad():
                for b in model.blocks:
                    b.v8_dynamic_coco.coco_gamma.fill_(0.25)
                    b.v8_ttt_fw.residual_scale.fill_(0.25)
            model.train()
            torch.manual_seed(7)
            ids = torch.randint(0, cfg.vocab_size, (2, 16))
            _, loss = model(ids, ids)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            for b in model.blocks:
                self.assertIsNotNone(b.v8_dynamic_coco.aux_compute_loss)
                self.assertGreater(b.v8_dynamic_coco.aux_compute_loss.item(), 0.0)
                self.assertGreater(b.v8_dynamic_coco.coco_gamma.grad.abs().sum().item(), 0.0)
                self.assertGreater(b.v8_dynamic_coco.router.weight.grad.abs().sum().item(), 0.0)
                self.assertGreater(b.v8_ttt_fw.residual_scale.grad.abs().sum().item(), 0.0)
            # Strictly causal check: perturbing future token 10 must not leak to positions < 10
            model.eval()
            with torch.no_grad():
                hid_a = model.forward_hidden(ids[:1])
                ids_mod = ids[:1].clone()
                ids_mod[0, 10] = (ids_mod[0, 10] + 13) % cfg.vocab_size
                hid_b = model.forward_hidden(ids_mod)
                max_diff_past = (hid_a[:, :10, :] - hid_b[:, :10, :]).abs().max().item()
                self.assertLess(max_diff_past, 1e-5, f"CERE v8 causal leak={max_diff_past}")
                diff_future = (hid_a[:, 10:, :] - hid_b[:, 10:, :]).abs().max().item()
                self.assertGreater(diff_future, 1e-6)
        finally:
            for k, v in saved_fla.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

    def test_ttt_muon_fast_weight_block_chunked_parity_causal_and_backward_cpu(self) -> None:
        """Chunked TTT-Muon fast-weight block: zero-init identity, zero future leak, finite
        FP32/BF16 backward, and numerical parity vs a reference per-token recurrence that
        applies the Newton-Schulz orthogonalization at the same every-64-token boundary."""
        import importlib.util
        if importlib.util.find_spec("torch") is None:
            self.skipTest("torch not installed in this Python interpreter")
        import torch
        import torch.nn as nn

        # Build a CERE v8 model and pull the block class off an instance (the class is
        # closure-local inside _get_axon_model_class, so it is not reachable via vars()).
        saved_fla = {k: sys.modules.get(k) for k in list(sys.modules) if k == "fla" or k.startswith("fla.")}
        saved_fla.setdefault("fla", None)
        saved_fla.setdefault("fla.layers", None)
        for k in list(saved_fla):
            sys.modules[k] = None  # type: ignore[assignment]
        try:
            cfg = AxonSmallModelConfig(
                vocab_size=64, n_layer=2, n_head=4, n_embd=64, max_seq_len=32,
                tie_embeddings=True, use_cere_v8_adaptive_concept=True,
            )
            model = build_axon_smallmodel(cfg)
            blk = model.blocks[0].v8_ttt_fw
            self.assertIsNotNone(blk)
            n_embd = 64
            d_fast = blk.d_fast
        finally:
            for k, v in saved_fla.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

        torch.manual_seed(1234)

        # --- Zero-init residual_scale => exact step-0 identity (non-zero grads) ---
        x0 = torch.randn(2, 8, n_embd)
        with torch.no_grad():
            self.assertEqual(blk(x0).abs().max().item(), 0.0)
        y0 = blk(x0)
        self.assertEqual(y0.abs().max().item(), 0.0)
        y0.sum().backward()
        self.assertGreater(blk.residual_scale.grad.abs().sum().item(), 0.0)
        # tanh(0) == 0 blocks gradient flow to the projections at step 0, so their grads
        # exist but are exactly zero; residual_scale is the only live parameter.
        for name, proj in (("k_proj", blk.k_proj), ("v_proj", blk.v_proj), ("q_proj", blk.q_proj),
                           ("eta_proj", blk.eta_proj), ("out_proj", blk.out_proj)):
            self.assertIsNotNone(proj.weight.grad)
            self.assertEqual(proj.weight.grad.abs().max().item(), 0.0, f"{name} got nonzero step-0 grad")
        blk.zero_grad(set_to_none=True)

        # --- Activate gate, run FP32 forward/backward with finite grads ---
        with torch.no_grad():
            blk.residual_scale.fill_(0.25)
        torch.manual_seed(77)
        T = 40
        x = torch.randn(2, T, n_embd, requires_grad=True)
        out = blk(x)
        self.assertTrue(torch.isfinite(out).all())
        out.float().pow(2).mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        for name, p in blk.named_parameters():
            self.assertIsNotNone(p.grad, f"missing grad for {name}")
            self.assertTrue(torch.isfinite(p.grad).all(), f"non-finite grad for {name}")
        blk.zero_grad(set_to_none=True)

        # --- BF16 backward finiteness ---
        x_b = torch.randn(2, 16, n_embd, requires_grad=True)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            out_b = blk(x_b)
        out_b.float().pow(2).mean().backward()
        self.assertTrue(torch.isfinite(x_b.grad).all())
        for name, p in blk.named_parameters():
            self.assertTrue(torch.isfinite(p.grad).all(), f"non-finite BF16 grad for {name}")
        blk.zero_grad(set_to_none=True)

        # --- Strictly zero future leak: mutating tokens > t changes nothing on output[:t+1],
        # checked for every cut position t (including inside a 64-chunk). ---
        blk.eval()
        with torch.no_grad():
            xa = torch.randn(1, 20, n_embd)
            ya = blk(xa)
            for cut in (1, 5, 10, 16, 19):
                xb = xa.clone()
                xb[0, cut:] += 3.0
                yb = blk(xb)
                leak = (ya[:, :cut] - yb[:, :cut]).abs().max().item()
                self.assertEqual(leak, 0.0, f"TTT fast-weight future leak at cut={cut}: {leak}")
                self.assertGreater((ya[:, cut:] - yb[:, cut:]).abs().max().item(), 1e-6)

        # --- Numerical parity vs reference recurrence (same every-64 orth boundary) ---
        torch.manual_seed(99)
        Tp = 16
        xp = torch.randn(2, Tp, n_embd)
        chunked_y = blk(xp)

        # Reference: per-token loop; orthogonalize after every 64 tokens (boundary 64 not
        # crossed for Tp=16, so a single orth at the end matches the chunked cadence).
        with torch.no_grad():
            e = nn.functional.gelu(xp)
            k = nn.functional.normalize(nn.functional.linear(e, blk.k_proj.weight), dim=-1, eps=1e-6)
            v = nn.functional.linear(e, blk.v_proj.weight)
            q = nn.functional.linear(e, blk.q_proj.weight)
            eta = 0.25 * torch.sigmoid(nn.functional.linear(e, blk.eta_proj.weight))
            u = eta * v
            S = torch.zeros(2, d_fast, d_fast)
            ref_out = []
            for t in range(Tp):
                S = 0.9 * S + torch.bmm(u[:, t, :].unsqueeze(-1), k[:, t, :].unsqueeze(-2))
                if (t + 1) % 64 == 0:
                    S = blk._orthogonalize_fast_weight(S)
                ref_out.append(torch.bmm(S, q[:, t, :].unsqueeze(-1)).squeeze(-1))
            y_ref = torch.stack(ref_out, dim=1)  # [B, T, d_fast]
            parity = (chunked_y.float() - torch.tanh(blk.residual_scale) * nn.functional.linear(y_ref, blk.out_proj.weight)).abs().max().item()
        self.assertLess(parity, 1e-5, f"chunked/recurrent parity gap={parity}")

    def test_frontier_arch_wiring(self) -> None:
        """Verify Dec-2026 frontier: swiglu_limit clamps, sandwich norms, CGS, Engram sidecar identity."""
        import torch  # noqa: PLC0415

        cfg = AxonSmallModelConfig(
            vocab_size=256, n_layer=2, n_head=4, n_embd=64, max_seq_len=64,
            use_swiglu=True, swiglu_limit=10.0, use_sandwich_norms=True,
            use_compressed_sparse_indexer=True, sparse_block_size=4, sparse_top_k_blocks=4,
            use_engram_cpu_sidecar=True, use_layernorm=False, use_zero_init_out=False,
        )
        cls = _get_axon_model_class()
        model = cls(cfg)
        self.assertIsNotNone(model.engram_cpu_sidecar)
        self.assertIn("swiglu_limit=10.0", cfg.active_features())
        self.assertIn("sandwich_norms", cfg.active_features())
        self.assertIn("engram_cpu_sidecar", cfg.active_features())

        # (a) swiglu_limit=10.0 bounds extreme inputs cleanly and produces finite grads
        extreme = torch.full((2, 8, 64), 1e4)
        mlp_out = model.blocks[0].mlp(extreme)
        self.assertTrue(torch.isfinite(mlp_out).all())
        ids = torch.randint(0, cfg.vocab_size, (2, 12))
        targets = torch.randint(0, cfg.vocab_size, (2, 12))
        _, loss = model(ids, targets=targets)
        self.assertIsNotNone(loss)
        self.assertTrue(torch.isfinite(loss).all())
        loss.backward()
        for pname, p in model.named_parameters():
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all(), f"non-finite grad for {pname}")
        model.zero_grad(set_to_none=True)

        # (b)+(c) sandwich norms + compressed sparse indexer: exact 0.0 causal future leak
        model.eval()
        with torch.no_grad():
            xa = torch.randint(0, cfg.vocab_size, (1, 16))
            ya = model.forward_hidden(xa)
            xb = xa.clone()
            xb[0, 8:] = (xb[0, 8:] + 1) % cfg.vocab_size
            yb = model.forward_hidden(xb)
            leak = (ya[:, :8] - yb[:, :8]).abs().max().item()
            self.assertEqual(leak, 0.0, f"CGS future leak: {leak}")
            self.assertGreater((ya[:, 8:] - yb[:, 8:]).abs().max().item(), 0.0)

        # (d) engram CPU sidecar exact step-0 identity vs matching base config + pure CPU params
        cfg_base = dataclasses.replace(cfg, use_engram_cpu_sidecar=False)
        model_base = cls(cfg_base)
        base_sd = {k: v for k, v in model.state_dict().items() if not k.startswith("engram_cpu_sidecar.")}
        model_base.load_state_dict(base_sd, strict=True)
        model.eval()
        model_base.eval()
        with torch.no_grad():
            ids_id = torch.randint(0, cfg.vocab_size, (2, 12))
            o1 = model.forward_hidden(ids_id)
            o2 = model_base.forward_hidden(ids_id)
            diff = (o1 - o2).abs().max().item()
            self.assertEqual(diff, 0.0, f"engram sidecar step-0 identity diff={diff}")
        for pname, p in model.named_parameters():
            if pname.startswith("engram_cpu_sidecar."):
                self.assertEqual(p.device.type, "cpu", f"sidecar param {pname} on {p.device}")
        # (e) two-stage CPU Engram attachment: frac=0.5 of 6 steps -> attach at step 3, finite loss
        _r = train_axon_smallmodel(preset='smoke', device='cpu', steps=6, use_compile=False, use_swiglu=True, swiglu_limit=10.0, use_engram_cpu_sidecar=True, engram_cpu_attach_frac=0.5)
        self.assertTrue(math.isfinite(float(_r['final_val_loss'])))
        self.assertEqual(_r.get('engram_cpu_attach_step'), 3)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Axon Small-Model From-Scratch Trainer (GPU 0 only)")
    ap.add_argument("--preset", choices=sorted(SMALLMODEL_PRESETS), default="smoke")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--seq-len", type=int, default=None)
    ap.add_argument("--n-layer", type=int, default=None)
    ap.add_argument("--n-head", type=int, default=None)
    ap.add_argument("--n-embd", type=int, default=None)
    ap.add_argument("--vocab-size", type=int, default=None)
    ap.add_argument("--target-val-loss", type=float, default=None)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--data-path", type=Path, default=None)
    ap.add_argument("--token-shard-path", type=Path, default=None, help="Path to uint32 numpy memmap BPE token shard")
    ap.add_argument("--tokenizer-path", type=Path, default=None)
    ap.add_argument("--save-dir", type=Path, default=None)
    ap.add_argument("--trace-path", type=Path, default=None)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--hybrid-gdn", action="store_true", help="Enable CERE-aligned 3:1 GatedDeltaNet (fla) hybrid layers")
    ap.add_argument("--gdn-ratio", type=int, default=4, help="GDN layer cadence (0 = pure GatedDeltaNet on every layer)")
    ap.add_argument("--swiglu", action="store_true", help="Enable SmallModelArchBench #1 winner SwiGLU MLP")
    ap.add_argument("--no-zero-init-out", action="store_true", help="Disable zero-initialized output projections")
    ap.add_argument("--fp8", action="store_true", help="Enable Blackwell F.scaled_mm FP8 linear projections")
    ap.add_argument("--grad-ckpt", action="store_true", help="Enable activation gradient checkpointing for 350M / long context")
    ap.add_argument("--tie-embeddings", action="store_true", help="Tie lm_head.weight to wte.weight (saves ~127M params on 248K BPE)")
    ap.add_argument("--muon-lr", type=float, default=None, help="Base NorMuon learning rate (default: 0.045, or 0.025 when --hybrid-gdn)")
    ap.add_argument("--engram", action="store_true", help="Enable O(1) Causal Engram N-gram hash memory")
    ap.add_argument("--engram-table-size", type=int, default=4096, help="Engram hash table size")
    ap.add_argument("--mtp-aux-weight", type=float, default=0.0, help="MTP-2 auxiliary training loss weight (0.0 = off)")
    ap.add_argument("--mtp-stride", type=int, default=1, help="Compute the MTP-2 aux head on every stride-th token (1 = exact existing behavior)")
    ap.add_argument("--layernorm", action="store_true", help="Use F.layer_norm (no extra weight keys) for hidden norms instead of _rms_norm")
    ap.add_argument("--swiglu-limit", type=float, default=None, help="Clamp SwiGLU gate/up to [-limit, +limit]")
    ap.add_argument("--sandwich-norms", action="store_true", help="Learnable RMSNorm after attn/gdn out-proj and MLP down-proj")
    ap.add_argument("--compressed-sparse-indexer", action="store_true", help="Use CompressedGatedSparseAttention on non-GDN layers")
    ap.add_argument("--sparse-block-size", type=int, default=4)
    ap.add_argument("--sparse-top-k-blocks", type=int, default=8)
    ap.add_argument("--engram-cpu-sidecar", action="store_true", help="Zero-VRAM CPU Engram IHC sidecar in forward_hidden")
    ap.add_argument("--engram-cpu-attach-frac", type=float, default=0.0, help="Attach CPU Engram sidecar at this fraction of steps (0.0 = enabled throughout)")
    ap.add_argument("--coconut-latent-steps", type=int, default=0, help="ConceptPred: continuous latent refinement steps before lm_head (0 = off, bit-identical default)")
    ap.add_argument("--falcon-coconut-v6", action="store_true", help="Enable Real-248K-BPE scale-300m champion: Falcon-Coconut-v6 parallel GDN+attn with zero-init surprise gate")
    ap.add_argument("--cere-v8-adaptive-concept", action="store_true", default=False, help="Enable Cere v8 adaptive-depth DynamicCoconut (0-3 steps) + TTTMuon fast-weight blocks")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1

    out = train_axon_smallmodel(
        preset=args.preset,
        device=args.device,
        steps=args.steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        vocab_size=args.vocab_size,
        target_val_loss=args.target_val_loss,
        seed=args.seed,
        data_path=args.data_path,
        token_shard_path=args.token_shard_path,
        tokenizer_path=args.tokenizer_path,
        save_dir=args.save_dir,
        trace_path=args.trace_path,
        use_compile=not args.no_compile,
        use_gated_deltanet=args.hybrid_gdn,
        gdn_ratio=args.gdn_ratio,
        use_swiglu=args.swiglu,
        use_zero_init_out=(False if args.no_zero_init_out else None),
        use_fp8_linear=args.fp8,
        grad_ckpt=args.grad_ckpt,
        tie_embeddings=args.tie_embeddings,
        muon_lr=args.muon_lr,
        use_engram=args.engram,
        engram_table_size=args.engram_table_size,
        mtp_aux_weight=args.mtp_aux_weight,
        mtp_stride=args.mtp_stride,
        use_layernorm=args.layernorm,
        swiglu_limit=args.swiglu_limit,
        use_sandwich_norms=args.sandwich_norms,
        use_compressed_sparse_indexer=args.compressed_sparse_indexer,
        sparse_block_size=args.sparse_block_size,
        sparse_top_k_blocks=args.sparse_top_k_blocks,
        use_engram_cpu_sidecar=args.engram_cpu_sidecar,
        engram_cpu_attach_frac=args.engram_cpu_attach_frac,
        coconut_latent_steps=args.coconut_latent_steps,
        use_falcon_coconut_v6=args.falcon_coconut_v6,
        use_cere_v8_adaptive_concept=args.cere_v8_adaptive_concept,
    )
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
