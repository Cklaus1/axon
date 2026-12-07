#!/usr/bin/env python3
"""Wave 11 (#1201-#1210): Architecture Co-Evolution v3 Frontier (CERE-ARCH-0009).

Clean-room PyTorch implementations (with graceful ``TORCH_AVAILABLE`` fallback)
combining frontier 2026 architectural motifs into ``CERE-ARCH-0009``:

  1. ``ScalableSoftmaxAttention`` (Mistral-Large-4 motif):
     Learned ``ssmax_scaling.s`` and ``ssmax_scaling.b`` parameters scaling
     causal attention logits by ``s * log(pos + 1) + b`` to counteract
     long-context attention entropy dilution, paired with QK-RMSNorm + GQA + RoPE.
  2. ``LatentMoEBlock`` (Nemotron-3-Ultra / Kimi-K3.1-Pro motif):
     ``fc1_latent_proj`` bottleneck, ``E`` latent-space SwiGLU experts,
     aux-loss-free ``e_score_correction_bias`` load balancing,
     ``fc2_latent_proj`` expansion, and always-active ``shared_expert``.
  3. ``4:1`` (and ``3:1`` / ``1:1`` / ``5:1`` / ``7:1``) KDA/SSM-to-Full-Attention
     hybrid layer scheduler (``build_v3_hybrid_schedule``).
  4. Full ``CereArchV3Model`` (``CERE-ARCH-0009``):
     ``QK-RMSNorm + BPE Engram + 3:1/4:1 KDA/SSM + hc_head + layers.{0,1,2}.tid2eid
     + ssmax_scaling + Latent MoE``.
  5. Long-context attention entropy retention evaluator (``512 -> 2048 -> 4096``).
  6. Iso-FLOP / Iso-VRAM fairness normalizer for controlled architecture ablations.
  7. Muon / Newton-Schulz orthogonalized momentum optimizer step utility.
  8. ``CERE-ARCH-0009`` Chinchilla scaling law tracker (``28M -> 1.3B``).
  9. ``CERE-1.3B-v1`` Chinchilla training & VRAM manifest generator.

All timestamps strictly use Eastern Time (``America/New_York``, ET) — never UTC.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from zoneinfo import ZoneInfo

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
except Exception:  # pragma: no cover - graceful fallback when torch absent
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

ET_ZONE = ZoneInfo("America/New_York")

SCHEMA_ARCH_V3_CONFIG = "cere.arch_coevolution_v3.config/v1"
SCHEMA_ENTROPY_RETENTION = "cere.arch_coevolution_v3.entropy_retention/v1"
SCHEMA_ISO_FAIRNESS = "cere.arch_coevolution_v3.iso_fairness/v1"
SCHEMA_SCALING_LAW = "cere.arch_coevolution_v3.scaling_law/v1"
SCHEMA_CHINCHILLA_MANIFEST = "cere.arch_coevolution_v3.chinchilla_manifest/v1"

SUPPORTED_HYBRID_RATIOS: dict[str, tuple[int, int]] = {
    "1:1": (1, 1),
    "3:1": (3, 1),
    "4:1": (4, 1),
    "5:1": (5, 1),
    "7:1": (7, 1),
}

DEFAULT_ENTROPY_LENGTHS: tuple[int, ...] = (512, 2048, 4096)

# Standard Muon quintic Newton-Schulz orthogonalization coefficients (Jordan et al.)
MUON_NS_COEFFS: tuple[float, float, float] = (3.4445, -4.7750, 2.0315)


# ---------------------------------------------------------------------------
# Timezone (Strictly Eastern Time) & Atomic I/O Helpers
# ---------------------------------------------------------------------------


def now_et() -> dt.datetime:
    """Return the current timezone-aware Eastern Time datetime."""
    return dt.datetime.now(ET_ZONE).replace(microsecond=0)


def format_et(ts: dt.datetime | None = None) -> str:
    """Format a datetime strictly in Eastern Time (EST/EDT, America/New_York)."""
    cur = ts.astimezone(ET_ZONE) if ts is not None else now_et()
    tz_abbr = cur.tzname() or "ET"
    return f"{cur.strftime('%Y-%m-%d %H:%M:%S')} {tz_abbr} (America/New_York)"


def format_et_iso(ts: dt.datetime | None = None) -> str:
    """Return ISO-8601 timestamp with America/New_York offset."""
    return (ts or now_et()).astimezone(ET_ZONE).isoformat()


def require_torch() -> None:
    """Raise an informative RuntimeError if PyTorch is unavailable."""
    if not TORCH_AVAILABLE:
        raise RuntimeError(
            "PyTorch is required for arch_coevolution_v3_frontier neural modules "
            "but is not installed in the active Python environment."
        )


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return path


# ---------------------------------------------------------------------------
# 1. 4:1 / 3:1 KDA/SSM-to-Full-Attention Hybrid Layer Scheduler & Configs
# ---------------------------------------------------------------------------


def build_v3_hybrid_schedule(num_layers: int, ratio: str = "4:1") -> list[str]:
    """Build an alternating KDA/SSM-to-Full-Attention (with ssmax) layer schedule.

    Args:
        num_layers: Total number of transformer layers (must be >= 1).
        ratio: Hybrid KDA/SSM:Full-Attention ratio. Supports ``"4:1"`` (default),
            ``"3:1"``, ``"1:1"``, ``"5:1"``, and ``"7:1"``.

    Returns:
        List of length ``num_layers`` with entries ``"kda_ssm"`` or ``"full_attn_ssmax"``.
        Whenever ``num_layers >= 2``, the final layer is anchored to
        ``"full_attn_ssmax"`` for end-of-stack global retrieval fidelity.
    """
    if num_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}")
    if ratio not in SUPPORTED_HYBRID_RATIOS:
        raise ValueError(
            f"Unsupported KDA/SSM:Full-Attention ratio {ratio!r}. "
            f"Supported: {sorted(SUPPORTED_HYBRID_RATIOS)}"
        )
    kda_count, full_count = SUPPORTED_HYBRID_RATIOS[ratio]
    period = kda_count + full_count
    schedule: list[str] = []
    for idx in range(num_layers):
        if (idx % period) < kda_count:
            schedule.append("kda_ssm")
        else:
            schedule.append("full_attn_ssmax")
    if num_layers >= 2 and schedule[-1] != "full_attn_ssmax":
        schedule[-1] = "full_attn_ssmax"
    return schedule


@dataclass(frozen=True)
class CereArchV3Config:
    """Clean-room CERE-ARCH-0009 configuration combining v3 frontier motifs."""

    model_name: str = "CERE-1.3B-v1"
    arch_id: str = "CERE-ARCH-0009"
    vocab_size: int = 65536
    d_model: int = 1536
    num_layers: int = 25
    num_heads: int = 12
    num_kv_heads: int = 4
    max_seq_len: int = 4096
    kda_ratio: str = "4:1"
    qk_rmsnorm: bool = True
    # BPE Engram (CERE-ARCH-0006 carried forward)
    engram_layers: tuple[int, ...] = (1, 6, 12, 18)
    engram_buckets: int = 8192
    engram_dim: int = 256
    engram_dropout: float = 0.05
    # Hyper-Connections multi-stream residual mixing (hc_head)
    use_hyper_connections: bool = True
    hc_num_streams: int = 4
    hc_scale_init: float = 0.05
    # Early-layer static tid2eid routing tables (layers.{0,1,2}.tid2eid)
    tid2eid_layers: tuple[int, ...] = (0, 1, 2)
    tid2eid_bias_strength: float = 1.5
    # Mistral-Large-4 Scalable-Softmax (ssmax_scaling.{s, b})
    use_ssmax_scaling: bool = True
    ssmax_s_init: float = 0.35
    ssmax_b_init: float = 1.0
    # Nemotron-3-Ultra Latent MoE
    use_latent_moe: bool = True
    d_latent: int = 512
    num_experts: int = 32
    top_k_experts: int = 4
    expert_latent_hidden_dim: int = 768
    shared_expert_hidden_dim: int = 1536
    aux_free_bias_gamma: float = 0.005
    # Dense fallback FFN (if use_latent_moe=False)
    ffn_hidden_dim: int = 4096
    # RoPE
    rope_theta: float = 500000.0
    rope_ntk_scale: float = 1.0
    tie_word_embeddings: bool = True
    schema_version: str = SCHEMA_ARCH_V3_CONFIG
    # Fused / vectorized Latent-MoE expert dispatch (numerically equivalent to the
    # per-expert reference loop; set False to run the reference loop).
    use_fused_moe: bool = True

    def attention_schedule(self) -> list[str]:
        return build_v3_hybrid_schedule(self.num_layers, self.kda_ratio)

    def head_dim(self) -> int:
        if self.d_model % self.num_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by num_heads ({self.num_heads})"
            )
        return self.d_model // self.num_heads

    @property
    def latent_compression_ratio(self) -> float:
        return float(self.d_latent) / max(float(self.d_model), 1.0)

    def estimated_param_counts(self) -> dict[str, int]:
        """Return exact analytic total and active parameter counts."""
        d = self.d_model
        h_dim = self.head_dim()
        kv_dim = self.num_kv_heads * h_dim
        schedule = self.attention_schedule()

        embed_params = self.vocab_size * d
        lm_head_params = 0 if self.tie_word_embeddings else self.vocab_size * d

        attn_total = 0
        for layer_kind in schedule:
            if layer_kind == "kda_ssm":
                # Q, K, V, O + decay_proj + beta_proj + norm + QK-RMSNorm
                attn_total += 4 * d * d + 2 * (d * self.num_heads + self.num_heads) + d + 2 * h_dim
            else:
                # Q, K, V, O + norm + QK-RMSNorm + ssmax_scaling.{s, b}
                attn_total += (
                    d * d + 2 * d * kv_dim + d * d + d + 2 * h_dim
                    + (2 * self.num_heads if self.use_ssmax_scaling else 0)
                )

        hc_total = 0
        if self.use_hyper_connections:
            s = self.hc_num_streams
            per_hc = s * s + 2 * s + d * (s * s + 2 * s) + 3 + d
            hc_total = self.num_layers * 2 * per_hc

        if self.use_latent_moe:
            dl = self.d_latent
            el_h = self.expert_latent_hidden_dim
            sh_h = self.shared_expert_hidden_dim
            # fc1_latent_proj + fc2_latent_proj + router + shared_expert (SwiGLU)
            per_layer_fixed = (
                d * dl + dl * d + d * self.num_experts + 3 * d * sh_h + d
            )
            per_expert_params = 3 * dl * el_h
            ffn_total = self.num_layers * (per_layer_fixed + self.num_experts * per_expert_params)
            ffn_active = self.num_layers * (per_layer_fixed + self.top_k_experts * per_expert_params)
        else:
            per_layer_dense = 3 * d * self.ffn_hidden_dim + d
            ffn_total = self.num_layers * per_layer_dense
            ffn_active = ffn_total

        active_engram_layers = [l for l in self.engram_layers if 0 <= l < self.num_layers]
        engram_total = len(active_engram_layers) * (
            self.engram_buckets * self.engram_dim + self.engram_dim * d + d * d + d + d
        )

        final_norm = d
        total_params = embed_params + lm_head_params + attn_total + hc_total + ffn_total + engram_total + final_norm
        active_params = embed_params + lm_head_params + attn_total + hc_total + ffn_active + engram_total + final_norm
        return {
            "total_params": int(total_params),
            "active_params": int(active_params),
            "embed_params": int(embed_params + lm_head_params),
            "attention_params": int(attn_total),
            "hyper_connections_params": int(hc_total),
            "ffn_total_params": int(ffn_total),
            "ffn_active_params": int(ffn_active),
            "engram_params": int(engram_total),
        }

    def config_sha256(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["attention_schedule"] = self.attention_schedule()
        out["param_counts"] = self.estimated_param_counts()
        out["latent_compression_ratio"] = round(self.latent_compression_ratio, 6)
        out["config_sha256"] = self.config_sha256()
        out["generated_at_et"] = format_et()
        return out


def build_cere_arch_0009_1_3b_config(kda_ratio: str = "4:1") -> CereArchV3Config:
    """Build the canonical ~1.3B ``CERE-1.3B-v1`` (``CERE-ARCH-0009``) blueprint."""
    build_v3_hybrid_schedule(25, kda_ratio)
    return CereArchV3Config(
        model_name="CERE-1.3B-v1",
        arch_id="CERE-ARCH-0009",
        vocab_size=65536,
        d_model=1536,
        num_layers=25,
        num_heads=12,
        num_kv_heads=4,
        max_seq_len=4096,
        kda_ratio=kda_ratio,
        qk_rmsnorm=True,
        engram_layers=(1, 6, 12, 18),
        engram_buckets=8192,
        engram_dim=256,
        engram_dropout=0.05,
        use_hyper_connections=True,
        hc_num_streams=4,
        hc_scale_init=0.05,
        tid2eid_layers=(0, 1, 2),
        tid2eid_bias_strength=1.5,
        use_ssmax_scaling=True,
        ssmax_s_init=0.35,
        ssmax_b_init=1.0,
        use_latent_moe=True,
        d_latent=512,
        num_experts=32,
        top_k_experts=4,
        expert_latent_hidden_dim=640,
        shared_expert_hidden_dim=1536,
        aux_free_bias_gamma=0.005,
        rope_theta=500000.0,
        rope_ntk_scale=1.0,
        tie_word_embeddings=True,
    )


def build_cere_arch_0009_micro_config(
    kda_ratio: str = "4:1",
    vocab_size: int = 256,
    d_model: int = 32,
    num_layers: int = 5,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    d_latent: int = 16,
    num_experts: int = 8,
    top_k_experts: int = 2,
    max_seq_len: int = 512,
) -> CereArchV3Config:
    """Compact ``CERE-ARCH-0009`` config for fast CPU/GPU forward+backward verification."""
    return CereArchV3Config(
        model_name="CERE-ARCH-0009-Micro",
        arch_id="CERE-ARCH-0009",
        vocab_size=vocab_size,
        d_model=d_model,
        num_layers=num_layers,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        max_seq_len=max_seq_len,
        kda_ratio=kda_ratio,
        qk_rmsnorm=True,
        engram_layers=(1, 3) if num_layers >= 4 else (0,),
        engram_buckets=64,
        engram_dim=16,
        engram_dropout=0.0,
        use_hyper_connections=True,
        hc_num_streams=4,
        hc_scale_init=0.05,
        tid2eid_layers=tuple(i for i in (0, 1, 2) if i < num_layers),
        tid2eid_bias_strength=1.5,
        use_ssmax_scaling=True,
        ssmax_s_init=0.35,
        ssmax_b_init=1.0,
        use_latent_moe=True,
        d_latent=d_latent,
        num_experts=num_experts,
        top_k_experts=top_k_experts,
        expert_latent_hidden_dim=d_latent * 2,
        shared_expert_hidden_dim=d_model,
        aux_free_bias_gamma=0.01,
        ffn_hidden_dim=d_model * 2,
        rope_theta=10000.0,
        rope_ntk_scale=1.0,
        tie_word_embeddings=True,
    )


# ---------------------------------------------------------------------------
# Grouped MoE dispatch helper (framework-light; only needs tensors at call time)
# ---------------------------------------------------------------------------


def prepare_grouped_moe_dispatch(
    flat_idx: "torch.Tensor",
    flat_w: "torch.Tensor",
    num_experts: int,
) -> tuple["torch.Tensor", "torch.Tensor", "torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    """Flatten ``(N, K)`` routing into ``M = N*K`` assignments sorted by expert id.

    Returns ``(sorted_token_ids, sorted_expert_ids, sorted_weights, counts, offs)``:

    - ``sorted_token_ids`` (M,) int64: source token row of every assignment
    - ``sorted_expert_ids`` (M,) int64: expert id, non-decreasing (stable sort)
    - ``sorted_weights`` (M,): combine weight of every assignment
    - ``counts`` (E,) int64: assignments per expert (zero for unused experts)
    - ``offs`` (E,) int32: inclusive cumulative offsets (``cumsum(counts)``), the
      group-end layout consumed by ``F.grouped_mm``
    """
    require_torch()
    if flat_idx.dim() != 2 or flat_idx.shape != flat_w.shape:
        raise ValueError(
            f"flat_idx and flat_w must both be (N, K); got {tuple(flat_idx.shape)} and "
            f"{tuple(flat_w.shape)}"
        )
    n_tokens, top_k = flat_idx.shape
    device = flat_idx.device
    token_ids = torch.arange(n_tokens, device=device, dtype=torch.long).repeat_interleave(top_k)
    expert_ids = flat_idx.reshape(-1).to(torch.long)
    weights = flat_w.reshape(-1)
    order = torch.sort(expert_ids, stable=True).indices
    sorted_token_ids = token_ids.index_select(0, order)
    sorted_expert_ids = expert_ids.index_select(0, order)
    sorted_weights = weights.index_select(0, order)
    counts = torch.bincount(expert_ids, minlength=int(num_experts)).to(torch.long)
    offs = torch.cumsum(counts, dim=0).to(torch.int32)
    return sorted_token_ids, sorted_expert_ids, sorted_weights, counts, offs


# ---------------------------------------------------------------------------
# 2. PyTorch Neural Modules (Mistral-Large-4 ssmax + Nemotron-3-Ultra Latent MoE
#    + Full CERE-ARCH-0009 Stack)
# ---------------------------------------------------------------------------

if TORCH_AVAILABLE:

    class RMSNorm(nn.Module):
        """Root Mean Square Layer Normalization."""

        def __init__(self, dim: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.eps = float(eps)
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            orig_dtype = x.dtype
            xf = x.float()
            inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (xf * inv_rms).to(orig_dtype) * self.weight


    class BPEEngramModule(nn.Module):
        """CERE-ARCH-0006/0009 BPE Engram hashed causal bigram lookup with gated residual."""

        def __init__(
            self,
            d_model: int,
            num_buckets: int = 4096,
            engram_dim: int = 128,
            dropout: float = 0.05,
        ) -> None:
            super().__init__()
            self.num_buckets = int(num_buckets)
            self.table = nn.Embedding(self.num_buckets, engram_dim)
            nn.init.normal_(self.table.weight, mean=0.0, std=0.02)
            self.proj = nn.Linear(engram_dim, d_model, bias=False)
            self.gate = nn.Linear(d_model, d_model, bias=True)
            self.norm = RMSNorm(d_model)
            self.drop = nn.Dropout(dropout)

        def forward(self, x: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
            prev_ids = torch.zeros_like(token_ids)
            if token_ids.size(1) > 1:
                prev_ids[:, 1:] = token_ids[:, :-1]
            hashed = torch.remainder(prev_ids * 1000003 + token_ids * 9176 + 17, self.num_buckets)
            mem = self.proj(self.table(hashed))
            g = torch.sigmoid(self.gate(self.norm(x)))
            return x + self.drop(g * mem)


    class HyperConnectionsHead(nn.Module):
        """Multi-stream residual width mixing (``hc_head_{base, fn, scale}``)."""

        def __init__(self, d_model: int, num_streams: int = 4, scale_init: float = 0.05) -> None:
            super().__init__()
            if num_streams < 1:
                raise ValueError(f"num_streams must be >= 1, got {num_streams}")
            self.d_model = int(d_model)
            self.num_streams = int(num_streams)
            self.norm = RMSNorm(d_model)

            base_mix = torch.eye(num_streams, dtype=torch.float32)
            base_read = torch.full((num_streams,), 1.0 / num_streams, dtype=torch.float32)
            base_write = torch.ones((num_streams,), dtype=torch.float32)
            self.hc_head_base = nn.Parameter(
                torch.cat([base_mix.reshape(-1), base_read, base_write], dim=0)
            )
            self.hc_head_fn = nn.Linear(
                d_model, num_streams * num_streams + 2 * num_streams, bias=False
            )
            nn.init.zeros_(self.hc_head_fn.weight)
            self.hc_head_scale = nn.Parameter(torch.full((3,), float(scale_init), dtype=torch.float32))

        def expand_streams(self, x: torch.Tensor) -> torch.Tensor:
            return x.unsqueeze(2).expand(-1, -1, self.num_streams, -1).clone()

        def collapse_streams(self, streams: torch.Tensor) -> torch.Tensor:
            return streams.mean(dim=2)

        def _compute_coeffs(
            self, streams: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            s = self.num_streams
            summary = self.norm(streams.mean(dim=2))
            dyn = torch.tanh(self.hc_head_fn(summary))
            s2 = s * s
            base_mix = self.hc_head_base[:s2].view(1, 1, s, s)
            base_read = self.hc_head_base[s2 : s2 + s].view(1, 1, s)
            base_write = self.hc_head_base[s2 + s :].view(1, 1, s)
            dyn_mix = dyn[..., :s2].view(*streams.shape[:2], s, s)
            dyn_read = dyn[..., s2 : s2 + s]
            dyn_write = dyn[..., s2 + s :]
            # Compute coefficients in fp32 (fp32 params meet bf16 Linear outputs under
            # autocast), then hand them back in the stream dtype so the einsums never
            # see mixed dtypes.
            scale = self.hc_head_scale.float()
            dyn_mix = dyn_mix.float()
            dyn_read = dyn_read.float()
            dyn_write = dyn_write.float()
            mix_mat = base_mix.float() + scale[0] * dyn_mix
            read_w = base_read.float() + scale[1] * dyn_read
            write_w = base_write.float() + scale[2] * dyn_write
            cdt = streams.dtype
            return mix_mat.to(cdt), read_w.to(cdt), write_w.to(cdt)

        def forward(
            self,
            streams: torch.Tensor,
            sublayer_fn: Callable[[torch.Tensor], torch.Tensor],
        ) -> torch.Tensor:
            mix_mat, read_w, write_w = self._compute_coeffs(streams)
            sublayer_in = torch.einsum("bts,btsd->btd", read_w, streams)
            sublayer_out = sublayer_fn(sublayer_in)
            mixed = torch.einsum("btij,btjd->btid", mix_mat, streams)
            scattered = write_w.unsqueeze(-1) * sublayer_out.unsqueeze(2)
            return mixed + scattered


    def _apply_rope(
        q: torch.Tensor,
        k: torch.Tensor,
        rope_theta: float = 100000.0,
        ntk_scale: float = 1.0,
        position_offset: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply Rotary Position Embeddings with optional NTK base scaling."""
        seq_len = q.size(2)
        head_dim = q.size(3)
        half = head_dim // 2
        if half == 0:
            return q, k
        scaled_theta = rope_theta * max(float(ntk_scale), 1.0)
        inv_freq = 1.0 / (
            scaled_theta ** (torch.arange(0, half, device=q.device, dtype=torch.float32) / half)
        )
        positions = torch.arange(
            position_offset, position_offset + seq_len, device=q.device, dtype=torch.float32
        )
        freqs = torch.outer(positions, inv_freq)
        cos = freqs.cos().unsqueeze(0).unsqueeze(0).to(dtype=q.dtype)
        sin = freqs.sin().unsqueeze(0).unsqueeze(0).to(dtype=q.dtype)

        def _rot(x: torch.Tensor) -> torch.Tensor:
            x1 = x[..., :half]
            x2 = x[..., half : 2 * half]
            rotated = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
            if 2 * half < head_dim:
                rotated = torch.cat([rotated, x[..., 2 * half :]], dim=-1)
            return rotated

        return _rot(q), _rot(k)


    class ScalableSoftmaxScaling(nn.Module):
        """Mistral-Large-4 ``ssmax_scaling`` module with learned ``s`` and ``b`` parameters.

        Computes the per-head position-dependent logit multiplier:
            ``scale(h, pos) = s[h] * log(pos + 1) + b[h]``
        where ``pos`` is the 0-indexed token position (so ``pos + 1 >= 1``,
        ``log(pos + 1) >= 0``). Exposes canonical ``ssmax_scaling.s`` and
        ``ssmax_scaling.b`` parameters in ``state_dict()``.
        """

        def __init__(
            self,
            num_heads: int,
            s_init: float = 0.35,
            b_init: float = 1.0,
        ) -> None:
            super().__init__()
            self.num_heads = int(num_heads)
            self.s = nn.Parameter(torch.full((self.num_heads,), float(s_init), dtype=torch.float32))
            self.b = nn.Parameter(torch.full((self.num_heads,), float(b_init), dtype=torch.float32))

        def compute_scale(
            self,
            seq_len: int,
            device: torch.device,
            dtype: torch.dtype,
            position_offset: int = 0,
        ) -> torch.Tensor:
            """Return tensor of shape ``(1, num_heads, seq_len, 1)``."""
            pos = torch.arange(
                position_offset,
                position_offset + seq_len,
                device=device,
                dtype=torch.float32,
            )
            log_pos = torch.log(pos + 1.0)  # (T,)
            # (H, 1) * (1, T) + (H, 1) -> (1, H, T, 1)
            scale = self.s.unsqueeze(-1) * log_pos.unsqueeze(0) + self.b.unsqueeze(-1)
            return scale.unsqueeze(0).unsqueeze(-1).to(dtype=dtype)

        def forward(
            self,
            q: torch.Tensor,
            position_offset: int = 0,
        ) -> torch.Tensor:
            """Scale query tensor ``(B, H, T, D_h)`` before dot-product attention.

            Because ``(scale * q) @ k^T == scale * (q @ k^T)``, scaling ``q``
            by ``s * log(pos + 1) + b`` is algebraically identical to scaling
            the attention logits by ``s * log(pos + 1) + b`` and works with
            both explicit softmax and Flash/SDPA kernels!
            """
            scale = self.compute_scale(
                seq_len=q.size(2),
                device=q.device,
                dtype=q.dtype,
                position_offset=position_offset,
            )
            return q * scale


    class ScalableSoftmaxAttention(nn.Module):
        """Mistral-Large-4 Scalable-Softmax GQA Attention with QK-RMSNorm & RoPE."""

        def __init__(
            self,
            d_model: int,
            num_heads: int,
            num_kv_heads: int,
            qk_rmsnorm: bool = True,
            use_ssmax_scaling: bool = True,
            ssmax_s_init: float = 0.35,
            ssmax_b_init: float = 1.0,
            rope_theta: float = 500000.0,
            rope_ntk_scale: float = 1.0,
        ) -> None:
            super().__init__()
            if d_model % num_heads != 0:
                raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
            if num_heads % num_kv_heads != 0:
                raise ValueError(
                    f"num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads})"
                )
            self.d_model = int(d_model)
            self.num_heads = int(num_heads)
            self.num_kv_heads = int(num_kv_heads)
            self.head_dim = self.d_model // self.num_heads
            self.kv_dim = self.num_kv_heads * self.head_dim
            self.rope_theta = float(rope_theta)
            self.rope_ntk_scale = float(rope_ntk_scale)
            self.use_ssmax_scaling = bool(use_ssmax_scaling)

            self.norm = RMSNorm(d_model)
            self.q_proj = nn.Linear(d_model, d_model, bias=False)
            self.k_proj = nn.Linear(d_model, self.kv_dim, bias=False)
            self.v_proj = nn.Linear(d_model, self.kv_dim, bias=False)
            self.o_proj = nn.Linear(d_model, d_model, bias=False)

            self.q_norm = RMSNorm(self.head_dim) if qk_rmsnorm else nn.Identity()
            self.k_norm = RMSNorm(self.head_dim) if qk_rmsnorm else nn.Identity()

            # Canonical Mistral-Large-4 parameter hierarchy: ssmax_scaling.{s, b}
            self.ssmax_scaling = (
                ScalableSoftmaxScaling(
                    num_heads=num_heads,
                    s_init=ssmax_s_init,
                    b_init=ssmax_b_init,
                )
                if self.use_ssmax_scaling
                else None
            )

        def project_qkv(
            self,
            x: torch.Tensor,
            position_offset: int = 0,
            apply_ssmax: bool = True,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            bsz, seq_len, _ = x.shape
            h = self.norm(x)
            q = self.q_proj(h).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(h).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(h).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

            q = self.q_norm(q)
            k = self.k_norm(k)
            q, k = _apply_rope(
                q,
                k,
                rope_theta=self.rope_theta,
                ntk_scale=self.rope_ntk_scale,
                position_offset=position_offset,
            )

            if apply_ssmax and self.ssmax_scaling is not None:
                q = self.ssmax_scaling(q, position_offset=position_offset)

            if self.num_kv_heads != self.num_heads:
                rep = self.num_heads // self.num_kv_heads
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
            return q, k, v

        def forward(
            self,
            x: torch.Tensor,
            position_offset: int = 0,
            return_attention_weights: bool = False,
        ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
            bsz, seq_len, _ = x.shape
            q, k, v = self.project_qkv(x, position_offset=position_offset, apply_ssmax=True)

            if not return_attention_weights:
                attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
                return self.o_proj(attn_out)

            scale = 1.0 / math.sqrt(self.head_dim)
            logits = torch.matmul(q, k.transpose(-2, -1)) * scale
            causal_mask = torch.triu(
                torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1
            )
            logits = logits.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
            weights = F.softmax(logits.float(), dim=-1).to(dtype=q.dtype)
            attn_out = torch.matmul(weights, v)
            attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
            return self.o_proj(attn_out), weights


    class KimiKDASSMBlock(nn.Module):
        """Gated Kimi Delta Attention / SSM linear-time recurrent mixer with QK-RMSNorm."""

        def __init__(self, d_model: int, num_heads: int, qk_rmsnorm: bool = True) -> None:
            super().__init__()
            self.d_model = int(d_model)
            self.num_heads = int(num_heads)
            self.head_dim = self.d_model // self.num_heads
            self.norm = RMSNorm(d_model)
            self.q_proj = nn.Linear(d_model, d_model, bias=False)
            self.k_proj = nn.Linear(d_model, d_model, bias=False)
            self.v_proj = nn.Linear(d_model, d_model, bias=False)
            self.decay_proj = nn.Linear(d_model, num_heads, bias=True)
            self.beta_proj = nn.Linear(d_model, num_heads, bias=True)
            self.o_proj = nn.Linear(d_model, d_model, bias=False)
            self.q_norm = RMSNorm(self.head_dim) if qk_rmsnorm else nn.Identity()
            self.k_norm = RMSNorm(self.head_dim) if qk_rmsnorm else nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            bsz, seq_len, _ = x.shape
            h = self.norm(x)
            q = self.q_norm(self.q_proj(h).view(bsz, seq_len, self.num_heads, self.head_dim))
            k = self.k_norm(self.k_proj(h).view(bsz, seq_len, self.num_heads, self.head_dim))
            v = self.v_proj(h).view(bsz, seq_len, self.num_heads, self.head_dim)

            q = F.normalize(q, p=2, dim=-1)
            k = F.normalize(k, p=2, dim=-1)
            decay = torch.sigmoid(self.decay_proj(h))
            beta = torch.sigmoid(self.beta_proj(h))
            # Unify dtypes (RMSNorm weights are fp32, Linear outputs are bf16 under
            # autocast) so the recurrence state / einsums never mix dtypes.
            cdt = x.dtype
            q = q.to(cdt)
            k = k.to(cdt)
            v = v.to(cdt)
            decay = decay.to(cdt)
            beta = beta.to(cdt)

            if seq_len <= 128:
                state = torch.zeros(
                    bsz, self.num_heads, self.head_dim, self.head_dim, device=x.device, dtype=x.dtype
                )
                outs: list[torch.Tensor] = []
                for t in range(seq_len):
                    kt = k[:, t]
                    vt = v[:, t]
                    qt = q[:, t]
                    dt_val = decay[:, t].unsqueeze(-1).unsqueeze(-1)
                    bt_val = beta[:, t].unsqueeze(-1)
                    pred_v = torch.einsum("bhij,bhj->bhi", state, kt)
                    delta = bt_val * (vt - pred_v)
                    state = dt_val * state + torch.einsum("bhi,bhj->bhij", delta, kt)
                    outs.append(torch.einsum("bhij,bhj->bhi", state, qt))
                out = torch.stack(outs, dim=1).reshape(bsz, seq_len, self.d_model)
            else:
                # Chunked linear recurrence for fast long-context sweeps
                chunk_size = 64
                q_p = F.elu(q) + 1.0
                k_p = F.elu(k) + 1.0
                weighted_v = v * beta.unsqueeze(-1)
                state = torch.zeros(
                    bsz, self.num_heads, self.head_dim, self.head_dim, device=x.device, dtype=x.dtype
                )
                chunks: list[torch.Tensor] = []
                for start in range(0, seq_len, chunk_size):
                    end = min(start + chunk_size, seq_len)
                    c_len = end - start
                    qc = q_p[:, start:end]
                    kc = k_p[:, start:end]
                    vc = weighted_v[:, start:end]
                    dc = decay[:, start:end].mean(dim=1).unsqueeze(-1).unsqueeze(-1)
                    scores = torch.einsum("bthd,bshd->bhts", qc, kc)
                    causal = torch.tril(torch.ones(c_len, c_len, device=x.device, dtype=x.dtype))
                    intra = torch.einsum("bhts,bshd->bthd", scores * causal.unsqueeze(0).unsqueeze(0), vc)
                    inter = torch.einsum("bhij,bthj->bthi", state, qc)
                    chunks.append((intra + inter) / math.sqrt(self.head_dim))
                    state = dc * state + torch.einsum("bthi,bthj->bhij", vc, kc) / float(c_len)
                out = torch.cat(chunks, dim=1).reshape(bsz, seq_len, self.d_model)
            return self.o_proj(out)


    class SwiGLUExpert(nn.Module):
        """Compact SwiGLU expert MLP."""

        def __init__(self, in_dim: int, hidden_dim: int) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(in_dim, hidden_dim, bias=False)
            self.up_proj = nn.Linear(in_dim, hidden_dim, bias=False)
            self.down_proj = nn.Linear(hidden_dim, in_dim, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


    class LatentMoEBlock(nn.Module):
        """Nemotron-3-Ultra / Kimi-K3.1-Pro Latent MoE Block.

        Canonical components:
          - ``fc1_latent_proj``: shared projection ``d_model -> d_latent``
          - ``experts``: ``E`` routed SwiGLU experts operating in ``d_latent``
          - ``gate`` + ``e_score_correction_bias``: aux-loss-free top-k router
          - ``fc2_latent_proj``: shared projection ``d_latent -> d_model``
          - ``shared_expert``: always-active dense expert in ``d_model``
        """

        def __init__(
            self,
            d_model: int,
            d_latent: int,
            num_experts: int = 16,
            top_k: int = 2,
            expert_latent_hidden_dim: int | None = None,
            shared_expert_hidden_dim: int | None = None,
            aux_free_bias_gamma: float = 0.005,
            use_fused_moe: bool = True,
        ) -> None:
            super().__init__()
            if num_experts < 1:
                raise ValueError(f"num_experts must be >= 1, got {num_experts}")
            if not (1 <= top_k <= num_experts):
                raise ValueError(f"top_k ({top_k}) must satisfy 1 <= top_k <= num_experts ({num_experts})")

            self.d_model = int(d_model)
            self.d_latent = int(d_latent)
            self.num_experts = int(num_experts)
            self.top_k = int(top_k)
            self.aux_free_bias_gamma = float(aux_free_bias_gamma)
            self.use_fused_moe = bool(use_fused_moe)

            el_hidden = int(expert_latent_hidden_dim if expert_latent_hidden_dim is not None else d_latent * 2)
            self.expert_latent_hidden_dim = el_hidden
            sh_hidden = int(shared_expert_hidden_dim if shared_expert_hidden_dim is not None else d_model)

            # Canonical Nemotron-3-Ultra Latent MoE tensor names
            self.fc1_latent_proj = nn.Linear(d_model, d_latent, bias=False)
            self.fc2_latent_proj = nn.Linear(d_latent, d_model, bias=False)
            self.gate = nn.Linear(d_model, num_experts, bias=False)
            # Aux-loss-free dynamic load-balancing bias (updated via sign of load error)
            self.register_buffer(
                "e_score_correction_bias",
                torch.zeros(num_experts, dtype=torch.float32),
                persistent=True,
            )
            self.experts = nn.ModuleList(
                [SwiGLUExpert(d_latent, el_hidden) for _ in range(num_experts)]
            )
            self.shared_expert = SwiGLUExpert(d_model, sh_hidden)

        @property
        def compression_ratio(self) -> float:
            return float(self.d_latent) / max(float(self.d_model), 1.0)

        def _pack_expert_weights(self, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
            """Pack canonical per-expert weights into contiguous 3D tensors.

            Returns ``(w_gate_up, w_down)`` with shapes ``[E, 2*H, d_latent]`` (gate rows
            first, then up rows) and ``[E, d_latent, H]``. Packing is a differentiable
            ``stack``/``cat`` of the live ``self.experts[e].*_proj.weight`` parameters, so
            gradients flow back to the canonical parameters and checkpoints are unchanged.
            """
            w_gate_up = torch.stack(
                [torch.cat([e.gate_proj.weight, e.up_proj.weight], dim=0) for e in self.experts],
                dim=0,
            )
            w_down = torch.stack([e.down_proj.weight for e in self.experts], dim=0)
            return w_gate_up.to(dtype=dtype).contiguous(), w_down.to(dtype=dtype).contiguous()

        def _grouped_mm_eligible(self, sorted_x: torch.Tensor) -> bool:
            """Blackwell/CUDA fast-path gate for ``F.grouped_mm`` (BF16, 16B-aligned dims)."""
            return bool(
                hasattr(F, "grouped_mm")
                and sorted_x.is_cuda
                and sorted_x.dtype == torch.bfloat16
                and sorted_x.size(0) > 0
                and self.d_latent % 8 == 0
                and self.expert_latent_hidden_dim % 8 == 0
            )

        def _experts_grouped_mm(
            self,
            sorted_x: torch.Tensor,
            offs: torch.Tensor,
            w_gate_up: torch.Tensor,
            w_down: torch.Tensor,
        ) -> torch.Tensor:
            gate_up = F.grouped_mm(sorted_x, w_gate_up.transpose(-2, -1), offs=offs)
            gate_act, up_act = gate_up.chunk(2, dim=-1)
            hidden_act = (F.silu(gate_act) * up_act).contiguous()
            return F.grouped_mm(hidden_act, w_down.transpose(-2, -1), offs=offs)

        def _experts_vectorized(
            self,
            sorted_x: torch.Tensor,
            sorted_expert_ids: torch.Tensor,
            counts: torch.Tensor,
            offs: torch.Tensor,
            w_gate_up: torch.Tensor,
            w_down: torch.Tensor,
        ) -> torch.Tensor:
            """Vectorized expert MLPs over expert-sorted rows (batched bmm or tight slices)."""
            num_rows = sorted_x.size(0)
            n_exp = self.num_experts
            counts_list = counts.tolist()
            max_c = max(counts_list)
            hdim = self.expert_latent_hidden_dim
            # Padded batched path when padding waste is bounded; tight per-slice otherwise.
            if n_exp * max_c <= 2 * num_rows:
                starts = offs.to(torch.long) - counts
                rank = torch.arange(num_rows, device=sorted_x.device) - starts[sorted_expert_ids]
                padded = sorted_x.new_zeros(n_exp, max_c, sorted_x.size(-1))
                padded = padded.index_put((sorted_expert_ids, rank), sorted_x)
                gate_up = torch.bmm(padded, w_gate_up.transpose(-2, -1))
                gate_act, up_act = gate_up[..., :hdim], gate_up[..., hdim:]
                hidden_act = F.silu(gate_act) * up_act
                y_pad = torch.bmm(hidden_act, w_down.transpose(-2, -1))
                return y_pad[sorted_expert_ids, rank]
            pieces: list[torch.Tensor] = []
            start = 0
            for eid, cnt in enumerate(counts_list):
                if cnt == 0:
                    continue
                xs = sorted_x[start : start + cnt]
                gu = F.linear(xs, w_gate_up[eid])
                act = F.silu(gu[..., :hdim]) * gu[..., hdim:]
                pieces.append(F.linear(act, w_down[eid]))
                start += cnt
            return torch.cat(pieces, dim=0)

        def _fused_expert_dispatch(
            self,
            flat_latent: torch.Tensor,
            flat_idx: torch.Tensor,
            flat_w: torch.Tensor,
            latent_out: torch.Tensor,
        ) -> torch.Tensor:
            """Grouped expert dispatch; accumulates into ``latent_out`` and returns counts."""
            sorted_token_ids, sorted_expert_ids, sorted_weights, counts, offs = (
                prepare_grouped_moe_dispatch(flat_idx, flat_w, self.num_experts)
            )
            expert_counts = counts.to(dtype=torch.float32)
            if sorted_token_ids.numel() == 0:
                return expert_counts
            sorted_x = flat_latent.index_select(0, sorted_token_ids).contiguous()
            w_gate_up, w_down = self._pack_expert_weights(sorted_x.dtype)

            sorted_y: torch.Tensor | None = None
            if self._grouped_mm_eligible(sorted_x):
                try:
                    sorted_y = self._experts_grouped_mm(sorted_x, offs, w_gate_up, w_down)
                except (RuntimeError, NotImplementedError):
                    sorted_y = None  # graceful fallback to the vectorized path
            if sorted_y is None:
                sorted_y = self._experts_vectorized(
                    sorted_x, sorted_expert_ids, counts, offs, w_gate_up, w_down
                )
            contrib = (sorted_y * sorted_weights.unsqueeze(-1)).to(dtype=latent_out.dtype)
            latent_out.index_add_(0, sorted_token_ids, contrib)
            return expert_counts

        @torch.no_grad()
        def update_e_score_correction_bias(
            self,
            expert_loads: torch.Tensor,
            gamma: float | None = None,
        ) -> torch.Tensor:
            """Update aux-loss-free ``e_score_correction_bias`` from observed expert loads.

            Increases bias for under-loaded experts and decreases bias for
            over-loaded experts using ``bias += gamma * sign(target - load)``.
            """
            step_gamma = float(self.aux_free_bias_gamma if gamma is None else gamma)
            loads = expert_loads.to(device=self.e_score_correction_bias.device, dtype=torch.float32)
            mean_load = loads.mean()
            error = mean_load - loads
            self.e_score_correction_bias.add_(step_gamma * torch.sign(error))
            # Center bias to zero mean to prevent unbounded drift
            self.e_score_correction_bias.sub_(self.e_score_correction_bias.mean())
            return self.e_score_correction_bias

        def forward(
            self,
            x: torch.Tensor,
            static_expert_bias: torch.Tensor | None = None,
            update_bias: bool = False,
            return_router_stats: bool = False,
        ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
            bsz, seq_len, dim = x.shape
            router_logits = self.gate(x)  # (B, T, E)
            if static_expert_bias is not None:
                router_logits = router_logits + static_expert_bias.to(dtype=router_logits.dtype)

            # Aux-loss-free routing: selection uses sigmoid(logits) + e_score_correction_bias;
            # combining weights use unbiased sigmoid(logits) normalized over top-k.
            raw_scores = torch.sigmoid(router_logits)
            selection_scores = raw_scores + self.e_score_correction_bias.to(dtype=raw_scores.dtype)
            _, topk_idx = torch.topk(selection_scores, k=self.top_k, dim=-1)
            topk_weights = torch.gather(raw_scores, dim=-1, index=topk_idx)
            topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-9)

            # Shared latent down-projection before expert dispatch
            latent_in = self.fc1_latent_proj(x)  # (B, T, d_latent)
            flat_latent = latent_in.reshape(-1, self.d_latent)
            flat_idx = topk_idx.reshape(-1, self.top_k)
            flat_w = topk_weights.reshape(-1, self.top_k)

            latent_out = torch.zeros_like(flat_latent)
            if self.use_fused_moe:
                expert_counts = self._fused_expert_dispatch(
                    flat_latent, flat_idx, flat_w, latent_out
                )
            else:
                expert_counts = torch.zeros(self.num_experts, device=x.device, dtype=torch.float32)
                for eid in range(self.num_experts):
                    mask = flat_idx == eid
                    if not bool(mask.any()):
                        continue
                    token_pos, slot_pos = torch.nonzero(mask, as_tuple=True)
                    expert_counts[eid] = float(token_pos.numel())
                    y_e = self.experts[eid](flat_latent[token_pos])
                    w_e = flat_w[token_pos, slot_pos].unsqueeze(-1)
                    # Router weights may be fp32 while expert outputs are bf16 (autocast):
                    # index_add_ requires matching dtypes.
                    latent_out.index_add_(0, token_pos, (y_e * w_e).to(dtype=latent_out.dtype))

            routed_out = self.fc2_latent_proj(latent_out.reshape(bsz, seq_len, self.d_latent))
            shared_out = self.shared_expert(x)
            combined = routed_out + shared_out

            if update_bias:
                self.update_e_score_correction_bias(expert_counts)

            if not return_router_stats:
                return combined

            total_disp = max(float(expert_counts.sum().item()), 1.0)
            load_frac = expert_counts / total_disp
            load_std = float(load_frac.std(unbiased=False).item())
            load_mean = float(load_frac.mean().item())
            load_cv = load_std / max(load_mean, 1e-9)
            probs = F.softmax(router_logits.float(), dim=-1)
            stats = {
                "expert_counts": [int(v) for v in expert_counts.detach().cpu().tolist()],
                "expert_load_fractions": [round(float(v), 6) for v in load_frac.detach().cpu().tolist()],
                "load_cv": round(load_cv, 6),
                "bias_norm": round(float(self.e_score_correction_bias.norm().item()), 6),
                "compression_ratio": round(self.compression_ratio, 6),
                "router_probs": probs,
            }
            return combined, stats


    class CereArchV3Block(nn.Module):
        """Single ``CERE-ARCH-0009`` transformer block.

        Integrates:
          - KDA/SSM or Scalable-Softmax Full Attention (both with QK-RMSNorm)
          - Optional BPE Engram module
          - Optional ``layers.{0,1,2}.tid2eid`` static token-to-expert routing bias buffer
          - Nemotron-3-Ultra ``LatentMoEBlock`` (or dense SwiGLU fallback)
          - ``hc_head`` multi-stream hyper-connections residual mixing
        """

        def __init__(self, cfg: CereArchV3Config, layer_idx: int, attn_type: str) -> None:
            super().__init__()
            self.layer_idx = int(layer_idx)
            self.attn_type = str(attn_type)
            self.use_hc = bool(cfg.use_hyper_connections)
            self.tid2eid_bias_strength = float(cfg.tid2eid_bias_strength)
            self.num_experts = int(cfg.num_experts)
            self.vocab_size = int(cfg.vocab_size)

            if attn_type == "kda_ssm":
                self.attn: nn.Module = KimiKDASSMBlock(
                    d_model=cfg.d_model,
                    num_heads=cfg.num_heads,
                    qk_rmsnorm=cfg.qk_rmsnorm,
                )
            else:
                self.attn = ScalableSoftmaxAttention(
                    d_model=cfg.d_model,
                    num_heads=cfg.num_heads,
                    num_kv_heads=cfg.num_kv_heads,
                    qk_rmsnorm=cfg.qk_rmsnorm,
                    use_ssmax_scaling=cfg.use_ssmax_scaling,
                    ssmax_s_init=cfg.ssmax_s_init,
                    ssmax_b_init=cfg.ssmax_b_init,
                    rope_theta=cfg.rope_theta,
                    rope_ntk_scale=cfg.rope_ntk_scale,
                )

            self.engram = (
                BPEEngramModule(
                    d_model=cfg.d_model,
                    num_buckets=cfg.engram_buckets,
                    engram_dim=cfg.engram_dim,
                    dropout=cfg.engram_dropout,
                )
                if layer_idx in cfg.engram_layers
                else None
            )

            # Canonical early-layer static routing table: layers.{0,1,2}.tid2eid
            if layer_idx in cfg.tid2eid_layers and cfg.use_latent_moe:
                tids = torch.arange(cfg.vocab_size, dtype=torch.long)
                table = torch.remainder(tids * 2654435761 + layer_idx * 97, cfg.num_experts)
                self.register_buffer("tid2eid", table, persistent=True)
            else:
                self.tid2eid = None

            self.ffn_norm = RMSNorm(cfg.d_model)
            self.use_latent_moe = bool(cfg.use_latent_moe)
            if self.use_latent_moe:
                self.ffn: nn.Module = LatentMoEBlock(
                    d_model=cfg.d_model,
                    d_latent=cfg.d_latent,
                    num_experts=cfg.num_experts,
                    top_k=cfg.top_k_experts,
                    expert_latent_hidden_dim=cfg.expert_latent_hidden_dim,
                    shared_expert_hidden_dim=cfg.shared_expert_hidden_dim,
                    aux_free_bias_gamma=cfg.aux_free_bias_gamma,
                    use_fused_moe=cfg.use_fused_moe,
                )
            else:
                self.ffn = SwiGLUExpert(cfg.d_model, cfg.ffn_hidden_dim)

            if self.use_hc:
                self.hc_head_attn = HyperConnectionsHead(
                    cfg.d_model, num_streams=cfg.hc_num_streams, scale_init=cfg.hc_scale_init
                )
                self.hc_head_ffn = HyperConnectionsHead(
                    cfg.d_model, num_streams=cfg.hc_num_streams, scale_init=cfg.hc_scale_init
                )
            else:
                self.hc_head_attn = None
                self.hc_head_ffn = None

        def _compute_static_expert_bias(
            self, token_ids: torch.Tensor, dtype: torch.dtype
        ) -> torch.Tensor | None:
            if self.tid2eid is None:
                return None
            clamped = torch.clamp(token_ids, min=0, max=self.vocab_size - 1)
            eids = self.tid2eid[clamped]
            one_hot = F.one_hot(eids, num_classes=self.num_experts).to(dtype=dtype)
            return self.tid2eid_bias_strength * one_hot

        def forward(
            self,
            state: torch.Tensor,
            token_ids: torch.Tensor,
            update_moe_bias: bool = False,
            return_router_stats: bool = False,
        ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any] | None]:
            captured_stats: dict[str, Any] | None = None

            def _attn_fn(inp: torch.Tensor) -> torch.Tensor:
                y = self.attn(inp)
                if self.engram is not None:
                    y = self.engram(y, token_ids)
                return y

            def _ffn_fn(inp: torch.Tensor) -> torch.Tensor:
                nonlocal captured_stats
                normed = self.ffn_norm(inp)
                if self.use_latent_moe:
                    static_bias = self._compute_static_expert_bias(token_ids, normed.dtype)
                    res = self.ffn(
                        normed,
                        static_expert_bias=static_bias,
                        update_bias=update_moe_bias,
                        return_router_stats=return_router_stats,
                    )
                    if return_router_stats:
                        y, captured_stats = res
                        return y
                    return res
                return self.ffn(normed)

            if self.use_hc and self.hc_head_attn is not None and self.hc_head_ffn is not None:
                state = self.hc_head_attn(state, _attn_fn)
                state = self.hc_head_ffn(state, _ffn_fn)
            else:
                state = state + _attn_fn(state)
                state = state + _ffn_fn(state)

            if return_router_stats:
                return state, captured_stats
            return state


    class CereArchV3Model(nn.Module):
        """Full ``CERE-ARCH-0009`` model:
        QK-RMSNorm + BPE Engram + 3:1/4:1 KDA/SSM + hc_head + layers.{0,1,2}.tid2eid
        + ssmax_scaling + Latent MoE.
        """

        def __init__(self, cfg: CereArchV3Config) -> None:
            super().__init__()
            self.cfg = cfg
            self.schedule = cfg.attention_schedule()
            self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
            nn.init.normal_(self.embed_tokens.weight, mean=0.0, std=0.02)

            self.layers = nn.ModuleList(
                [
                    CereArchV3Block(cfg, layer_idx=idx, attn_type=kind)
                    for idx, kind in enumerate(self.schedule)
                ]
            )
            self.final_norm = RMSNorm(cfg.d_model)
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
            if cfg.tie_word_embeddings:
                self.lm_head.weight = self.embed_tokens.weight

        def forward(
            self,
            input_ids: torch.Tensor,
            labels: torch.Tensor | None = None,
            update_moe_bias: bool = False,
            return_router_stats: bool = False,
        ) -> dict[str, Any]:
            x = self.embed_tokens(input_ids)
            if self.cfg.use_hyper_connections and len(self.layers) > 0:
                hc0 = self.layers[0].hc_head_attn
                state = hc0.expand_streams(x) if hc0 is not None else x
            else:
                state = x

            layer_router_stats: dict[int, dict[str, Any]] = {}
            router_probs_list: list[torch.Tensor] = []

            for layer in self.layers:
                if return_router_stats:
                    state, stats = layer(
                        state,
                        input_ids,
                        update_moe_bias=update_moe_bias,
                        return_router_stats=True,
                    )
                    if stats is not None:
                        router_probs_list.append(stats["router_probs"])
                        layer_router_stats[layer.layer_idx] = {
                            k: v for k, v in stats.items() if k != "router_probs"
                        }
                else:
                    state = layer(
                        state,
                        input_ids,
                        update_moe_bias=update_moe_bias,
                        return_router_stats=False,
                    )

            if self.cfg.use_hyper_connections and len(self.layers) > 0:
                hc_last = self.layers[-1].hc_head_ffn
                hidden = hc_last.collapse_streams(state) if hc_last is not None else state
            else:
                hidden = state

            hidden = self.final_norm(hidden)
            logits = self.lm_head(hidden)

            loss = None
            if labels is not None:
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                loss = F.cross_entropy(
                    shift_logits.view(-1, self.cfg.vocab_size),
                    shift_labels.view(-1),
                )

            out: dict[str, Any] = {
                "logits": logits,
                "loss": loss,
                "attention_schedule": list(self.schedule),
            }
            if return_router_stats:
                out["router_stats"] = layer_router_stats
                out["router_probs_per_layer"] = router_probs_list
            return out

else:  # pragma: no cover

    class ScalableSoftmaxAttention:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            require_torch()

    class LatentMoEBlock:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            require_torch()

    class CereArchV3Model:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            require_torch()


# ---------------------------------------------------------------------------
# 3. Long-Context Attention Entropy Retention Evaluator (512 -> 2048 -> 4096)
# ---------------------------------------------------------------------------


def _shannon_entropy_and_peak_numpy(logits: np.ndarray) -> tuple[float, float, float]:
    """Compute normalized Shannon entropy H/log(L), raw entropy, and peak weight."""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_l = np.exp(shifted)
    probs = exp_l / np.sum(exp_l, axis=-1, keepdims=True)
    eps = 1e-12
    raw_h = -np.sum(probs * np.log(np.clip(probs, eps, 1.0)), axis=-1)
    max_h = math.log(max(logits.shape[-1], 2))
    norm_h = float(np.mean(raw_h) / max_h)
    peak_p = float(np.mean(np.max(probs, axis=-1)))
    return norm_h, float(np.mean(raw_h)), peak_p


def evaluate_long_context_entropy_retention(
    attn_module: Any | None = None,
    seq_lengths: Sequence[int] = DEFAULT_ENTROPY_LENGTHS,
    num_heads: int = 4,
    head_dim: int = 16,
    ssmax_s: float = 0.55,
    ssmax_b: float = 1.0,
    probe_queries: int = 16,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate long-context attention entropy retention across ``512 -> 2048 -> 4096``.

    Compares Mistral-Large-4 Scalable-Softmax (``s * log(pos + 1) + b``) against
    vanilla unscaled Softmax (``s = 0, b = 1``) on matched needle-in-haystack
    query/key geometry. Works with an optional live ``ScalableSoftmaxAttention``
    PyTorch module (extracting its learned ``ssmax_scaling.{s, b}``) OR pure
    NumPy fallback when PyTorch is unavailable.
    """
    lengths = tuple(int(L) for L in seq_lengths)
    if not lengths or any(L < 2 for L in lengths):
        raise ValueError(f"seq_lengths must be non-empty integers >= 2, got {seq_lengths}")

    # Extract learned s, b if a live ScalableSoftmaxAttention (or CereArchV3Model) was supplied
    s_vec: np.ndarray
    b_vec: np.ndarray
    if TORCH_AVAILABLE and attn_module is not None:
        ssmax_mod = None
        if hasattr(attn_module, "ssmax_scaling") and attn_module.ssmax_scaling is not None:
            ssmax_mod = attn_module.ssmax_scaling
            num_heads = int(attn_module.num_heads)
            head_dim = int(attn_module.head_dim)
        elif hasattr(attn_module, "layers"):
            for layer in attn_module.layers:
                if hasattr(layer, "attn") and getattr(layer.attn, "ssmax_scaling", None) is not None:
                    ssmax_mod = layer.attn.ssmax_scaling
                    num_heads = int(layer.attn.num_heads)
                    head_dim = int(layer.attn.head_dim)
                    break
        if ssmax_mod is not None:
            s_vec = ssmax_mod.s.detach().cpu().float().numpy()
            b_vec = ssmax_mod.b.detach().cpu().float().numpy()
        else:
            s_vec = np.full((num_heads,), float(ssmax_s), dtype=np.float32)
            b_vec = np.full((num_heads,), float(ssmax_b), dtype=np.float32)
    else:
        s_vec = np.full((num_heads,), float(ssmax_s), dtype=np.float32)
        b_vec = np.full((num_heads,), float(ssmax_b), dtype=np.float32)

    rng = np.random.default_rng(seed)
    max_len = max(lengths)
    # Unit-norm random haystack keys + coherent needle keys per head
    keys_all = rng.standard_normal((num_heads, max_len, head_dim)).astype(np.float32)
    keys_all /= np.linalg.norm(keys_all, axis=-1, keepdims=True) + 1e-8

    per_length: list[dict[str, Any]] = []
    scale_inv_sqrt = 1.0 / math.sqrt(head_dim)

    for seq_len in lengths:
        # Evaluate the final `probe_queries` causal positions (where dilution is harshest)
        k_sub = keys_all[:, :seq_len, :]  # (H, L, D)
        q_positions = np.linspace(max(seq_len // 2, 1), seq_len - 1, num=min(probe_queries, seq_len), dtype=np.int64)
        # Construct queries aligned with an early needle key (position 7) + realistic noise
        needle_idx = min(7, seq_len - 1)
        needle_k = k_sub[:, needle_idx : needle_idx + 1, :]  # (H, 1, D)
        q_noise = rng.standard_normal((num_heads, len(q_positions), head_dim)).astype(np.float32)
        q_noise /= np.linalg.norm(q_noise, axis=-1, keepdims=True) + 1e-8
        queries = 0.85 * needle_k + 0.35 * q_noise
        queries /= np.linalg.norm(queries, axis=-1, keepdims=True) + 1e-8
        # Scale by sqrt(head_dim) so pre-softmax dot-product SNR mirrors trained QK-RMSNorm
        base_logits = np.einsum("hqd,hkd->hqk", queries, k_sub) * (scale_inv_sqrt * math.sqrt(head_dim) * 1.4)

        # Causal mask for each probed query position
        key_idx = np.arange(seq_len)[None, None, :]
        causal_invalid = key_idx > q_positions[None, :, None]

        vanilla_logits = np.where(causal_invalid, -1e9, base_logits)
        log_pos = np.log(q_positions.astype(np.float32) + 1.0)  # (Q,)
        ssmax_mult = s_vec[:, None, None] * log_pos[None, :, None] + b_vec[:, None, None]
        ssmax_logits = np.where(causal_invalid, -1e9, base_logits * ssmax_mult)

        v_norm_h, v_raw_h, v_peak = _shannon_entropy_and_peak_numpy(vanilla_logits)
        s_norm_h, s_raw_h, s_peak = _shannon_entropy_and_peak_numpy(ssmax_logits)

        # Needle retrieval attention mass at position `needle_idx`
        v_shift = vanilla_logits - np.max(vanilla_logits, axis=-1, keepdims=True)
        v_probs = np.exp(v_shift) / np.sum(np.exp(v_shift), axis=-1, keepdims=True)
        s_shift = ssmax_logits - np.max(ssmax_logits, axis=-1, keepdims=True)
        s_probs = np.exp(s_shift) / np.sum(np.exp(s_shift), axis=-1, keepdims=True)

        v_needle = float(np.mean(v_probs[:, :, needle_idx]))
        s_needle = float(np.mean(s_probs[:, :, needle_idx]))

        per_length.append(
            {
                "seq_len": int(seq_len),
                "vanilla_normalized_entropy": round(v_norm_h, 6),
                "ssmax_normalized_entropy": round(s_norm_h, 6),
                "entropy_reduction_delta": round(v_norm_h - s_norm_h, 6),
                "vanilla_raw_entropy_nats": round(v_raw_h, 6),
                "ssmax_raw_entropy_nats": round(s_raw_h, 6),
                "vanilla_peak_weight": round(v_peak, 6),
                "ssmax_peak_weight": round(s_peak, 6),
                "vanilla_needle_mass": round(v_needle, 6),
                "ssmax_needle_mass": round(s_needle, 6),
                "needle_retention_gain_x": round(s_needle / max(v_needle, 1e-9), 4),
            }
        )

    first, last = per_length[0], per_length[-1]
    ssmax_entropy_retention_ratio = last["ssmax_normalized_entropy"] / max(
        first["ssmax_normalized_entropy"], 1e-9
    )
    vanilla_entropy_retention_ratio = last["vanilla_normalized_entropy"] / max(
        first["vanilla_normalized_entropy"], 1e-9
    )
    ssmax_beats_vanilla_long_ctx = (
        last["ssmax_normalized_entropy"] < last["vanilla_normalized_entropy"]
        and last["ssmax_needle_mass"] > last["vanilla_needle_mass"]
    )

    return {
        "schema": SCHEMA_ENTROPY_RETENTION,
        "generated_at_et": format_et(),
        "seq_lengths": list(lengths),
        "ssmax_s_mean": round(float(np.mean(s_vec)), 6),
        "ssmax_b_mean": round(float(np.mean(b_vec)), 6),
        "per_length": per_length,
        "ssmax_entropy_drift_ratio": round(ssmax_entropy_retention_ratio, 6),
        "vanilla_entropy_drift_ratio": round(vanilla_entropy_retention_ratio, 6),
        "ssmax_beats_vanilla_at_max_len": bool(ssmax_beats_vanilla_long_ctx),
    }


# ---------------------------------------------------------------------------
# 4. Iso-FLOP / Iso-VRAM Fairness Normalizer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArchitectureComputeProfile:
    """Analytic per-token FLOPs and VRAM footprint for an architecture arm."""

    name: str
    total_params: int
    active_params: int
    flops_per_token_fwd: float
    flops_per_token_train: float
    weight_vram_gb: float
    kv_cache_vram_gb: float
    total_eval_vram_gb: float
    flop_ratio_to_target: float
    vram_ratio_to_target: float
    iso_flop_fair: bool
    iso_vram_fair: bool
    recommended_width_scale: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_arch_compute_footprint(
    cfg: CereArchV3Config,
    seq_len: int = 4096,
    batch_size: int = 1,
    dtype_bytes: int = 2,
) -> dict[str, float]:
    """Analytic forward/training FLOPs per token and VRAM footprint (weights + KV)."""
    counts = cfg.estimated_param_counts()
    active_non_embed = counts["active_params"] - counts["embed_params"]
    schedule = cfg.attention_schedule()
    n_full = schedule.count("full_attn_ssmax")
    n_kda = schedule.count("kda_ssm")
    h_dim = cfg.head_dim()

    # Standard 2*N_active matmul FLOPs + quadratic attention FLOPs on full_attn layers
    # + linear recurrent FLOPs on KDA/SSM layers
    matmul_flops = 2.0 * float(active_non_embed)
    full_attn_flops = float(n_full) * 4.0 * float(cfg.d_model) * float(seq_len)
    kda_ssm_flops = float(n_kda) * 6.0 * float(cfg.num_heads) * float(h_dim * h_dim)
    fwd_flops_per_token = matmul_flops + full_attn_flops + kda_ssm_flops
    train_flops_per_token = 3.0 * fwd_flops_per_token

    weight_bytes = float(counts["total_params"]) * float(dtype_bytes)
    # Only full-attention layers require O(seq_len) KV cache; KDA/SSM uses O(1) recurrent state!
    kv_bytes = (
        float(n_full) * 2.0 * float(batch_size) * float(seq_len) * float(cfg.num_kv_heads * h_dim) * float(dtype_bytes)
        + float(n_kda) * float(batch_size) * float(cfg.num_heads * h_dim * h_dim) * float(dtype_bytes)
    )
    gb = 1024.0 ** 3
    return {
        "total_params": float(counts["total_params"]),
        "active_params": float(counts["active_params"]),
        "flops_per_token_fwd": fwd_flops_per_token,
        "flops_per_token_train": train_flops_per_token,
        "weight_vram_gb": weight_bytes / gb,
        "kv_cache_vram_gb": kv_bytes / gb,
        "total_eval_vram_gb": (weight_bytes + kv_bytes) / gb,
    }


def normalize_iso_flop_vram(
    candidates: Mapping[str, CereArchV3Config],
    reference_name: str | None = None,
    seq_len: int = 4096,
    batch_size: int = 1,
    dtype_bytes: int = 2,
    tolerance: float = 0.05,
) -> dict[str, Any]:
    """Evaluate and normalize competing architectures under iso-FLOP & iso-VRAM fairness."""
    if not candidates:
        raise ValueError("candidates must be a non-empty mapping of name -> CereArchV3Config")
    ref_key = reference_name if reference_name in candidates else next(iter(candidates.keys()))
    raw_metrics = {
        name: estimate_arch_compute_footprint(cfg, seq_len=seq_len, batch_size=batch_size, dtype_bytes=dtype_bytes)
        for name, cfg in candidates.items()
    }
    target_flops = max(raw_metrics[ref_key]["flops_per_token_train"], 1.0)
    target_vram = max(raw_metrics[ref_key]["total_eval_vram_gb"], 1e-9)

    profiles: dict[str, dict[str, Any]] = {}
    all_fair = True
    for name, m in raw_metrics.items():
        flop_ratio = m["flops_per_token_train"] / target_flops
        vram_ratio = m["total_eval_vram_gb"] / target_vram
        iso_flop = abs(flop_ratio - 1.0) <= tolerance
        iso_vram = abs(vram_ratio - 1.0) <= tolerance
        if not (iso_flop and iso_vram):
            all_fair = False
        # Since FLOPs scale ~ quadratically with width d_model, sqrt(target / actual) aligns FLOPs
        width_scale = math.sqrt(1.0 / max(flop_ratio, 1e-9))
        prof = ArchitectureComputeProfile(
            name=name,
            total_params=int(m["total_params"]),
            active_params=int(m["active_params"]),
            flops_per_token_fwd=round(m["flops_per_token_fwd"], 2),
            flops_per_token_train=round(m["flops_per_token_train"], 2),
            weight_vram_gb=round(m["weight_vram_gb"], 6),
            kv_cache_vram_gb=round(m["kv_cache_vram_gb"], 6),
            total_eval_vram_gb=round(m["total_eval_vram_gb"], 6),
            flop_ratio_to_target=round(flop_ratio, 6),
            vram_ratio_to_target=round(vram_ratio, 6),
            iso_flop_fair=iso_flop,
            iso_vram_fair=iso_vram,
            recommended_width_scale=round(width_scale, 6),
        )
        profiles[name] = prof.to_dict()

    return {
        "schema": SCHEMA_ISO_FAIRNESS,
        "generated_at_et": format_et(),
        "reference_arm": ref_key,
        "tolerance": float(tolerance),
        "seq_len": int(seq_len),
        "all_arms_iso_fair": bool(all_fair),
        "profiles": profiles,
    }


# ---------------------------------------------------------------------------
# 5. Muon / Newton-Schulz Orthogonalized Momentum Optimizer Step Utility
# ---------------------------------------------------------------------------


def newton_schulz_orthogonalize(
    G: Any,
    steps: int = 5,
    eps: float = 1e-7,
    polar_polish: bool = True,
) -> Any:
    """Apply quintic Newton-Schulz orthogonalization to a 2D matrix (PyTorch or NumPy).

    Approximates the polar factor ``U V^T`` of ``G = U S V^T`` without SVD,
    using the Muon coefficients ``(3.4445, -4.7750, 2.0315)`` followed by an
    optional classic cubic polar polish ``1.5 * X - 0.5 * (X @ X^T) @ X`` so
    non-zero singular values converge tightly onto ``1.0``.
    """
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    a, b, c = MUON_NS_COEFFS

    if TORCH_AVAILABLE and isinstance(G, torch.Tensor):
        if G.ndim != 2:
            raise ValueError(f"Expected 2D tensor, got shape {tuple(G.shape)}")
        orig_dtype = G.dtype
        X = G.float()
        transposed = X.size(0) > X.size(1)
        if transposed:
            X = X.T
        norm = X.norm()
        X = X / (norm + eps)
        for _ in range(steps):
            A = X @ X.T
            B = b * A + c * (A @ A)
            X = a * X + B @ X
        if polar_polish:
            for _ in range(2):
                A = X @ X.T
                X = 1.5 * X - 0.5 * (A @ X)
        if transposed:
            X = X.T
        return X.to(dtype=orig_dtype)

    arr = np.asarray(G, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {arr.shape}")
    transposed = arr.shape[0] > arr.shape[1]
    X_np = arr.T.copy() if transposed else arr.copy()
    X_np /= float(np.linalg.norm(X_np)) + eps
    for _ in range(steps):
        A_np = X_np @ X_np.T
        B_np = b * A_np + c * (A_np @ A_np)
        X_np = a * X_np + B_np @ X_np
    if polar_polish:
        for _ in range(2):
            A_np = X_np @ X_np.T
            X_np = 1.5 * X_np - 0.5 * (A_np @ X_np)
    if transposed:
        X_np = X_np.T
    return X_np.astype(np.asarray(G).dtype if np.issubdtype(np.asarray(G).dtype, np.floating) else np.float32)


def muon_optimizer_step(
    named_params: Sequence[tuple[str, Any]],
    state: dict[str, dict[str, Any]],
    lr: float = 0.02,
    aux_lr: float = 3e-4,
    momentum: float = 0.95,
    nesterov: bool = True,
    ns_steps: int = 5,
    weight_decay: float = 0.01,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> dict[str, Any]:
    """Execute one hybrid Muon (2D hidden matrices) + AdamW (1D/embed/head/ssmax) step.

    Returns diagnostics including the count of orthogonalized matrices,
    mean post-NS orthogonality residual, and global update L2 norm.
    """
    require_torch()
    muon_count = 0
    aux_count = 0
    ortho_errors: list[float] = []
    update_sq_sum = 0.0

    with torch.no_grad():
        for name, param in named_params:
            if not param.requires_grad or param.grad is None:
                continue
            grad = param.grad
            p_state = state.setdefault(name, {})

            is_embed_or_head = (
                "embed_tokens" in name
                or "lm_head" in name
                or "engram.table" in name
                or "ssmax_scaling" in name
            )
            use_muon = (param.ndim == 2) and (not is_embed_or_head) and min(param.shape) >= 2

            if use_muon:
                buf = p_state.get("momentum_buffer")
                if buf is None:
                    buf = torch.zeros_like(grad)
                    p_state["momentum_buffer"] = buf
                buf.mul_(momentum).add_(grad)
                g_eff = grad + momentum * buf if nesterov else buf
                ortho = newton_schulz_orthogonalize(g_eff, steps=ns_steps)
                # RMS aspect-ratio scaling: sqrt(max(1, rows / cols))
                scale = math.sqrt(max(1.0, float(param.shape[0]) / max(float(param.shape[1]), 1.0)))
                if weight_decay > 0.0:
                    param.mul_(1.0 - lr * weight_decay)
                step_delta = ortho * (lr * scale)
                param.sub_(step_delta)

                # Track orthogonal-projector residual ||(G^2) - G||_F / sqrt(r)
                # (exact 0 for both full-rank and rank-deficient polar factors!)
                r = min(ortho.shape)
                gram = ortho.float() @ ortho.float().T if ortho.shape[0] <= ortho.shape[1] else ortho.float().T @ ortho.float()
                ortho_err = float((gram @ gram - gram).norm().item() / math.sqrt(r))
                ortho_errors.append(ortho_err)
                update_sq_sum += float(step_delta.float().pow(2).sum().item())
                muon_count += 1
            else:
                step_idx = int(p_state.get("step", 0)) + 1
                p_state["step"] = step_idx
                exp_avg = p_state.get("exp_avg")
                exp_avg_sq = p_state.get("exp_avg_sq")
                if exp_avg is None:
                    exp_avg = torch.zeros_like(grad)
                    exp_avg_sq = torch.zeros_like(grad)
                    p_state["exp_avg"] = exp_avg
                    p_state["exp_avg_sq"] = exp_avg_sq
                exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                bc1 = 1.0 - beta1 ** step_idx
                bc2 = 1.0 - beta2 ** step_idx
                denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
                step_delta = (exp_avg / bc1) / denom * aux_lr
                if weight_decay > 0.0 and param.ndim >= 2:
                    param.mul_(1.0 - aux_lr * weight_decay)
                param.sub_(step_delta)
                update_sq_sum += float(step_delta.float().pow(2).sum().item())
                aux_count += 1

    return {
        "muon_param_count": muon_count,
        "aux_adamw_param_count": aux_count,
        "mean_orthogonality_error": round(float(np.mean(ortho_errors)), 6) if ortho_errors else 0.0,
        "max_orthogonality_error": round(float(np.max(ortho_errors)), 6) if ortho_errors else 0.0,
        "global_update_l2_norm": round(math.sqrt(update_sq_sum), 6),
        "stepped_at_et": format_et(),
    }


# ---------------------------------------------------------------------------
# 6. CERE-ARCH-0009 Scaling Law Tracker (28M -> 1.3B)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScalingObservation:
    """Single empirical scaling-law point for CERE-ARCH-0009."""

    label: str
    params: int
    tokens: int
    val_loss: float
    arch_id: str = "CERE-ARCH-0009"
    recorded_at_et: str = field(default_factory=format_et)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CereArch0009ScalingLawTracker:
    """Tracks and fits ``CERE-ARCH-0009`` scaling from ``28M`` to ``1.3B``.

    Fits the power law ``L(N) = L_inf + A * N^(-alpha)`` (alongside token-matched
    Chinchilla scaling) via log-space least squares over candidate ``L_inf``
    asymptotes, returning exact ``R^2``, fitted exponent ``alpha``, and
    ``1.3B`` target loss predictions.
    """

    def __init__(self, observations: Sequence[ScalingObservation] | None = None) -> None:
        self._observations: list[ScalingObservation] = list(observations or [])

    def add_observation(
        self,
        label: str,
        params: int,
        tokens: int,
        val_loss: float,
        arch_id: str = "CERE-ARCH-0009",
    ) -> ScalingObservation:
        if params <= 0 or tokens <= 0 or val_loss <= 0:
            raise ValueError("params, tokens, and val_loss must be strictly positive")
        obs = ScalingObservation(
            label=label,
            params=int(params),
            tokens=int(tokens),
            val_loss=float(val_loss),
            arch_id=arch_id,
        )
        self._observations.append(obs)
        return obs

    @property
    def observations(self) -> list[ScalingObservation]:
        return sorted(self._observations, key=lambda o: o.params)

    def fit(self, target_params: int = 1_300_000_000) -> dict[str, Any]:
        obs = self.observations
        if len(obs) < 3:
            raise ValueError(f"Need at least 3 scaling observations to fit power law, got {len(obs)}")

        n_arr = np.array([float(o.params) for o in obs], dtype=np.float64)
        l_arr = np.array([float(o.val_loss) for o in obs], dtype=np.float64)
        log_n = np.log(n_arr)

        min_loss = float(np.min(l_arr))
        best_r2 = -1e9
        best_params = (1.0, 1.0, 0.1)

        # Grid search over irreducible entropy floor L_inf in [0.2, 0.92 * min_loss]
        for floor in np.linspace(0.20, max(0.25, 0.92 * min_loss), num=60):
            shifted = l_arr - floor
            if np.any(shifted <= 1e-6):
                continue
            y = np.log(shifted)
            # Linear regression: y = log(A) - alpha * log(N)
            slope, intercept = np.polyfit(log_n, y, 1)
            alpha = -float(slope)
            if alpha <= 0.005:
                continue
            a_coeff = float(math.exp(intercept))
            preds = floor + a_coeff * np.power(n_arr, -alpha)
            ss_res = float(np.sum((l_arr - preds) ** 2))
            ss_tot = float(np.sum((l_arr - np.mean(l_arr)) ** 2)) + 1e-12
            r2 = 1.0 - ss_res / ss_tot
            if r2 > best_r2:
                best_r2 = r2
                best_params = (float(floor), a_coeff, alpha)

        l_inf, a_coeff, alpha = best_params
        pred_target = l_inf + a_coeff * (float(target_params) ** (-alpha))
        preds_obs = l_inf + a_coeff * np.power(n_arr, -alpha)
        rmse = float(math.sqrt(np.mean((l_arr - preds_obs) ** 2)))
        monotonic = all(obs[i].val_loss >= obs[i + 1].val_loss for i in range(len(obs) - 1))

        return {
            "schema": SCHEMA_SCALING_LAW,
            "generated_at_et": format_et(),
            "arch_id": obs[-1].arch_id,
            "num_observations": len(obs),
            "param_range": {"min_params": obs[0].params, "max_params": obs[-1].params},
            "fitted_law": {
                "formula": "L(N) = L_inf + A * N^(-alpha)",
                "L_inf": round(l_inf, 6),
                "A": round(a_coeff, 4),
                "alpha": round(alpha, 6),
                "r_squared": round(best_r2, 6),
                "rmse": round(rmse, 6),
            },
            "monotonic_loss_improvement": bool(monotonic),
            "target_prediction": {
                "target_params": int(target_params),
                "predicted_val_loss": round(pred_target, 6),
                "ci95_low": round(max(0.0, pred_target - 1.96 * rmse), 6),
                "ci95_high": round(pred_target + 1.96 * rmse, 6),
            },
            "observations": [o.to_dict() for o in obs],
        }


# ---------------------------------------------------------------------------
# 7. CERE-1.3B-v1 Chinchilla Training & VRAM Manifest Generator
# ---------------------------------------------------------------------------


def generate_cere_1_3b_chinchilla_manifest(
    config: CereArchV3Config | None = None,
    gpu_name: str = "RTX 5090 (Blackwell SM120)",
    gpu_vram_gb: float = 32.0,
    gpu_bf16_tflops: float = 209.5,
    mfu: float = 0.42,
    chinchilla_tokens_per_param: float = 20.0,
    overtrain_multiplier: float = 1.0,
    seq_len: int = 4096,
    micro_batch_size: int = 2,
    global_batch_tokens: int = 524_288,
    activation_checkpointing: bool = True,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Generate the ``CERE-1.3B-v1`` Chinchilla training & VRAM manifest."""
    cfg = config or build_cere_arch_0009_1_3b_config(kda_ratio="4:1")
    counts = cfg.estimated_param_counts()
    total_params = counts["total_params"]
    active_params = counts["active_params"]

    chinchilla_tokens = int(round(total_params * chinchilla_tokens_per_param * overtrain_multiplier))
    total_train_flops = 6.0 * float(active_params) * float(chinchilla_tokens)
    effective_flops_per_sec = gpu_bf16_tflops * 1e12 * mfu
    est_single_gpu_hours = total_train_flops / max(effective_flops_per_sec * 3600.0, 1.0)
    total_steps = max(1, math.ceil(chinchilla_tokens / max(global_batch_tokens, 1)))
    tokens_per_micro_step = micro_batch_size * seq_len
    grad_accum_steps = max(1, math.ceil(global_batch_tokens / max(tokens_per_micro_step, 1)))

    gb = 1024.0 ** 3
    # BF16 weights (2B), BF16 grads (2B), Muon/AdamW master+momentum states (~6B mixed FP32/BF16)
    weights_gb = (total_params * 2.0) / gb
    grads_gb = (total_params * 2.0) / gb
    # Muon stores only 1 momentum buffer for 2D matrices (vs 2 for AdamW), cutting optimizer RAM ~35%
    optimizer_gb = (total_params * 5.2) / gb
    # Activations: checkpointing stores only layer inputs + hc streams (~10% of uncheckpointed)
    act_factor = 1.2 if activation_checkpointing else 12.0
    activations_gb = (
        float(micro_batch_size) * float(seq_len) * float(cfg.d_model) * float(cfg.num_layers) * act_factor * 2.0
    ) / gb
    workspace_overhead_gb = 1.25
    peak_train_vram_gb = weights_gb + grads_gb + optimizer_gb + activations_gb + workspace_overhead_gb
    fits_single_gpu = peak_train_vram_gb <= gpu_vram_gb

    manifest: dict[str, Any] = {
        "schema": SCHEMA_CHINCHILLA_MANIFEST,
        "generated_at_et": format_et(),
        "generated_at_et_iso": format_et_iso(),
        "model_name": cfg.model_name,
        "arch_id": cfg.arch_id,
        "config_sha256": cfg.config_sha256(),
        "attention_schedule": cfg.attention_schedule(),
        "kda_ratio": cfg.kda_ratio,
        "param_counts": counts,
        "chinchilla_plan": {
            "tokens_per_param": float(chinchilla_tokens_per_param),
            "overtrain_multiplier": float(overtrain_multiplier),
            "total_training_tokens": chinchilla_tokens,
            "total_training_tokens_billions": round(chinchilla_tokens / 1e9, 4),
            "total_training_flops": total_train_flops,
            "total_training_petaflop_days": round(total_train_flops / (1e15 * 86400.0), 4),
            "seq_len": int(seq_len),
            "micro_batch_size": int(micro_batch_size),
            "global_batch_tokens": int(global_batch_tokens),
            "grad_accum_steps": int(grad_accum_steps),
            "total_optimizer_steps": int(total_steps),
            "optimizer": "hybrid_muon_newton_schulz_plus_adamw",
            "muon_lr": 0.02,
            "aux_adamw_lr": 3e-4,
            "aux_free_bias_gamma": cfg.aux_free_bias_gamma,
        },
        "hardware_and_vram": {
            "gpu_name": gpu_name,
            "gpu_vram_gb": float(gpu_vram_gb),
            "gpu_bf16_tflops": float(gpu_bf16_tflops),
            "assumed_mfu": float(mfu),
            "activation_checkpointing": bool(activation_checkpointing),
            "weights_bf16_gb": round(weights_gb, 4),
            "gradients_bf16_gb": round(grads_gb, 4),
            "optimizer_states_gb": round(optimizer_gb, 4),
            "activations_gb": round(activations_gb, 4),
            "workspace_overhead_gb": round(workspace_overhead_gb, 4),
            "peak_train_vram_gb": round(peak_train_vram_gb, 4),
            "vram_headroom_gb": round(gpu_vram_gb - peak_train_vram_gb, 4),
            "fits_single_gpu": bool(fits_single_gpu),
            "estimated_single_gpu_hours": round(est_single_gpu_hours, 2),
        },
    }
    digest = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    manifest["manifest_sha256"] = f"sha256:{digest}"

    if out_path is not None:
        _atomic_write_json(Path(out_path), manifest)
    return manifest


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Wave 11: CERE-ARCH-0009 frontier architecture manifest & entropy evaluator."
    )
    parser.add_argument("--ratio", default="4:1", choices=sorted(SUPPORTED_HYBRID_RATIOS))
    parser.add_argument("--out-manifest", type=Path, default=None)
    parser.add_argument("--eval-entropy", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    cfg = build_cere_arch_0009_1_3b_config(kda_ratio=args.ratio)
    manifest = generate_cere_1_3b_chinchilla_manifest(config=cfg, out_path=args.out_manifest)
    output: dict[str, Any] = {"manifest": manifest}
    if args.eval_entropy:
        output["entropy_retention"] = evaluate_long_context_entropy_retention()
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
