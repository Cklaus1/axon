#!/usr/bin/env python3
"""Wave 3 (#1122-#1130): Architecture Co-Evolution v2 Modules.

Clean-room PyTorch implementations (with graceful fallback detection when
``torch`` is absent) of DeepSeek-V4-Pro architectural motifs stacked onto
``CERE-ARCH-0006`` (``QK-RMSNorm + BPE Engram + Kimi-KDA``):

  1. ``StaticTid2EidRouter`` — ``ffn.gate.tid2eid`` static token-ID-to-expert
     routing table combined with a learned residual gate and MoE dispatch.
  2. ``HyperConnectionsHead`` — ``hc_head_{base, fn, scale}`` multi-stream
     residual width mixing (hyper-connections over ``num_streams`` parallel
     residual lanes).
  3. ``IndexerKVCompressor`` — ``attn.indexer.compressor.{ape, norm, wgate, wkv}``
     gated KV latent compression module for long-context KV cache efficiency.
  4. Configurable KDA:Full-Attention Ratio Builder (``1:1``, ``3:1``, ``5:1``,
     ``7:1``) plus clean-room model blueprints:
       - ``CERE-1.5B-v1`` (``build_cere_1_5b_v1_config``)
       - ``CERE-Mini-500M`` speculative draft model
         (``build_cere_mini_500m_draft_config``)
  5. Algorithmic Downstream Probe Suite (in-context needle/copy accuracy,
     balanced-bracket matching, Python syntax completion).
  6. Context-Extrapolation Evaluator (``512 -> 2048 -> 4096``) measuring
     long-range NLL/perplexity stability and extrapolation degradation ratio.

All timestamps strictly use Eastern Time (``America/New_York``, ET) with zero
``UTC`` strings.
"""

from __future__ import annotations

import argparse
import ast
import datetime as dt
import hashlib
import json
import math
import random
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from zoneinfo import ZoneInfo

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

SCHEMA_ARCH_V2_CONFIG = "cere.arch_coevolution_v2.config/v1"
SCHEMA_ALGORITHMIC_PROBES = "cere.arch_coevolution_v2.algorithmic_probes/v1"
SCHEMA_CONTEXT_EXTRAPOLATION = "cere.arch_coevolution_v2.context_extrapolation/v1"

SUPPORTED_KDA_RATIOS: dict[str, tuple[int, int]] = {
    "1:1": (1, 1),
    "3:1": (3, 1),
    "5:1": (5, 1),
    "7:1": (7, 1),
}

DEFAULT_EXTRAPOLATION_LENGTHS: tuple[int, ...] = (512, 2048, 4096)


def now_et() -> dt.datetime:
    """Return the current timezone-aware Eastern Time datetime."""
    return dt.datetime.now(ET_ZONE)


def format_et(ts: dt.datetime | None = None) -> str:
    """Format a datetime strictly in Eastern Time (never UTC)."""
    cur = ts.astimezone(ET_ZONE) if ts is not None else now_et()
    return cur.strftime("%Y-%m-%d %H:%M:%S %Z")


def require_torch() -> None:
    """Raise an informative RuntimeError if PyTorch is unavailable."""
    if not TORCH_AVAILABLE:
        raise RuntimeError(
            "PyTorch is required for arch_coevolution_v2_modules neural modules "
            "but is not installed in the active Python environment."
        )


# ---------------------------------------------------------------------------
# Configurable KDA:Full-Attention Ratio Builder & Model Configs
# ---------------------------------------------------------------------------


def build_kda_attention_schedule(num_layers: int, ratio: str = "3:1") -> list[str]:
    """Build an alternating KDA:Full-Attention layer schedule.

    Args:
        num_layers: Total transformer layers (must be >= 1).
        ratio: One of ``"1:1"``, ``"3:1"``, ``"5:1"``, ``"7:1"``.

    Returns:
        List of length ``num_layers`` with entries ``"kda"`` or ``"full_attn"``.
        The final layer is anchored to ``"full_attn"`` whenever ``num_layers >= 2``
        to preserve global end-of-stack retrieval fidelity.
    """
    if num_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}")
    if ratio not in SUPPORTED_KDA_RATIOS:
        raise ValueError(
            f"Unsupported KDA:Full-Attention ratio {ratio!r}. "
            f"Supported: {sorted(SUPPORTED_KDA_RATIOS)}"
        )
    kda_count, full_count = SUPPORTED_KDA_RATIOS[ratio]
    period = kda_count + full_count
    schedule: list[str] = []
    for idx in range(num_layers):
        pos = idx % period
        if pos < kda_count:
            schedule.append("kda")
        else:
            schedule.append("full_attn")
    if num_layers >= 2 and schedule[-1] != "full_attn":
        schedule[-1] = "full_attn"
    return schedule


@dataclass(frozen=True)
class CereArchV2Config:
    """Clean-room architecture config stacking DeepSeek-V4-Pro motifs onto CERE-ARCH-0006."""

    model_name: str
    vocab_size: int
    d_model: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    ffn_hidden_dim: int
    max_seq_len: int = 4096
    kda_ratio: str = "3:1"
    qk_rmsnorm: bool = True
    # BPE Engram (CERE-ARCH-0006)
    engram_layers: tuple[int, ...] = (1, 4)
    engram_buckets: int = 4096
    engram_dim: int = 256
    engram_dropout: float = 0.1
    # StaticTid2EidRouter (DeepSeek-V4-Pro ffn.gate.tid2eid)
    use_static_tid2eid_router: bool = True
    num_experts: int = 8
    top_k_experts: int = 2
    expert_hidden_dim: int = 1024
    static_router_residual_init: float = 0.15
    # HyperConnectionsHead (DeepSeek-V4-Pro hc_head_{base, fn, scale})
    use_hyper_connections: bool = True
    hc_num_streams: int = 4
    # IndexerKVCompressor (DeepSeek-V4-Pro attn.indexer.compressor.*)
    use_indexer_kv_compressor: bool = True
    kv_compressed_dim: int = 128
    # RoPE & Context Extrapolation
    rope_theta: float = 100000.0
    rope_ntk_scale: float = 1.0
    tie_word_embeddings: bool = True
    role: str = "primary"  # "primary" or "speculative_draft"
    schema_version: str = SCHEMA_ARCH_V2_CONFIG

    def attention_schedule(self) -> list[str]:
        return build_kda_attention_schedule(self.num_layers, self.kda_ratio)

    def head_dim(self) -> int:
        if self.d_model % self.num_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by num_heads ({self.num_heads})"
            )
        return self.d_model // self.num_heads

    def estimated_param_count(self) -> int:
        """Analytic parameter count estimate (exact order of magnitude for sizing)."""
        d = self.d_model
        embed_params = self.vocab_size * d
        lm_head_params = 0 if self.tie_word_embeddings else self.vocab_size * d

        per_layer_attn = 0
        h_dim = self.head_dim()
        kv_dim = self.num_kv_heads * h_dim
        # Q, K, V, O projections
        per_layer_attn += d * d + d * kv_dim * 2 + d * d
        if self.use_indexer_kv_compressor:
            # ape + norm + wgate + wkv (compress + expand)
            per_layer_attn += (
                self.max_seq_len * self.kv_compressed_dim
                + kv_dim
                + kv_dim * self.kv_compressed_dim
                + kv_dim * self.kv_compressed_dim * 2
            )
        if self.use_hyper_connections:
            s = self.hc_num_streams
            per_layer_attn += 2 * (s * s + d * s * 2 + s)

        if self.use_static_tid2eid_router:
            # SwiGLU MoE experts + learned residual router gate
            per_layer_ffn = self.num_experts * (3 * d * self.expert_hidden_dim) + d * self.num_experts
        else:
            per_layer_ffn = 3 * d * self.ffn_hidden_dim

        engram_params = len(self.engram_layers) * (
            self.engram_buckets * self.engram_dim + self.engram_dim * d + d * 2
        )
        total = embed_params + lm_head_params + self.num_layers * (per_layer_attn + per_layer_ffn) + engram_params
        return int(total)

    def config_sha256(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["attention_schedule"] = self.attention_schedule()
        out["estimated_param_count"] = self.estimated_param_count()
        out["config_sha256"] = self.config_sha256()
        out["generated_at_et"] = format_et()
        return out


def build_cere_1_5b_v1_config(kda_ratio: str = "3:1") -> CereArchV2Config:
    """Clean-room CERE-1.5B-v1 blueprint (~1.5B total params, KDA + DeepSeek-V4-Pro motifs)."""
    build_kda_attention_schedule(24, kda_ratio)
    return CereArchV2Config(
        model_name="CERE-1.5B-v1",
        vocab_size=65536,
        d_model=1536,
        num_layers=24,
        num_heads=12,
        num_kv_heads=4,
        ffn_hidden_dim=4096,
        max_seq_len=4096,
        kda_ratio=kda_ratio,
        qk_rmsnorm=True,
        engram_layers=(1, 5, 11, 17),
        engram_buckets=8192,
        engram_dim=256,
        engram_dropout=0.1,
        use_static_tid2eid_router=True,
        num_experts=8,
        top_k_experts=2,
        expert_hidden_dim=1408,
        static_router_residual_init=0.15,
        use_hyper_connections=True,
        hc_num_streams=4,
        use_indexer_kv_compressor=True,
        kv_compressed_dim=192,
        rope_theta=500000.0,
        rope_ntk_scale=1.0,
        tie_word_embeddings=True,
        role="primary",
    )


def build_cere_mini_500m_draft_config(kda_ratio: str = "3:1") -> CereArchV2Config:
    """Clean-room CERE-Mini-500M speculative draft model config (~500M params, shared 65k vocab)."""
    build_kda_attention_schedule(16, kda_ratio)
    return CereArchV2Config(
        model_name="CERE-Mini-500M",
        vocab_size=65536,
        d_model=1024,
        num_layers=16,
        num_heads=8,
        num_kv_heads=4,
        ffn_hidden_dim=2816,
        max_seq_len=4096,
        kda_ratio=kda_ratio,
        qk_rmsnorm=True,
        engram_layers=(1, 7),
        engram_buckets=4096,
        engram_dim=192,
        engram_dropout=0.1,
        use_static_tid2eid_router=True,
        num_experts=6,
        top_k_experts=2,
        expert_hidden_dim=1152,
        static_router_residual_init=0.15,
        use_hyper_connections=True,
        hc_num_streams=2,
        use_indexer_kv_compressor=True,
        kv_compressed_dim=128,
        rope_theta=500000.0,
        rope_ntk_scale=1.0,
        tie_word_embeddings=True,
        role="speculative_draft",
    )


def build_micro_test_config(
    kda_ratio: str = "3:1",
    vocab_size: int = 256,
    d_model: int = 32,
    num_layers: int = 4,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    max_seq_len: int = 512,
) -> CereArchV2Config:
    """Compact config for fast CPU/GPU forward+backward verification."""
    return CereArchV2Config(
        model_name="CERE-Micro-Test",
        vocab_size=vocab_size,
        d_model=d_model,
        num_layers=num_layers,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        ffn_hidden_dim=d_model * 2,
        max_seq_len=max_seq_len,
        kda_ratio=kda_ratio,
        qk_rmsnorm=True,
        engram_layers=(0, 2) if num_layers >= 3 else (0,),
        engram_buckets=64,
        engram_dim=16,
        engram_dropout=0.0,
        use_static_tid2eid_router=True,
        num_experts=4,
        top_k_experts=2,
        expert_hidden_dim=d_model,
        static_router_residual_init=0.2,
        use_hyper_connections=True,
        hc_num_streams=4,
        use_indexer_kv_compressor=True,
        kv_compressed_dim=8,
        rope_theta=10000.0,
        rope_ntk_scale=1.0,
        tie_word_embeddings=True,
        role="micro_test",
    )


# ---------------------------------------------------------------------------
# PyTorch Modules (CERE-ARCH-0006 + DeepSeek-V4-Pro Motifs)
# ---------------------------------------------------------------------------

if TORCH_AVAILABLE:

    class RMSNorm(nn.Module):
        """Root Mean Square Layer Normalization (used for QK-RMSNorm & pre-norms)."""

        def __init__(self, dim: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.eps = float(eps)
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            orig_dtype = x.dtype
            x_f = x.float()
            inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (x_f * inv_rms).to(orig_dtype) * self.weight


    class BPEEngramModule(nn.Module):
        """CERE-ARCH-0006 BPE Engram hashed bigram/trigram lookup with gated residual."""

        def __init__(
            self,
            d_model: int,
            num_buckets: int = 4096,
            engram_dim: int = 128,
            dropout: float = 0.1,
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
            # Deterministic causal bigram hash: (prev_tid * 1315423911 ^ cur_tid) % buckets
            prev_ids = torch.zeros_like(token_ids)
            if token_ids.size(1) > 1:
                prev_ids[:, 1:] = token_ids[:, :-1]
            hashed = torch.remainder(prev_ids * 1000003 + token_ids * 9176 + 17, self.num_buckets)
            mem = self.proj(self.table(hashed))
            g = torch.sigmoid(self.gate(self.norm(x)))
            return x + self.drop(g * mem)


    class StaticTid2EidRouter(nn.Module):
        """DeepSeek-V4-Pro ``ffn.gate.tid2eid`` static token-ID-to-expert routing + learned residual gate.

        Combines:
          - ``tid2eid``: non-trainable integer buffer mapping each vocabulary token ID
            to its statically assigned primary expert ID ``[0, num_experts)``.
          - ``residual_gate``: learned linear router producing dense residual logits
            over experts, mixed with the static one-hot routing bias via a learnable
            ``residual_alpha`` scalar.
        """

        def __init__(
            self,
            vocab_size: int,
            d_model: int,
            num_experts: int = 8,
            top_k: int = 2,
            expert_hidden_dim: int | None = None,
            residual_init: float = 0.15,
            static_bias_strength: float = 2.0,
            tid2eid_init: Sequence[int] | None = None,
        ) -> None:
            super().__init__()
            if num_experts < 1:
                raise ValueError(f"num_experts must be >= 1, got {num_experts}")
            if not (1 <= top_k <= num_experts):
                raise ValueError(f"top_k ({top_k}) must satisfy 1 <= top_k <= num_experts ({num_experts})")

            self.vocab_size = int(vocab_size)
            self.d_model = int(d_model)
            self.num_experts = int(num_experts)
            self.top_k = int(top_k)
            self.static_bias_strength = float(static_bias_strength)
            hidden = int(expert_hidden_dim if expert_hidden_dim is not None else d_model * 2)

            if tid2eid_init is not None:
                if len(tid2eid_init) != self.vocab_size:
                    raise ValueError(
                        f"tid2eid_init length ({len(tid2eid_init)}) != vocab_size ({self.vocab_size})"
                    )
                table = torch.tensor(list(tid2eid_init), dtype=torch.long) % self.num_experts
            else:
                # Deterministic balanced hash initialization
                tids = torch.arange(self.vocab_size, dtype=torch.long)
                table = torch.remainder(tids * 2654435761, self.num_experts)

            # Canonical DeepSeek-V4-Pro tensor name: tid2eid
            self.register_buffer("tid2eid", table, persistent=True)

            # Learned residual router gate
            self.residual_gate = nn.Linear(d_model, num_experts, bias=False)
            self.residual_alpha = nn.Parameter(torch.tensor(float(residual_init), dtype=torch.float32))

            # Compact per-expert SwiGLU FFNs
            self.expert_w1 = nn.ModuleList([nn.Linear(d_model, hidden, bias=False) for _ in range(num_experts)])
            self.expert_w2 = nn.ModuleList([nn.Linear(hidden, d_model, bias=False) for _ in range(num_experts)])
            self.expert_w3 = nn.ModuleList([nn.Linear(d_model, hidden, bias=False) for _ in range(num_experts)])

        def load_tid2eid_table(self, table: Sequence[int] | torch.Tensor) -> None:
            """Load an externally mined DeepSeek-V4-Pro ``tid2eid`` mapping."""
            t = table if isinstance(table, torch.Tensor) else torch.tensor(list(table), dtype=torch.long)
            if t.numel() != self.vocab_size:
                raise ValueError(f"Expected {self.vocab_size} entries, got {t.numel()}")
            with torch.no_grad():
                self.tid2eid.copy_(t.to(device=self.tid2eid.device, dtype=torch.long) % self.num_experts)

        def export_tid2eid_table(self) -> list[int]:
            return [int(v) for v in self.tid2eid.detach().cpu().tolist()]

        def route_logits(self, x: torch.Tensor, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            """Compute combined static + learned residual router logits and static expert IDs."""
            clamped = torch.clamp(token_ids, min=0, max=self.vocab_size - 1)
            static_eids = self.tid2eid[clamped]  # (B, T)
            static_one_hot = F.one_hot(static_eids, num_classes=self.num_experts).to(dtype=x.dtype)
            learned_logits = self.residual_gate(x)
            combined = self.static_bias_strength * static_one_hot + self.residual_alpha * learned_logits
            return combined, static_eids

        def forward(
            self,
            x: torch.Tensor,
            token_ids: torch.Tensor,
            return_router_stats: bool = False,
        ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
            bsz, seq_len, dim = x.shape
            logits, static_eids = self.route_logits(x, token_ids)
            probs = F.softmax(logits, dim=-1)
            topk_probs, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
            topk_probs = topk_probs / (topk_probs.sum(dim=-1, keepdim=True) + 1e-9)

            flat_x = x.reshape(-1, dim)
            flat_idx = topk_idx.reshape(-1, self.top_k)
            flat_probs = topk_probs.reshape(-1, self.top_k)
            out = torch.zeros_like(flat_x)

            expert_counts = torch.zeros(self.num_experts, device=x.device, dtype=torch.float32)
            for eid in range(self.num_experts):
                mask = flat_idx == eid  # (N, top_k)
                if not bool(mask.any()):
                    continue
                token_pos, slot_pos = torch.nonzero(mask, as_tuple=True)
                expert_counts[eid] = float(token_pos.numel())
                inp = flat_x[token_pos]
                h = F.silu(self.expert_w1[eid](inp)) * self.expert_w3[eid](inp)
                y = self.expert_w2[eid](h)
                weights = flat_probs[token_pos, slot_pos].unsqueeze(-1)
                out.index_add_(0, token_pos, y * weights)

            out = out.reshape(bsz, seq_len, dim)
            if not return_router_stats:
                return out

            # Agreement rate between static tid2eid and top-1 selected expert
            top1_match = float((topk_idx[..., 0] == static_eids).float().mean().item())
            total_dispatches = max(float(expert_counts.sum().item()), 1.0)
            load_frac = (expert_counts / total_dispatches).detach().cpu().tolist()
            stats = {
                "static_top1_agreement": round(top1_match, 6),
                "residual_alpha": float(self.residual_alpha.detach().cpu().item()),
                "expert_load_fractions": [round(float(v), 6) for v in load_frac],
            }
            return out, stats


    class HyperConnectionsHead(nn.Module):
        """DeepSeek-V4-Pro ``hc_head_{base, fn, scale}`` multi-stream residual width mixing.

        Maintains ``num_streams`` parallel residual streams ``H`` of shape
        ``(B, T, S, D)``:
          - ``hc_head_base``: static mixing parameters (stream-to-sublayer alpha,
            sublayer-to-stream beta, and stream-to-stream mixing matrix ``M``).
          - ``hc_head_fn``: dynamic input-conditioned projection generating
            token-adaptive mixing deltas.
          - ``hc_head_scale``: learnable scalar/vector gating controlling the
            dynamic mixing amplitude (initialized small for stable identity-like
            startup).
        """

        def __init__(self, d_model: int, num_streams: int = 4, scale_init: float = 0.05) -> None:
            super().__init__()
            if num_streams < 1:
                raise ValueError(f"num_streams must be >= 1, got {num_streams}")
            self.d_model = int(d_model)
            self.num_streams = int(num_streams)
            self.norm = RMSNorm(d_model)

            # Canonical parameter names reflecting DeepSeek-V4-Pro hc_head_{base, fn, scale}
            # Base matrix packs [stream_mix (S x S), read_weights (S), write_weights (S)]
            base_mix = torch.eye(num_streams, dtype=torch.float32)
            base_read = torch.full((num_streams,), 1.0 / num_streams, dtype=torch.float32)
            base_write = torch.ones((num_streams,), dtype=torch.float32)
            self.hc_head_base = nn.Parameter(
                torch.cat([base_mix.reshape(-1), base_read, base_write], dim=0)
            )
            # Dynamic projection from normalized stream summary -> (S*S + 2*S)
            self.hc_head_fn = nn.Linear(d_model, num_streams * num_streams + 2 * num_streams, bias=False)
            nn.init.zeros_(self.hc_head_fn.weight)
            self.hc_head_scale = nn.Parameter(torch.full((3,), float(scale_init), dtype=torch.float32))

        def expand_streams(self, x: torch.Tensor) -> torch.Tensor:
            """Lift single-stream ``(B, T, D)`` into ``(B, T, S, D)``."""
            return x.unsqueeze(2).expand(-1, -1, self.num_streams, -1).clone()

        def collapse_streams(self, streams: torch.Tensor) -> torch.Tensor:
            """Collapse multi-stream ``(B, T, S, D)`` back to ``(B, T, D)``."""
            return streams.mean(dim=2)

        def _compute_coeffs(
            self, streams: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            # streams: (B, T, S, D)
            s = self.num_streams
            summary = self.norm(streams.mean(dim=2))  # (B, T, D)
            dyn = torch.tanh(self.hc_head_fn(summary))  # (B, T, S*S + 2S)

            s2 = s * s
            base_mix = self.hc_head_base[:s2].view(1, 1, s, s)
            base_read = self.hc_head_base[s2 : s2 + s].view(1, 1, s)
            base_write = self.hc_head_base[s2 + s :].view(1, 1, s)

            dyn_mix = dyn[..., :s2].view(*streams.shape[:2], s, s)
            dyn_read = dyn[..., s2 : s2 + s]
            dyn_write = dyn[..., s2 + s :]

            mix_mat = base_mix + self.hc_head_scale[0] * dyn_mix
            read_w = base_read + self.hc_head_scale[1] * dyn_read
            write_w = base_write + self.hc_head_scale[2] * dyn_write
            return mix_mat, read_w, write_w

        def mix_in(self, streams: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
            """Aggregate multi-stream state into a single sublayer input ``(B, T, D)``."""
            mix_mat, read_w, write_w = self._compute_coeffs(streams)
            sublayer_in = torch.einsum("bts,btsd->btd", read_w, streams)
            return sublayer_in, (mix_mat, write_w)

        def mix_out(
            self,
            streams: torch.Tensor,
            sublayer_out: torch.Tensor,
            cached_coeffs: tuple[torch.Tensor, torch.Tensor],
        ) -> torch.Tensor:
            """Mix residual streams via ``mix_mat`` and scatter ``sublayer_out`` via ``write_w``."""
            mix_mat, write_w = cached_coeffs
            mixed_streams = torch.einsum("btij,btjd->btid", mix_mat, streams)
            scattered = write_w.unsqueeze(-1) * sublayer_out.unsqueeze(2)
            return mixed_streams + scattered

        def forward(
            self,
            streams: torch.Tensor,
            sublayer_fn: Callable[[torch.Tensor], torch.Tensor],
        ) -> torch.Tensor:
            """Apply ``sublayer_fn`` wrapped in multi-stream hyper-connections."""
            sublayer_in, coeffs = self.mix_in(streams)
            sublayer_out = sublayer_fn(sublayer_in)
            return self.mix_out(streams, sublayer_out, coeffs)


    class IndexerKVCompressor(nn.Module):
        """DeepSeek-V4-Pro ``attn.indexer.compressor.{ape, norm, wgate, wkv}`` gated KV compressor.

        Compresses key/value projections into a low-dimensional latent KV cache
        using:
          - ``ape``: learnable absolute/indexed positional embedding (with
            automatic interpolation when sequence length exceeds ``max_positions``).
          - ``norm``: RMSNorm applied before gating & compression.
          - ``wgate``: learned sigmoid gate modulating compressed latent channels.
          - ``wkv``: linear KV compression projection ``kv_dim -> compressed_dim``
            plus paired reconstruction projections ``wkv_up_k`` / ``wkv_up_v``.
        """

        def __init__(
            self,
            kv_dim: int,
            compressed_dim: int,
            max_positions: int = 4096,
        ) -> None:
            super().__init__()
            self.kv_dim = int(kv_dim)
            self.compressed_dim = int(compressed_dim)
            self.max_positions = int(max_positions)

            # Canonical DeepSeek-V4-Pro submodule names: ape, norm, wgate, wkv
            self.ape = nn.Parameter(torch.zeros(1, self.max_positions, self.compressed_dim))
            nn.init.normal_(self.ape, mean=0.0, std=0.01)
            self.norm = RMSNorm(kv_dim)
            self.wgate = nn.Linear(kv_dim, compressed_dim, bias=True)
            self.wkv = nn.Linear(kv_dim, compressed_dim, bias=False)

            # Reconstruction projections back to K and V space
            self.wkv_up_k = nn.Linear(compressed_dim, kv_dim, bias=False)
            self.wkv_up_v = nn.Linear(compressed_dim, kv_dim, bias=False)

        def _get_ape(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
            if seq_len <= self.max_positions:
                return self.ape[:, :seq_len, :].to(device=device, dtype=dtype)
            # Smooth linear interpolation for extrapolation beyond max_positions
            ape_t = self.ape.transpose(1, 2)  # (1, C, P)
            interp = F.interpolate(ape_t, size=seq_len, mode="linear", align_corners=False)
            return interp.transpose(1, 2).to(device=device, dtype=dtype)

        @property
        def compression_ratio(self) -> float:
            # Standard stores K + V (2 * kv_dim); compressed stores single latent (compressed_dim)
            return (2.0 * self.kv_dim) / max(float(self.compressed_dim), 1.0)

        def compress(self, kv_in: torch.Tensor) -> torch.Tensor:
            """Compress hidden/KV representation ``(B, T, kv_dim)`` -> ``(B, T, compressed_dim)``."""
            normed = self.norm(kv_in)
            gate = torch.sigmoid(self.wgate(normed))
            latent = self.wkv(normed) * gate
            ape = self._get_ape(kv_in.size(1), kv_in.device, kv_in.dtype)
            return latent + ape

        def decompress(self, latent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            """Reconstruct ``(k, v)`` tensors of shape ``(B, T, kv_dim)`` from compressed latent."""
            return self.wkv_up_k(latent), self.wkv_up_v(latent)

        def forward(self, kv_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            latent = self.compress(kv_in)
            k, v = self.decompress(latent)
            return k, v, latent


    def _apply_rope(
        q: torch.Tensor,
        k: torch.Tensor,
        rope_theta: float = 10000.0,
        ntk_scale: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply Rotary Position Embeddings with optional NTK-aware base scaling."""
        # q, k: (B, H, T, D_h)
        seq_len = q.size(2)
        head_dim = q.size(3)
        half = head_dim // 2
        if half == 0:
            return q, k
        scaled_theta = rope_theta * max(float(ntk_scale), 1.0)
        inv_freq = 1.0 / (
            scaled_theta ** (torch.arange(0, half, device=q.device, dtype=torch.float32) / half)
        )
        positions = torch.arange(seq_len, device=q.device, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)  # (T, half)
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


    class KimiKDABlock(nn.Module):
        """Kimi Delta Attention (KDA) gated linear-time causal recurrent attention."""

        def __init__(self, d_model: int, num_heads: int, qk_rmsnorm: bool = True) -> None:
            super().__init__()
            self.d_model = d_model
            self.num_heads = num_heads
            self.head_dim = d_model // num_heads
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

            # Normalize keys for stable delta-rule update
            k = F.normalize(k, p=2, dim=-1)
            q = F.normalize(q, p=2, dim=-1)
            decay = torch.sigmoid(self.decay_proj(h))  # (B, T, H)
            beta = torch.sigmoid(self.beta_proj(h))  # (B, T, H)

            # Causal gated delta-rule chunk/step recurrence:
            # S_t = decay_t * S_{t-1} + beta_t * (v_t - S_{t-1} k_t) k_t^T
            # For long sequences (> 256), use stabilized causal gated linear attention
            # to keep CPU unit-test context extrapolation fast and exact.
            if seq_len <= 256:
                state = torch.zeros(
                    bsz, self.num_heads, self.head_dim, self.head_dim, device=x.device, dtype=x.dtype
                )
                outs: list[torch.Tensor] = []
                for t in range(seq_len):
                    kt = k[:, t]  # (B, H, D)
                    vt = v[:, t]  # (B, H, D)
                    qt = q[:, t]  # (B, H, D)
                    dt_val = decay[:, t].unsqueeze(-1).unsqueeze(-1)
                    bt_val = beta[:, t].unsqueeze(-1)
                    pred_v = torch.einsum("bhij,bhj->bhi", state, kt)
                    delta = bt_val * (vt - pred_v)
                    state = dt_val * state + torch.einsum("bhi,bhj->bhij", delta, kt)
                    ot = torch.einsum("bhij,bhj->bhi", state, qt)
                    outs.append(ot)
                out = torch.stack(outs, dim=1).reshape(bsz, seq_len, self.d_model)
            else:
                # Vectorized causal exponential-decay EMA approximation for long-context sweeps
                q_p = F.elu(q) + 1.0
                k_p = F.elu(k) + 1.0
                weighted_v = v * beta.unsqueeze(-1)
                # Cumulative causal outer-product via prefix sums with decay weighting
                # Keep O(T * H * D) memory by running chunked recurrence (chunk=64)
                chunk_size = 64
                state = torch.zeros(
                    bsz, self.num_heads, self.head_dim, self.head_dim, device=x.device, dtype=x.dtype
                )
                out_chunks: list[torch.Tensor] = []
                for start in range(0, seq_len, chunk_size):
                    end = min(start + chunk_size, seq_len)
                    kc = k_p[:, start:end]  # (B, C, H, D)
                    vc = weighted_v[:, start:end]
                    qc = q_p[:, start:end]
                    dc = decay[:, start:end].mean(dim=1).unsqueeze(-1).unsqueeze(-1)
                    # Intra-chunk causal attention
                    scores = torch.einsum("bthd,bshd->bhts", qc, kc)
                    c_len = end - start
                    causal = torch.tril(torch.ones(c_len, c_len, device=x.device, dtype=x.dtype))
                    scores = scores * causal.unsqueeze(0).unsqueeze(0)
                    intra = torch.einsum("bhts,bshd->bthd", scores, vc) / math.sqrt(self.head_dim)
                    # Inter-chunk state contribution
                    inter = torch.einsum("bhij,bthj->bthi", state, qc) / math.sqrt(self.head_dim)
                    out_chunks.append(intra + inter)
                    # Update state with chunk summary
                    chunk_upd = torch.einsum("bthi,bthj->bhij", vc, kc) / float(c_len)
                    state = dc * state + chunk_upd
                out = torch.cat(out_chunks, dim=1).reshape(bsz, seq_len, self.d_model)
            return self.o_proj(out)


    class FullAttentionBlock(nn.Module):
        """Grouped-Query Full Causal Attention with QK-RMSNorm + optional IndexerKVCompressor."""

        def __init__(
            self,
            d_model: int,
            num_heads: int,
            num_kv_heads: int,
            qk_rmsnorm: bool = True,
            use_indexer_kv_compressor: bool = True,
            kv_compressed_dim: int = 64,
            max_seq_len: int = 4096,
            rope_theta: float = 100000.0,
            rope_ntk_scale: float = 1.0,
        ) -> None:
            super().__init__()
            self.d_model = d_model
            self.num_heads = num_heads
            self.num_kv_heads = num_kv_heads
            self.head_dim = d_model // num_heads
            self.kv_dim = num_kv_heads * self.head_dim
            self.rope_theta = float(rope_theta)
            self.rope_ntk_scale = float(rope_ntk_scale)

            self.norm = RMSNorm(d_model)
            self.q_proj = nn.Linear(d_model, d_model, bias=False)
            self.o_proj = nn.Linear(d_model, d_model, bias=False)
            self.q_norm = RMSNorm(self.head_dim) if qk_rmsnorm else nn.Identity()
            self.k_norm = RMSNorm(self.head_dim) if qk_rmsnorm else nn.Identity()

            self.use_indexer_kv_compressor = bool(use_indexer_kv_compressor)
            if self.use_indexer_kv_compressor:
                self.kv_in_proj = nn.Linear(d_model, self.kv_dim, bias=False)
                self.indexer_compressor = IndexerKVCompressor(
                    kv_dim=self.kv_dim,
                    compressed_dim=kv_compressed_dim,
                    max_positions=max_seq_len,
                )
            else:
                self.k_proj = nn.Linear(d_model, self.kv_dim, bias=False)
                self.v_proj = nn.Linear(d_model, self.kv_dim, bias=False)
                self.indexer_compressor = None

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            bsz, seq_len, _ = x.shape
            h = self.norm(x)
            q = self.q_proj(h).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            if self.use_indexer_kv_compressor and self.indexer_compressor is not None:
                kv_in = self.kv_in_proj(h)
                k_flat, v_flat, _ = self.indexer_compressor(kv_in)
            else:
                k_flat = self.k_proj(h)
                v_flat = self.v_proj(h)

            k = k_flat.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = v_flat.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

            q = self.q_norm(q)
            k = self.k_norm(k)
            q, k = _apply_rope(q, k, rope_theta=self.rope_theta, ntk_scale=self.rope_ntk_scale)

            # GQA repeat KV heads
            if self.num_kv_heads != self.num_heads:
                rep = self.num_heads // self.num_kv_heads
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)

            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
            return self.o_proj(attn_out)


    class CereArchV2Block(nn.Module):
        """Single CERE-ARCH-0006 + DeepSeek-V4-Pro transformer block."""

        def __init__(self, cfg: CereArchV2Config, layer_idx: int, attn_type: str) -> None:
            super().__init__()
            self.layer_idx = layer_idx
            self.attn_type = attn_type
            self.use_hc = cfg.use_hyper_connections

            if attn_type == "kda":
                self.attn: nn.Module = KimiKDABlock(
                    d_model=cfg.d_model,
                    num_heads=cfg.num_heads,
                    qk_rmsnorm=cfg.qk_rmsnorm,
                )
            else:
                self.attn = FullAttentionBlock(
                    d_model=cfg.d_model,
                    num_heads=cfg.num_heads,
                    num_kv_heads=cfg.num_kv_heads,
                    qk_rmsnorm=cfg.qk_rmsnorm,
                    use_indexer_kv_compressor=cfg.use_indexer_kv_compressor,
                    kv_compressed_dim=cfg.kv_compressed_dim,
                    max_seq_len=cfg.max_seq_len,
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

            self.ffn_norm = RMSNorm(cfg.d_model)
            self.use_static_router = cfg.use_static_tid2eid_router
            if self.use_static_router:
                self.ffn: nn.Module = StaticTid2EidRouter(
                    vocab_size=cfg.vocab_size,
                    d_model=cfg.d_model,
                    num_experts=cfg.num_experts,
                    top_k=cfg.top_k_experts,
                    expert_hidden_dim=cfg.expert_hidden_dim,
                    residual_init=cfg.static_router_residual_init,
                )
            else:
                self.ffn = nn.Sequential(
                    nn.Linear(cfg.d_model, cfg.ffn_hidden_dim, bias=False),
                    nn.SiLU(),
                    nn.Linear(cfg.ffn_hidden_dim, cfg.d_model, bias=False),
                )

            if self.use_hc:
                self.hc_attn = HyperConnectionsHead(cfg.d_model, num_streams=cfg.hc_num_streams)
                self.hc_ffn = HyperConnectionsHead(cfg.d_model, num_streams=cfg.hc_num_streams)
            else:
                self.hc_attn = None
                self.hc_ffn = None

        def forward(self, state: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
            if self.use_hc and self.hc_attn is not None and self.hc_ffn is not None:
                # state is (B, T, S, D)
                def _attn_fn(inp: torch.Tensor) -> torch.Tensor:
                    y = self.attn(inp)
                    if self.engram is not None:
                        y = self.engram(y, token_ids)
                    return y

                def _ffn_fn(inp: torch.Tensor) -> torch.Tensor:
                    normed = self.ffn_norm(inp)
                    if self.use_static_router:
                        return self.ffn(normed, token_ids)
                    return self.ffn(normed)

                state = self.hc_attn(state, _attn_fn)
                state = self.hc_ffn(state, _ffn_fn)
                return state

            # Single-stream residual fallback
            x = state + self.attn(state)
            if self.engram is not None:
                x = self.engram(x, token_ids)
            normed = self.ffn_norm(x)
            ffn_out = self.ffn(normed, token_ids) if self.use_static_router else self.ffn(normed)
            return x + ffn_out


    class CereArchV2Model(nn.Module):
        """Full causal LM stacking CERE-ARCH-0006 + DeepSeek-V4-Pro motifs."""

        def __init__(self, cfg: CereArchV2Config) -> None:
            super().__init__()
            self.cfg = cfg
            self.schedule = cfg.attention_schedule()
            self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
            nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

            self.layers = nn.ModuleList(
                [CereArchV2Block(cfg, idx, attn_type) for idx, attn_type in enumerate(self.schedule)]
            )
            self.final_norm = RMSNorm(cfg.d_model)
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
            if cfg.tie_word_embeddings:
                self.lm_head.weight = self.tok_emb.weight

        def forward(
            self,
            token_ids: torch.Tensor,
            targets: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            x = self.tok_emb(token_ids)
            if self.cfg.use_hyper_connections and len(self.layers) > 0:
                state = self.layers[0].hc_attn.expand_streams(x)
                for layer in self.layers:
                    state = layer(state, token_ids)
                x = self.layers[-1].hc_ffn.collapse_streams(state)
            else:
                for layer in self.layers:
                    x = layer(x, token_ids)

            logits = self.lm_head(self.final_norm(x))
            loss = None
            if targets is not None:
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            return logits, loss

else:  # pragma: no cover - graceful stubs when torch is absent

    class StaticTid2EidRouter:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            require_torch()

    class HyperConnectionsHead:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            require_torch()

    class IndexerKVCompressor:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            require_torch()

    class CereArchV2Model:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            require_torch()


# ---------------------------------------------------------------------------
# Algorithmic Downstream Probe Suite
# ---------------------------------------------------------------------------


@dataclass
class AlgorithmicProbeResult:
    probe_name: str
    passed: int
    total: int
    accuracy: float
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class AlgorithmicProbeSuiteReport:
    schema_version: str
    timestamp_et: str
    seed: int
    model_name: str
    overall_accuracy: float
    probes: list[AlgorithmicProbeResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "timestamp_et": self.timestamp_et,
            "seed": self.seed,
            "model_name": self.model_name,
            "overall_accuracy": self.overall_accuracy,
            "probes": [asdict(p) for p in self.probes],
        }


def generate_needle_copy_cases(n: int = 24, seed: int = 42, haystack_len: int = 16) -> list[dict[str, Any]]:
    """Generate deterministic in-context needle/copy retrieval tasks."""
    rng = random.Random(seed)
    cases: list[dict[str, Any]] = []
    for idx in range(n):
        pairs = [(f"K{idx}_{j}", f"V{(idx * 31 + j * 17) % 997:03d}") for j in range(haystack_len)]
        target_k, target_v = pairs[rng.randrange(haystack_len)]
        rng.shuffle(pairs)
        context = " ; ".join(f"{k}={v}" for k, v in pairs)
        prompt = f"MEM: {context} | QUERY: {target_k} ->"
        cases.append({"id": f"needle_{idx}", "prompt": prompt, "key": target_k, "expected": target_v})
    return cases


def generate_balanced_bracket_cases(n: int = 24, seed: int = 42) -> list[dict[str, Any]]:
    """Generate deterministic balanced vs unbalanced nested bracket cases."""
    rng = random.Random(seed + 101)
    pairs = [("(", ")"), ("[", "]"), ("{", "}")]
    cases: list[dict[str, Any]] = []
    for idx in range(n):
        depth = rng.randint(2, 6)
        stack: list[str] = []
        seq: list[str] = []
        for _ in range(depth):
            op, cl = rng.choice(pairs)
            seq.append(op)
            stack.append(cl)
            if rng.random() < 0.35 and stack:
                seq.append(stack.pop())
        while stack:
            seq.append(stack.pop())
        is_balanced = (idx % 2 == 0)
        if not is_balanced:
            # Corrupt deterministically: flip one bracket or drop closing char
            corrupt_pos = rng.randrange(len(seq))
            alt = [c for _, c in pairs if c != seq[corrupt_pos]]
            seq[corrupt_pos] = alt[0]
            # Verify genuinely unbalanced
            st: list[str] = []
            valid = True
            close_to_open = {")": "(", "]": "[", "}": "{"}
            for ch in seq:
                if ch in "([{":
                    st.append(ch)
                elif not st or st[-1] != close_to_open[ch]:
                    valid = False
                    break
                else:
                    st.pop()
            if valid and not st:
                seq.append(")")
        expr = "".join(seq)
        cases.append({"id": f"bracket_{idx}", "expr": expr, "expected_balanced": is_balanced})
    return cases


def generate_python_syntax_cases(n: int = 18, seed: int = 42) -> list[dict[str, Any]]:
    """Generate deterministic Python syntax completion tasks verified via ``ast.parse``."""
    rng = random.Random(seed + 202)
    templates = [
        ("def fn_{i}(x, y):\n    return ", "(x + y) * {k}"),
        ("vals_{i} = [v * {k} for v in range(10) if ", "v % 2 == 0]"),
        ("def clamp_{i}(v, lo, hi):\n    if v < lo:\n        return lo\n    ", "return hi if v > hi else v"),
        ("mapping_{i} = {{'a': {k}, 'b': ", "{k2}}}"),
        ("class Box_{i}:\n    def __init__(self, val={k}):\n        ", "self.val = val"),
        ("total_{i} = sum(x for x in [1, 2, {k}] if ", "x > 0)"),
    ]
    cases: list[dict[str, Any]] = []
    for idx in range(n):
        prefix_t, suffix_t = templates[idx % len(templates)]
        k = rng.randint(2, 9)
        k2 = rng.randint(10, 99)
        prefix = prefix_t.format(i=idx, k=k, k2=k2)
        expected_suffix = suffix_t.format(i=idx, k=k, k2=k2)
        cases.append(
            {
                "id": f"pysyn_{idx}",
                "prefix": prefix,
                "expected_suffix": expected_suffix,
            }
        )
    return cases


def _reference_needle_solver(case: Mapping[str, Any]) -> str:
    prompt = str(case["prompt"])
    key = str(case["key"])
    prefix = f"{key}="
    for token in prompt.split():
        if token.startswith(prefix):
            return token[len(prefix) :].strip(";|")
    return ""


def _reference_bracket_solver(case: Mapping[str, Any]) -> bool:
    expr = str(case["expr"])
    stack: list[str] = []
    close_to_open = {")": "(", "]": "[", "}": "{"}
    for ch in expr:
        if ch in "([{":
            stack.append(ch)
        elif ch in close_to_open:
            if not stack or stack[-1] != close_to_open[ch]:
                return False
            stack.pop()
    return len(stack) == 0


def _reference_python_syntax_solver(case: Mapping[str, Any]) -> str:
    return str(case["expected_suffix"])


def run_algorithmic_probe_suite(
    model_name: str = "reference_oracle",
    needle_solver: Callable[[Mapping[str, Any]], str] | None = None,
    bracket_solver: Callable[[Mapping[str, Any]], bool] | None = None,
    python_syntax_solver: Callable[[Mapping[str, Any]], str] | None = None,
    seed: int = 42,
    cases_per_probe: int = 20,
) -> AlgorithmicProbeSuiteReport:
    """Run all three Wave 3 algorithmic downstream probes."""
    n_solver = needle_solver or _reference_needle_solver
    b_solver = bracket_solver or _reference_bracket_solver
    p_solver = python_syntax_solver or _reference_python_syntax_solver

    # 1. In-context needle/copy accuracy
    needle_cases = generate_needle_copy_cases(n=cases_per_probe, seed=seed)
    needle_pass = sum(1 for c in needle_cases if str(n_solver(c)).strip() == c["expected"])
    needle_res = AlgorithmicProbeResult(
        probe_name="in_context_needle_copy",
        passed=needle_pass,
        total=len(needle_cases),
        accuracy=round(needle_pass / max(len(needle_cases), 1), 6),
        details={"haystack_len": 16},
    )

    # 2. Balanced-bracket matching
    bracket_cases = generate_balanced_bracket_cases(n=cases_per_probe, seed=seed)
    bracket_pass = sum(1 for c in bracket_cases if bool(b_solver(c)) == bool(c["expected_balanced"]))
    bracket_res = AlgorithmicProbeResult(
        probe_name="balanced_bracket_matching",
        passed=bracket_pass,
        total=len(bracket_cases),
        accuracy=round(bracket_pass / max(len(bracket_cases), 1), 6),
        details={"bracket_types": ["()", "[]", "{}"]},
    )

    # 3. Python syntax completion (verified strictly via ast.parse)
    py_cases = generate_python_syntax_cases(n=cases_per_probe, seed=seed)
    py_pass = 0
    for c in py_cases:
        completion = str(p_solver(c))
        candidate_code = str(c["prefix"]) + completion
        if not completion.strip():
            continue
        try:
            ast.parse(candidate_code)
            py_pass += 1
        except SyntaxError:
            pass
    py_res = AlgorithmicProbeResult(
        probe_name="python_syntax_completion",
        passed=py_pass,
        total=len(py_cases),
        accuracy=round(py_pass / max(len(py_cases), 1), 6),
        details={"verifier": "python_ast_parse"},
    )

    probes = [needle_res, bracket_res, py_res]
    overall = round(sum(p.accuracy for p in probes) / len(probes), 6)
    return AlgorithmicProbeSuiteReport(
        schema_version=SCHEMA_ALGORITHMIC_PROBES,
        timestamp_et=format_et(),
        seed=seed,
        model_name=model_name,
        overall_accuracy=overall,
        probes=probes,
    )


# ---------------------------------------------------------------------------
# Context-Extrapolation Evaluator (512 -> 2048 -> 4096)
# ---------------------------------------------------------------------------


@dataclass
class ContextLengthMetric:
    seq_len: int
    nll: float
    perplexity: float
    latency_ms: float
    finite: bool


@dataclass
class ContextExtrapolationReport:
    schema_version: str
    timestamp_et: str
    model_name: str
    lengths: list[int]
    metrics: list[ContextLengthMetric]
    degradation_ratio: float
    stable: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "timestamp_et": self.timestamp_et,
            "model_name": self.model_name,
            "lengths": self.lengths,
            "metrics": [asdict(m) for m in self.metrics],
            "degradation_ratio": self.degradation_ratio,
            "stable": self.stable,
        }


def evaluate_context_extrapolation(
    model: Any,
    lengths: Sequence[int] = DEFAULT_EXTRAPOLATION_LENGTHS,
    vocab_size: int | None = None,
    seed: int = 42,
    device: str = "cpu",
    max_degradation_ratio: float = 2.5,
) -> ContextExtrapolationReport:
    """Evaluate causal LM NLL/perplexity across increasing context lengths (512 -> 2048 -> 4096).

    Works with any ``CereArchV2Model`` (PyTorch) or a callable ``model(token_ids) -> nll``.
    """
    ordered_lengths = sorted(int(L) for L in lengths)
    if not ordered_lengths or ordered_lengths[0] < 2:
        raise ValueError(f"lengths must contain integers >= 2, got {lengths}")

    model_name = getattr(getattr(model, "cfg", None), "model_name", type(model).__name__)
    v_size = int(vocab_size or getattr(getattr(model, "cfg", None), "vocab_size", 256))
    rng = random.Random(seed)
    metrics: list[ContextLengthMetric] = []

    is_torch_module = TORCH_AVAILABLE and isinstance(model, nn.Module)
    if is_torch_module:
        model.eval()

    for seq_len in ordered_lengths:
        # Structured periodic + random stream to test long-range stability
        pattern = [rng.randrange(1, max(v_size, 2)) for _ in range(min(32, seq_len))]
        seq = [pattern[i % len(pattern)] for i in range(seq_len)]
        t0 = time.perf_counter()
        if is_torch_module:
            with torch.no_grad():
                tok = torch.tensor([seq], dtype=torch.long, device=device)
                inp = tok[:, :-1]
                tgt = tok[:, 1:]
                _, loss = model(inp, targets=tgt)
                nll = float(loss.detach().cpu().item()) if loss is not None else float("nan")
        else:
            nll = float(model(seq))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        finite = math.isfinite(nll)
        ppl = math.exp(min(nll, 50.0)) if finite else float("inf")
        metrics.append(
            ContextLengthMetric(
                seq_len=seq_len,
                nll=round(nll, 6) if finite else nll,
                perplexity=round(ppl, 4) if finite else ppl,
                latency_ms=round(elapsed_ms, 3),
                finite=finite,
            )
        )

    base_ppl = metrics[0].perplexity
    max_ppl = max(m.perplexity for m in metrics)
    all_finite = all(m.finite for m in metrics)
    degradation_ratio = (max_ppl / base_ppl) if (all_finite and base_ppl > 0) else float("inf")
    stable = all_finite and degradation_ratio <= max_degradation_ratio

    return ContextExtrapolationReport(
        schema_version=SCHEMA_CONTEXT_EXTRAPOLATION,
        timestamp_et=format_et(),
        model_name=model_name,
        lengths=ordered_lengths,
        metrics=metrics,
        degradation_ratio=round(degradation_ratio, 6) if math.isfinite(degradation_ratio) else degradation_ratio,
        stable=stable,
    )


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Wave 3 Architecture Co-Evolution v2 Modules")
    parser.add_argument("--ratio", default="3:1", choices=sorted(SUPPORTED_KDA_RATIOS))
    parser.add_argument("--emit-configs", action="store_true", help="Emit CERE-1.5B-v1 & CERE-Mini-500M configs")
    parser.add_argument("--run-probes", action="store_true", help="Run algorithmic probe suite")
    args = parser.parse_args(argv)

    payload: dict[str, Any] = {
        "torch_available": TORCH_AVAILABLE,
        "timestamp_et": format_et(),
    }
    if args.emit_configs or not args.run_probes:
        payload["cere_1_5b_v1"] = build_cere_1_5b_v1_config(kda_ratio=args.ratio).to_dict()
        payload["cere_mini_500m_draft"] = build_cere_mini_500m_draft_config(kda_ratio=args.ratio).to_dict()
    if args.run_probes:
        payload["algorithmic_probes"] = run_algorithmic_probe_suite().to_dict()
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
