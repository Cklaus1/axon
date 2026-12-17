#!/usr/bin/env python3
"""smallmodel_arch_bench: ~50M Parameter Architecture Benchmark — ArchSpec Toggles + Leaderboard.

Benchmarks frontier-inspired ~50M-parameter decoder architectures on the Axon repo corpus under
identical training conditions (same seed, same train/val batches, WSD schedule, AdamW + optional
Muon) and emits a ranked leaderboard (best_val_loss ascending, ties by wall_s) plus fastest_to_target
and fastest_decode winners.

Every architecture is ONE `ArchSpec` — a frozen dataclass of orthogonal toggles (attention family,
MLP family, norm/pos/embed/residual/softcap/loop/MTP/concept levers) — described in `ARCH_SPECS`.
Preset tiers: `historical`, `frontier_baseline`, `inspired_iteration`, and `evolved` (discovered
candidates produced by `--evolve`). Highlights of the preset surface:

  - nanogpt_vanilla     : learned absolute positions + LayerNorm + GELU MLP + full causal attention.
  - llama3_dense_gqa    : GQA 4:1 + RoPE + RMSNorm + dense SwiGLU + standard residuals (GQA reference).
  - qwen3_dense_qknorm  : GQA 4:1 + QK-Norm + RoPE + dense SwiGLU.
  - mixtral_sparse_moe  : GQA + RoPE + Top-2 sparse MoE WITHOUT a shared expert.
  - qwen4_gdn_hc        : 3:1 GatedDeltaNet : full attention (QSA) + 4-stream Hyper-Connections + SwiGLU.
  - deepseek_mla_moe    : Multi-Head Latent Attention (compressed KV latent, RoPE on Q/K) + fine-grained
                          MoE (8 routed top-2 + 1 shared expert).
  - gemma4_swa_ve       : 3:1 sliding-window : global attention + low-rank VE + logit softcap + SwiGLU + QK-Norm.
  - pure_gdn_linear     : 100% GatedDeltaNet (no QSA layers) + SwiGLU; zero growing KV per token.
  - axon_dense_baseline / looped_depth_l2 / axon_mtp2 / concept_patch_hnet / axon_frontier_synth:
                          inspired-iteration presets (U-Net skips, weight-tied loop, MTP-2 head,
                          stride-4 causal concept backbone, and their combined synthesis).
  - qwen4_concept_gdn_hc: 3:1 GDN:QSA + 4-stream HC + stride-4 ConceptPatch + SwiGLU + MTP-2.

`--ablate ARCH` runs 1-factor-at-a-time toggle ablations off the preset and renders a marginal
attribution table (delta_val_bpb, delta_2x_ctx_bpb, delta_kv_bytes, delta_decode_ms). `--evolve`
runs a data-driven mutate/crossover loop seeded from the leaderboard's top-2 and appends discovered
`evolved` specs to the board.

STRICT SAFETY:
  - GPU 0 ONLY. ``assert_gpu0_only`` raises ValueError for ``cuda:1``, ``gpu1``, ``cere-t4``,
    ``:18307``, ``:18308`` (and any device index > 0). The CUDA context is pinned to device 0 via
    ``torch.cuda.set_device(0)`` before any allocation; nothing ever touches GPU 1.
  - Immutable reference telemetry (e.g. ``trainbench_*``) is never written; ``_check_forbidden_write``
    blocks any mutation attempt against those names.
  - Default output dir is /var/lib/axon-forge/telemetry; outputs are emitted only with --write.

Usage:
  python3 smallmodel_arch_bench.py --self-test
  python3 smallmodel_arch_bench.py --profile frontier-50m --archs axon_dense_baseline,qwen4_gdn_hc
  python3 smallmodel_arch_bench.py --profile smoke --device cuda:0 --write --json
  python3 smallmodel_arch_bench.py --ablate qwen4_gdn_hc --profile smoke
  python3 smallmodel_arch_bench.py --evolve --evolve-budget 6 --profile smoke
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import json
import math
import os
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

try:  # module-level nn alias for block base classes (RMSNorm/Block/... subclass nn.Module).
    import torch.nn as nn  # type: ignore
    _MODULE_BASE: type = nn.Module
except Exception:  # pragma: no cover - torch always present at runtime
    nn = None
    _MODULE_BASE = object

ET = ZoneInfo("America/New_York")
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_AXON_REPO = Path("/home/cklaus/projects/axon")

# Safety tokens: any device/reference naming GPU 1 or the GPU-1 production endpoint is refused.
FORBIDDEN_GPU1_TOKENS = ("cuda:1", "gpu1", "cere-t4", ":18307", ":18308", "gpu-1", "prod-t4", "cuda1")

# Immutable reference telemetry names this harness must NEVER write (read-only reference allowed).
FORBIDDEN_WRITE_PATHS = (
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
    "axon_tools_perf_baseline.json",
)
REFERENCE_BASELINE_PATH = DEFAULT_TELEMETRY_DIR / "trainbench_track_b_baseline.json"


# ----------------------------------------------------------------------------------
# ArchSpec: orthogonal, composable architecture toggles
# ----------------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class ArchSpec:
    """Any benchmarked architecture, described purely by orthogonal toggles.

    attn_type:     'mha' | 'gqa' | 'mla' | 'swa_global_3to1' | 'gdn_qsa_3to1' | 'pure_gdn'
    mlp_type:      'gelu' | 'relu2' | 'swiglu' | 'moe_top2' | 'moe_shared_top2'
    norm_type:     'layernorm' | 'rmsnorm'
    pos_type:      'learned_abs' | 'rope'
    residual_type: 'standard' | 'unet_skips' | 'hyper_conn_4'
    concept_patch: 1 = none, 4 = stride-4 causal concept backbone.
    loop_passes:   1 = no weight-tied loop, 2 = looped middle block with depth-conditioned norms.
    mtp_heads:     1 or 2 (auxiliary next-next-token head when 2).
    """

    name: str
    family_tier: str  # 'historical' | 'frontier_baseline' | 'inspired_iteration' | 'evolved'
    attn_type: str = "mha"
    mlp_type: str = "gelu"
    norm_type: str = "layernorm"
    pos_type: str = "learned_abs"
    qk_norm: bool = False
    residual_type: str = "standard"
    value_embeds: bool = False
    logit_softcap: float | None = None
    loop_passes: int = 1
    mtp_heads: int = 1
    concept_patch: int = 1
    use_muon: bool = True

    def toggle_signature(self) -> tuple:
        """Stable dedup signature over every toggle except name/tier/muon (evolution dedup key)."""
        return tuple(getattr(self, f.name) for f in dataclasses.fields(self)
                     if f.name not in ("name", "family_tier", "use_muon"))

    def active_features(self) -> list[str]:
        """Human-readable list of the non-default toggles this spec activates."""
        out: list[str] = []
        if self.attn_type != "mha":
            out.append(f"attn={self.attn_type}")
        if self.mlp_type != "gelu":
            out.append(f"mlp={self.mlp_type}")
        if self.norm_type != "layernorm":
            out.append(f"norm={self.norm_type}")
        if self.pos_type != "learned_abs":
            out.append(f"pos={self.pos_type}")
        if self.qk_norm:
            out.append("qk_norm")
        if self.residual_type != "standard":
            out.append(f"residual={self.residual_type}")
        if self.value_embeds:
            out.append("value_embeds")
        if self.logit_softcap is not None:
            out.append(f"softcap={self.logit_softcap}")
        if self.loop_passes != 1:
            out.append(f"loop_passes={self.loop_passes}")
        if self.mtp_heads != 1:
            out.append(f"mtp_heads={self.mtp_heads}")
        if self.concept_patch != 1:
            out.append(f"concept_patch={self.concept_patch}")
        return out


def _gqa_kv_scale(n_embd: int, n_head: int) -> float:
    """Fraction of KV bytes a 4:1 GQA head-group layout stores relative to full MHA."""
    return float(max(1, n_head // 4)) / float(max(1, n_head))


ARCH_SPECS: dict[str, ArchSpec] = {
    # ---- historical ----
    "nanogpt_vanilla": ArchSpec(
        name="nanogpt_vanilla", family_tier="historical",
        attn_type="mha", mlp_type="gelu", norm_type="layernorm", pos_type="learned_abs",
    ),
    # ---- frontier baselines ----
    "llama3_dense_gqa": ArchSpec(
        name="llama3_dense_gqa", family_tier="frontier_baseline",
        attn_type="gqa", mlp_type="swiglu", norm_type="rmsnorm", pos_type="rope",
    ),
    "qwen3_dense_qknorm": ArchSpec(
        name="qwen3_dense_qknorm", family_tier="frontier_baseline",
        attn_type="gqa", mlp_type="swiglu", norm_type="rmsnorm", pos_type="rope", qk_norm=True,
    ),
    "mixtral_sparse_moe": ArchSpec(
        name="mixtral_sparse_moe", family_tier="frontier_baseline",
        attn_type="gqa", mlp_type="moe_top2", norm_type="rmsnorm", pos_type="rope",
    ),
    "qwen4_gdn_hc": ArchSpec(
        name="qwen4_gdn_hc", family_tier="frontier_baseline",
        attn_type="gdn_qsa_3to1", mlp_type="swiglu", norm_type="rmsnorm", pos_type="rope",
        residual_type="hyper_conn_4",
    ),
    "deepseek_mla_moe": ArchSpec(
        name="deepseek_mla_moe", family_tier="frontier_baseline",
        attn_type="mla", mlp_type="moe_shared_top2", norm_type="rmsnorm", pos_type="rope",
    ),
    "gemma4_swa_ve": ArchSpec(
        name="gemma4_swa_ve", family_tier="frontier_baseline",
        attn_type="swa_global_3to1", mlp_type="swiglu", norm_type="rmsnorm", pos_type="rope",
        qk_norm=True, value_embeds=True, logit_softcap=30.0,
    ),
    "pure_gdn_linear": ArchSpec(
        name="pure_gdn_linear", family_tier="frontier_baseline",
        attn_type="pure_gdn", mlp_type="swiglu", norm_type="rmsnorm", pos_type="rope",
    ),
    # ---- inspired iterations ----
    "axon_dense_baseline": ArchSpec(
        name="axon_dense_baseline", family_tier="inspired_iteration",
        attn_type="mha", mlp_type="relu2", norm_type="rmsnorm", pos_type="rope",
        qk_norm=True, residual_type="unet_skips", value_embeds=True, logit_softcap=30.0,
    ),
    "looped_depth_l2": ArchSpec(
        name="looped_depth_l2", family_tier="inspired_iteration",
        attn_type="mha", mlp_type="swiglu", norm_type="rmsnorm", pos_type="rope",
        qk_norm=True, loop_passes=2,
    ),
    "axon_mtp2": ArchSpec(
        name="axon_mtp2", family_tier="inspired_iteration",
        attn_type="mha", mlp_type="relu2", norm_type="rmsnorm", pos_type="rope",
        qk_norm=True, logit_softcap=30.0, mtp_heads=2,
    ),
    "concept_patch_hnet": ArchSpec(
        name="concept_patch_hnet", family_tier="inspired_iteration",
        attn_type="mha", mlp_type="swiglu", norm_type="rmsnorm", pos_type="rope",
        qk_norm=True, concept_patch=4,
    ),
    "axon_frontier_synth": ArchSpec(
        name="axon_frontier_synth", family_tier="inspired_iteration",
        attn_type="gdn_qsa_3to1", mlp_type="moe_shared_top2", norm_type="rmsnorm", pos_type="rope",
        residual_type="hyper_conn_4", value_embeds=True, logit_softcap=30.0, mtp_heads=2,
    ),
    "qwen4_concept_gdn_hc": ArchSpec(
        name="qwen4_concept_gdn_hc", family_tier="inspired_iteration",
        attn_type="gdn_qsa_3to1", mlp_type="swiglu", norm_type="rmsnorm", pos_type="rope",
        residual_type="hyper_conn_4", mtp_heads=2, concept_patch=4,
    ),
}

# Full compatibility surface for every consumer of the previous arch list.
ARCH_NAMES = tuple(ARCH_SPECS.keys())


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def assert_gpu0_only(target: str) -> None:
    """Raise ValueError if `target` names GPU 1 / the GPU-1 production endpoint in any form."""
    low = str(target).lower()
    for bad in FORBIDDEN_GPU1_TOKENS:
        if bad in low:
            raise ValueError(f"smallmodel_arch_bench refuses GPU 1 reference: {target!r}")
    # Any explicit cuda device index other than 0 is refused too.
    if "cuda" in low and ":" in low:
        tail = low.split("cuda:")[-1]
        digits = ""
        for ch in tail:
            if ch.isdigit():
                digits += ch
            else:
                break
        if digits and int(digits) != 0:
            raise ValueError(f"smallmodel_arch_bench refuses non-zero CUDA device: {target!r}")


@dataclasses.dataclass(frozen=True)
class Profile:
    name: str
    n_layer: int
    n_head: int
    n_embd: int
    seq_len: int
    vocab_size: int
    batch_size: int
    steps: int
    target_val_loss: float

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


PROFILES: dict[str, Profile] = {
    "smoke": Profile("smoke", n_layer=4, n_head=4, n_embd=128, seq_len=128, vocab_size=256,
                     batch_size=4, steps=8, target_val_loss=4.5),
    "scale-15m": Profile("scale-15m", n_layer=8, n_head=6, n_embd=384, seq_len=512, vocab_size=16384,
                         batch_size=8, steps=100, target_val_loss=2.6),
    "frontier-50m": Profile("frontier-50m", n_layer=12, n_head=8, n_embd=512, seq_len=512,
                            vocab_size=32768, batch_size=8, steps=120, target_val_loss=2.5),
    "scale-150m": Profile("scale-150m", n_layer=16, n_head=12, n_embd=768, seq_len=512,
                          vocab_size=32768, batch_size=4, steps=100, target_val_loss=2.4),
}


# ----------------------------------------------------------------------------------
# Corpus loader
# ----------------------------------------------------------------------------------
def _collect_source_files(corpus_dir: Path) -> list[Path]:
    out: list[Path] = []
    for child in sorted(corpus_dir.rglob("*")):
        if not child.is_file():
            continue
        if child.suffix not in (".py", ".rs"):
            continue
        parts = set(child.parts)
        if any(p in parts for p in ("__pycache__", ".git", "target", ".venv", "node_modules")):
            continue
        out.append(child)
    return out


def load_corpus(repo_root: Path = DEFAULT_AXON_REPO, max_bytes: int = 4_000_000) -> bytes:
    """Deterministic sorted concatenation of .py/.rs sources under forge_inkling_eval/ and crates/,
    capped at ~max_bytes (tail kept, so the cap always lands on full files)."""
    buf = bytearray()
    for base in (repo_root / "tools" / "forge_inkling_eval", repo_root / "crates"):
        if not base.is_dir():
            continue
        for p in _collect_source_files(base):
            try:
                data = p.read_bytes()
            except OSError:
                continue
            buf.extend(data)
            if len(buf) >= max_bytes:
                break
        if len(buf) >= max_bytes:
            break
    return bytes(buf[-max_bytes:]) if len(buf) > max_bytes else bytes(buf)


def _byte_tokenizer() -> Callable[[bytes, int], list[int]]:
    def enc(raw: bytes, vocab_size: int) -> list[int]:
        return [b % vocab_size for b in raw]
    return enc


def _bpe_tokenizer(tokenizer_path: Path | None) -> Callable[[bytes, int], list[int]] | None:
    """Return a BPE encode fn via tokenizers.Tokenizer, or None if unavailable (clean fallback)."""
    if tokenizer_path is None or not Path(tokenizer_path).is_file():
        return None
    try:
        from tokenizers import Tokenizer  # type: ignore
    except Exception:
        return None
    try:
        tok = Tokenizer.from_file(str(tokenizer_path))
    except Exception:
        return None

    def enc(raw: bytes, _vs: int) -> list[int]:
        return tok.encode(raw.decode("utf-8", errors="replace")).ids
    return enc


@dataclasses.dataclass
class Split:
    train: list[int]
    val: list[int]
    corpus_sha256: str
    mode_used: str
    bytes_per_token: float = 1.0


def build_split(raw: bytes, profile: Profile, corpus_mode: str,
                tokenizer_path: Path | None = None) -> Split:
    """Deterministic 90/10 token split with corpus_sha256 over the raw corpus bytes."""
    enc: Callable[[bytes, int], list[int]] | None = None
    mode_used = corpus_mode
    used_bpe = False
    if corpus_mode == "bpe":
        enc = _bpe_tokenizer(tokenizer_path)
        if enc is not None:
            used_bpe = True
        else:
            mode_used = "byte (bpe unavailable: clean fallback)"
    if enc is None:
        enc = _byte_tokenizer()
        if corpus_mode == "bpe":
            mode_used = "byte (bpe unavailable: clean fallback)"
        else:
            mode_used = "byte"
    tokens = enc(raw, profile.vocab_size)
    if not used_bpe:
        tokens = [t % profile.vocab_size for t in tokens]
    else:
        tokens = [t % profile.vocab_size for t in tokens] or [0]
    bpt = (len(raw) / float(max(1, len(tokens)))) if used_bpe else 1.0
    split = max(1, int(len(tokens) * 0.90))
    return Split(train=tokens[:split], val=tokens[split:] or tokens[:1],
                 corpus_sha256=hashlib.sha256(raw).hexdigest()[:16], mode_used=mode_used,
                 bytes_per_token=bpt)


def make_batches(tokens: list[int], seq_len: int, batch_size: int,
                 device: str, shuffle: bool, seed: int) -> list[Any]:
    """Non-overlapping contiguous chunks of `seq_len` tokens, packed into batches of `batch_size`.
    Deterministic: shuffle uses a local Generator seeded by `seed` (never the global RNG)."""
    import torch
    if not tokens:
        return []
    t = torch.tensor(tokens, dtype=torch.long)
    n_full = (len(t) // seq_len) * seq_len
    t = t[:n_full].view(-1, seq_len)
    if t.shape[0] < 2:
        return []
    if shuffle:
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(t.shape[0], generator=g)
        t = t[perm]
    batches = [t[i:i + batch_size] for i in range(0, t.shape[0] - 1, batch_size)]
    return [b.to(device) for b in batches]


# ----------------------------------------------------------------------------------
# Building blocks
# ----------------------------------------------------------------------------------
def _rms_norm(x: Any, weight: Any, eps: float = 1e-6) -> Any:
    import torch
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * weight


class RMSNorm(_MODULE_BASE):
    def __init__(self, dim: int):
        super().__init__()
        import torch
        import torch.nn as nn
        self.weight = nn.Parameter(torch.ones(dim))
        self._eps = 1e-6

    def forward(self, x: Any) -> Any:
        return _rms_norm(x, self.weight, self._eps)


def _rope_cos_sin(T: int, head_dim: int, device: Any, dtype: Any) -> tuple[Any, Any]:
    import torch
    half = head_dim // 2
    freqs = 1.0 / (10000.0 ** (torch.arange(0, half, device=device, dtype=torch.float32) / max(half, 1)))
    pos = torch.arange(T, device=device, dtype=torch.float32)
    ang = torch.outer(pos, freqs)
    return ang.cos().to(dtype)[None, None, :, :], ang.sin().to(dtype)[None, None, :, :]


def _apply_rope(x: Any, cos: Any, sin: Any) -> Any:
    import torch
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:2 * half]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def _swiglu_inner(x: Any, w1: Any, w3: Any, w2: Any) -> Any:
    import torch.nn.functional as F
    return F.linear(F.silu(F.linear(x, w3)) * F.linear(x, w1), w2)


def _gelu_mlp(x: Any, fc: Any, proj: Any, relu2: bool) -> Any:
    import torch.nn.functional as F
    h = F.linear(x, fc)
    h = F.relu(h).square() if relu2 else F.gelu(h)
    return F.linear(h, proj)


class CausalSelfAttention(_MODULE_BASE):
    """Full causal attention with optional QK-Norm, RoPE, sliding window, low-rank VE mixing,
    and 4:1 grouped-query KV heads (`n_kv_heads = max(1, n_head // 4)`)."""

    def __init__(self, n_embd: int, n_head: int, use_qk_norm: bool = True, use_rope: bool = True,
                 n_kv_heads: int | None = None):
        super().__init__()
        import torch
        import torch.nn as nn
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.use_qk_norm = use_qk_norm
        self.use_rope = use_rope
        self.n_kv_heads = max(1, min(n_head, n_kv_heads if n_kv_heads is not None else n_head))
        self.q = nn.Linear(n_embd, n_head * self.head_dim, bias=False)
        self.k = nn.Linear(n_embd, self.n_kv_heads * self.head_dim, bias=False)
        self.v = nn.Linear(n_embd, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_embd, n_embd, bias=False)

    def forward(self, x: Any, window: int | None = None, ve_embed: Any = None) -> Any:
        import torch
        import torch.nn.functional as F
        B, T, C = x.shape
        q = self.q(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if ve_embed is not None:
            # value-embedding stream is per-query-head; project its grouped KV slice to match k/v.
            h = self.n_head // self.n_kv_heads if self.n_head % self.n_kv_heads == 0 else 1
            v_full = ve_embed.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
            v = v + F.pad(v_full.reshape(B, self.n_kv_heads, h, self.head_dim)
                          .mean(dim=2).flatten(2), (0, 0))
        if self.use_qk_norm:
            q = _rms_norm(q, torch.ones(self.head_dim, device=q.device, dtype=q.dtype))
            k = _rms_norm(k, torch.ones(self.head_dim, device=k.device, dtype=k.dtype))
        if self.use_rope:
            cos, sin = _rope_cos_sin(T, self.head_dim, x.device, q.dtype)
            q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
        # Repeat-interleave the grouped KV heads up to n_head (sdpa kernel handles the broadcast).
        reps = self.n_head // self.n_kv_heads
        k_full = k.repeat_interleave(reps, dim=1) if reps > 1 else k
        v_full = v.repeat_interleave(reps, dim=1) if reps > 1 else v
        if window is not None and window < T:
            pos = torch.arange(T, device=x.device)
            mask = (pos[:, None] >= pos[None, :]) & ((pos[:, None] - pos[None, :]) < window)
            y = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=mask, is_causal=False)
        else:
            y = F.scaled_dot_product_attention(q, k_full, v_full, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(y)


class Block(_MODULE_BASE):
    """Pre-norm attention + MLP residual block. MLP family, attention family (mha/gqa), sliding
    window, QK-Norm, RoPE and norm type are all data-driven toggles from the ArchSpec."""

    def __init__(self, cfg: Profile, spec: ArchSpec, window: int | None = None):
        super().__init__()
        import torch.nn as nn
        self.spec = spec
        self.window = window
        n_kv = max(1, cfg.n_head // 4) if spec.attn_type == "gqa" else None
        self.attn = CausalSelfAttention(cfg.n_embd, cfg.n_head, use_qk_norm=spec.qk_norm,
                                        use_rope=spec.pos_type == "rope", n_kv_heads=n_kv)
        norm = nn.LayerNorm(cfg.n_embd) if spec.norm_type == "layernorm" else RMSNorm(cfg.n_embd)
        self.ln1 = norm
        self.ln2 = norm
        if spec.mlp_type == "swiglu":
            inter = int((cfg.n_embd * 8) // 3)
            inter = max(64, (inter + 63) // 64 * 64)
            self.w1 = nn.Linear(cfg.n_embd, inter, bias=False)  # gate
            self.w3 = nn.Linear(cfg.n_embd, inter, bias=False)  # up
            self.w2 = nn.Linear(inter, cfg.n_embd, bias=False)  # down
        else:
            self.relu2 = spec.mlp_type == "relu2"
            self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=False)
            self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=False)

    def forward(self, x: Any, ve_embed: Any = None) -> Any:
        x = x + self.attn(self.ln1(x), window=self.window, ve_embed=ve_embed)
        if self.spec.mlp_type == "swiglu":
            x = x + _swiglu_inner(self.ln2(x), self.w1.weight, self.w3.weight, self.w2.weight)
        else:
            x = x + _gelu_mlp(self.ln2(x), self.fc.weight, self.proj.weight, self.relu2)
        return x


class GatedDeltaNet(_MODULE_BASE):
    """Linear-attention block. Uses fla.layers.GatedDeltaNet on CUDA when available, else a clean
    deterministic fallback: causal gated depthwise Conv1d + linear (no extra deps)."""

    def __init__(self, cfg: Profile, use_cuda: bool, layer_idx: int = 0):
        super().__init__()
        import torch.nn as nn
        self.cfg = cfg
        self.use_fla = False
        self._fla = None
        if use_cuda:
            os.environ.setdefault("TRITON_CACHE_DIR", "/var/cache/axon-triton")
            try:
                from fla.layers import GatedDeltaNet as _FlaGDN  # type: ignore
                self._fla = _FlaGDN
                self.use_fla = True
            except Exception:
                self.use_fla = False
        if self.use_fla:
            self.inner = self._fla(
                hidden_size=cfg.n_embd,
                expand_v=1.0,
                head_dim=cfg.n_embd // cfg.n_head,
                num_heads=cfg.n_head,
                mode="chunk",
                use_gate=True,
                use_short_conv=True,
                layer_idx=layer_idx,
            )
        else:
            self.in_proj = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)  # q,k,v
            self.conv = nn.Conv1d(cfg.n_embd, cfg.n_embd, kernel_size=4, groups=cfg.n_embd,
                                  padding=3, bias=False)
            self.gate = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
            self.out = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)

    def forward(self, x: Any) -> Any:
        import torch
        B, T, C = x.shape
        if self.use_fla:
            res = self.inner(x)
            return res[0] if isinstance(res, tuple) else res
        qkv = self.in_proj(x)
        q, k, v = qkv.chunk(3, dim=-1)
        # causal gated depthwise conv over the value stream
        vc = self.conv(v.transpose(1, 2))[..., :T].transpose(1, 2)
        gate = torch.sigmoid(self.gate(x))
        y = self.out(q * (vc * gate))
        return y


class GDNBlock(_MODULE_BASE):
    """GatedDeltaNet (linear attention) + spec.mlp_type MLP, pre-norm, optional MoE MLP."""

    def __init__(self, cfg: Profile, spec: ArchSpec, use_cuda: bool, layer_idx: int = 0):
        super().__init__()
        import torch.nn as nn
        self.spec = spec
        norm = nn.LayerNorm(cfg.n_embd) if spec.norm_type == "layernorm" else RMSNorm(cfg.n_embd)
        self.ln1 = norm
        self.gdn = GatedDeltaNet(cfg, use_cuda, layer_idx=layer_idx)
        self.ln2 = norm
        if spec.mlp_type == "moe_shared_top2":
            self.moe = FineGrainedMoE(cfg, use_shared=True)
        elif spec.mlp_type == "moe_top2":
            self.moe = FineGrainedMoE(cfg, use_shared=False)
        else:
            self.moe = None
        inter = int((cfg.n_embd * 8) // 3)
        inter = max(64, (inter + 63) // 64 * 64)
        self.w1 = nn.Linear(cfg.n_embd, inter, bias=False)
        self.w3 = nn.Linear(cfg.n_embd, inter, bias=False)
        self.w2 = nn.Linear(inter, cfg.n_embd, bias=False)

    def forward(self, x: Any) -> Any:
        x = x + self.gdn(self.ln1(x))
        if self.moe is not None:
            x = x + self.moe(self.ln2(x))
        else:
            x = x + _swiglu_inner(self.ln2(x), self.w1.weight, self.w3.weight, self.w2.weight)
        return x


class FineGrainedMoE(_MODULE_BASE):
    """Fine-grained routed SwiGLU experts (top-2) with an optional always-active shared expert,
    aux-loss-free bias balancing. `use_shared=False` yields sparse-Mixtral-style MoE."""

    def __init__(self, cfg: Profile, n_experts: int = 8, top_k: int = 2, use_shared: bool = True):
        super().__init__()
        import torch
        import torch.nn as nn
        self.cfg = cfg
        self.n_experts = n_experts
        self.top_k = top_k
        self.use_shared = use_shared
        self.expert_inter = cfg.n_embd
        self.shared_inter = cfg.n_embd * 2
        self.gate = nn.Linear(cfg.n_embd, n_experts, bias=False)
        self.register_buffer("bias", torch.zeros(n_experts))  # aux-loss-free balancing bias
        self._w1 = nn.ParameterList([
            nn.Parameter(torch.randn(self.expert_inter, cfg.n_embd) * 0.02) for _ in range(n_experts)])
        self._w3 = nn.ParameterList([
            nn.Parameter(torch.randn(self.expert_inter, cfg.n_embd) * 0.02) for _ in range(n_experts)])
        self._w2 = nn.ParameterList([
            nn.Parameter(torch.randn(cfg.n_embd, self.expert_inter) * 0.02) for _ in range(n_experts)])
        if use_shared:
            self.shared_w1 = nn.Parameter(torch.randn(self.shared_inter, cfg.n_embd) * 0.02)
            self.shared_w3 = nn.Parameter(torch.randn(self.shared_inter, cfg.n_embd) * 0.02)
            self.shared_w2 = nn.Parameter(torch.randn(cfg.n_embd, self.shared_inter) * 0.02)

    def forward(self, x: Any) -> Any:
        import torch
        import torch.nn.functional as F
        B, T, C = x.shape
        flat = x.reshape(-1, C)
        raw_logits = self.gate(flat)
        sel_logits = raw_logits + self.bias.to(raw_logits.dtype)
        _, topk_idx = torch.topk(sel_logits, self.top_k, dim=-1)
        topk_val = raw_logits.gather(1, topk_idx)
        topk_w = F.softmax(topk_val, dim=-1)
        if self.use_shared:
            out = _swiglu_inner(flat, self.shared_w1, self.shared_w3, self.shared_w2)
        else:
            out = torch.zeros_like(flat)
        counts = torch.zeros(self.n_experts, device=flat.device, dtype=torch.float32)
        for e in range(self.n_experts):
            mask = (topk_idx == e)
            if not bool(mask.any()):
                continue
            slot = mask.float().argmax(dim=-1)
            sel = mask.any(dim=-1)
            idx = torch.nonzero(sel).squeeze(-1)
            counts[e] = float(idx.numel())
            w = topk_w[idx, slot[idx]]
            expert_out = _swiglu_inner(flat[idx], self._w1[e], self._w3[e], self._w2[e])
            out[idx] = out[idx] + w.unsqueeze(-1).to(expert_out.dtype) * expert_out
        if self.training:
            with torch.no_grad():
                target = float(flat.shape[0] * self.top_k) / float(self.n_experts)
                self.bias.add_(torch.sign(target - counts) * 1e-3)
        return out.reshape(B, T, C)


class MLABlock(_MODULE_BASE):
    """Multi-Head Latent Attention: compressed KV latent (rank=n_embd//4) with RoPE on Q/K."""

    def __init__(self, cfg: Profile):
        super().__init__()
        import torch.nn as nn
        self.cfg = cfg
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.latent_rank = max(1, cfg.n_embd // 4)
        self.w_dq = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.w_dqk = nn.Linear(cfg.n_embd, self.latent_rank, bias=False)
        self.w_uk = nn.Linear(self.latent_rank, cfg.n_embd, bias=False)
        self.w_uv = nn.Linear(self.latent_rank, cfg.n_embd, bias=False)
        self.w_o = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)

    def forward(self, h: Any) -> Any:
        import torch
        import torch.nn.functional as F
        B, T, C = h.shape
        q = self.w_dq(h).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        latent = self.w_dqk(h)
        k = self.w_uk(latent).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = self.w_uv(latent).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        cos, sin = _rope_cos_sin(T, self.head_dim, h.device, q.dtype)
        q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.w_o(y)


class MLAMoEBlock(_MODULE_BASE):
    """MLA attention + Fine-Grained MoE SwiGLU, single pre-norm."""

    def __init__(self, cfg: Profile, spec: ArchSpec):
        super().__init__()
        norm = nn.LayerNorm(cfg.n_embd) if spec.norm_type == "layernorm" else RMSNorm(cfg.n_embd)
        self.ln1 = norm
        self.mla = MLABlock(cfg)
        self.ln2 = norm
        if spec.mlp_type == "moe_top2":
            self.moe = FineGrainedMoE(cfg, use_shared=False)
        else:
            self.moe = FineGrainedMoE(cfg, use_shared=True)

    def forward(self, x: Any) -> Any:
        x = x + self.mla(self.ln1(x))
        x = x + self.moe(self.ln2(x))
        return x


class ConceptPatchBackbone(_MODULE_BASE):
    """Hierarchical Concept-Patch (H-Net/BLT-style) strictly causal stride-4 concept backbone.

    Compresses completed causal patches of `patch_size=4` tokens into concept vectors, runs deep
    causal Transformer layers at 4x shorter sequence length, and injects only PAST completed
    concept representations (strictly shifted by 1 patch -> zero future token leakage!) back into
    the local token decoder.
    """

    def __init__(self, cfg: Profile, spec: ArchSpec, n_concept_layers: int, patch_size: int = 4):
        super().__init__()
        import torch.nn as nn
        self.patch_size = patch_size
        self.pool_proj = nn.Linear(cfg.n_embd * patch_size, cfg.n_embd, bias=False)
        self.concept_blocks = nn.ModuleList([Block(cfg, spec) for _ in range(max(1, n_concept_layers))])
        self.unpool_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        import torch
        self.concept_gate = nn.Parameter(torch.tensor(0.5))

    def forward(self, x: Any) -> Any:
        import torch
        B, T, C = x.shape
        P = self.patch_size
        n_full = T // P
        if n_full < 1:
            return x
        # Compress each completed patch [0..P-1], [P..2P-1], ... into one concept token
        chunks = x[:, : n_full * P, :].reshape(B, n_full, P * C)
        concepts = self.pool_proj(chunks)
        for blk in self.concept_blocks:
            concepts = blk(concepts)
        # Strictly causal shift: tokens in patch k (positions k*P .. (k+1)*P-1) may ONLY see
        # concepts from patches <= k-1 (never patch k itself, avoiding future-within-patch leakage!)
        shifted = torch.zeros((B, n_full, C), device=x.device, dtype=concepts.dtype)
        if n_full > 1:
            shifted[:, 1:, :] = self.unpool_proj(concepts[:, :-1, :])
        up = shifted.unsqueeze(2).expand(B, n_full, P, C).reshape(B, n_full * P, C)
        out = x.clone()
        out[:, : n_full * P, :] = out[:, : n_full * P, :] + self.concept_gate.to(x.dtype) * up.to(x.dtype)
        # Tail tokens after n_full*P can safely attend to the last completed concept (n_full - 1)
        if n_full * P < T:
            last_c = self.unpool_proj(concepts[:, -1:, :]).to(x.dtype)
            out[:, n_full * P :, :] = out[:, n_full * P :, :] + self.concept_gate.to(x.dtype) * last_c
        return out


def _init_weights(model: Any, std: float = 0.02) -> None:
    import torch.nn as nn
    for m in model.modules():
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=std)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=std)


# ----------------------------------------------------------------------------------
# Unified model
# ----------------------------------------------------------------------------------
class SmallArchModel(_MODULE_BASE):
    """Unified frontier-inspired small LM built directly from an ArchSpec: every feature is an
    orthogonal data-driven toggle (attention family, MLP family, norm, pos, QK-Norm, residual
    family, value embeddings, softcap, loop passes, MTP heads, concept patch)."""

    def __init__(self, cfg: Profile, spec: ArchSpec, use_cuda: bool = False):
        import torch
        import torch.nn as nn
        super().__init__()
        self.cfg = cfg
        self.spec = spec
        self.arch = spec.name
        self.use_cuda = use_cuda
        self.n_layer = cfg.n_layer
        self.n_head = cfg.n_head
        self.n_embd = cfg.n_embd
        self.vocab_size = cfg.vocab_size
        self.head_dim = cfg.n_embd // cfg.n_head
        # n_kv_heads for growing-KV accounting (GQA 4:1; 0 growing per token for pure_gdn).
        self.n_kv_heads = max(1, cfg.n_head // 4) if spec.attn_type == "gqa" else cfg.n_head
        self.use_softcap = spec.logit_softcap is not None
        self.softcap = float(spec.logit_softcap) if self.use_softcap else None
        self.use_mtp = spec.mtp_heads == 2
        self.use_hc = spec.residual_type == "hyper_conn_4"
        self.use_ve = spec.value_embeds
        self.use_unet = spec.residual_type == "unet_skips"
        self.use_moe = spec.mlp_type in ("moe_top2", "moe_shared_top2")
        self.use_loop = spec.loop_passes == 2
        self.use_concept = spec.concept_patch > 1

        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.wpe = nn.Embedding(cfg.seq_len + 4, cfg.n_embd) if spec.pos_type == "learned_abs" else None
        self.ln_final = (nn.LayerNorm(cfg.n_embd) if spec.norm_type == "layernorm"
                         else RMSNorm(cfg.n_embd))
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        # Value embeddings (low-rank): token -> rank -> emb, mixed into V of early/late layers.
        self.ve_embeds: nn.ModuleList | None = None
        if self.use_ve:
            rank = max(1, cfg.n_embd // 4)
            self.ve_embeds = nn.ModuleList([
                nn.Embedding(cfg.vocab_size, rank),
                nn.Linear(rank, cfg.n_embd, bias=False),
            ])

        self.half = cfg.n_layer // 2
        self.skip_weights = nn.Parameter(torch.ones(self.half)) if self.use_unet and self.half > 0 else None

        self.blocks = nn.ModuleList()
        self.loop_blocks = nn.ModuleList()
        self.post_blocks = nn.ModuleList()
        self.concept_backbone: ConceptPatchBackbone | None = None
        self._build_blocks()

        # Hyper-Connections: learnable 4-stream mixing + dynamic inject weights, near-identity init.
        if self.use_hc:
            self.hc_mix = nn.Parameter(torch.eye(4) * 0.9 + torch.full((4, 4), 0.025))
            self.hc_inject = nn.Parameter(torch.zeros(4))

        # Looped depth: depth-conditioned RMSNorm + residual gate (shared across loop passes).
        if self.use_loop:
            self.loop_norms = nn.ModuleList([RMSNorm(cfg.n_embd) for _ in range(spec.loop_passes)])
            self.loop_alpha = nn.Parameter(torch.full((1,), 0.25))

        # MTP auxiliary next-next-token head.
        if self.use_mtp:
            self.mtp_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        _init_weights(self)
        if self.use_softcap:
            nn.init.zeros_(self.lm_head.weight)  # zero-init output projection (softcap family)

    def _build_blocks(self) -> None:
        cfg = self.cfg
        spec = self.spec
        n = self.n_layer
        if spec.attn_type in ("swa_global_3to1", "gdn_qsa_3to1"):
            w = min(256, cfg.seq_len // 2)
            for i in range(n):
                if spec.attn_type == "swa_global_3to1":
                    window = w if (i % 4 != 3) else None  # 3:1 sliding-window : global
                    self.blocks.append(Block(cfg, spec, window=window))
                else:
                    is_attn = (i % 4 == 0) or (i == n - 1)  # 3:1 GDN : full attention (QSA)
                    if is_attn:
                        self.blocks.append(Block(cfg, spec))
                    else:
                        self.blocks.append(GDNBlock(cfg, spec, use_cuda=self.use_cuda, layer_idx=i))
        elif spec.attn_type == "pure_gdn":
            for i in range(n):
                self.blocks.append(GDNBlock(cfg, spec, use_cuda=self.use_cuda, layer_idx=i))
        elif spec.attn_type == "mla":
            for _ in range(n):
                self.blocks.append(MLAMoEBlock(cfg, spec))
        elif spec.attn_type in ("mha", "gqa"):
            if spec.loop_passes == 2:
                # weight-tied looped middle block: shallow pre/post stacks around L=2 recurrent passes
                n_pre = max(1, n // 4)
                n_post = max(1, n // 4)
                n_mid = max(1, n - n_pre - n_post)
                for _ in range(n_pre):
                    self.blocks.append(Block(cfg, spec))
                for _ in range(n_mid):
                    self.loop_blocks.append(Block(cfg, spec))
                for _ in range(n_post):
                    self.post_blocks.append(Block(cfg, spec))
            else:
                for _ in range(n):
                    self.blocks.append(Block(cfg, spec))
        else:
            raise ValueError(f"unknown attn_type {spec.attn_type!r}")
        if spec.concept_patch > 1:
            n_enc = max(1, n // 4)
            n_dec = max(1, n // 4)
            n_con = max(1, n - n_enc - n_dec)
            for _ in range(n_enc):
                self.blocks.append(Block(cfg, spec))
            self.concept_backbone = ConceptPatchBackbone(cfg, spec, n_concept_layers=n_con,
                                                         patch_size=spec.concept_patch)
            for _ in range(n_dec):
                self.post_blocks.append(Block(cfg, spec))

    def _ve_for_layer(self, layer_idx: int, ids: Any) -> Any:
        if self.ve_embeds is None:
            return None
        emb, up = self.ve_embeds
        n_ve = max(1, min(3, self.half))
        which = None
        if layer_idx < n_ve:
            which = layer_idx
        elif (self.n_layer - 1 - layer_idx) < n_ve:
            which = self.n_layer - 1 - layer_idx
        if which is None:
            return None
        return up(emb(ids))

    def _apply_softcap(self, logits: Any) -> Any:
        if self.softcap is None:
            return logits
        import torch
        cap = float(self.softcap)
        return cap * torch.tanh(logits / cap)

    def _hyper_connect(self, x: Any) -> Any:
        import torch
        # 4-stream Hyper-Connections: replicate to 4 streams, mix across the stream axis with a
        # learnable (near-identity) matrix plus a dynamic per-stream inject weight.
        B, T, C = x.shape
        streams = x.unsqueeze(1).expand(B, 4, T, C)          # [B,4(stream),T,C]
        # mixed[b,o,t,c] = sum_i hc_mix[i,o] * streams[b,i,t,c]  (contract input stream i -> output o)
        mixed = torch.einsum("bits,io->bots", streams, self.hc_mix)  # [B,4,T,C]
        inject = self.hc_inject.view(1, 4, 1, 1)
        mixed = mixed + inject * streams
        return mixed.mean(dim=1)                            # collapse to [B,T,C]

    def forward(self, ids: Any, targets: Any = None) -> dict[str, Any]:
        import torch
        import torch.nn.functional as F
        B, T = ids.shape
        x = self.wte(ids)
        if self.wpe is not None:
            pos = torch.arange(T, device=ids.device).clamp(max=self.wpe.num_embeddings - 1)
            x = x + self.wpe(pos)[None, :, :]
        else:
            # pre-norm final norm for every RoPE-family stack (learned-abs stacks keep raw final x)
            x = self.ln_final(x)

        skips: list[Any] = []
        for idx, blk in enumerate(self.blocks):
            if self.use_unet and self.skip_weights is not None and idx >= self.half and skips:
                x = x + self.skip_weights[idx - self.half] * skips.pop()
            ve_embed = self._ve_for_layer(idx, ids) if self.use_ve else None
            if isinstance(blk, (GDNBlock, MLAMoEBlock)):
                x = blk(x)
            else:
                x = blk(x, ve_embed=ve_embed)
            if self.use_unet and self.skip_weights is not None and idx < self.half:
                skips.append(x)

        if self.use_loop and len(self.loop_blocks) > 0:
            h = x
            for loop_i in range(int(self.spec.loop_passes)):
                h_in = self.loop_norms[loop_i % len(self.loop_norms)](h)
                h_step = h_in
                for lblk in self.loop_blocks:
                    h_step = lblk(h_step)
                h = h + self.loop_alpha.to(h.dtype) * (h_step - h_in)
            x = h
            for pblk in self.post_blocks:
                x = pblk(x)
        elif self.use_concept and self.concept_backbone is not None:
            x = self.concept_backbone(x)
            for pblk in self.post_blocks:
                x = pblk(x)

        if self.use_hc:
            x = self._hyper_connect(x)

        x_norm = self.ln_final(x)
        logits = self._apply_softcap(self.lm_head(x_norm))
        out: dict[str, Any] = {"logits": logits}
        if targets is not None:
            out["loss"] = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
        if self.use_mtp and targets is not None:
            # next-next-token head: `targets` is already shifted by +1 (`t+1`), so shift by -1 targets `t+2`.
            mtp_logits = self._apply_softcap(self.mtp_head(x_norm))
            out["mtp_logits"] = mtp_logits
            tgt2 = torch.roll(targets, shifts=-1, dims=1)
            valid = torch.ones_like(tgt2, dtype=torch.bool)
            valid[:, -1:] = False  # last position has no t+2 target
            mtp_loss = F.cross_entropy(
                mtp_logits.reshape(-1, mtp_logits.shape[-1]), tgt2.reshape(-1),
                reduction="none").view(B, T)
            out["mtp_loss"] = (mtp_loss * valid).sum() / valid.sum().clamp(min=1)
        return out

    def count_params(self) -> tuple[int, int, int, int]:
        """Return (total_params, active_params, non_emb_params, active_non_emb_params)."""
        total = sum(p.numel() for p in self.parameters())
        emb_params = sum(p.numel() for n, p in self.named_parameters()
                         if n.startswith(("wte.", "wpe.", "lm_head.", "mtp_head.", "ve_embeds.")))
        inactive_moe = 0
        for m in self.modules():
            if isinstance(m, FineGrainedMoE):
                routed_total = sum(p.numel() for p in list(m._w1) + list(m._w3) + list(m._w2))
                inactive_moe += int(routed_total * (1.0 - float(m.top_k) / float(m.n_experts)))
        active = total - inactive_moe
        non_emb = total - emb_params
        active_non_emb = active - emb_params
        return total, active, non_emb, active_non_emb

    def analytical_kv_bytes_per_tok(self) -> int:
        """Analytical BF16 KV cache bytes per token at long context (100K+ regime).

        BF16 = 2 bytes; a full-KV attention layer stores K and V = 4 * n_embd bytes/layer/token.
        GQA stores 4 * n_embd * n_kv_heads/n_head (4:1 GQA = 1/4 of MHA). GDN/pure-GDN layers hold
        a constant O(1) recurrent state (0 growing KV). MLA stores one compressed latent
        (2 * n_embd//4). SWA layers use a bounded O(W) ring buffer (0 unbounded growth; only global
        layers count full). ConceptPatch runs concept attention at 1/patch token rate.
        """
        e = self.cfg.n_embd
        kv_bytes = 0
        for blk in self.blocks:
            if isinstance(blk, GDNBlock):
                continue  # constant recurrent state, 0 growing KV bytes/tok
            if isinstance(blk, MLAMoEBlock):
                kv_bytes += 2 * max(1, e // 4)
            elif isinstance(blk, Block):
                if blk.window is None:
                    kv_bytes += int(4 * e * _gqa_kv_scale(e, blk.attn.n_head))
        for blk in self.loop_blocks:
            kv_bytes += int(4 * e * _gqa_kv_scale(e, blk.attn.n_head))
        for blk in self.post_blocks:
            kv_bytes += int(4 * e * _gqa_kv_scale(e, blk.attn.n_head))
        if self.concept_backbone is not None:
            p = max(1, self.concept_backbone.patch_size)
            kv_bytes += (len(self.concept_backbone.concept_blocks) * 4 * e) // p
        return int(kv_bytes)

    def non_emb_flops_per_tok(self) -> float:
        """Analytical forward+backward non-embedding FLOPs per token (~6 * active_non_emb + attention)."""
        _, _, _, active_non_emb = self.count_params()
        # Looped depth executes loop_blocks `loop_passes` times per token
        loop_extra = 0
        if self.use_loop and len(self.loop_blocks) > 0:
            loop_extra = sum(p.numel() for p in self.loop_blocks.parameters())
        eff_params = active_non_emb + loop_extra * (int(self.spec.loop_passes) - 1)
        return float(6 * eff_params + 12 * self.n_layer * self.cfg.seq_len * self.cfg.n_embd)

    def project_hc_spectral_norm(self, max_norm: float = 1.25) -> float:
        """Enforce bounded Hyper-Connection spectral norm <= max_norm (prevents 100B+ residual explosion)."""
        if not self.use_hc:
            return 1.0
        import torch
        with torch.no_grad():
            svals = torch.linalg.svdvals(self.hc_mix.float())
            sn = float(svals.max().item())
            if sn > max_norm:
                self.hc_mix.data.mul_(max_norm / sn)
                sn = max_norm
        return sn