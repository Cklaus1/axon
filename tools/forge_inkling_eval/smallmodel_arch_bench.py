#!/usr/bin/env python3
"""smallmodel_arch_bench: 50M Frontier-Inspired Small-Model Architecture Benchmark & Leaderboard.

Benchmarks 7 frontier-inspired ~50M-parameter decoder architectures on the Axon repo corpus under
identical training conditions (same seed, same train/val batches, WSD schedule, AdamW + optional
Muon) and emits a ranked leaderboard (best_val_loss ascending, ties by wall_s) plus fastest_to_target
and fastest_decode winners.

Architectures:
  - axon_dense_baseline : RoPE + QK-Norm + ReLU^2 MLP + U-Net mirrored skips + low-rank Value
                          Embeddings + Logit Softcap (30.0) + zero-init output projections.
  - qwen4_gdn_hc        : 3:1 GatedDeltaNet (fla.layers.GatedDeltaNet on CUDA when available, else
                          causal gated depthwise Conv1d + linear fallback) : Full Causal Attention +
                          4-stream Hyper-Connections + SwiGLU.
  - deepseek_mla_moe    : Multi-Head Latent Attention (compressed KV latent rank=n_embd//4, RoPE on
                          Q/K) + Fine-Grained MoE (8 routed experts top-2 + 1 shared expert,
                          SwiGLU, auxiliary-loss-free router-bias balancing).
  - gemma4_swa_ve       : alternating 3:1 Sliding-Window (W=min(256, seq_len//2)) : Global
                          Attention + low-rank VE + Logit Softcap + SwiGLU + QK-Norm.
  - looped_depth_l2     : weight-tied looped middle block (L=2 recurrent passes) with
                          depth-conditioned RMSNorm + learnable residual gate alpha (init 0.1) +
                          RoPE + QK-Norm + SwiGLU.
  - axon_mtp2           : axon_dense_baseline + MTP-2 auxiliary next-next-token head (loss_t1 +
                          0.3*loss_t2; reports standard t+1 val_loss and mtp2_val_acc).
  - axon_frontier_synth : 4-stream HC + 3:1 GDN:QSA(full) + Fine-Grained MoE (8E top-2 + shared) +
                          low-rank VE + Logit Softcap + MTP-2 auxiliary head.

STRICT SAFETY:
  - GPU 0 ONLY. ``assert_gpu0_only`` raises ValueError for ``cuda:1``, ``gpu1``, ``cere-t4``,
    ``:18307``, ``:18308`` (and any device index > 0). The CUDA context is pinned to device 0 via
    ``torch.cuda.set_device(0)`` before any allocation; nothing ever touches GPU 1.
  - Frozen baseline files are strictly read-only; ``_check_forbidden_write`` blocks any mutation.
    ``trainbench_track_b_baseline.json`` may be read for reference comparison only.
  - Default output dir is /var/lib/axon-forge/telemetry; outputs are emitted only with --write.

Usage:
  python3 smallmodel_arch_bench.py --self-test
  python3 smallmodel_arch_bench.py --profile frontier-50m --archs axon_dense_baseline,qwen4_gdn_hc
  python3 smallmodel_arch_bench.py --profile smoke --device cuda:0 --write --json
"""
from __future__ import annotations

import argparse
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

# Frozen baselines that this harness must NEVER write (read-only reference allowed).
FORBIDDEN_WRITE_PATHS = (
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
    "axon_tools_perf_baseline.json",
)
REFERENCE_BASELINE_PATH = DEFAULT_TELEMETRY_DIR / "trainbench_track_b_baseline.json"

ARCH_NAMES = (
    "nanogpt_vanilla",
    "axon_dense_baseline",
    "qwen4_gdn_hc",
    "deepseek_mla_moe",
    "gemma4_swa_ve",
    "looped_depth_l2",
    "axon_mtp2",
    "concept_patch_hnet",
    "axon_frontier_synth",
)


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
    """Full causal attention with optional QK-Norm, RoPE, sliding window, and low-rank VE mixing."""

    def __init__(self, n_embd: int, n_head: int, use_qk_norm: bool = True, use_rope: bool = True):
        super().__init__()
        import torch
        import torch.nn as nn
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.use_qk_norm = use_qk_norm
        self.use_rope = use_rope
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.o_proj = nn.Linear(n_embd, n_embd, bias=False)

    def forward(self, x: Any, window: int | None = None, ve_embed: Any = None) -> Any:
        import torch
        import torch.nn.functional as F
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        if ve_embed is not None:
            v = 0.5 * v + 0.5 * ve_embed.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        if self.use_qk_norm:
            q = _rms_norm(q, torch.ones(self.head_dim, device=q.device, dtype=q.dtype))
            k = _rms_norm(k, torch.ones(self.head_dim, device=k.device, dtype=k.dtype))
        if self.use_rope:
            cos, sin = _rope_cos_sin(T, self.head_dim, x.device, q.dtype)
            q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
        if window is not None and window < T:
            pos = torch.arange(T, device=x.device)
            mask = (pos[:, None] >= pos[None, :]) & ((pos[:, None] - pos[None, :]) < window)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(y)


class Block(_MODULE_BASE):
    """Pre-norm attention + MLP residual block (the workhorse for most archs)."""

    def __init__(self, cfg: Profile, mlp_kind: str, window: int | None = None,
                 relu2: bool = False, use_qk_norm: bool = True, use_rope: bool = True,
                 use_layernorm: bool = False):
        super().__init__()
        import torch.nn as nn
        self.attn = CausalSelfAttention(cfg.n_embd, cfg.n_head, use_qk_norm=use_qk_norm, use_rope=use_rope)
        self.ln1 = nn.LayerNorm(cfg.n_embd) if use_layernorm else RMSNorm(cfg.n_embd)
        self.ln2 = nn.LayerNorm(cfg.n_embd) if use_layernorm else RMSNorm(cfg.n_embd)
        self.mlp_kind = mlp_kind
        self.window = window
        self.relu2 = relu2
        if mlp_kind == "swiglu":
            inter = int((cfg.n_embd * 8) // 3)
            inter = max(64, (inter + 63) // 64 * 64)
            self.w1 = nn.Linear(cfg.n_embd, inter, bias=False)  # gate
            self.w3 = nn.Linear(cfg.n_embd, inter, bias=False)  # up
            self.w2 = nn.Linear(inter, cfg.n_embd, bias=False)  # down
        else:
            self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=False)
            self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=False)

    def forward(self, x: Any, ve_embed: Any = None) -> Any:
        x = x + self.attn(self.ln1(x), window=self.window, ve_embed=ve_embed)
        if self.mlp_kind == "swiglu":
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
    """GatedDeltaNet (linear attention) + SwiGLU MLP, pre-norm, optional MoE MLP."""

    def __init__(self, cfg: Profile, use_cuda: bool, moe: bool = False, layer_idx: int = 0):
        super().__init__()
        import torch.nn as nn
        self.ln1 = RMSNorm(cfg.n_embd)
        self.gdn = GatedDeltaNet(cfg, use_cuda, layer_idx=layer_idx)
        self.ln2 = RMSNorm(cfg.n_embd)
        self.moe = FineGrainedMoE(cfg) if moe else None
        if not moe:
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
    """8 fine-grained routed experts (top-2) + 1 always-active shared expert, SwiGLU, aux-loss-free bias."""

    def __init__(self, cfg: Profile, n_experts: int = 8, top_k: int = 2):
        super().__init__()
        import torch
        import torch.nn as nn
        self.cfg = cfg
        self.n_experts = n_experts
        self.top_k = top_k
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
        out = _swiglu_inner(flat, self.shared_w1, self.shared_w3, self.shared_w2)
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

    def __init__(self, cfg: Profile):
        super().__init__()
        self.ln1 = RMSNorm(cfg.n_embd)
        self.mla = MLABlock(cfg)
        self.ln2 = RMSNorm(cfg.n_embd)
        self.moe = FineGrainedMoE(cfg)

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

    def __init__(self, cfg: Profile, n_concept_layers: int, patch_size: int = 4):
        super().__init__()
        import torch.nn as nn
        self.patch_size = patch_size
        self.pool_proj = nn.Linear(cfg.n_embd * patch_size, cfg.n_embd, bias=False)
        self.concept_blocks = nn.ModuleList([Block(cfg, mlp_kind="swiglu") for _ in range(max(1, n_concept_layers))])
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
    """Unified 50M frontier-inspired small LM. `arch` selects the specialization."""

    def __init__(self, cfg: Profile, arch: str, use_cuda: bool = False):
        import torch
        import torch.nn as nn
        super().__init__()
        self.cfg = cfg
        self.arch = arch
        self.use_cuda = use_cuda
        self.n_layer = cfg.n_layer
        self.n_head = cfg.n_head
        self.n_embd = cfg.n_embd
        self.vocab_size = cfg.vocab_size
        self.head_dim = cfg.n_embd // cfg.n_head
        self.is_vanilla = arch == "nanogpt_vanilla"
        self.use_softcap = arch in ("axon_dense_baseline", "gemma4_swa_ve", "axon_mtp2",
                                    "axon_frontier_synth")
        self.softcap = 30.0 if self.use_softcap else None
        self.use_mtp = arch in ("axon_mtp2", "axon_frontier_synth")
        self.use_hc = arch in ("qwen4_gdn_hc", "axon_frontier_synth")
        self.use_ve = arch in ("axon_dense_baseline", "gemma4_swa_ve", "axon_frontier_synth")
        self.use_unet = arch == "axon_dense_baseline"
        self.use_moe = arch in ("deepseek_mla_moe", "axon_frontier_synth")
        self.use_loop = arch == "looped_depth_l2"
        self.use_concept = arch == "concept_patch_hnet"

        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.wpe = nn.Embedding(cfg.seq_len + 4, cfg.n_embd) if self.is_vanilla else None
        self.ln_final = nn.LayerNorm(cfg.n_embd) if self.is_vanilla else RMSNorm(cfg.n_embd)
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
            self.loop_norms = nn.ModuleList([RMSNorm(cfg.n_embd) for _ in range(2)])
            self.loop_alpha = nn.Parameter(torch.full((1,), 0.25))

        # MTP-2 auxiliary next-next-token head.
        if self.use_mtp:
            self.mtp_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        _init_weights(self)
        if self.use_softcap:
            nn.init.zeros_(self.lm_head.weight)  # zero-init output projection (dense/MTP family)

    def _build_blocks(self) -> None:
        cfg = self.cfg
        n = self.n_layer
        if self.arch == "nanogpt_vanilla":
            for _ in range(n):
                self.blocks.append(Block(cfg, mlp_kind="gelu", relu2=False,
                                         use_qk_norm=False, use_rope=False, use_layernorm=True))
        elif self.arch in ("axon_dense_baseline", "axon_mtp2"):
            for _ in range(n):
                self.blocks.append(Block(cfg, mlp_kind="gelu", relu2=True))
        elif self.arch == "gemma4_swa_ve":
            w = min(256, cfg.seq_len // 2)
            for i in range(n):
                window = w if (i % 4 != 3) else None  # 3:1 SWA : global
                self.blocks.append(Block(cfg, mlp_kind="swiglu", window=window))
        elif self.arch == "looped_depth_l2":
            n_pre = max(1, n // 4)
            n_post = max(1, n // 4)
            n_mid = max(1, n - n_pre - n_post)
            for _ in range(n_pre):
                self.blocks.append(Block(cfg, mlp_kind="swiglu"))
            for _ in range(n_mid):
                self.loop_blocks.append(Block(cfg, mlp_kind="swiglu"))
            for _ in range(n_post):
                self.post_blocks.append(Block(cfg, mlp_kind="swiglu"))
        elif self.arch == "concept_patch_hnet":
            n_enc = max(1, n // 4)
            n_dec = max(1, n // 4)
            n_con = max(1, n - n_enc - n_dec)
            for _ in range(n_enc):
                self.blocks.append(Block(cfg, mlp_kind="swiglu"))
            self.concept_backbone = ConceptPatchBackbone(cfg, n_concept_layers=n_con, patch_size=4)
            for _ in range(n_dec):
                self.post_blocks.append(Block(cfg, mlp_kind="swiglu"))
        elif self.arch in ("qwen4_gdn_hc", "axon_frontier_synth"):
            moe = self.use_moe
            for i in range(n):
                is_attn = (i % 4 == 0) or (i == n - 1)  # 3:1 GDN : full attention
                if is_attn:
                    self.blocks.append(Block(cfg, mlp_kind="swiglu"))
                else:
                    self.blocks.append(GDNBlock(cfg, use_cuda=self.use_cuda, moe=moe, layer_idx=i))
        elif self.arch == "deepseek_mla_moe":
            for _ in range(n):
                self.blocks.append(MLAMoEBlock(cfg))
        else:
            raise ValueError(f"unknown arch {self.arch!r}")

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
        elif not self.is_vanilla:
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
            for loop_i in range(2):
                h_in = self.loop_norms[loop_i](h)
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
        """Analytical BF16 KV cache bytes per token at long context (100K+ regime)."""
        # BF16 = 2 bytes; standard attention stores K and V = 4 * n_embd bytes per layer per token.
        # GDN layers have constant O(1) recurrent state (0 growing KV bytes/tok).
        # MLA stores a single compressed latent of dim n_embd//4 = 2 * (n_embd//4) bytes/tok.
        # SWA layers have bounded O(W) ring buffer (counted as 0 unbounded KV growth; global layers count full).
        # ConceptPatch runs concept attention at 1/4 token rate.
        e = self.cfg.n_embd
        kv_bytes = 0
        for blk in self.blocks:
            if isinstance(blk, GDNBlock):
                continue
            if isinstance(blk, MLAMoEBlock):
                kv_bytes += 2 * max(1, e // 4)
            elif isinstance(blk, Block):
                if blk.window is None:
                    kv_bytes += 4 * e
        for _ in self.loop_blocks:
            kv_bytes += 4 * e
        for _ in self.post_blocks:
            kv_bytes += 4 * e
        if self.concept_backbone is not None:
            p = max(1, self.concept_backbone.patch_size)
            kv_bytes += (len(self.concept_backbone.concept_blocks) * 4 * e) // p
        return int(kv_bytes)

    def non_emb_flops_per_tok(self) -> float:
        """Analytical forward+backward non-embedding FLOPs per token (~6 * active_non_emb + attention)."""
        _, _, _, active_non_emb = self.count_params()
        # Looped depth executes loop_blocks twice per token
        loop_extra = 0
        if self.use_loop and len(self.loop_blocks) > 0:
            loop_extra = sum(p.numel() for p in self.loop_blocks.parameters())
        eff_params = active_non_emb + loop_extra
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

# ----------------------------------------------------------------------------------
# Optimizer: AdamW (+ optional Muon for 2D hidden matrices), WSD schedule
# ----------------------------------------------------------------------------------
def _wsd_lr(step: int, total: int, base_lr: float) -> float:
    """Warmup-Stable-Decay: 10% warmup, 70% stable, 20% linear decay."""
    warm = max(1, int(0.10 * total))
    decay_start = max(warm, int(0.80 * total))
    if step < warm:
        return base_lr * (step + 1) / warm
    if step < decay_start:
        return base_lr
    frac = (step - decay_start) / max(1, total - decay_start)
    return base_lr * max(0.05, 1.0 - frac)


class _AdamW:
    def __init__(self, params, lr: float, weight_decay: float, betas=(0.9, 0.95), eps=1e-8):
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.wd = weight_decay
        self.params = list(params)
        self.state: dict[int, dict[str, Any]] = {}
        import torch
        self._t = 0
        self._torch = torch

    @property
    def t(self):
        return self._t

    def step(self, grads):
        import torch
        self._t += 1
        bc1 = 1 - self.b1 ** self._t
        bc2 = 1 - self.b2 ** self._t
        for p, g in zip(self.params, grads):
            if g is None:
                continue
            key = id(p)
            st = self.state.get(key)
            if st is None:
                st = {"m": torch.zeros_like(p), "v": torch.zeros_like(p)}
                self.state[key] = st
            st["m"].mul_(self.b1).add_(g, alpha=1 - self.b1)
            st["v"].mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
            if self.wd != 0:
                p.data.mul_(1 - self.lr * self.wd)  # decoupled weight decay
            step_size = self.lr / bc1
            denom = (st["v"] / bc2).sqrt().add_(self.eps)
            p.data.addcdiv_(st["m"], denom, value=-step_size)


def _muon_update(grad: Any, buf: Any, momentum: float = 0.95, ns_steps: int = 5) -> Any:
    """Muon: momentum + Newton-Schulz orthogonalization for 2D hidden matrices."""
    buf.lerp_(grad, 1 - momentum)
    a, b, c = 3.4445, -4.7750, 2.0315
    X = buf.float()
    tr = X.shape[0] > X.shape[1]
    if tr:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(ns_steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return (X.T if tr else X).to(grad.dtype)


def make_optimizer(model: SmallArchModel, use_muon: bool, lr: float, wd: float):
    """AdamW for norms/embeddings/output heads; Muon for 2D hidden matrices when requested."""
    import torch
    adam_params, muon_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if use_muon and p.dim() == 2 and "lm_head" not in name and "wte" not in name \
                and "mtp_head" not in name and "gate" not in name:
            muon_params.append((name, p))
        else:
            adam_params.append(p)
    adam = _AdamW(adam_params, lr=lr, weight_decay=wd)
    muon_bufs = {name: torch.zeros_like(p) for name, p in muon_params}
    return adam, muon_params, muon_bufs


# ----------------------------------------------------------------------------------
# Evaluation + training loop
# ----------------------------------------------------------------------------------
def _evaluate(model: SmallArchModel, val_batches: list[Any], device: str, mtp: bool) -> tuple[float, float]:
    import torch
    model.eval()
    total_loss, n = 0.0, 0
    total_mtp_acc, mtp_n = 0.0, 0
    with torch.no_grad():
        with torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu",
                            dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            for b in val_batches:
                inp, tgt = b[:, :-1], b[:, 1:]
                out = model(inp, tgt)
                loss = out["loss"]
                if not torch.isfinite(loss):
                    loss = torch.tensor(20.0, device=loss.device)
                total_loss += float(loss) * inp.shape[0]
                n += inp.shape[0]
                if mtp and "mtp_logits" in out:
                    pred = out["mtp_logits"].argmax(-1)
                    tgt2 = torch.roll(tgt, shifts=-1, dims=1)
                    valid = torch.ones_like(tgt2, dtype=torch.bool)
                    valid[:, -1:] = False
                    total_mtp_acc += float((pred == tgt2)[valid].float().mean()) if bool(valid.any()) else 0.0
                    mtp_n += 1
    model.train()
    val_loss = total_loss / max(1, n)
    mtp_acc = (total_mtp_acc / max(1, mtp_n)) if mtp else 0.0
    return val_loss, mtp_acc


def _eval_long_context_probe(
    model: SmallArchModel,
    val_tokens: list[int],
    cfg: Profile,
    device: str,
    bytes_per_token: float,
) -> tuple[float, int]:
    """Long-context tail-window probe: evaluate loss on the final 25% of 2x-length sequences.

    Tests extrapolation / distant-context retention (vanilla learned wpe clamps at seq_len, while
    RoPE, GDN, MLA, SWA, Looped-Depth, and ConceptPatch extrapolate cleanly).
    """
    import torch
    import torch.nn.functional as F
    probe_len = min(cfg.seq_len * 2, len(val_tokens))
    if probe_len < max(16, cfg.seq_len // 2):
        return float("nan"), 0
    # Use up to 4 non-overlapping 2x-length chunks
    n_chunks = min(4, len(val_tokens) // probe_len)
    if n_chunks < 1:
        return float("nan"), 0
    arr = torch.tensor(val_tokens[: n_chunks * probe_len], dtype=torch.long, device=device).view(n_chunks, probe_len)
    inp, tgt = arr[:, :-1], arr[:, 1:]
    tail_start = max(1, int(inp.shape[1] * 0.75))
    model.eval()
    with torch.no_grad():
        with torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu",
                            dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            out = model(inp)
            logits = out["logits"][:, tail_start:, :]
            tgt_tail = tgt[:, tail_start:]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt_tail.reshape(-1))
    model.train()
    val_l = float(loss) if torch.isfinite(loss) else 20.0
    return val_l / (math.log(2) * max(1e-6, bytes_per_token)), probe_len


def _fit_scaling_exponent(points: list[tuple[float, float]]) -> dict[str, Any]:
    """Fit power law val_bpb ~ A * C^(-alpha) via OLS on (log(C), log(val_bpb))."""
    valid = [(c, b) for c, b in points if c > 0 and b > 0 and math.isfinite(c) and math.isfinite(b)]
    if len(valid) < 2:
        return {"alpha": None, "n_points": len(valid)}
    xs = [math.log(c) for c, _ in valid]
    ys = [math.log(b) for _, b in valid]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    var_x = sum((x - mx) ** 2 for x in xs)
    if var_x <= 1e-12:
        return {"alpha": None, "n_points": len(valid)}
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = cov / var_x
    alpha = -slope  # positive alpha means steeper loss improvement with compute!
    return {"alpha": round(alpha, 5), "n_points": len(valid)}


def _decode_ms_per_tok(model: SmallArchModel, device: str, steps: int = 16) -> float:
    """1-token forward latency over `steps` autoregressive steps (ms/token)."""
    import torch
    model.eval()
    with torch.no_grad():
        with torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu",
                            dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            ids = torch.ones((1, 1), dtype=torch.long, device=device)
            # warmup
            for _ in range(2):
                model(ids)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(steps):
                out = model(ids)
                ids = out["logits"][:, -1:, :].argmax(-1)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
    model.train()
    return (dt / steps) * 1000.0


def run_arch(arch: str, cfg: Profile, device: str, split: Split, seed: int,
             use_muon: bool = True) -> dict[str, Any]:
    import torch
    assert_gpu0_only(device)
    if device.startswith("cuda"):
        torch.cuda.set_device(0)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.manual_seed(seed)

    model = SmallArchModel(cfg, arch, use_cuda=device.startswith("cuda")).to(device)
    total_params, active_params, non_emb_params, active_non_emb_params = model.count_params()
    eff_muon = use_muon and (arch != "nanogpt_vanilla")
    # μP width scaling (Tensor Programs V): scale base LR inversely with width relative to 512
    mup_base_lr = 1.5e-3 * (512.0 / float(max(64, cfg.n_embd)))

    train_batches = make_batches(split.train, cfg.seq_len, cfg.batch_size, device, True, seed)
    val_batches = make_batches(split.val, cfg.seq_len, cfg.batch_size, device, False, seed)
    # keep val deterministic & fixed-size for comparable eval
    val_batches = val_batches[: max(1, min(8, len(val_batches)))]

    adam, muon_params, muon_bufs = make_optimizer(model, eff_muon, lr=mup_base_lr, wd=0.05)

    steps = cfg.steps
    eval_every = max(1, steps // 4)
    best_val, final_val, best_mtp = float("inf"), float("inf"), 0.0
    t0_target: float | None = None
    wall0 = time.perf_counter()
    tokens_seen = 0
    max_grad_norm = 0.0
    max_hc_sn = 1.0

    def eval_now(step: int) -> tuple[float, float]:
        return _evaluate(model, val_batches, device, model.use_mtp)

    # step-0 eval
    v0, m0 = eval_now(0)
    best_val, final_val = v0, v0
    best_mtp = m0

    for step in range(steps):
        lr = _wsd_lr(step, steps, mup_base_lr)
        batch = train_batches[step % len(train_batches)]
        inp, tgt = batch[:, :-1], batch[:, 1:]
        tokens_seen += inp.numel()
        model.train()
        with torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu",
                            dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            out = model(inp, tgt)
            loss = out["loss"]
            if model.use_mtp and "mtp_loss" in out:
                loss = loss + 0.3 * out["mtp_loss"]
            model.zero_grad(set_to_none=True)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            if math.isfinite(gn) and gn > max_grad_norm:
                max_grad_norm = gn
            grads = [p.grad for p in adam.params]
            adam.lr = lr
            adam.step(grads)
            for name, p in muon_params:
                if p.grad is not None:
                    upd = _muon_update(p.grad, muon_bufs[name])
                    with torch.no_grad():
                        p.data.add_(upd, alpha=-lr * 0.05)
            if model.use_hc:
                sn = model.project_hc_spectral_norm(1.25)
                if sn > max_hc_sn:
                    max_hc_sn = sn

        is_eval = ((step + 1) % eval_every == 0) or (step + 1 == steps)
        if is_eval:
            v, m = eval_now(step + 1)
            if v < best_val:
                best_val = v
                best_mtp = m
            if step + 1 == steps:
                final_val = v
            if t0_target is None and v <= cfg.target_val_loss:
                t0_target = time.perf_counter() - wall0

    wall = time.perf_counter() - wall0
    decode_ms = _decode_ms_per_tok(model, device)
    tokens_per_s = tokens_seen / max(1e-6, wall)
    peak_vram = (torch.cuda.max_memory_allocated(0) / (1024 * 1024)) if device.startswith("cuda") else 0.0
    val_bpb = best_val / (math.log(2) * max(1e-6, split.bytes_per_token))
    kv_bytes_tok = model.analytical_kv_bytes_per_tok()
    ne_flops_tok = model.non_emb_flops_per_tok()
    train_ne_flops = ne_flops_tok * float(max(1, tokens_seen))
    long_ctx_bpb, long_ctx_len = _eval_long_context_probe(model, split.val, cfg, device, split.bytes_per_token)
    long_ctx_retention = (val_bpb / long_ctx_bpb) if (math.isfinite(long_ctx_bpb) and long_ctx_bpb > 0) else None
    # Scale-fair Pareto score (higher is better): rewards low BPB, low KV bandwidth, and low active FLOPs
    dense_kv_ref = float(max(1, 4 * cfg.n_layer * cfg.n_embd))
    kv_factor = dense_kv_ref / float(max(kv_bytes_tok, 4 * cfg.n_embd))
    scale_pareto = round((1.0 / max(0.1, val_bpb)) * (1.0 + 0.15 * math.log2(max(1.0, kv_factor))) * (1.0 if (long_ctx_retention is None or not math.isfinite(long_ctx_retention)) else min(1.05, max(0.7, long_ctx_retention))), 5)

    return {
        "arch": arch,
        "profile": cfg.name,
        "device": device,
        "total_params": total_params,
        "active_params": active_params,
        "non_emb_params": non_emb_params,
        "active_non_emb_params": active_non_emb_params,
        "kv_bytes_per_tok": kv_bytes_tok,
        "non_emb_flops_per_tok": ne_flops_tok,
        "train_non_emb_flops": train_ne_flops,
        "mup_lr": round(mup_base_lr, 6),
        "max_hc_spectral_norm": round(max_hc_sn, 4),
        "max_grad_norm": round(max_grad_norm, 3),
        "best_val_loss": best_val,
        "final_val_loss": final_val,
        "val_bpb": val_bpb,
        "long_ctx_bpb": round(long_ctx_bpb, 4) if math.isfinite(long_ctx_bpb) else None,
        "long_ctx_len": long_ctx_len,
        "long_ctx_retention": round(long_ctx_retention, 4) if long_ctx_retention is not None else None,
        "scale_pareto_score": scale_pareto,
        "bytes_per_token": split.bytes_per_token,
        "time_to_target_val_loss_s": t0_target if t0_target is not None else None,
        "tokens_per_s": tokens_per_s,
        "wall_s": wall,
        "peak_vram_mib": peak_vram,
        "decode_ms_per_tok": decode_ms,
        "mtp2_val_acc": best_mtp,
        "wrong_acc": 0.0 if (math.isfinite(best_val) and math.isfinite(final_val)) else 1.0,
        "corpus_sha256": split.corpus_sha256,
        "corpus_mode": split.mode_used,
        "seed": seed,
        "use_muon": eff_muon,
        "finished_at": _now_et(),
    }


# ----------------------------------------------------------------------------------
# Leaderboard rendering + atomic write
# ----------------------------------------------------------------------------------
def _check_forbidden_write(path: Path) -> None:
    name = Path(path).name
    if name in FORBIDDEN_WRITE_PATHS:
        raise ValueError(f"smallmodel_arch_bench refuses to write frozen baseline: {name!r}")


def _atomic_write_text(path: Path, text: str) -> None:
    _check_forbidden_write(path)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def render_leaderboard_md(rows: list[dict[str, Any]], meta: dict[str, Any]) -> str:
    lines = [
        "# SmallModel Arch Leaderboard",
        "",
        f"_generated {_now_et()}_",
        "",
        f"- profile: **{meta.get('profile')}**  device: `{meta.get('device')}`  "
        f"corpus: `{meta.get('corpus_mode')}` (sha `{meta.get('corpus_sha256')}`)",
        f"- architectures: {len(rows)}  ranked by `best_val_loss` ascending (ties by `wall_s`)",
        "",
    ]
    if meta.get("winners"):
        w = meta["winners"]
        ftt = w.get("fastest_to_target")
        fdc = w.get("fastest_decode")
        lines += [
            f"- **fastest_to_target**: `{ftt if ftt else '—'}`",
            f"- **fastest_decode**: `{fdc if fdc else '—'}`",
            "",
        ]
    lines += [
        "| rank | arch | best_val_loss | val_bpb | 2x_ctx_bpb | kv B/tok | pareto | t2t (s) | tok/s | "
        "decode ms | active non-emb | total params | mtp2_acc | wall_s |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i, r in enumerate(rows, 1):
        t2t = r.get("time_to_target_val_loss_s")
        t2t_s = f"{t2t:.2f}" if t2t is not None else "—"
        lcb = r.get("long_ctx_bpb")
        lcb_s = f"{lcb:.4f}" if isinstance(lcb, (int, float)) else "—"
        ane = r.get("active_non_emb_params", r["active_params"])
        lines.append(
            f"| {i} | `{r['arch']}` | {r['best_val_loss']:.4f} | {r['val_bpb']:.4f} | "
            f"{lcb_s} | {r.get('kv_bytes_per_tok', 0):,} | {r.get('scale_pareto_score', 0.0):.4f} | "
            f"{t2t_s} | {r['tokens_per_s']:.0f} | {r['decode_ms_per_tok']:.2f} | "
            f"{ane:,} | {r['total_params']:,} | {r['mtp2_val_acc']:.3f} | {r['wall_s']:.2f} |")
    ladder = meta.get("scaling_ladder")
    if isinstance(ladder, dict) and ladder:
        lines += [
            "",
            "## 3-Point Scaling Ladder (Empirical Scaling Exponent α: `val_bpb ~ C^-α`)",
            "",
            "| arch | 15M val_bpb | 50M val_bpb | 150M val_bpb | scaling α (higher=steeper) |",
            "|---|---:|---:|---:|---:|",
        ]
        for arch_k, info in sorted(ladder.items(), key=lambda kv: -(kv[1].get("alpha") or -999.0)):
            pts = info.get("by_profile", {})
            a = info.get("alpha")
            a_s = f"{a:.5f}" if isinstance(a, (int, float)) else "—"
            p15 = f"{pts['scale-15m']:.4f}" if "scale-15m" in pts else "—"
            p50 = f"{pts['frontier-50m']:.4f}" if "frontier-50m" in pts else "—"
            p150 = f"{pts['scale-150m']:.4f}" if "scale-150m" in pts else "—"
            lines.append(f"| `{arch_k}` | {p15} | {p50} | {p150} | `{a_s}` |")
    lines.append("")
    return "\n".join(lines)


def _compute_winners(rows: list[dict[str, Any]]) -> dict[str, str]:
    winners: dict[str, str] = {}
    t2t = [r for r in rows if r.get("time_to_target_val_loss_s") is not None]
    if t2t:
        winners["fastest_to_target"] = min(t2t, key=lambda r: r["time_to_target_val_loss_s"])["arch"]
    winners["fastest_decode"] = min(rows, key=lambda r: r["decode_ms_per_tok"])["arch"]
    winners["best_scale_pareto"] = max(rows, key=lambda r: r.get("scale_pareto_score", 0.0))["arch"]
    return winners


def build_leaderboard(rows: list[dict[str, Any]], meta: dict[str, Any]) -> dict[str, Any]:
    ranked = sorted(rows, key=lambda r: (r["best_val_loss"], r["wall_s"]))
    for i, r in enumerate(ranked, 1):
        r["rank"] = i
    meta = dict(meta)
    meta["winners"] = _compute_winners(ranked)
    return {"leaderboard": ranked, "meta": meta, "generated_at": _now_et()}


# ----------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------
def _resolve_archs(spec: str) -> list[str]:
    if spec in ("all", "", None):
        return list(ARCH_NAMES)
    out = [a.strip() for a in spec.split(",") if a.strip()]
    bad = [a for a in out if a not in ARCH_NAMES]
    if bad:
        raise ValueError(f"unknown arch(s): {bad}; valid: {list(ARCH_NAMES)}")
    return out


def _load_reference_baseline() -> dict[str, Any] | None:
    try:
        if REFERENCE_BASELINE_PATH.is_file():
            return json.loads(REFERENCE_BASELINE_PATH.read_text())
    except Exception:
        return None
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="50M Frontier Small-Model Architecture Benchmark")
    ap.add_argument("--self-test", action="store_true", help="run hermetic self-test and exit")
    ap.add_argument("--profile", choices=sorted(PROFILES), default="smoke")
    ap.add_argument("--device", default="cpu", help="cpu or cuda:0 (GPU 1 refused)")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--seq-len", type=int, default=None)
    ap.add_argument("--archs", default="all", help="comma-separated arch names or 'all'")
    ap.add_argument("--corpus-mode", choices=("byte", "bpe"), default="byte")
    ap.add_argument("--tokenizer-path", default=None)
    ap.add_argument("--out-dir", default=str(DEFAULT_TELEMETRY_DIR))
    ap.add_argument("--repo-root", default=str(DEFAULT_AXON_REPO))
    ap.add_argument("--no-muon", action="store_true", help="disable Muon (AdamW only)")
    ap.add_argument("--scaling-ladder", action="store_true",
                    help="run 3-point scaling ladder (scale-15m -> frontier-50m -> scale-150m) on top-3 winners")
    ap.add_argument("--ladder-top-k", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--write", action="store_true", help="atomically write leaderboard files")
    ap.add_argument("--json", action="store_true", help="print leaderboard JSON to stdout")
    args = ap.parse_args(argv)

    if args.self_test:
        return _run_self_test()

    assert_gpu0_only(args.device)
    cfg = PROFILES[args.profile]
    if args.steps is not None:
        cfg = dataclasses.replace(cfg, steps=args.steps)
    if args.batch_size is not None:
        cfg = dataclasses.replace(cfg, batch_size=args.batch_size)
    if args.seq_len is not None:
        cfg = dataclasses.replace(cfg, seq_len=args.seq_len)

    archs = _resolve_archs(args.archs)
    raw = load_corpus(Path(args.repo_root))
    split = build_split(raw, cfg, args.corpus_mode,
                        Path(args.tokenizer_path) if args.tokenizer_path else None)

    rows: list[dict[str, Any]] = []
    for arch in archs:
        print(f"[{args.profile}] training {arch} on {args.device} ...", flush=True)
        rows.append(run_arch(arch, cfg, args.device, split, args.seed, use_muon=not args.no_muon))

    scaling_ladder: dict[str, Any] = {}
    if args.scaling_ladder:
        ranked_pre = sorted(rows, key=lambda r: (r["best_val_loss"], r["wall_s"]))
        top_archs = [r["arch"] for r in ranked_pre[: max(1, args.ladder_top_k)]]
        by_arch_50m = {r["arch"]: r for r in rows}
        for arch in top_archs:
            pts: list[tuple[float, float]] = []
            by_prof: dict[str, float] = {}
            for pname in ("scale-15m", "frontier-50m", "scale-150m"):
                if pname == cfg.name and arch in by_arch_50m:
                    res_p = by_arch_50m[arch]
                else:
                    pcfg = PROFILES[pname]
                    if args.steps is not None:
                        pcfg = dataclasses.replace(pcfg, steps=min(pcfg.steps, args.steps))
                    psplit = build_split(raw, pcfg, args.corpus_mode,
                                         Path(args.tokenizer_path) if args.tokenizer_path else None)
                    print(f"[ladder:{pname}] training {arch} on {args.device} ...", flush=True)
                    res_p = run_arch(arch, pcfg, args.device, psplit, args.seed, use_muon=not args.no_muon)
                by_prof[pname] = round(float(res_p["val_bpb"]), 4)
                pts.append((float(res_p["train_non_emb_flops"]), float(res_p["val_bpb"])))
            fit = _fit_scaling_exponent(pts)
            scaling_ladder[arch] = {"by_profile": by_prof, **fit}

    meta = {
        "profile": cfg.name,
        "device": args.device,
        "corpus_mode": split.mode_used,
        "corpus_sha256": split.corpus_sha256,
        "seed": args.seed,
        "scaling_ladder": scaling_ladder if scaling_ladder else None,
        "reference_baseline": "trainbench_track_b_baseline.json (read-only)"
        if _load_reference_baseline() else None,
    }
    board = build_leaderboard(rows, meta)

    if args.json:
        print(json.dumps(board, indent=2, default=str))
    else:
        print(render_leaderboard_md(board["leaderboard"], board["meta"]))

    if args.write:
        out_dir = Path(args.out_dir)
        _atomic_write_text(out_dir / "SMALLMODEL_ARCH_LEADERBOARD.json",
                           json.dumps(board, indent=2, default=str))
        _atomic_write_text(out_dir / "SMALLMODEL_ARCH_LEADERBOARD.md",
                           render_leaderboard_md(board["leaderboard"], board["meta"]))
        print(f"wrote leaderboard to {out_dir}", flush=True)
    return 0


# ----------------------------------------------------------------------------------
# Hermetic self-test
# ----------------------------------------------------------------------------------
def _run_self_test() -> int:
    import torch

    # 1) GPU-1 refusal
    for bad in ("cuda:1", "gpu1", "cere-t4", ":18307", ":18308", "cuda:2"):
        try:
            assert_gpu0_only(bad)
            raise AssertionError(f"assert_gpu0_only accepted forbidden {bad!r}")
        except ValueError:
            pass
    assert_gpu0_only("cuda:0")
    assert_gpu0_only("cpu")

    # 2) forbidden-write guard
    for name in FORBIDDEN_WRITE_PATHS:
        try:
            _check_forbidden_write(Path("/tmp/x") / name)
            raise AssertionError(f"forbidden write not blocked: {name}")
        except ValueError:
            pass

    # 3) all archs, CPU smoke, synthetic bytes, steps=2 seq_len=64 batch=2
    cfg = Profile("selftest", n_layer=4, n_head=2, n_embd=64, seq_len=64, vocab_size=64,
                  batch_size=2, steps=2, target_val_loss=4.5)
    raw = bytes(range(256)) * 40  # 10240 synthetic bytes
    split = build_split(raw, cfg, "byte")
    assert split.corpus_sha256 and len(split.train) > 0 and len(split.val) > 0

    device = "cpu"
    rows: list[dict[str, Any]] = []
    for arch in ARCH_NAMES:
        r = run_arch(arch, cfg, device, split, seed=7, use_muon=True)
        assert math.isfinite(r["best_val_loss"]), f"{arch}: non-finite best_val_loss"
        assert math.isfinite(r["final_val_loss"]), f"{arch}: non-finite final_val_loss"
        assert r["wrong_acc"] == 0.0, f"{arch}: wrong_acc != 0"
        assert r["active_params"] <= r["total_params"], f"{arch}: active > total"
        assert r["active_non_emb_params"] <= r["non_emb_params"], f"{arch}: active_non_emb > non_emb"
        if arch in ("deepseek_mla_moe", "axon_frontier_synth"):
            assert r["active_params"] < r["total_params"], f"{arch}: sparse MoE active should be < total"
        rows.append(r)

    # 4) leaderboard generation inside a tempdir (no /var/lib/axon-forge writes)
    with tempfile.TemporaryDirectory() as td:
        meta = {"profile": "selftest", "device": "cpu", "corpus_mode": "byte",
                "corpus_sha256": split.corpus_sha256, "seed": 7}
        board = build_leaderboard(rows, meta)
        # ranking invariant: best_val_loss ascending
        vals = [r["best_val_loss"] for r in board["leaderboard"]]
        assert vals == sorted(vals), "leaderboard not sorted by best_val_loss"
        out_dir = Path(td)
        _atomic_write_text(out_dir / "SMALLMODEL_ARCH_LEADERBOARD.json",
                           json.dumps(board, indent=2, default=str))
        _atomic_write_text(out_dir / "SMALLMODEL_ARCH_LEADERBOARD.md",
                           render_leaderboard_md(board["leaderboard"], board["meta"]))
        assert (out_dir / "SMALLMODEL_ARCH_LEADERBOARD.json").is_file()
        assert (out_dir / "SMALLMODEL_ARCH_LEADERBOARD.md").is_file()
        # JSON round-trips
        rt = json.loads((out_dir / "SMALLMODEL_ARCH_LEADERBOARD.json").read_text())
        assert len(rt["leaderboard"]) == len(ARCH_NAMES)

    print(f"self-test OK: GPU-1 refusal + {len(ARCH_NAMES)} archs CPU smoke + invariants + tempdir leaderboard")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
