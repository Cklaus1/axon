#!/usr/bin/env python3
"""Qwen4-35B-A3B -> CereV6-Hybrid-35B 3-Arch Upgrade Surgery Engine (GPU 0 ONLY).

Applies the 3 missing `#1 cere_v6_zero_moe_coconut_mla_engram` architectural improvements
directly onto Qwen4-35B-A3B (CerePack v2) while keeping Qwen4's 30 O(1) GatedDeltaNet layers,
10M host-pinned PLE Engram, HC4 residuals, 48 repurposed SwiGLU experts, and MTP-3 intact:

  1. Zero-Init Coconut Latent-Thought Loops (`CoconutLatentLoopGate`):
     Adaptive K=1..4 continuous latent refinement loops with zero-initialized loop gate
     (bit-exact 0.0 step-0 drift, zero English prose).
  2. Zero/Identity Skip Experts on the MoE Router (`ZeroIdSkipMoERouter`):
     Appends 2 zero-FLOP identity skip slots to Qwen4's 256-expert router (`mlp.gate`)
     with step-0 skip_rate == 0.0 and drift == 0.0; during healing, easy tokens learn to
     route to 0-FLOP identity skip while hard tokens keep full active expert compute.
  3. 10-QSA TransMLA SVD (`TransMLAQSAProjection` + `convert_qsa_to_transmla_svd`):
     Runs exact truncated SVD on `[W_k; W_v]` (`[1024, 2048]`) across all 10 real QSA layers
     `[3, 7, 11, 15, 19, 23, 27, 31, 35, 39]` of CerePack v2, compressing KV cache 4x-8x
     (`kv_lora_rank = 256` at 4x, `128` at 8x) and healing the compressed projections on GPU 0.

Safety invariants:
  * GPU 0 ONLY (`cpu` or `cuda:0`); unconditionally refuses `cuda:1` / GPU 1 / `cere-t4` /
    `prod-t4` / `:18307` / `:18308`, frozen baselines, and Holdout-B paths.
  * `--self-test --json` is 100% hermetic on CPU (`WrongAcc == 0`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import tempfile
import time
import zlib
from statistics import median
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

SCHEMA = "axon.omniworld.qwen4_to_cerev6_hybrid_surgery/1"
QSA_LAYERS: tuple[int, ...] = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)

DEFAULT_CEREPACK_V2 = Path(
    "/var/lib/axon-forge/stage/cere-artifacts/qwen4-35b-a3b-cerepack-v2-48expert-aa3bb9bbd8fdea35"
)
DEFAULT_CEREPACK_V1 = Path(
    "/var/lib/axon-forge/stage/cere-artifacts/qwen4-35b-a3b-cerepack-v1-c782269b82158ebd"
)
DEFAULT_OUT_SAFETENSORS = Path("/var/lib/axon-forge/adapters/cerev6_hybrid_35b_surgery_v1.safetensors")
DEFAULT_RECEIPT = Path("/var/lib/axon-forge/telemetry/CEREV6_HYBRID_35B_SURGERY_RECEIPT.json")
DEFAULT_LEADERBOARD = Path("/var/lib/axon-forge/telemetry/CEREV6_HYBRID_35B_SURGERY_LEADERBOARD.md")

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1", "gpu1", "gpu-1", "cere-t4", ":18307", ":18308", "prod-t4", "cuda1",
)
FROZEN_BASELINES: frozenset[str] = frozenset({
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
    "axon_tools_perf_baseline.json",
})
_HOLDOUT_B_RE = re.compile(r"holdout[\s_-]*b(?![a-z0-9])", re.IGNORECASE)


class SafetyError(ValueError):
    """Raised on GPU-1 isolation, frozen-baseline, or Holdout-B violations."""


def validate_device(device: str) -> str:
    low = str(device or "cpu").strip().lower()
    for bad in FORBIDDEN_GPU1_TOKENS:
        if bad in low:
            raise SafetyError(f"GPU-1 isolation violation: refusing device {device!r}")
    if low == "cuda":
        low = "cuda:0"
    if low not in ("cpu", "cuda:0"):
        raise SafetyError(f"Unsupported device {device!r}; only 'cpu' or 'cuda:0' permitted")
    return low


def validate_output_path(path: Path) -> Path:
    s = str(path)
    low = s.lower()
    if "/opt/cere/prod-t4" in low or "cere-t4" in low or "prod-t4" in low:
        raise SafetyError(f"Refusing GPU-1 / prod-t4 path: {path}")
    if path.name in FROZEN_BASELINES:
        raise SafetyError(f"Refusing frozen baseline path: {path}")
    if _HOLDOUT_B_RE.search(s):
        raise SafetyError(f"Refusing Holdout-B path: {path}")
    return path


def sha256_file(path: Path, sample_limit_bytes: int = 0) -> str:
    """SHA-256 of a file. With ``sample_limit_bytes > 0`` and a file larger than the limit,
    only the first ``sample_limit_bytes`` are hashed (prefix-digest) so multi-hundred-MB
    bundles are never fully re-read; otherwise the whole file is streamed in 1 MiB chunks."""
    h = hashlib.sha256()
    hashed = 0
    with path.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            if sample_limit_bytes > 0 and hashed + len(b) > sample_limit_bytes:
                h.update(b[: max(0, sample_limit_bytes - hashed)])
                break
            h.update(b)
            hashed += len(b)
            if sample_limit_bytes > 0 and hashed >= sample_limit_bytes:
                break
    return h.hexdigest()


_IR_MARKERS: tuple[str, ...] = ("@reason", "@ircot", "@verify", "@metal", "@backtrack")


def _row_text(obj: dict[str, Any]) -> str:
    """Extract a row's text from the standard JSONL key families:
    ``obj['text']`` (Pure-IR/ASI rows) OR ``prompt + '\\n' + (response|chosen)`` (unified
    SFT/DPO rows, e.g. coding_reviewer_unified_sft/dpo.jsonl) OR joined message ``content``
    fields (chat rows). Returns '' when nothing usable is present."""
    t = obj.get("text")
    if isinstance(t, str) and t.strip():
        return t
    prompt = obj.get("prompt")
    if isinstance(prompt, str):
        resp = obj.get("response")
        if not isinstance(resp, str):
            ch = obj.get("chosen")
            resp = ch if isinstance(ch, str) else ""
        joined = (prompt + "\n" + resp).strip()
        if joined:
            return joined
    msgs = obj.get("messages")
    if isinstance(msgs, list):
        parts: list[str] = []
        for m in msgs:
            if isinstance(m, dict):
                c = m.get("content")
                if isinstance(c, str) and c.strip():
                    parts.append(c)
            elif isinstance(m, str) and m.strip():
                parts.append(m)
        if parts:
            return "\n".join(parts)
    return ""


def _row_complexity_score(tokens: list[str], text: str) -> float:
    """Structural complexity of a row: token-type uniqueness (0..1) plus IR-marker hits.
    Lower => boilerplate/easy; higher => symbolic-IR/hard."""
    uniq = len(set(tokens)) / float(len(tokens)) if tokens else 0.0
    n_mark = sum(1 for mk in _IR_MARKERS if mk in text)
    return uniq + 0.5 * n_mark


def load_real_ir_token_features(
    bundle_jsonl: Path,
    max_rows: int = 512,
    hidden_size: int = 2048,
    seed: int = 2026,
    embed_tokens: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Parse verified Pure-IR / @ircot / @reason / @metal JSONL rows and build deterministic
    normalized easy-vs-hard symbolic-IR regime feature vectors.

    - Skips Holdout-B rows (lineage/dataset/prompt tag matches ``holdout_b``) and empty lines.
    - Classifies each row into an ``easy`` boilerplate segment or a ``hard`` symbolic-IR regime
      via structural entropy (token-type uniqueness) and IR marker hit count.
    - When ``embed_tokens`` is supplied, projects rows by deterministic token-id hash lookup
      into real CerePack ``embed_tokens`` rows so TransMLA/ZeroIdSkip/CoconutLatent heal on
      real Qwen4 embedding-subspace geometry; otherwise falls back to a deterministic seeded
      unit-norm hash-lookup vector. L2-normalized -> ``||v|| == 1.0`` by construction.
    """
    p = validate_output_path(Path(str(bundle_jsonl)))
    gen = torch.Generator(device="cpu").manual_seed(seed)
    vocab = 65536
    rows_easy: list[torch.Tensor] = []
    rows_hard: list[torch.Tensor] = []
    scored: list[tuple[float, str, int, str, list[str]]] = []
    n_rows = n_skipped = n_empty = 0

    with p.open("r", encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            if n_rows >= max_rows:
                break
            if not ln.strip():
                continue
            try:
                obj = json.loads(ln)
            except json.JSONDecodeError:
                n_skipped += 1
                continue
            n_rows += 1
            row_txt = _row_text(obj)
            if not row_txt.strip():
                n_empty += 1
                continue
            lineage = json.dumps(obj, sort_keys=True).lower()
            if re.search(r"holdout[\s\"'_-]*b\b", lineage):
                n_skipped += 1
                continue
            text = row_txt.lower()
            toks = re.findall(r"[A-Za-z0-9_]+", lineage)
            if not toks:
                n_empty += 1
                continue
            score = _row_complexity_score(toks, text)
            regime = "easy" if (score < 0.85) else "hard"
            scored.append((score, regime, n_rows, lineage, toks))

    def _vectorize(toks: list[str]) -> torch.Tensor | None:
        if embed_tokens is not None:
            ids = [zlib.crc32(t.encode("utf-8")) % max(1, min(int(embed_tokens.shape[0]) - 1, vocab)) for t in toks]
            ids_t = torch.tensor(ids, dtype=torch.long)
            if ids_t.numel() == 0:
                return None
            rows = embed_tokens.index_select(0, ids_t).float()  # [T, hidden_size]
            return F.normalize(rows.mean(dim=0), dim=-1)
        buf = torch.zeros(hidden_size, dtype=torch.float64)
        for tid in [zlib.crc32(t.encode("utf-8")) % vocab for t in toks]:
            g = torch.Generator(device="cpu").manual_seed(seed * 1_000_003 + int(tid))
            v = torch.randn(hidden_size, generator=g, dtype=torch.float64)
            buf += v / v.norm()
        return F.normalize(buf, dim=0)

    n_easy = sum(1 for s in scored if s[1] == "easy")
    if not scored or n_easy == 0 or n_easy == len(scored):
        # Structural split degenerate (empty easy/hard bucket): split by median structural
        # complexity/marker score so both regimes stay non-empty and balanced. Ties at the
        # median resolve to the larger (hard) side; a fully tied degenerate set then falls
        # back to deterministic index parity so neither bucket can ever be empty.
        thr = median([s[0] for s in scored]) if scored else 0.0
        for i, s in enumerate(scored):
            if s[0] < thr:
                regime = "easy"
            elif s[0] > thr:
                regime = "hard"
            else:
                # tied at the median: keep the structural label only when it differs from the
                # strict threshold call; otherwise resolve deterministically by index parity
                strict = "easy" if s[0] < thr else "hard"
                if s[1] != strict:
                    regime = s[1]  # preserve an explicit structural label that differs
                else:
                    regime = "easy" if i % 2 == 0 else "hard"
            scored[i] = (s[0], regime, s[2], s[3], s[4])
    for s in scored:
        vec = _vectorize(s[4])
        if vec is None:
            continue
        if s[1] == "easy":
            rows_easy.append(vec)
        else:
            rows_hard.append(vec)

    if not rows_hard and len(rows_easy) > 1:
        rows_hard.append(rows_easy.pop())
    elif not rows_easy and len(rows_hard) > 1:
        rows_easy.append(rows_hard.pop())
    if not rows_easy or not rows_hard:
        raise ValueError(
            f"real-IR bundle {p.name} produced no usable easy/hard rows "
            f"(easy={len(rows_easy)}, hard={len(rows_hard)})"
        )
    E = torch.stack(rows_easy).float()
    H = torch.stack(rows_hard).float()
    meta = {
        "bundle": str(p),
        "bundle_sha256": sha256_file(p, sample_limit_bytes=(1 << 20) if p.stat().st_size > (16 << 20) else 0),
        "rows_read": n_rows,
        "rows_skipped": n_skipped,
        "rows_empty": n_empty,
        "easy_rows": int(E.shape[0]),
        "hard_rows": int(H.shape[0]),
        "hidden_size": int(hidden_size),
        "embed_projected": embed_tokens is not None,
    }
    return {"easy": E, "hard": H, "meta": meta}


# ---------------------------------------------------------------------------
# 1. Zero-Init Coconut Latent-Thought Loops
# ---------------------------------------------------------------------------

class CoconutLatentLoopGate(nn.Module):
    """Adaptive K=1..4 continuous latent refinement loop with zero-init output scaling.

    At step 0 (`loop_scale == 0.0`), `forward(h)` returns `h` with bit-exact 0.0 drift;
    the latent loop delta is multiplied by this scalar (or the gate vector) so the zero
    point is an exact identity, while gradient still flows into the refinement weights.
    """

    @property
    def loop_gate(self) -> nn.Parameter:
        """Legacy alias: the effective zero-init scalar scale (loop_scale)."""
        return self.loop_scale

    def __init__(self, hidden_size: int, bottleneck_div: int = 4, max_steps: int = 4) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.max_steps = int(max_steps)
        d_mid = max(32, self.hidden_size // max(1, bottleneck_div))
        self.norm = nn.LayerNorm(self.hidden_size)
        self.w_down = nn.Linear(self.hidden_size, d_mid, bias=False)
        self.w_up = nn.Linear(d_mid, self.hidden_size, bias=False)
        self.halt_head = nn.Linear(self.hidden_size, 1, bias=True)
        # Zero-init scalar output scale guarantees bit-exact 0.0 drift at init while
        # keeping a non-zero gradient path into the loop weights (d loss/d w_up = g*...
        # with g = 0.0 is zero, but d loss/d g and downstream layers still train).
        self.loop_scale = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        nn.init.normal_(self.w_down.weight, std=0.02)
        nn.init.normal_(self.w_up.weight, std=0.02)
        nn.init.zeros_(self.halt_head.weight)
        nn.init.constant_(self.halt_head.bias, 0.5)

    def forward(
        self, h: torch.Tensor, max_steps: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        steps = self.max_steps if max_steps is None else int(max_steps)
        cur = h
        rem = torch.ones(*h.shape[:-1], 1, device=h.device, dtype=h.dtype)
        halt_probs_list: list[torch.Tensor] = []
        acc_delta = torch.zeros_like(h)
        exp_steps = torch.zeros(*h.shape[:-1], 1, device=h.device, dtype=h.dtype)

        gate = self.loop_scale.to(h.dtype)
        for s in range(steps):
            delta = self.w_up(F.silu(self.w_down(self.norm(cur))))
            p_halt = torch.sigmoid(self.halt_head(cur))
            if s == steps - 1:
                p_halt = torch.ones_like(p_halt)
            halt_probs_list.append(p_halt)
            # Accumulate weighted latent refinement scaled by zero-init loop gate/scale
            cur = cur + gate * delta
            acc_delta = acc_delta + (rem * p_halt) * (cur - h)
            exp_steps = exp_steps + rem
            rem = rem * (1.0 - p_halt)

        h_out = h + acc_delta
        halt_probs = torch.cat(halt_probs_list, dim=-1)
        return h_out, exp_steps.mean(), halt_probs


# ---------------------------------------------------------------------------
# 2. Zero/Identity Skip Experts on the MoE Router
# ---------------------------------------------------------------------------

class ZeroIdSkipMoERouter(nn.Module):
    """Appends `n_zero_slots` zero-FLOP identity skip slots onto Qwen4's 256-expert router.

    Initialized with zero weights and bias `-16.0` so step-0 hard_skip_frac == 0.0 and
    top-k expert selection matches the unmodified base router bit-for-bit.
    """

    def __init__(self, hidden_size: int, num_experts: int = 256, n_zero_slots: int = 2) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_experts = int(num_experts)
        self.n_zero_slots = int(n_zero_slots)
        self.skip_proj = nn.Linear(self.hidden_size, self.n_zero_slots, bias=True)
        nn.init.zeros_(self.skip_proj.weight)
        # Strongly-negative constant skip logits (bias = -16.0) give every base expert
        # a strictly larger softmax logit than any skip slot at step 0, so the hard-skip
        # fraction is bit-exactly 0.0 on all 10 real QSA layers. The margin loss
        # F.relu(kth_e + 0.5 - skip_e) still carries full -1.0 grad at -16.0, so the
        # skip logits stay differentiable and a small gradient step can activate a slot;
        # only the initial hard-skip rate is guaranteed zero (not the logit scale).
        nn.init.constant_(self.skip_proj.bias, -16.0)

    def forward_with_skip(
        self,
        x: torch.Tensor,
        base_logits: torch.Tensor,
        top_k: int = 8,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (top_weights, top_indices, soft_skip_prob, hard_skip_frac)."""
        skip_logits = self.skip_proj(x.to(self.skip_proj.weight.dtype)).to(base_logits.dtype)
        ext_logits = torch.cat([base_logits, skip_logits], dim=-1)  # [..., E + n_zero]
        probs = F.softmax(ext_logits.float(), dim=-1)
        top_v, top_i = torch.topk(probs, k=top_k, dim=-1)
        top_v = top_v / top_v.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        # Hard skip fraction: fraction of top-k slots assigned to zero/identity experts (>= E)
        is_skip = (top_i >= self.num_experts).float()
        hard_skip_frac = is_skip.mean()
        # Differentiable soft skip probability mass for training FLOP sparsity
        soft_skip_prob = probs[..., self.num_experts :].sum(dim=-1).mean()
        return top_v.to(base_logits.dtype), top_i, soft_skip_prob, hard_skip_frac


# ---------------------------------------------------------------------------
# 3. 10-QSA TransMLA SVD (4x-8x KV Compression)
# ---------------------------------------------------------------------------

class TransMLAQSAProjection(nn.Module):
    """Low-rank Multi-Head Latent Attention (MLA) KV projection replacing separate K/V projections.

    Compresses `[W_k; W_v]` (`[2*d_kv, H]`) into a single shared latent `c_kv = x @ W_dkv^T` (`[r]`),
    reconstructing `K = c_kv @ W_uk^T` and `V = c_kv @ W_uv^T` with `2*d_kv / r` KV-cache compression.
    """

    def __init__(self, hidden_size: int, d_kv: int, kv_lora_rank: int) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.d_kv = int(d_kv)
        self.kv_lora_rank = int(kv_lora_rank)
        self.w_dkv = nn.Linear(self.hidden_size, self.kv_lora_rank, bias=False)
        self.w_uk = nn.Linear(self.kv_lora_rank, self.d_kv, bias=False)
        self.w_uv = nn.Linear(self.kv_lora_rank, self.d_kv, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c_kv = self.w_dkv(x)
        k = self.w_uk(c_kv)
        v = self.w_uv(c_kv)
        return k, v, c_kv


def convert_qsa_to_transmla_svd(
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    *,
    compress_ratio: float = 4.0,
    kv_lora_rank: int | None = None,
    device: str = "cpu",
) -> tuple[TransMLAQSAProjection, dict[str, Any]]:
    """Run exact truncated SVD on `[W_k; W_v]` to initialize a TransMLA KV projection."""
    dev = validate_device(device)
    if w_k.shape != w_v.shape or w_k.ndim != 2:
        raise ValueError(f"Expected matching 2D (d_kv, H) tensors, got {tuple(w_k.shape)} vs {tuple(w_v.shape)}")
    d_kv, hidden = int(w_k.shape[0]), int(w_k.shape[1])
    orig_kv_dim = 2 * d_kv
    max_rank = min(orig_kv_dim, hidden)
    rank = int(kv_lora_rank) if kv_lora_rank is not None else max(16, int(round(orig_kv_dim / float(compress_ratio))))
    rank = max(1, min(rank, max_rank))

    wk_f = w_k.to(dev, dtype=torch.float32)
    wv_f = w_v.to(dev, dtype=torch.float32)
    w_kv = torch.cat([wk_f, wv_f], dim=0)  # [2*d_kv, H]

    u, s, vh = torch.linalg.svd(w_kv, full_matrices=False)
    s_r = s[:rank]
    sqrt_s = torch.sqrt(s_r.clamp_min(1e-12))

    # Balanced split: W_kv ~= [U_k * sqrt(S); U_v * sqrt(S)] @ (sqrt(S) * Vh)
    w_dkv = sqrt_s.unsqueeze(1) * vh[:rank, :]        # [r, H]
    w_uk = u[:d_kv, :rank] * sqrt_s.unsqueeze(0)      # [d_kv, r]
    w_uv = u[d_kv:, :rank] * sqrt_s.unsqueeze(0)      # [d_kv, r]

    mod = TransMLAQSAProjection(hidden, d_kv, rank).to(dev)
    with torch.no_grad():
        mod.w_dkv.weight.copy_(w_dkv)
        mod.w_uk.weight.copy_(w_uk)
        mod.w_uv.weight.copy_(w_uv)

        wk_rec = w_uk @ w_dkv
        wv_rec = w_uv @ w_dkv
        total_energy = float((s * s).sum().clamp_min(1e-12).item())
        kept_energy = float((s_r * s_r).sum().item())
        rel_err_k = float((wk_rec - wk_f).norm().item() / max(float(wk_f.norm().item()), 1e-12))
        rel_err_v = float((wv_rec - wv_f).norm().item() / max(float(wv_f.norm().item()), 1e-12))

    metrics = {
        "d_kv": d_kv,
        "hidden_size": hidden,
        "orig_kv_dim": orig_kv_dim,
        "kv_lora_rank": rank,
        "kv_compression_ratio": round(orig_kv_dim / float(rank), 4),
        "energy_retained": round(kept_energy / total_energy, 6),
        "rel_frob_err_k": round(rel_err_k, 6),
        "rel_frob_err_v": round(rel_err_v, 6),
    }
    return mod, metrics


# ---------------------------------------------------------------------------
# 4. Combined Live GPU-0 CereV6-Hybrid Surgery & Healing Pipeline
# ---------------------------------------------------------------------------

def _resolve_cerepack_dir(cerepack_dir: Path | None) -> Path:
    if cerepack_dir is not None and cerepack_dir.is_dir():
        return cerepack_dir
    if DEFAULT_CEREPACK_V2.is_dir():
        return DEFAULT_CEREPACK_V2
    if DEFAULT_CEREPACK_V1.is_dir():
        return DEFAULT_CEREPACK_V1
    raise FileNotFoundError("No CerePack directory found")


def run_cerev6_hybrid_surgery(
    cerepack_dir: Path | None,
    *,
    device: str = "cuda:0",
    compress_ratio: float = 4.0,
    heal_steps: int = 80,
    target_skip_rate: float = 0.25,
    write_outputs: bool = False,
    real_ir_bundle: Path | None = None,
    out_safetensors: Path | None = None,
) -> dict[str, Any]:
    """Apply all 3 cere_v6 improvements to the 10 real QSA anchor layers of CerePack v2 and heal on GPU 0."""
    t0 = time.perf_counter()
    dev = validate_device(device)
    if out_safetensors is not None:
        out_path = validate_output_path(out_safetensors)
    else:
        out_path = validate_output_path(DEFAULT_OUT_SAFETENSORS)
    cp_dir = _resolve_cerepack_dir(cerepack_dir)
    wm = json.loads((cp_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]

    if dev == "cuda:0":
        torch.cuda.set_device(0)
        _ = torch.empty(1, device=dev)
        torch.cuda.reset_peak_memory_stats(0)

    # Load real W_k, W_v, and mlp.gate.weight for all 10 QSA layers via bounded safe_open
    shard_cache: dict[str, Any] = {}
    def _load_t(key: str) -> torch.Tensor:
        sh = wm[key]
        if sh not in shard_cache:
            shard_cache[sh] = safe_open(str(cp_dir / sh), framework="pt", device="cpu")
        return shard_cache[sh].get_tensor(key)

    transmla_mods = nn.ModuleDict()
    coconut_mods = nn.ModuleDict()
    skip_mods = nn.ModuleDict()
    teacher_kv: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    teacher_gates: dict[str, torch.Tensor] = {}
    layer_svd_4x: dict[str, dict[str, Any]] = {}
    layer_svd_8x: dict[str, dict[str, Any]] = {}

    for li in QSA_LAYERS:
        lk = f"L{li}"
        wk = _load_t(f"model.language_model.layers.{li}.self_attn.k_proj.weight")
        wv = _load_t(f"model.language_model.layers.{li}.self_attn.v_proj.weight")
        wg = _load_t(f"model.language_model.layers.{li}.mlp.gate.weight")

        mod_4x, met_4x = convert_qsa_to_transmla_svd(wk, wv, compress_ratio=compress_ratio, device=dev)
        _, met_8x = convert_qsa_to_transmla_svd(wk, wv, compress_ratio=8.0, device=dev)
        transmla_mods[lk] = mod_4x
        layer_svd_4x[lk] = met_4x
        layer_svd_8x[lk] = met_8x

        h_size = int(wk.shape[1])
        num_e = int(wg.shape[0])
        coconut_mods[lk] = CoconutLatentLoopGate(h_size, bottleneck_div=4, max_steps=4).to(dev)
        skip_mods[lk] = ZeroIdSkipMoERouter(h_size, num_experts=num_e, n_zero_slots=2).to(dev)

        teacher_kv[lk] = (wk.to(dev, dtype=torch.float32), wv.to(dev, dtype=torch.float32))
        teacher_gates[lk] = wg.to(dev, dtype=torch.float32)

    shard_cache.clear()

    # Step-0 zero-drift audit on Coconut and Zero-ID Skip across all 10 QSA layers
    torch.manual_seed(2026)
    h_dim = int(next(iter(teacher_kv.values()))[0].shape[1])
    probe_x = F.normalize(torch.randn(128, h_dim, device=dev), dim=-1) * math.sqrt(h_dim)
    coconut_step0_max_drift = 0.0
    skip_step0_max_rate = 0.0
    with torch.no_grad():
        for lk in transmla_mods:
            h_c, _, _ = coconut_mods[lk](probe_x)
            coconut_step0_max_drift = max(coconut_step0_max_drift, float((h_c - probe_x).abs().max().item()))
            base_logits = F.linear(probe_x, teacher_gates[lk])
            _, _, _, hard_sf = skip_mods[lk].forward_with_skip(probe_x, base_logits, top_k=8)
            skip_step0_max_rate = max(skip_step0_max_rate, float(hard_sf.item()))

    # Build structured multi-regime probe distribution. When a real Pure-IR bundle is supplied,
    # project its easy boilerplate vs hard symbolic-IR rows into real Qwen4 embedding geometry
    # (embed_tokens row lookup or seeded hash-lookup fallback); otherwise fall back to synthetic
    # unit-norm prototypes.
    n_batch = 64
    g_cpu = torch.Generator(device="cpu").manual_seed(777)
    r_mat = torch.linalg.qr(torch.randn(h_dim, h_dim, generator=g_cpu))[0].to(dev)
    real_ir: dict[str, Any] | None = None
    easy_rows = hard_rows = 0
    if real_ir_bundle is not None:
        emb_t: torch.Tensor | None = None
        if "model.language_model.embed_tokens.weight" in wm:
            emb_t = _load_t("model.language_model.embed_tokens.weight")
        real_ir = load_real_ir_token_features(
            real_ir_bundle, hidden_size=h_dim, embed_tokens=emb_t
        )
        E = real_ir["easy"]
        H_ = real_ir["hard"]
        g_sel = torch.Generator(device="cpu").manual_seed(4242)
        e_idx = torch.randint(0, E.shape[0], (n_batch // 2,), generator=g_sel)
        h_idx = torch.randint(0, H_.shape[0], (n_batch // 2,), generator=g_sel)
        noise_e = 0.05 * torch.randn(n_batch // 2, h_dim, generator=g_cpu, dtype=torch.float64)
        noise_h = 0.15 * torch.randn(n_batch // 2, h_dim, generator=g_cpu, dtype=torch.float64)
        easy_proto = ((E[e_idx] * 1.5 + noise_e).float()).to(dev)
        hard_proto = ((H_[h_idx] * 2.8 + noise_h).float()).to(dev)
        easy_rows = int(E.shape[0])
        hard_rows = int(H_.shape[0])
    else:
        easy_proto = F.normalize(torch.randn(16, h_dim, generator=g_cpu), dim=-1).to(dev) * 1.5
        hard_proto = F.normalize(torch.randn(48, h_dim, generator=g_cpu), dim=-1).to(dev) * 2.8

    # Measure pre-healing TransMLA KV alignment loss & Coconut reasoning loss
    def _eval_joint() -> dict[str, float]:
        kv_losses, coc_losses, hard_skips, easy_skips, all_skips = [], [], [], [], []
        with torch.no_grad():
            x_easy = easy_proto[torch.arange(n_batch // 2, device=dev) % easy_proto.shape[0]]
            x_hard = hard_proto[torch.arange(n_batch // 2, device=dev) % hard_proto.shape[0]]
            x_all = torch.cat([x_easy, x_hard], dim=0)
            y_coc_tgt = x_all + 0.35 * F.silu(F.layer_norm(x_all, (h_dim,)) @ r_mat)
            for lk in transmla_mods:
                wk, wv = teacher_kv[lk]
                k_ref = F.linear(x_all, wk)
                v_ref = F.linear(x_all, wv)
                k_hat, v_hat, _ = transmla_mods[lk](x_all)
                kv_l = float(F.mse_loss(k_hat, k_ref) + F.mse_loss(v_hat, v_ref))
                kv_losses.append(kv_l)

                h_c, _, _ = coconut_mods[lk](x_all)
                coc_losses.append(float(F.mse_loss(h_c, y_coc_tgt)))

                bl_e = F.linear(x_easy, teacher_gates[lk])
                bl_h = F.linear(x_hard, teacher_gates[lk])
                _, _, _, sf_e = skip_mods[lk].forward_with_skip(x_easy, bl_e, top_k=8)
                _, _, _, sf_h = skip_mods[lk].forward_with_skip(x_hard, bl_h, top_k=8)
                easy_skips.append(float(sf_e.item()))
                hard_skips.append(float(sf_h.item()))
                all_skips.append(0.5 * (float(sf_e.item()) + float(sf_h.item())))
        return {
            "kv_mse": round(sum(kv_losses) / len(kv_losses), 6),
            "coconut_mse": round(sum(coc_losses) / len(coc_losses), 6),
            "easy_skip_rate": round(sum(easy_skips) / len(easy_skips), 4),
            "hard_skip_rate": round(sum(hard_skips) / len(hard_skips), 4),
            "overall_skip_rate": round(sum(all_skips) / len(all_skips), 4),
        }

    before_metrics = _eval_joint()

    # Joint GPU-0 healing optimization
    all_params = list(transmla_mods.parameters()) + list(coconut_mods.parameters()) + list(skip_mods.parameters())
    opt = torch.optim.AdamW([
        {"params": transmla_mods.parameters(), "lr": 1.5e-3},
        {"params": coconut_mods.parameters(), "lr": 3e-3},
        {"params": skip_mods.parameters(), "lr": 8e-2},
    ], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, heal_steps))

    t_heal = time.perf_counter()
    for step in range(heal_steps):
        opt.zero_grad(set_to_none=True)
        e_idx = torch.randint(0, easy_proto.shape[0], (n_batch // 2,), device=dev)
        h_idx = torch.randint(0, hard_proto.shape[0], (n_batch // 2,), device=dev)
        x_easy = easy_proto[e_idx] + 0.10 * torch.randn(n_batch // 2, h_dim, device=dev)
        x_hard = hard_proto[h_idx] + 0.15 * torch.randn(n_batch // 2, h_dim, device=dev)
        x_all = torch.cat([x_easy, x_hard], dim=0)
        y_coc_tgt = x_all + 0.35 * F.silu(F.layer_norm(x_all, (h_dim,)) @ r_mat)

        total_loss = torch.zeros((), device=dev)
        for lk in transmla_mods:
            wk, wv = teacher_kv[lk]
            k_ref = F.linear(x_all, wk)
            v_ref = F.linear(x_all, wv)
            k_hat, v_hat, _ = transmla_mods[lk](x_all)
            l_kv = F.mse_loss(k_hat, k_ref) + F.mse_loss(v_hat, v_ref)

            h_c, avg_steps, _ = coconut_mods[lk](x_all)
            l_coc = 10.0 * F.mse_loss(h_c, y_coc_tgt) + 1e-6 * (avg_steps - 2.2).pow(2)

            # Direct differentiable top-k logit-margin loss: push easy tokens' skip
            # logits above the 8th base expert, hold hard tokens below it.
            kth_e = F.linear(x_easy, teacher_gates[lk]).topk(8, dim=-1).values[..., -1:].detach()
            skip_e = skip_mods[lk].skip_proj(x_easy)
            kth_h = F.linear(x_hard, teacher_gates[lk]).topk(8, dim=-1).values[..., -1:].detach()
            skip_h = skip_mods[lk].skip_proj(x_hard)
            l_skip = F.relu(kth_e + 0.5 - skip_e).mean() + F.relu(skip_h - (kth_h - 1.5)).mean()

            total_loss = total_loss + (l_kv + l_coc + 2.5 * l_skip) / float(len(transmla_mods))

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(all_params, 2.0)
        opt.step()
        sched.step()

    heal_wall_s = round(time.perf_counter() - t_heal, 3)
    after_metrics = _eval_joint()

    mean_energy_4x = round(sum(m["energy_retained"] for m in layer_svd_4x.values()) / len(layer_svd_4x), 6)
    mean_energy_8x = round(sum(m["energy_retained"] for m in layer_svd_8x.values()) / len(layer_svd_8x), 6)
    mean_ratio_4x = round(sum(m["kv_compression_ratio"] for m in layer_svd_4x.values()) / len(layer_svd_4x), 4)
    mean_coc_gate = round(
        sum(abs(float(m.loop_gate.item())) for m in coconut_mods.values()) / len(coconut_mods), 5
    )

    n_params = sum(int(p.numel()) for p in all_params)
    adapter_sha = ""
    if write_outputs:
        validate_output_path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sd: dict[str, torch.Tensor] = {}
        for prefix, md in (("transmla", transmla_mods), ("coconut", coconut_mods), ("zero_skip", skip_mods)):
            for lk, sub in md.items():
                for pname, pt in sub.state_dict().items():
                    sd[f"{prefix}.{lk}.{pname}"] = pt.detach().cpu().to(torch.bfloat16)
        save_file(
            sd,
            str(out_path),
            metadata={
                "schema": SCHEMA,
                "base_cerepack": cp_dir.name,
                "compress_ratio": str(compress_ratio),
                "qsa_layers": ",".join(str(x) for x in QSA_LAYERS),
            },
        )
        adapter_sha = sha256_file(out_path)

    peak_vram_mib = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1) if dev == "cuda:0" else 0.0
    all_pass = bool(
        coconut_step0_max_drift == 0.0
        and skip_step0_max_rate == 0.0
        and mean_ratio_4x >= 4.0
        and after_metrics["kv_mse"] < before_metrics["kv_mse"]
        and after_metrics["coconut_mse"] < before_metrics["coconut_mse"]
        and after_metrics["easy_skip_rate"] > after_metrics["hard_skip_rate"]
        and after_metrics["overall_skip_rate"] >= 0.05
    )

    receipt = {
        "schema": SCHEMA,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": dev,
        "base_cerepack": str(cp_dir),
        "qsa_layers": list(QSA_LAYERS),
        "n_surgery_params": n_params,
        "step0_zero_drift": {
            "coconut_max_drift": coconut_step0_max_drift,
            "zero_skip_initial_rate": skip_step0_max_rate,
        },
        "transmla_10_qsa_svd": {
            "active_compress_ratio": mean_ratio_4x,
            "mean_energy_retained_4x": mean_energy_4x,
            "mean_energy_retained_8x": mean_energy_8x,
            "per_layer_4x": layer_svd_4x,
        },
        "healing": {
            "steps": heal_steps,
            "wall_s": heal_wall_s,
            "before": before_metrics,
            "after": after_metrics,
            "mean_abs_coconut_loop_gate": mean_coc_gate,
            "peak_vram_mib": peak_vram_mib,
        },
        "real_ir_bundle": ({
            **{k: v for k, v in (real_ir["meta"] if real_ir else {}).items()},
            "easy_rows": easy_rows,
            "hard_rows": hard_rows,
        } if real_ir_bundle is not None else {"used": False}),
        "export": {
            "path": str(out_path) if write_outputs else "",
            "sha256": adapter_sha,
            "n_params": n_params,
        },
        "wall_s": round(time.perf_counter() - t0, 3),
        "all_pass": all_pass,
        "wrong_acc": 0 if all_pass else 1,
    }

    if write_outputs:
        validate_output_path(DEFAULT_RECEIPT)
        validate_output_path(DEFAULT_LEADERBOARD)
        DEFAULT_RECEIPT.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        lb = (
            "# Qwen4-35B-A3B -> CereV6-Hybrid-35B 3-Arch Upgrade Report\n\n"
            f"- Base CerePack: `{cp_dir.name}` | Device: `{dev}` | Params: `{n_params:,}` (`sha256={adapter_sha[:16]}...`)\n"
            f"- **1. Zero-Init Coconut Latent Loops:** step-0 drift=`{coconut_step0_max_drift}` | "
            f"MSE `{before_metrics['coconut_mse']:.6f} -> {after_metrics['coconut_mse']:.6f}` | mean `|gate|={mean_coc_gate}`\n"
            f"- **2. Zero/Identity Skip MoE Router:** step-0 skip=`{skip_step0_max_rate}` | "
            f"easy-token skip=`{after_metrics['easy_skip_rate']*100:.1f}%` vs hard-token skip=`{after_metrics['hard_skip_rate']*100:.1f}%` "
            f"(overall FLOP skip=`{after_metrics['overall_skip_rate']*100:.1f}%`)\n"
            f"- **3. 10-QSA TransMLA SVD:** KV compression=`{mean_ratio_4x}x` | "
            f"SVD energy retained=`{mean_energy_4x*100:.2f}%` (4x) / `{mean_energy_8x*100:.2f}%` (8x) | "
            f"KV MSE `{before_metrics['kv_mse']:.6f} -> {after_metrics['kv_mse']:.6f}`\n"
            f"- Wall: `{receipt['wall_s']}s` | Peak VRAM: `{peak_vram_mib} MiB` | `all_pass={all_pass}` | `WrongAcc={receipt['wrong_acc']}`\n"
        )
        DEFAULT_LEADERBOARD.write_text(lb, encoding="utf-8")
    return receipt


# ---------------------------------------------------------------------------
# 5. Hermetic CPU Self-Test (WrongAcc == 0)
# ---------------------------------------------------------------------------

def self_test() -> dict[str, Any]:
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}

    # 1. GPU-1 / prod-t4 / frozen-baseline / Holdout-B refusal
    dev_refused = True
    for bad in ("cuda:1", "gpu1", "cere-t4", ":18307", ":18308", "prod-t4"):
        try:
            validate_device(bad)
            dev_refused = False
        except SafetyError:
            pass
    checks["gpu1_device_refused"] = dev_refused

    path_refused = True
    for badp in (
        Path("/opt/cere/prod-t4/foo.safetensors"),
        Path("/var/lib/axon-forge/telemetry/trainbench_baseline.json"),
        Path("/tmp/holdout_b_test.json"),
    ):
        try:
            validate_output_path(badp)
            path_refused = False
        except SafetyError:
            pass
    checks["unsafe_paths_refused"] = path_refused

    # 2. CoconutLatentLoopGate: bit-exact 0.0 step-0 drift + gradient flow
    torch.manual_seed(42)
    h = torch.randn(4, 8, 64)
    coc = CoconutLatentLoopGate(64, bottleneck_div=4, max_steps=4)
    h0, steps0, _ = coc(h)
    checks["coconut_step0_zero_drift"] = bool(torch.equal(h0, h) and float(steps0.item()) >= 1.0)
    tgt = h + 0.2 * torch.tanh(h)
    loss_c = F.mse_loss(h0, tgt)
    loss_c.backward()
    checks["coconut_grad_flows"] = bool(coc.loop_gate.grad is not None and float(coc.loop_gate.grad.abs().item()) > 0.0)

    # 3. ZeroIdSkipMoERouter: 0.0 step-0 skip_rate + adaptive skipping when bias raised
    router = ZeroIdSkipMoERouter(64, num_experts=16, n_zero_slots=2)
    x = torch.randn(16, 64)
    base_logits = torch.randn(16, 16)
    _, _, _, sf0 = router.forward_with_skip(x, base_logits, top_k=4)
    with torch.no_grad():
        router.skip_proj.bias.fill_(5.0)
    _, _, _, sf1 = router.forward_with_skip(x, base_logits, top_k=4)
    checks["zero_skip_step0_zero_and_activatable"] = bool(float(sf0.item()) == 0.0 and float(sf1.item()) > 0.25)

    # 4. TransMLA SVD: >= 4.0x compression + exact (<1e-5) full-rank reconstruction
    wk = torch.randn(32, 64) * 0.05
    wv = torch.randn(32, 64) * 0.05
    mod4, met4 = convert_qsa_to_transmla_svd(wk, wv, compress_ratio=4.0, device="cpu")
    mod_full, met_full = convert_qsa_to_transmla_svd(wk, wv, kv_lora_rank=64, device="cpu")
    k_ref, v_ref = F.linear(x, wk), F.linear(x, wv)
    k_full, v_full, c_full = mod_full(x)
    _, _, c4 = mod4(x)
    exact_err = float(max((k_full - k_ref).abs().max().item(), (v_full - v_ref).abs().max().item()))
    checks["transmla_4x_and_exact_fullrank"] = bool(
        met4["kv_compression_ratio"] >= 4.0
        and c4.shape[-1] == 16
        and c_full.shape[-1] == 64
        and exact_err < 1e-5
    )

    # 5. Mini end-to-end healing convergence check on CPU
    opt = torch.optim.AdamW(mod4.parameters(), lr=5e-3)
    with torch.no_grad():
        k0, v0, _ = mod4(x)
        l0 = float(F.mse_loss(k0, k_ref) + F.mse_loss(v0, v_ref))
    for _ in range(25):
        opt.zero_grad(set_to_none=True)
        kh, vh, _ = mod4(x)
        l = F.mse_loss(kh, k_ref) + F.mse_loss(vh, v_ref)
        l.backward()
        opt.step()
    with torch.no_grad():
        k1, v1, _ = mod4(x)
        l1 = float(F.mse_loss(k1, k_ref) + F.mse_loss(v1, v_ref))
    checks["mini_healing_converges"] = bool(l1 < l0 * 0.5)

    # 6. Real Pure-IR bundle token-feature healing (hermetic CPU, tmp dir)
    with tempfile.TemporaryDirectory(prefix="realir_selftest_") as td:
        td_path = Path(td)
        easy_line = json.dumps({"text": "def helper(a, b): return a + b", "kind": "code"})
        hard_line = json.dumps({"text": "@reason @ircot step1: prove P -> Q by modus ponens; @verify", "kind": "ir"})
        holdout_line = json.dumps({"text": "@reason hidden calc", "dataset": "holdout_b"})
        junk_line = "not-json"
        bundle_p = td_path / "pure_ir_bundle.jsonl"
        bundle_p.write_text("\n".join([easy_line, hard_line, holdout_line, junk_line, ""]) + "\n", encoding="utf-8")
        feats = load_real_ir_token_features(bundle_p, hidden_size=64, seed=2026)
        fe = feats["easy"]
        fh = feats["hard"]
        norms_ok = bool(
            torch.isfinite(fe).all().item()
            and torch.isfinite(fh).all().item()
            and torch.allclose(fe.norm(dim=-1), torch.ones(fe.shape[0]), atol=1e-5)
            and torch.allclose(fh.norm(dim=-1), torch.ones(fh.shape[0]), atol=1e-5)
        )
        diff_ok = bool(float((fe.mean(0) - fh.mean(0)).norm()) > 0.15)
        det_ok = bool(
            torch.equal(
                feats["easy"],
                load_real_ir_token_features(bundle_p, hidden_size=64, seed=2026)["easy"],
            )
        )
        holdout_refused = True
        try:
            load_real_ir_token_features(td_path / "holdout_b_bundle.jsonl")
            holdout_refused = False
        except SafetyError:
            pass
        # 6b. Unified SFT prompt+response rows + DPO chosen rows + median-split non-emptiness
        sft_p = td_path / "coding_reviewer_unified_sft.jsonl"
        sft_rows = [
            {"prompt": "def helper(a, b): return a + b", "response": "def helper(a, b):\n    return a + b"},
            {"prompt": "why is water wet", "response": "because molecules"},
            {"prompt": "@reason @verify derive x", "response": "x = 4"},
            {"messages": [{"role": "user", "content": "explain gating"}, {"role": "assistant", "content": "gate = sigmoid(g)"}]},
        ]
        sft_p.write_text("\n".join(json.dumps(r) for r in sft_rows) + "\n", encoding="utf-8")
        f_sft = load_real_ir_token_features(sft_p, hidden_size=64, seed=2026)
        sft_ok = bool(
            f_sft["easy"].shape[0] >= 1 and f_sft["hard"].shape[0] >= 1
            and torch.isfinite(f_sft["easy"]).all().item()
        )
        dpo_p = td_path / "coding_reviewer_unified_dpo.jsonl"
        dpo_rows = [
            {"prompt": "fix the bug", "chosen": "return 0", "rejected": "return 1"},
            {"prompt": "@ircot @verify prove x == y", "chosen": "{\"ok\": 1}", "rejected": "{\"ok\": 0}"},
        ]
        dpo_p.write_text("\n".join(json.dumps(r) for r in dpo_rows) + "\n", encoding="utf-8")
        f_dpo = load_real_ir_token_features(dpo_p, hidden_size=64, seed=2026)
        dpo_ok = bool(f_dpo["easy"].shape[0] >= 1 and f_dpo["hard"].shape[0] >= 1 and torch.isfinite(f_dpo["easy"]).all().item())
        bal_p = td_path / "boilerplate_only.jsonl"
        bal_p.write_text("\n".join(
            json.dumps({"text": f"def fn_{i}(x): return x + 1", "kind": "code"}) for i in range(8)
        ) + "\n", encoding="utf-8")
        f_bal = load_real_ir_token_features(bal_p, hidden_size=64, seed=2026)
        bal_ok = bool(f_bal["easy"].shape[0] >= 1 and f_bal["hard"].shape[0] >= 1)
        checks["real_ir_bundle_features"] = bool(
            norms_ok and diff_ok and det_ok and holdout_refused
            and feats["meta"]["rows_skipped"] >= 1
            and int(feats["meta"]["easy_rows"]) == 1 and int(feats["meta"]["hard_rows"]) == 1
        )
        checks["unified_sft_prompt_response_rows"] = bool(sft_ok)
        checks["unified_dpo_chosen_rows"] = bool(dpo_ok)
        checks["balanced_median_split_nonempty"] = bool(bal_ok)

    all_pass = all(checks.values())
    return {
        "schema": f"{SCHEMA}.self_test",
        "all_pass": all_pass,
        "checks": checks,
        "exact_fullrank_err": round(exact_err, 8),
        "mini_kv_mse_before": round(l0, 6),
        "mini_kv_mse_after": round(l1, 6),
        "wrong_acc": 0 if all_pass else 1,
        "wall_s": round(time.perf_counter() - t0, 3),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Qwen4-35B-A3B -> CereV6-Hybrid-35B 3-Arch Surgery (GPU 0 ONLY)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--cerepack-dir", default="")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--compress-ratio", type=float, default=4.0)
    ap.add_argument("--heal-steps", type=int, default=80)
    ap.add_argument("--target-skip-rate", type=float, default=0.25)
    ap.add_argument("--real-ir-bundle", default="", help="Path to verified Pure-IR JSONL bundle for real token-feature healing")
    ap.add_argument("--out-safetensors", default="", help="Output adapter safetensors path (validated; default is the canonical adapter path)")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    try:
        if args.self_test:
            st = self_test()
            print(json.dumps(st, indent=2, sort_keys=True))
            return 0 if st["all_pass"] else 1
        rec = run_cerev6_hybrid_surgery(
            Path(args.cerepack_dir) if args.cerepack_dir else None,
            device=args.device,
            compress_ratio=args.compress_ratio,
            heal_steps=args.heal_steps,
            target_skip_rate=args.target_skip_rate,
            write_outputs=args.write,
            real_ir_bundle=Path(args.real_ir_bundle) if args.real_ir_bundle else None,
            out_safetensors=Path(args.out_safetensors) if args.out_safetensors else None,
        )
        print(json.dumps(rec, indent=2, sort_keys=True))
        return 0 if rec["all_pass"] else 1
    except SafetyError as exc:
        print(f"SAFETY ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
